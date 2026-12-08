import argparse
import os
import time
from pathlib import Path
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from data.loader import TokenShardDataset
from model.transformer import ModelConfig, Transformer
from model.io import load_config
from train.checkpoint import save_checkpoint, resume_checkpoint
from train.utils import setup_distributed, seed_all, cosine_lr, autocast_context, cleanup


@torch.no_grad()
def evaluate(model, loader, device, steps, dtype):
    model.eval(); losses = []
    for i, (x, y) in enumerate(loader):
        if i >= steps: break
        with autocast_context(device, dtype): losses.append(model(x.to(device), y.to(device))[1].item())
    model.train()
    return sum(losses) / max(1, len(losses))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/model_25m.yaml"); p.add_argument("--data", required=True)
    p.add_argument("--output", default="artifacts/pretrain"); p.add_argument("--resume"); p.add_argument("--wandb-project")
    args = p.parse_args(); cfg = load_config(args.config); tc, mc = cfg["train"], ModelConfig(**cfg["model"])
    distributed, rank, local_rank, device = setup_distributed(); seed_all(tc["seed"], rank)
    train_ds = TokenShardDataset(args.data, mc.max_seq_len, "train"); val_ds = TokenShardDataset(args.data, mc.max_seq_len, "validation")
    sampler = DistributedSampler(train_ds, shuffle=True, seed=tc["seed"]) if distributed else None
    loader = DataLoader(train_ds, tc["batch_size"], shuffle=sampler is None, sampler=sampler, num_workers=tc["num_workers"], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, tc["batch_size"], shuffle=False, num_workers=0)
    if len(loader) == 0: raise ValueError("not enough training tokens for one batch")
    model = Transformer(mc).to(device); print(f"parameters: {model.num_parameters():,}") if rank == 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["learning_rate"], betas=(0.9, 0.95), weight_decay=tc["weight_decay"], fused=device.type == "cuda")
    start = resume_checkpoint(args.resume, model, optimizer) if args.resume else 0
    if tc.get("compile") and hasattr(torch, "compile"): model = torch.compile(model)
    if distributed: model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and tc["dtype"] == "float16")
    run = None
    if rank == 0 and args.wandb_project:
        import wandb; run = wandb.init(project=args.wandb_project, config=cfg)
    iterator = iter(loader); tokens_seen = 0; wall = time.time(); optimizer.zero_grad(set_to_none=True)
    for step in range(start, tc["max_steps"]):
        lr = cosine_lr(step, tc["max_steps"], tc["warmup_steps"], tc["learning_rate"], tc["min_lr_ratio"])
        for group in optimizer.param_groups: group["lr"] = lr
        total_loss = 0.0
        for micro in range(tc["grad_accum_steps"]):
            try: x, y = next(iterator)
            except StopIteration:
                if sampler: sampler.set_epoch(step)
                iterator = iter(loader); x, y = next(iterator)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            sync = micro == tc["grad_accum_steps"] - 1
            context = model.no_sync() if distributed and not sync else __import__("contextlib").nullcontext()
            with context, autocast_context(device, tc["dtype"]):
                loss = model(x, y)[1] / tc["grad_accum_steps"]
            scaler.scale(loss).backward(); total_loss += loss.item(); tokens_seen += x.numel() * (dist_world := (torch.distributed.get_world_size() if distributed else 1))
        scaler.unscale_(optimizer); grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        if rank == 0 and (step + 1) % 10 == 0:
            elapsed = time.time() - wall; metrics = {"loss": total_loss, "perplexity": min(1e6, __import__("math").exp(total_loss)), "lr": lr, "grad_norm": float(grad_norm), "tokens_per_sec": tokens_seen / elapsed, "step": step + 1}
            print(metrics); run.log(metrics) if run else None; wall = time.time(); tokens_seen = 0
        if (step + 1) % tc["eval_interval"] == 0 and len(val_ds):
            value = evaluate(model, val_loader, device, tc["eval_steps"], tc["dtype"])
            if distributed:
                value_tensor = torch.tensor(value, device=device); torch.distributed.all_reduce(value_tensor); value = value_tensor.item() / torch.distributed.get_world_size()
            if rank == 0:
                print("validation_loss", value); run.log({"validation_loss": value, "step": step + 1}) if run else None
        if rank == 0 and (step + 1) % tc["save_interval"] == 0: save_checkpoint(Path(args.output) / f"step-{step+1}.pt", model, optimizer, step + 1, cfg)
    if rank == 0: save_checkpoint(Path(args.output) / "final.pt", model, optimizer, tc["max_steps"], cfg)
    if run: run.finish()
    cleanup()


if __name__ == "__main__": main()

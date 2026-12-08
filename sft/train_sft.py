import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from model.io import load_model, load_config
from sft.lora import apply_lora, lora_state_dict
from train.utils import autocast_context, cosine_lr, seed_all


class JsonlSFT(Dataset):
    def __init__(self, path): self.rows = [json.loads(x) for x in open(path, encoding="utf-8")]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def collate(rows, pad_id=0):
    n = max(len(r["input_ids"]) for r in rows); x = torch.full((len(rows), n), pad_id, dtype=torch.long); y = torch.full_like(x, -100)
    for i, r in enumerate(rows):
        m = len(r["input_ids"]); x[i, :m] = torch.tensor(r["input_ids"]); y[i, :m] = torch.tensor(r["labels"])
    return x, y


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/model_25m.yaml"); p.add_argument("--checkpoint", required=True); p.add_argument("--data", required=True)
    p.add_argument("--output", default="artifacts/sft/model.pt"); p.add_argument("--mode", choices=["full", "lora"], default="lora"); p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5); p.add_argument("--batch-size", type=int, default=2); p.add_argument("--grad-accum", type=int, default=8); p.add_argument("--lora-rank", type=int, default=16)
    args = p.parse_args(); cfg = load_config(args.config); seed_all(cfg["train"]["seed"]); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.config, args.checkpoint, str(device)); replaced = apply_lora(model, args.lora_rank) if args.mode == "lora" else []
    print("LoRA modules:", len(replaced)); ds = JsonlSFT(args.data); loader = DataLoader(ds, args.batch_size, shuffle=True, collate_fn=collate)
    params = [x for x in model.parameters() if x.requires_grad]; opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    total = args.epochs * len(loader); step = 0; opt.zero_grad(set_to_none=True); model.train()
    for epoch in range(args.epochs):
        for x, y in loader:
            lr = cosine_lr(step, total, max(1, total // 20), args.lr, 0.1)
            for g in opt.param_groups: g["lr"] = lr
            with autocast_context(device, cfg["train"]["dtype"]): loss = model(x.to(device), y.to(device))[1] / args.grad_accum
            loss.backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            if step % 20 == 0: print({"step": step, "loss": loss.item() * args.grad_accum, "lr": lr})
            step += 1
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    state = lora_state_dict(model) if args.mode == "lora" else model.state_dict(); torch.save({"model": state, "mode": args.mode, "config": cfg}, out)


if __name__ == "__main__": main()

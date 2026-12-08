import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from model.io import load_model, load_config
from train.utils import autocast_context, seed_all


class Pairs(Dataset):
    def __init__(self, path): self.rows = [json.loads(x) for x in open(path, encoding="utf-8")]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def pad(rows, key, value):
    n = max(len(r[key]) for r in rows); out = torch.full((len(rows), n), value, dtype=torch.long)
    for i, r in enumerate(rows): out[i, :len(r[key])] = torch.tensor(r[key])
    return out


def collate(rows):
    return tuple(pad(rows, key, -100 if "labels" in key else 0) for key in ("chosen_ids", "chosen_labels", "rejected_ids", "rejected_labels"))


def sequence_logps(model, ids, labels):
    logits = model(ids)[0]; mask = labels != -100; safe = labels.masked_fill(~mask, 0)
    token_logps = F.log_softmax(logits, -1).gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(-1)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/model_25m.yaml"); p.add_argument("--checkpoint", required=True); p.add_argument("--data", required=True)
    p.add_argument("--output", default="artifacts/dpo/model.pt"); p.add_argument("--beta", type=float, default=0.1); p.add_argument("--lr", type=float, default=5e-7); p.add_argument("--batch-size", type=int, default=1); p.add_argument("--epochs", type=int, default=1)
    args = p.parse_args(); cfg = load_config(args.config); seed_all(cfg["train"]["seed"]); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = load_model(args.config, args.checkpoint, str(device)); reference = load_model(args.config, args.checkpoint, str(device)).eval()
    for p0 in reference.parameters(): p0.requires_grad_(False)
    loader = DataLoader(Pairs(args.data), args.batch_size, shuffle=True, collate_fn=collate); opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    step = 0
    for _ in range(args.epochs):
        for ci, cl, ri, rl in loader:
            ci, cl, ri, rl = (x.to(device) for x in (ci, cl, ri, rl))
            with autocast_context(device, cfg["train"]["dtype"]):
                pc, pr = sequence_logps(policy, ci, cl), sequence_logps(policy, ri, rl)
                with torch.no_grad(): rc, rr = sequence_logps(reference, ci, cl), sequence_logps(reference, ri, rl)
                margin = (pc - pr) - (rc - rr); loss = -F.logsigmoid(args.beta * margin).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
            if step % 20 == 0: print({"step": step, "loss": loss.item(), "reward_margin": (args.beta * margin).mean().item()})
            step += 1
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); torch.save({"model": policy.state_dict(), "config": cfg}, out)


if __name__ == "__main__": main()

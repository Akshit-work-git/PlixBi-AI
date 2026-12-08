import argparse
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from align.dpo import Pairs, collate
from model.io import load_model, load_config


class RewardModel(nn.Module):
    def __init__(self, backbone):
        super().__init__(); self.backbone = backbone; self.head = nn.Linear(backbone.cfg.dim, 1, bias=False)

    def forward(self, ids):
        hidden = self.backbone.hidden_states(ids); last = (ids != 0).sum(1).clamp_min(1) - 1
        return self.head(hidden[torch.arange(ids.size(0), device=ids.device), last]).squeeze(-1)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--data", required=True); p.add_argument("--output", default="artifacts/reward/model.pt")
    p.add_argument("--epochs", type=int, default=1); p.add_argument("--batch-size", type=int, default=2); p.add_argument("--lr", type=float, default=1e-5); args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model = RewardModel(load_model(args.config, args.checkpoint)).to(device)
    loader = DataLoader(Pairs(args.data), args.batch_size, shuffle=True, collate_fn=collate); opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for _ in range(args.epochs):
        for ci, _, ri, _ in loader:
            cr, rr = model(ci.to(device)), model(ri.to(device)); loss = -F.logsigmoid(cr - rr).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True); torch.save({"model": model.state_dict(), "config": load_config(args.config)}, out)


if __name__ == "__main__": main()

import argparse
import math
import torch
from torch.utils.data import DataLoader
from data.loader import TokenShardDataset
from model.io import load_model, load_config


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--data", required=True); p.add_argument("--batch-size", type=int, default=4); p.add_argument("--max-batches", type=int, default=100); args = p.parse_args()
    cfg = load_config(args.config); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model = load_model(args.config, args.checkpoint, str(device)).eval()
    loader = DataLoader(TokenShardDataset(args.data, cfg["model"]["max_seq_len"], "validation"), args.batch_size)
    total_loss = total_tokens = 0
    with torch.inference_mode():
        for i, (x, y) in enumerate(loader):
            if i >= args.max_batches: break
            _, loss = model(x.to(device), y.to(device)); count = y.numel(); total_loss += loss.item() * count; total_tokens += count
    nll = total_loss / total_tokens; print({"negative_log_likelihood": nll, "perplexity": math.exp(min(20, nll)), "tokens": total_tokens})


if __name__ == "__main__": main()

import argparse
from pathlib import Path
import torch
from model.io import load_model, load_config
from sft.lora import apply_lora, merge_lora


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True, help="base checkpoint"); p.add_argument("--adapter", required=True); p.add_argument("--output", required=True); args = p.parse_args()
    model = load_model(args.config, args.checkpoint); state = torch.load(args.adapter, map_location="cpu", weights_only=False)["model"]
    first = next(v for k, v in state.items() if k.endswith(".A")); apply_lora(model, rank=first.shape[0]); missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected: raise ValueError(f"unexpected adapter keys: {unexpected}")
    model = merge_lora(model); out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": load_config(args.config)}, out); print("saved merged model to", out)


if __name__ == "__main__": main()

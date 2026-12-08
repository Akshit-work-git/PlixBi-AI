from pathlib import Path
import torch
import yaml
from model.transformer import ModelConfig, Transformer


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(config_path: str, checkpoint: str | None = None, device: str = "cpu") -> Transformer:
    cfg = load_config(config_path)
    model = Transformer(ModelConfig(**cfg["model"]))
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state), strict=True)
    return model.to(device)

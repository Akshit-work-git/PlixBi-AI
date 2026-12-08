from pathlib import Path
import random
import numpy as np
import torch


def save_checkpoint(path, model, optimizer, step, config):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    raw = raw._orig_mod if hasattr(raw, "_orig_mod") else raw
    state = {"model": raw.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "config": config,
             "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}}
    torch.save(state, path)


def resume_checkpoint(path, model, optimizer=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    raw = model.module if hasattr(model, "module") else model
    raw = raw._orig_mod if hasattr(raw, "_orig_mod") else raw
    raw.load_state_dict(state["model"])
    if optimizer is not None and "optimizer" in state: optimizer.load_state_dict(state["optimizer"])
    if "rng" in state:
        random.setstate(state["rng"]["python"]); np.random.set_state(state["rng"]["numpy"]); torch.set_rng_state(state["rng"]["torch"])
    return int(state.get("step", 0))

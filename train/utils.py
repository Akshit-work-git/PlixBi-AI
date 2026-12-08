import math
import os
import random
from contextlib import nullcontext
import numpy as np
import torch
import torch.distributed as dist


def setup_distributed():
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        rank, local_rank = dist.get_rank(), int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, rank, local_rank, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, device


def seed_all(seed: int, rank: int = 0):
    random.seed(seed + rank); np.random.seed(seed + rank); torch.manual_seed(seed + rank)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed + rank)


def cosine_lr(step: int, max_steps: int, warmup: int, peak: float, min_ratio: float):
    if step < warmup: return peak * (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def autocast_context(device, dtype_name: str):
    if device.type != "cuda": return nullcontext()
    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def cleanup():
    if dist.is_initialized(): dist.destroy_process_group()

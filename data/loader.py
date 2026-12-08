import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class TokenShardDataset(Dataset):
    def __init__(self, directory: str | Path, seq_len: int, split: str = "train"):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        self.arrays = [np.memmap(directory / s["file"], mode="r", dtype=np.uint32) for s in manifest["shards"] if s["split"] == split]
        self.seq_len = seq_len
        self.samples = [max(0, (len(a) - 1) // seq_len) for a in self.arrays]
        self.cumulative = np.cumsum(self.samples)

    def __len__(self):
        return int(self.cumulative[-1]) if len(self.cumulative) else 0

    def __getitem__(self, idx):
        shard = int(np.searchsorted(self.cumulative, idx, side="right"))
        before = 0 if shard == 0 else int(self.cumulative[shard - 1])
        start = (idx - before) * self.seq_len
        chunk = np.asarray(self.arrays[shard][start:start+self.seq_len+1], dtype=np.int64)
        return torch.from_numpy(chunk[:-1].copy()), torch.from_numpy(chunk[1:].copy())

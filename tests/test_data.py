import json
import numpy as np
from data.clean import MinHashDeduper, normalize_text, quality_ok
from data.loader import TokenShardDataset


def test_clean_and_dedup():
    text = "The quick brown fox is in the field. " * 30
    assert quality_ok(normalize_text(text))
    d = MinHashDeduper()
    assert not d.is_duplicate(text)
    assert d.is_duplicate(text + " Extra words.")


def test_shard_loader(tmp_path):
    np.arange(41, dtype=np.uint32).tofile(tmp_path / "train-00000.bin")
    (tmp_path / "manifest.json").write_text(json.dumps({"shards": [{"file": "train-00000.bin", "split": "train", "tokens": 41}]}))
    ds = TokenShardDataset(tmp_path, seq_len=8)
    assert len(ds) == 5
    x, y = ds[1]
    assert x.tolist() == list(range(8, 16)) and y.tolist() == list(range(9, 17))

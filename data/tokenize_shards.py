import argparse
import json
from pathlib import Path
import numpy as np
from tokenizer import ChatTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--output-dir", default="artifacts/tokens")
    p.add_argument("--shard-tokens", type=int, default=10_000_000)
    p.add_argument("--validation-fraction", type=float, default=0.01)
    args = p.parse_args()
    tok, out = ChatTokenizer(args.tokenizer), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    buffers = {"train": [], "validation": []}; counts = {"train": 0, "validation": 0}; shards = []

    def flush(split):
        if not buffers[split]: return
        idx = counts[split]; arr = np.asarray(buffers[split], dtype=np.uint32)
        name = f"{split}-{idx:05d}.bin"; arr.tofile(out / name)
        shards.append({"file": name, "split": split, "tokens": int(arr.size)})
        counts[split] += 1; buffers[split].clear()

    with open(args.input, encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line); split = "validation" if (i * 2654435761 % 10_000) < args.validation_fraction * 10_000 else "train"
            buffers[split].extend(tok.encode(row["text"], add_bos=True, add_eos=True))
            if len(buffers[split]) >= args.shard_tokens: flush(split)
    flush("train"); flush("validation")
    (out / "manifest.json").write_text(json.dumps({"dtype": "uint32", "vocab_size": tok.vocab_size, "shards": shards}, indent=2))
    print("wrote", len(shards), "shards to", out)


if __name__ == "__main__": main()

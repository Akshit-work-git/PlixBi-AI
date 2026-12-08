import argparse
import json
import random
from pathlib import Path
from datasets import load_dataset
from data.clean import MinHashDeduper, exact_hash, normalize_text, quality_ok

SOURCES = {
    "fineweb": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", field="text", kind="web"),
    "wikipedia": dict(path="wikimedia/wikipedia", name="20231101.en", split="train", field="text", kind="web"),
    "code": dict(path="bigcode/the-stack-smol", name=None, split="train", field="content", kind="code"),
    "math": dict(path="open-web-math/open-web-math", name=None, split="train", field="text", kind="web"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="artifacts/raw/clean.jsonl")
    p.add_argument("--sources", nargs="+", default=list(SOURCES))
    p.add_argument("--samples-per-source", type=int, default=2500)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    random.seed(args.seed)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    exact, deduper, counts = set(), MinHashDeduper(), {}
    with out.open("w", encoding="utf-8") as f:
        for source in args.sources:
            spec = SOURCES[source]
            ds = load_dataset(spec["path"], spec["name"], split=spec["split"], streaming=True)
            ds = ds.shuffle(seed=args.seed, buffer_size=10_000)
            kept = 0
            for row in ds:
                text = normalize_text(str(row.get(spec["field"], "")))
                digest = exact_hash(text)
                if digest in exact or not quality_ok(text, spec["kind"]) or deduper.is_duplicate(text):
                    continue
                exact.add(digest)
                f.write(json.dumps({"text": text, "source": source}, ensure_ascii=False) + "\n")
                kept += 1
                if kept >= args.samples_per_source:
                    break
            counts[source] = kept
            print(source, kept)
    print("saved", sum(counts.values()), "documents to", out)


if __name__ == "__main__":
    main()

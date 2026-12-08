import argparse
import json
from pathlib import Path
from datasets import load_dataset
from tokenizer import ChatTokenizer
from sft.chat import encode_chat_for_sft

SOURCES = {
    "openhermes": ("teknium/OpenHermes-2.5", "train"),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "train_sft"),
    "alpaca": ("tatsu-lab/alpaca", "train"),
}


def convert(row):
    if "messages" in row: return [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    if "conversations" in row:
        roles = {"system": "system", "human": "user", "gpt": "assistant"}
        return [{"role": roles.get(m["from"], m["from"]), "content": m["value"]} for m in row["conversations"]]
    prompt = row.get("instruction", "") + (("\n\nInput:\n" + row["input"]) if row.get("input") else "")
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": row["output"]}]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--tokenizer", required=True); p.add_argument("--output", default="artifacts/sft/train.jsonl")
    p.add_argument("--sources", nargs="+", default=list(SOURCES)); p.add_argument("--samples-per-source", type=int, default=5000); p.add_argument("--max-length", type=int, default=1024)
    args = p.parse_args(); tok = ChatTokenizer(args.tokenizer); out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for source in args.sources:
            path, split = SOURCES[source]; ds = load_dataset(path, split=split, streaming=True).shuffle(seed=1337, buffer_size=5000)
            kept = 0
            for row in ds:
                try: ids, labels = encode_chat_for_sft(tok, convert(row), args.max_length)
                except (KeyError, ValueError, TypeError): continue
                if any(x != -100 for x in labels):
                    f.write(json.dumps({"input_ids": ids, "labels": labels}) + "\n"); kept += 1
                if kept >= args.samples_per_source: break
            print(source, kept)


if __name__ == "__main__": main()

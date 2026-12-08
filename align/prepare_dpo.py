import argparse
import json
from pathlib import Path
from datasets import load_dataset
from tokenizer import ChatTokenizer
from sft.chat import encode_chat_for_sft


def main():
    p = argparse.ArgumentParser(); p.add_argument("--tokenizer", required=True); p.add_argument("--output", default="artifacts/dpo/train.jsonl")
    p.add_argument("--dataset", default="Anthropic/hh-rlhf"); p.add_argument("--split", default="train"); p.add_argument("--samples", type=int, default=10000); p.add_argument("--max-length", type=int, default=1024)
    args = p.parse_args(); tok = ChatTokenizer(args.tokenizer); out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset, split=args.split, streaming=True).shuffle(seed=1337, buffer_size=5000)
    with out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            # HH-RLHF stores full transcripts; the final Assistant turn is the preference target.
            def parse(transcript):
                chunks = transcript.split("\n\nHuman: "); messages = []
                for chunk in chunks:
                    if not chunk.strip(): continue
                    human, sep, assistant = chunk.partition("\n\nAssistant: ")
                    messages.append({"role": "user", "content": human.strip()})
                    if sep: messages.append({"role": "assistant", "content": assistant.strip()})
                return messages
            chosen, rejected = parse(row["chosen"]), parse(row["rejected"])
            c_ids, c_labels = encode_chat_for_sft(tok, chosen, args.max_length); r_ids, r_labels = encode_chat_for_sft(tok, rejected, args.max_length)
            f.write(json.dumps({"chosen_ids": c_ids, "chosen_labels": c_labels, "rejected_ids": r_ids, "rejected_labels": r_labels}) + "\n")
            if i + 1 >= args.samples: break
    print("saved", min(args.samples, i + 1), "pairs to", out)


if __name__ == "__main__": main()

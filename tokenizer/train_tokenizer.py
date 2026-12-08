import argparse
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from tokenizer.tokenizer import SPECIAL_TOKENS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", nargs="+", required=True, help="Clean JSONL or text files")
    p.add_argument("--output", default="artifacts/tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=32000)
    args = p.parse_args()

    def lines():
        import json
        for name in args.input:
            with open(name, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if name.endswith(".jsonl"):
                        yield json.loads(line)["text"]
                    else:
                        yield line

    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.normalizer = normalizers.Sequence([normalizers.NFKC()])
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, min_frequency=2, special_tokens=SPECIAL_TOKENS + ["<|unk|>"])
    tok.train_from_iterator(lines(), trainer=trainer)
    tok.decoder = decoders.ByteLevel()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    print(f"saved {tok.get_vocab_size()} token tokenizer to {out}")


if __name__ == "__main__":
    main()

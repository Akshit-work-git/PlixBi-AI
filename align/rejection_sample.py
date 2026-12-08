import argparse
import torch
from align.reward_model import RewardModel
from model.io import load_model
from serve.inference import Generator


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--reward-checkpoint", required=True); p.add_argument("--tokenizer", required=True); p.add_argument("--prompt", required=True); p.add_argument("--candidates", type=int, default=4); args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"; gen = Generator(args.config, args.checkpoint, args.tokenizer, device=device)
    reward = RewardModel(load_model(args.config, args.checkpoint)).to(device); reward.load_state_dict(torch.load(args.reward_checkpoint, map_location=device)["model"]); reward.eval()
    texts = [gen.chat([{"role": "user", "content": args.prompt}], max_new_tokens=256) for _ in range(args.candidates)]
    ids = [gen.tokenizer.encode(t, add_bos=True)[:gen.model.cfg.max_seq_len] for t in texts]; n = max(map(len, ids)); batch = torch.zeros(len(ids), n, dtype=torch.long, device=device)
    for i, row in enumerate(ids): batch[i, :len(row)] = torch.tensor(row, device=device)
    scores = reward(batch); best = scores.argmax().item(); print(texts[best]); print("reward:", scores[best].item())


if __name__ == "__main__": main()

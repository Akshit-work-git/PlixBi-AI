import argparse
import torch
from model.io import load_model
from model.quantize import quantize_model
from model.transformer import KVCache
from serve.sampling import sample_next
from sft.chat import render_chat
from tokenizer import ChatTokenizer


class Generator:
    def __init__(self, config, checkpoint, tokenizer, device=None, adapter=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = load_model(config, None); bits = state.get("quantization_bits")
        if bits: quantize_model(self.model, bits)
        self.model.load_state_dict(state.get("model", state))
        if adapter:
            from sft.lora import apply_lora
            adapter_state = torch.load(adapter, map_location="cpu", weights_only=False)["model"]
            first = next(v for k, v in adapter_state.items() if k.endswith(".A")); apply_lora(self.model, rank=first.shape[0])
            missing, unexpected = self.model.load_state_dict(adapter_state, strict=False)
            if unexpected: raise ValueError(f"unexpected adapter keys: {unexpected}")
        self.model.to(self.device).eval(); self.tokenizer = ChatTokenizer(tokenizer)

    @torch.inference_mode()
    def stream_chat(self, messages, max_new_tokens=256, temperature=0.8, top_p=0.95, top_k=50, repetition_penalty=1.05, min_new_tokens=4):
        prompt = render_chat(messages, add_generation_prompt=True); ids = self.tokenizer.encode(prompt)
        ids = ids[-(self.model.cfg.max_seq_len - max_new_tokens):]; history = torch.tensor([ids], device=self.device); cache = KVCache(len(self.model.layers)); logits, _ = self.model(history, cache=cache)
        output, prior = [], ""
        for _ in range(min(max_new_tokens, self.model.cfg.max_seq_len - len(ids))):
            next_logits = logits[:, -1].clone()
            blocked = [token_id for token, token_id in self.tokenizer.ids.items() if token != "<|eos|>"]
            next_logits[:, blocked] = float("-inf")
            if len(output) < min_new_tokens or not prior.strip():
                next_logits[:, self.tokenizer.eos_id] = float("-inf")
            token = sample_next(next_logits, history, temperature, top_p, top_k, repetition_penalty); value = token.item()
            if value == self.tokenizer.eos_id: break
            output.append(value); history = torch.cat((history, token), 1); text = self.tokenizer.decode(output, skip_special_tokens=True)
            delta, prior = text[len(prior):], text
            if delta: yield delta
            logits, _ = self.model(token, cache=cache)

    def chat(self, messages, **kwargs): return "".join(self.stream_chat(messages, **kwargs))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--adapter"); p.add_argument("--tokenizer", required=True); p.add_argument("--prompt", required=True); p.add_argument("--max-new-tokens", type=int, default=256); args = p.parse_args()
    gen = Generator(args.config, args.checkpoint, args.tokenizer, adapter=args.adapter)
    for piece in gen.stream_chat([{"role": "user", "content": args.prompt}], args.max_new_tokens): print(piece, end="", flush=True)
    print()


if __name__ == "__main__": main()

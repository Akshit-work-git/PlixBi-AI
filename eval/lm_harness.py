"""lm-evaluation-harness adapter. Install the `eval` extra before running."""
import argparse
import torch
import torch.nn.functional as F
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval import simple_evaluate
from model.io import load_model
from tokenizer import ChatTokenizer


@register_model("scratch_llama")
class ScratchLM(LM):
    def __init__(self, config, checkpoint, tokenizer, batch_size=1, device=None, **kwargs):
        super().__init__(); self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); self.model = load_model(config, checkpoint, str(self.device)).eval(); self.tok = ChatTokenizer(tokenizer); self._batch_size = int(batch_size)
    @property
    def eot_token_id(self): return self.tok.eos_id
    @property
    def max_length(self): return self.model.cfg.max_seq_len
    @property
    def max_gen_toks(self): return 256
    @property
    def batch_size(self): return self._batch_size
    @property
    def device(self): return self._device
    @device.setter
    def device(self, value): self._device = value
    def tok_encode(self, string, **kwargs): return self.tok.encode(string)
    def tok_decode(self, tokens, **kwargs): return self.tok.decode(tokens)

    @torch.inference_mode()
    def _score(self, context, continuation):
        c, t = self.tok_encode(context), self.tok_encode(continuation); all_ids = ([self.tok.bos_id] + c + t)[-self.max_length:]
        start = max(1, len(all_ids) - len(t)); x = torch.tensor([all_ids[:-1]], device=self.device); targets = torch.tensor(all_ids[1:], device=self.device)
        logits = self.model(x)[0][0]; selected = F.log_softmax(logits, -1).gather(1, targets[:, None]).squeeze(1); part = selected[start-1:]
        greedy = logits[start-1:].argmax(-1); return part.sum().item(), bool(torch.equal(greedy, targets[start-1:]))
    def loglikelihood(self, requests): return [self._score(*r.args) for r in requests]
    def loglikelihood_rolling(self, requests): return [self._score("", r.args[0])[0] for r in requests]
    def generate_until(self, requests):
        outputs = []
        for req in requests:
            prompt, opts = req.args; encoded = [self.tok.bos_id] + self.tok_encode(prompt); ids = torch.tensor([encoded[-self.max_length:]], device=self.device)
            generated = self.model.generate(ids, min(opts.get("max_gen_toks", self.max_gen_toks), self.max_length - ids.size(1)), eos_id=self.eot_token_id, temperature=0, top_p=1, top_k=0, repetition_penalty=1)
            text = self.tok_decode(generated[0, ids.size(1):].tolist(), skip_special_tokens=True)
            for stop in opts.get("until", []): text = text.split(stop)[0]
            outputs.append(text)
        return outputs


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--checkpoint",required=True);p.add_argument("--tokenizer",required=True);p.add_argument("--tasks",default="mmlu,hellaswag,arc_challenge,gsm8k");p.add_argument("--limit",type=float);p.add_argument("--output",default="artifacts/eval/results.json");a=p.parse_args()
    result=simple_evaluate(model="scratch_llama",model_args=f"config={a.config},checkpoint={a.checkpoint},tokenizer={a.tokenizer}",tasks=a.tasks.split(","),limit=a.limit,confirm_run_unsafe_code=True)
    import json; from pathlib import Path; out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,default=str));print(result["results"])


if __name__=="__main__":main()

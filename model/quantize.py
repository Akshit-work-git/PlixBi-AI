import argparse
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from model.io import load_model, load_config


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int):
        super().__init__(); self.in_features, self.out_features, self.bits = linear.in_features, linear.out_features, bits
        w = linear.weight.detach().float(); limit = 127 if bits == 8 else 7
        scale = w.abs().amax(1).clamp_min(1e-8) / limit; q = torch.round(w / scale[:, None]).clamp(-limit, limit).to(torch.int8)
        self.register_buffer("scale", scale.to(torch.float16))
        if bits == 8: self.register_buffer("qweight", q)
        else:
            unsigned = (q + 8).to(torch.uint8)
            if unsigned.size(1) % 2: unsigned = F.pad(unsigned, (0, 1), value=8)
            self.register_buffer("qweight", unsigned[:, 0::2] | (unsigned[:, 1::2] << 4))

    def weight(self):
        if self.bits == 8: q = self.qweight
        else:
            low, high = self.qweight & 15, self.qweight >> 4
            q = torch.stack((low, high), -1).flatten(1)[:, :self.in_features].to(torch.int8) - 8
        return q.to(self.scale.dtype) * self.scale[:, None]

    def forward(self, x): return F.linear(x, self.weight().to(x.dtype))


def quantize_model(model: nn.Module, bits: int):
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear): setattr(model, name, QuantLinear(child, bits))
        else: quantize_model(child, bits)
    return model


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--bits", type=int, choices=[4, 8], required=True); p.add_argument("--output", required=True); args = p.parse_args()
    model = quantize_model(load_model(args.config, args.checkpoint), args.bits); out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "quantization_bits": args.bits, "config": load_config(args.config)}, out); print("saved", out)


if __name__ == "__main__": main()

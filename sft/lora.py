import math
import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__(); self.base = base; self.scale = alpha / rank; self.dropout = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(rank, base.in_features)); self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5)); self.base.weight.requires_grad_(False)

    def forward(self, x): return self.base(x) + (self.dropout(x) @ self.A.t() @ self.B.t()) * self.scale

    def merged_linear(self):
        merged = nn.Linear(self.base.in_features, self.base.out_features, bias=False, device=self.base.weight.device, dtype=self.base.weight.dtype)
        update = (self.B.float() @ self.A.float()) * self.scale
        merged.weight.data.copy_(self.base.weight.data + update.to(self.base.weight.dtype))
        return merged


def apply_lora(model: nn.Module, rank=16, alpha=32.0, dropout=0.05, targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    replaced = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.split(".")[-1] in targets:
            parent_name, child = name.rsplit(".", 1); parent = model.get_submodule(parent_name)
            setattr(parent, child, LoRALinear(module, rank, alpha, dropout)); replaced.append(name)
    for name, p in model.named_parameters():
        p.requires_grad = name.endswith(".A") or name.endswith(".B")
    return replaced


def lora_state_dict(model): return {k: v for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}


def merge_lora(model: nn.Module):
    for name, child in list(model.named_children()):
        if isinstance(child, LoRALinear): setattr(model, name, child.merged_linear())
        else: merge_lora(child)
    return model

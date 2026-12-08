import torch


def sample_next(logits: torch.Tensor, history: torch.Tensor, temperature: float = 0.8, top_p: float = 0.95,
                top_k: int = 50, repetition_penalty: float = 1.0) -> torch.Tensor:
    logits = logits.clone()
    if repetition_penalty != 1.0:
        for b in range(logits.size(0)):
            seen = torch.unique(history[b])
            values = logits[b, seen]
            logits[b, seen] = torch.where(values < 0, values * repetition_penalty, values / repetition_penalty)
    if temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    logits /= temperature
    if top_k > 0:
        cutoff = logits.topk(min(top_k, logits.size(-1))).values[:, -1, None]
        logits.masked_fill_(logits < cutoff, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if 0 < top_p < 1:
        sorted_probs, sorted_idx = probs.sort(descending=True)
        remove = sorted_probs.cumsum(-1) - sorted_probs > top_p
        sorted_probs.masked_fill_(remove, 0)
        sorted_probs /= sorted_probs.sum(-1, keepdim=True)
        choice = torch.multinomial(sorted_probs, 1)
        return sorted_idx.gather(-1, choice)
    return torch.multinomial(probs, 1)

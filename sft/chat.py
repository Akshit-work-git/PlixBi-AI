from tokenizer import ChatTokenizer

ROLE_TOKENS = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|tool|>", "tool_result": "<|tool_result|>"}


def render_chat(messages: list[dict], add_generation_prompt: bool = False) -> str:
    parts = ["<|bos|>"]
    for msg in messages:
        role = msg["role"]
        if role not in ROLE_TOKENS: raise ValueError(f"unknown role: {role}")
        parts.append(f"{ROLE_TOKENS[role]}\n{msg['content']}<|eos|>\n")
    if add_generation_prompt: parts.append("<|assistant|>\n")
    return "".join(parts)


def encode_chat_for_sft(tokenizer: ChatTokenizer, messages: list[dict], max_length: int):
    ids, labels = [tokenizer.bos_id], [-100]
    for msg in messages:
        role = msg["role"]
        prefix = tokenizer.encode(ROLE_TOKENS[role] + "\n")
        content = tokenizer.encode(str(msg["content"])) + [tokenizer.eos_id]
        ids.extend(prefix + content)
        labels.extend(([-100] * len(prefix)) + (content if role == "assistant" else [-100] * len(content)))
    ids, labels = ids[:max_length + 1], labels[:max_length + 1]
    return ids[:-1], labels[1:]

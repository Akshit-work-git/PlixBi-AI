from pathlib import Path
from tokenizers import Tokenizer

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|tool_result|>"]


class ChatTokenizer:
    def __init__(self, path: str | Path):
        self.backend = Tokenizer.from_file(str(path))
        self.ids = {t: self.backend.token_to_id(t) for t in SPECIAL_TOKENS}
        if any(v is None for v in self.ids.values()):
            raise ValueError("Tokenizer is missing required special tokens")

    @property
    def vocab_size(self) -> int:
        return self.backend.get_vocab_size()

    @property
    def eos_id(self) -> int:
        return self.ids["<|eos|>"]

    @property
    def bos_id(self) -> int:
        return self.ids["<|bos|>"]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.backend.encode(text).ids
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def token_id(self, token: str) -> int:
        value = self.backend.token_to_id(token)
        if value is None:
            raise KeyError(token)
        return value

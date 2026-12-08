from __future__ import annotations
import hashlib
import html
import re
import unicodedata
from collections import Counter

WORD_RE = re.compile(r"[A-Za-z][A-Za-z']+")
URL_RE = re.compile(r"https?://\S+")
SPACE_RE = re.compile(r"[ \t]+")
COMMON_ENGLISH = {"the", "of", "and", "to", "in", "is", "that", "for", "it", "with", "as", "on", "this", "be", "are", "by", "from", "or", "an", "at"}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\x00", "")
    lines = [SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def is_probably_english(text: str) -> bool:
    words = [w.lower() for w in WORD_RE.findall(text[:10000])]
    if len(words) < 20:
        return False
    ascii_ratio = sum(ord(c) < 128 for c in text) / max(1, len(text))
    common_ratio = sum(w in COMMON_ENGLISH for w in words) / len(words)
    return ascii_ratio > 0.85 and common_ratio > 0.025


def quality_ok(text: str, source: str = "web") -> bool:
    if not 200 <= len(text) <= 500_000:
        return False
    lines = text.splitlines()
    words = WORD_RE.findall(text)
    if len(words) < 50:
        return False
    if source != "code" and not is_probably_english(text):
        return False
    symbol_ratio = sum(not (c.isalnum() or c.isspace()) for c in text) / len(text)
    if source != "code" and symbol_ratio > 0.25:
        return False
    repeated = Counter(line for line in lines if len(line) > 20)
    if repeated and max(repeated.values()) > max(5, len(lines) // 3):
        return False
    return True


def exact_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class MinHashDeduper:
    """Small, dependency-free MinHash LSH suitable for streamed sampling."""
    def __init__(self, num_perm: int = 64, bands: int = 8, threshold: float = 0.82):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm, self.bands, self.rows, self.threshold = num_perm, bands, num_perm // bands, threshold
        self.buckets: dict[tuple[int, tuple[int, ...]], list[tuple[int, ...]]] = {}

    @staticmethod
    def _shingles(text: str) -> set[str]:
        words = text.lower().split()
        return {" ".join(words[i:i+5]) for i in range(max(1, len(words) - 4))}

    def _signature(self, text: str) -> tuple[int, ...]:
        shingles = self._shingles(text)
        return tuple(min(int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8, person=i.to_bytes(8, "little")).digest(), "little") for s in shingles) for i in range(self.num_perm))

    def is_duplicate(self, text: str) -> bool:
        sig = self._signature(text)
        candidates = set()
        for band in range(self.bands):
            part = sig[band*self.rows:(band+1)*self.rows]
            candidates.update(self.buckets.get((band, part), []))
        if any(sum(a == b for a, b in zip(sig, other)) / self.num_perm >= self.threshold for other in candidates):
            return True
        for band in range(self.bands):
            part = sig[band*self.rows:(band+1)*self.rows]
            self.buckets.setdefault((band, part), []).append(sig)
        return False

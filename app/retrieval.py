from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable

ASCII_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_.+-]*|\d+(?:\.\d+)?")
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]+")
STOP_WORDS = {
    "的",
    "了",
    "是",
    "在",
    "和",
    "与",
    "及",
    "或",
    "请",
    "问",
    "一下",
    "怎么",
    "如何",
    "什么",
    "是否",
    "可以",
    "哪些",
}


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = [token for token in ASCII_TOKEN_RE.findall(lowered) if token not in STOP_WORDS]
    for block in CHINESE_RE.findall(lowered):
        if len(block) == 1:
            if block not in STOP_WORDS:
                tokens.append(block)
            continue
        # Character bigrams capture Chinese terms without requiring jieba.
        tokens.extend(
            block[index : index + 2]
            for index in range(len(block) - 1)
            if block[index : index + 2] not in STOP_WORDS
        )
        for char in block:
            if char not in STOP_WORDS:
                tokens.append(char)
    return tokens or [lowered.strip()]


class BM25Index:
    def __init__(self, documents: list[str], *, k1: float = 1.4, b: float = 0.7) -> None:
        self.k1 = k1
        self.b = b
        self.tokenized = [tokenize(document) for document in documents]
        self.frequencies = [Counter(tokens) for tokens in self.tokenized]
        self.lengths = [len(tokens) for tokens in self.tokenized]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths))
        document_frequency: Counter[str] = Counter()
        for frequency in self.frequencies:
            document_frequency.update(frequency.keys())
        total = len(documents)
        self.idf = {
            term: math.log(1 + (total - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def scores(self, query: str) -> list[float]:
        query_tokens = tokenize(query)
        output: list[float] = []
        for frequency, length in zip(self.frequencies, self.lengths, strict=True):
            score = 0.0
            for term in query_tokens:
                tf = frequency.get(term, 0)
                if not tf:
                    continue
                denominator = tf + self.k1 * (1 - self.b + self.b * length / max(1, self.avg_length))
                score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denominator
            output.append(score)
        return output


def hash_embedding(text: str, dimensions: int = 384) -> list[float]:
    """Deterministic local embedding used by demo mode and tests."""
    vector = [0.0] * dimensions
    for token in tokenize(text):
        for feature in (f"t:{token}", f"g:{token[:2]}:{token[-1:]}"):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % dimensions
            vector[index] += 1.0 if (value >> 63) == 0 else -1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=False))


def min_max(scores: Iterable[float]) -> list[float]:
    values = list(scores)
    if not values:
        return []
    low, high = min(values), max(values)
    if math.isclose(low, high):
        return [1.0 if high > 0 else 0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def lexical_overlap(query: str, text: str) -> float:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    text_tokens = set(tokenize(text))
    return len(query_tokens & text_tokens) / len(query_tokens)


def text_quality_penalty(text: str) -> float:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 20:
        return 0.65
    if len(set(compact)) / max(1, len(compact)) < 0.16:
        return 0.8
    return 1.0


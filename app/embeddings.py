"""Offline embeddings.

Default: deterministic feature hashing of word/char n-grams. No model download,
no API key, identical vectors on every machine. Optional sentence-transformers
for better semantic recall when a model is available.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import numpy as np

WORD = re.compile(r"[a-z0-9]+")
DIM = 4096


class HashEmbedder:
    name = "hash-4096"

    def __init__(self, dim: int = DIM):
        self.dim = dim

    def _features(self, text: str) -> Counter:
        toks = WORD.findall(text.lower())
        feats: list[str] = ["w:" + t for t in toks]
        feats += ["b:" + a + "_" + b for a, b in zip(toks, toks[1:])]
        norm = re.sub(r"\s+", " ", text.lower())
        for n in (3, 4, 5):
            feats += ["c" + str(n) + ":" + norm[i:i + n]
                      for i in range(max(0, len(norm) - n + 1))]
        return Counter(feats)

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, count in self._features(text).items():
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                number = int.from_bytes(digest, "big")
                idx = number % self.dim
                sign = 1.0 if (number >> 63) & 1 else -1.0
                matrix[row, idx] += sign * (1.0 + np.log(count))
        return normalize(matrix)


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # installed on demand
        self.model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return normalize(np.asarray(self.model.encode(texts), dtype=np.float32))


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def get_embedder(kind: str):
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder()
    return HashEmbedder()

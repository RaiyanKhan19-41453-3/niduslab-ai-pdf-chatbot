"""FAISS vector index + BM25 hybrid retrieval."""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .chunking import Chunk
from .embeddings import get_embedder

WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the of in to for on with by as from and or is are was were be been
being this that these those it its you your we our i he she they them their there here
what which who whom whose how when where why does do did done can could will would should
about according book into over under above below than then so not no yes""".split())


def stem(word: str) -> str:
    """Light suffix normalisation: regularisation/regularizer -> regular.

    Full stemmers over-truncate short words ("bias" -> "bia"), so only long
    words with clear derivational suffixes are changed.
    """
    for suffix in ("isations", "izations", "isation", "ization", "isers", "izers",
                   "iser", "izer", "ations", "ation"):
        if word.endswith(suffix) and len(word) > len(suffix) + 3:
            return word[:-len(suffix)]
    if len(word) > 5 and word.endswith("ing") and not word.endswith(("sing", "ring")):
        return word[:-3]
    if len(word) > 4 and word.endswith("es") and not word.endswith(("ses", "xes")):
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Content words only, lightly stemmed. Stopwords made 'What is the capital
    of France?' look relevant to every chunk in the book."""
    return [stem(t) for t in WORD.findall(text.lower()) if t not in STOPWORDS]


class Store:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, bm25: BM25Okapi,
                 embedder_name: str):
        self.chunks = chunks
        self.embedder = get_embedder(embedder_name)
        self.vectors = vectors
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors))
        self.bm25 = bm25
        self.corpus_tokens = [tokenize(c.search_text) for c in chunks]

    @classmethod
    def build(cls, chunks: list[Chunk], kind: str = "hash") -> "Store":
        embedder = get_embedder(kind)
        vectors = embedder.embed([c.search_text for c in chunks])
        bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks])
        store = cls(chunks, vectors, bm25, embedder.name)
        store.save(config.INDEX_DIR)
        return store

    @classmethod
    def load(cls, kind: str = "hash") -> "Store":
        with open(config.INDEX_DIR / "chunks.pkl", "rb") as f:
            chunks = pickle.load(f)
        with open(config.INDEX_DIR / "bm25.pkl", "rb") as f:
            bm25 = pickle.load(f)
        vectors = np.load(config.INDEX_DIR / "vectors.npy")
        index = faiss.read_index(str(config.INDEX_DIR / "faiss.index"))
        store = cls(chunks, vectors, bm25, kind)
        store.index = index
        return store

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        with open(directory / "bm25.pkl", "wb") as f:
            pickle.dump(self.bm25, f)
        np.save(directory / "vectors.npy", self.vectors)
        faiss.write_index(self.index, str(directory / "faiss.index"))

    def search(self, question: str, k: int | None = None) -> list[dict]:
        k = k or config.TOP_K
        query = self.embedder.embed([question])[0]
        dense, ids = self.index.search(np.ascontiguousarray(query[None, :]), min(k * 3, len(self.chunks)))
        keyword = np.asarray(self.bm25.get_scores(tokenize(question)), dtype=np.float32)
        # Saturating transform keeps one keyword hit from swamping everything.
        kw_norm = keyword / np.maximum(keyword + 12.0, 1e-9)
        # "What is X?" questions: reward the chunk that actually defines X,
        # rather than one that merely mentions the surrounding words.
        subject = ""
        m = re.search(r"\b(?:what is|define|definition of)\s+(?:an?|the)?\s*([a-z0-9 \-]+)",
                      question.lower())
        if m:
            subject = re.split(r"\s+(?:according|in|for|of the book|used)\b", m.group(1))[0].strip()
        subject_tokens = tokenize(subject)
        results = []
        seen = set()
        for rank, idx in enumerate(ids[0]):
            idx = int(idx)
            if idx < 0 or idx in seen:
                continue
            seen.add(idx)
            score = 0.62 * float(dense[0, rank]) + 0.38 * float(kw_norm[idx])
            lead = self.chunks[idx].text[:160].lower()
            if subject_tokens and all(t in lead for t in subject_tokens):
                score += min(0.18, 0.12 * len(subject_tokens))
            results.append({
                **self.chunks[idx].as_dict(),
                "score": round(score, 4),
                "dense": round(float(dense[0, rank]), 4),
                "bm25": round(float(keyword[idx]), 4),
            })
        return sorted(results, key=lambda r: r["score"], reverse=True)[:k]

    def best(self, question: str, k: int | None = None) -> tuple[list[dict], dict]:
        hits = self.search(question, k)
        if not hits:
            return [], {"dense": 0.0, "bm25": 0.0, "score": 0.0}
        return hits, {
            "dense": hits[0]["dense"],
            "bm25": hits[0]["bm25"],
            "score": hits[0]["score"],
        }

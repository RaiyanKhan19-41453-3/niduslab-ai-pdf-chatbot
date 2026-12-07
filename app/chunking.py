"""Split extracted blocks into retrieval chunks.

Atomic content (tables, figures, formulas, worked examples, definitions, key
ideas) is never split: a row without its header or a tree without its root is
useless. Only ordinary prose is split, at sentence boundaries.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .extraction import Block

MAX_TEXT_CHARS = 850


@dataclass
class Chunk:
    id: str
    text: str
    search_text: str
    type: str
    section: str
    page: int
    label: str
    caption: str
    raw_lines: list[str]

    def as_dict(self) -> dict:
        return {
            "id": self.id, "text": self.text, "search_text": self.search_text,
            "type": self.type, "section": self.section, "page": self.page,
            "label": self.label, "caption": self.caption,
            "raw_lines": self.raw_lines,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**{k: d.get(k, "") if k != "page" else int(d["page"])
                      for k in cls.__dataclass_fields__})


SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(])")


def split_prose(text: str, limit: int = MAX_TEXT_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = SENTENCE.split(text.replace("\n", " "))
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > limit:
            pieces.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current.strip():
        pieces.append(current.strip())
    return pieces


def build_chunks(blocks: Iterable[Block]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for idx, block in enumerate(blocks):
        pieces = ([block.text] if block.type != "text"
                  else split_prose(block.text))
        for part in pieces:
            header = f"{block.type} {block.label} {block.caption} {block.section} PDF page {block.page}"
            chunks.append(Chunk(
                id=f"p{block.page:02d}-{block.type}-{idx:03d}-{len(chunks):03d}",
                text=part,
                search_text=f"{header}\n{part}",
                type=block.type,
                section=block.section,
                page=block.page,
                label=block.label,
                caption=block.caption,
                raw_lines=block.raw_lines,
            ))
    return chunks

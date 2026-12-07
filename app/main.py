"""FastAPI service. Exact required contract: POST /ask."""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from . import config
from .answers import answer
from .vectorstore import Store

log = logging.getLogger("niduslab")
app = FastAPI(title="NidusLab PDF Chatbot", version="1.0.0")

store: Store | None = None


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def clean(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


@app.on_event("startup")
def startup() -> None:
    global store
    try:
        store = Store.load(config.EMBEDDINGS)
        log.info("Loaded index: %d chunks", len(store.chunks))
    except Exception as exc:  # index missing or stale -> rebuild from the PDF
        log.warning("Rebuilding index (%s)", exc)
        from .chunking import build_chunks
        from .extraction import extract_all
        store = Store.build(build_chunks(extract_all()), config.EMBEDDINGS)
        log.info("Built index: %d chunks", len(store.chunks))


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "chunks": len(store.chunks) if store else 0,
        "provider": config.LLM_PROVIDER,
        "embeddings": config.EMBEDDINGS,
    }


@app.post("/ask")
def ask(payload: Question) -> dict:
    if store is None:
        raise HTTPException(status_code=503, detail="index not ready")
    try:
        return answer(payload.question, store)
    except Exception as exc:
        log.exception("Answer failed: %s", exc)
        raise HTTPException(status_code=500, detail="Could not answer the question") from exc

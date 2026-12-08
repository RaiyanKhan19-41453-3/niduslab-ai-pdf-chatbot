"""FastAPI service. Exact required contract: POST /ask."""
from __future__ import annotations

import logging
import time

from fastapi import FastAPI, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel, Field, field_validator

from . import config
from .answers import answer
from .vectorstore import Store

log = logging.getLogger("niduslab")
app = FastAPI(title="NidusLab PDF Chatbot", version="1.0.0")


class TimingMiddleware(BaseHTTPMiddleware):
    """Cheap latency tracking without changing the /ask response schema."""

    async def dispatch(self, request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
        log.info("%s %s %.1fms", request.method, request.url.path, elapsed_ms)
        return response


app.add_middleware(TimingMiddleware)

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
        return
    except Exception as exc:  # index missing or stale -> rebuild from the PDF
        log.warning("Rebuilding index (%s)", exc)
    try:
        from .chunking import build_chunks
        from .extraction import extract_all
        store = Store.build(build_chunks(extract_all()), config.EMBEDDINGS)
        log.info("Built index: %d chunks", len(store.chunks))
    except Exception as exc:  # unreadable/missing PDF must not crash the server
        log.error("PDF/index unavailable: %s", exc)
        store = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if store else "degraded",
        "chunks": len(store.chunks) if store else 0,
        "provider": config.LLM_PROVIDER,
        "embeddings": config.EMBEDDINGS,
        **({} if store else {"error": "PDF or index could not be read"}),
    }


@app.post("/ask")
def ask(payload: Question) -> dict:
    if store is None:
        raise HTTPException(status_code=503,
                            detail="PDF or index unavailable; please try again later")
    try:
        return answer(payload.question, store)
    except Exception as exc:
        log.exception("Answer failed: %s", exc)
        raise HTTPException(status_code=500, detail="Could not answer the question") from exc

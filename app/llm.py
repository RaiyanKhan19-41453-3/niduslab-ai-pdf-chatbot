"""Optional grounded LLM. No key needed for the deterministic fallback."""
from __future__ import annotations

import re

import httpx

from . import config
from .sources import public_source

SYSTEM = """You are a question-answering assistant for ONE source: the book
"Machine Learning Essentials". Answer using ONLY the CONTEXT provided.
Rules:
1. If the context does not contain the answer, say exactly: "I don't know. This is not covered in the book."
2. If the question assumes something false, correct it using the context and say what the book really says.
3. Never use general knowledge, guessing, or inference beyond the context.
4. For calculations, use the formula shown in the context and show the arithmetic. Do not do mental arithmetic you cannot show.
5. Keep the answer concise (2-5 sentences). Cite evidence inline like [p. 33, Figure 7.1.1] or [p. 18, Table 3.5.1]."""


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[{h['type'].upper()} {h['label']} | {h['section']} | PDF page {h['page']}]\n{h['text']}"
        for h in hits
    )
    return f"{SYSTEM}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"


def generate(question: str, hits: list[dict]) -> str | None:
    if config.LLM_PROVIDER == "gemini" and config.GEMINI_API_KEY:
        return _gemini(question, hits)
    if config.LLM_PROVIDER == "openai":
        return _openai(question, hits)
    return None


def _gemini(question: str, hits: list[dict]) -> str | None:
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{config.GEMINI_MODEL}:generateContent?key={config.GEMINI_API_KEY}")
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": build_prompt(question, hits)}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 400},
    }
    try:
        r = httpx.post(url, json=payload, timeout=30.0)
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None


def _openai(question: str, hits: list[dict]) -> str | None:
    url = config.LLM_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"}
    payload = {
        "model": config.LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(question, hits)},
        ],
        "temperature": 0,
    }
    try:
        r = httpx.post(url, json=payload, headers=headers, timeout=60.0)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def select_sources(answer: str, hits: list[dict]) -> list[dict]:
    """Cite only chunks the answer actually mentions; else the top hits."""
    picked, seen = [], set()
    low = answer.lower()
    for h in hits:
        label = h.get("label", "").lower()
        mentioned = bool(label) and label in low
        page_mentioned = re.search(rf"\b(?:p\.?|page)\s*\.?\s*{h['page']}\b", low) is not None
        if not (mentioned or page_mentioned):
            continue
        source = public_source(h)
        key = (source["section"], source["page"], source["type"], source["label"])
        if key not in seen:
            seen.add(key)
            picked.append(source)
    if not picked:
        for h in hits[:2]:
            source = public_source(h)
            key = (source["section"], source["page"], source["type"], source["label"])
            if key not in seen:
                seen.add(key)
                picked.append(source)
    return picked[:4]

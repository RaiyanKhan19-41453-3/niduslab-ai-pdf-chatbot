"""Deterministic arithmetic from formulas and constants that are in the book.

The LLM never does arithmetic: every calculation here uses Python on a formula
that was actually retrieved from the PDF. If the formula/constants are not in
the retrieved context, no calculation is attempted.
"""
from __future__ import annotations

import math
import re
from typing import Optional

from .sources import public_source

NUM = r"(-?\d+(?:\.\d+)?)"


def normalize(text: str) -> str:
    return text.replace("−", "-").replace("–", "-").replace("×", "*").replace("−", "-")


def sources(hits: list[dict], count: int = 2) -> list[dict]:
    return [public_source(h) for h in hits[:count]]


def relevant(hits: list[dict], needle: str, count: int = 2) -> list[dict]:
    """Cite the chunks that actually contain the formula/constants used."""
    chosen = [h for h in hits if needle.lower() in h["text"].lower()]
    return sources(chosen[:count] or hits[:count])


def result(answer: str, hits: list[dict]) -> dict:
    return {"answer": answer, "sources": hits, "calculation": True}


def find_number(text: str, pattern: str) -> Optional[float]:
    m = re.search(pattern, text, re.I)
    return float(m.group(1)) if m else None


def try_calculate(question: str, hits: list[dict]) -> Optional[dict]:
    q = normalize(question.lower())
    context = normalize("\n".join(h["text"] for h in hits))

    # ---- Worked example: house-price linear model (PDF p.16) ----------------
    if ("house" in q or "m2" in q or "m²" in question or "square metre" in q) and \
       ("age" in q or "year" in q):
        intercept = find_number(context, r"intercept of\s*(" + NUM + r")")
        area_w = find_number(context, r"weight of\s*(" + NUM + r")\s*on area")
        age_w = find_number(context, r"weight of\s*(" + NUM + r")\s*on age")
        area = find_number(q, r"(" + NUM + r")\s*(?:m2|m²|square metres?)")
        age = find_number(q, r"(" + NUM + r")\s*(?:years? old|years?)")
        if None not in (intercept, area_w, age_w, area, age):
            value = intercept + area_w * area + age_w * age
            working = (f"{intercept:g} + ({area_w:g} x {area:g}) + ({age_w:g} x {age:g}) "
                       f"= {value:g} thousand dollars")
            dollars = f"${value * 1000:,.0f}"
            return result(f"Using the book's worked model (intercept {intercept:g}, "
                          f"area weight {area_w:g}, age weight {age_w:g}): {working}, "
                          f"i.e. {dollars}.", relevant(hits, "A model for house prices"))

    # ---- Bayes' theorem: medical test (PDF p.11) ----------------------------
    if "medical test" in q or ("disease" in q and "test" in q):
        if "disease affects 1%" in context and "95%" in context:
            prior, sens, fpr = 0.01, 0.95, 0.05
            posterior = (sens * prior) / (sens * prior + fpr * (1 - prior))
            return result(
                f"Using Bayes' theorem (PDF p.11): "
                f"(0.95 x 0.01) / ((0.95 x 0.01) + (0.05 x 0.99)) = "
                f"{posterior:.4f}, about {posterior * 100:.0f}%. "
                "So a positive result is a true case only about 16% of the time "
                "because the condition is rare.", relevant(hits, "A disease affects 1%"))

    # ---- Sigmoid ------------------------------------------------------------
    if "sigmoid" in q and ("1/(1" in context or "1 + e-" in context):
        z = find_number(q, r"(?:z\s*=\s*|sigmoid(?:\s+of)?\s*)(" + NUM + r")")
        if z is not None:
            value = 1 / (1 + math.exp(-z))
            return result(f"From the book's sigmoid sigma(z) = 1/(1 + e^-z): "
                          f"sigma({z:g}) = 1/(1 + e^-{z:g}) = {value:.4f}.",
                          relevant(hits, "1/(1 + e"))

    # ---- Gradient descent update --------------------------------------------
    if "gradient descent" in q and "learning rate" in context and "gradient" in context:
        old = find_number(q, r"(?:old\s+(?:weights?|value)\s*(?:of|=|is)?\s*)(" + NUM + r")")
        rate = find_number(q, r"(?:learning\s+rate\s*(?:of|=|is)?\s*)(" + NUM + r")")
        grad = find_number(q, r"(?:gradient\s*(?:of|=|is)?\s*)(" + NUM + r")")
        if None not in (old, rate, grad):
            new = old - rate * grad
            return result(f"Using the book's update rule (new = old - learning rate x gradient): "
                          f"{old:g} - ({rate:g} x {grad:g}) = {new:g}.",
                          relevant(hits, "new weights = old weights"))

    # ---- Confusion-matrix derived measures ----------------------------------
    if any(w in q for w in ("precision", "recall", "f1", "specificity", "accuracy")) \
            and "TP" in context and "FP" in context:
        tp = find_number(q, r"\btp\s*[=:]\s*(" + NUM + r")")
        fp = find_number(q, r"\bfp\s*[=:]\s*(" + NUM + r")")
        fn = find_number(q, r"\bfn\s*[=:]\s*(" + NUM + r")")
        tn = find_number(q, r"\btn\s*[=:]\s*(" + NUM + r")")
        if tp is not None and fp is not None:
            precision = tp / (tp + fp)
            extra = ""
            if fn is not None:
                recall = tp / (tp + fn)
                extra = (f" Recall = TP/(TP+FN) = {tp:g}/({tp:g}+{fn:g}) = {recall:.3f}. "
                         f"F1 = {2 * precision * recall / (precision + recall):.3f}.")
            return result(f"From Table 5.3.2: precision = TP/(TP+FP) = "
                          f"{tp:g}/({tp:g}+{fp:g}) = {precision:.3f}.{extra}",
                          relevant(hits, "TP / (TP + FP)"))

    return None

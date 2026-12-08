"""Fast unit tests for pure functions (no Docker or PDF needed)."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.calculator import try_calculate
from app.chunking import split_prose
from app.sources import public_source
from app.vectorstore import stem, tokenize


def hit(text: str, *, kind: str = "text", page: int = 1, label: str = "") -> dict:
    return {"text": text, "section": "test section", "page": page,
            "type": kind, "label": label, "raw_lines": []}


@pytest.mark.parametrize("word,expected", [
    ("regularisation", "regular"),
    ("regularizer", "regular"),
    ("coefficients", "coefficient"),
    ("kernels", "kernel"),
    ("datasets", "dataset"),
    ("bias", "bias"),
])
def test_stem_is_conservative(word, expected):
    assert stem(word) == expected


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("What is the capital of France?") == ["capital", "france"]
    assert "kernel" in tokenize("Which kernels are available?")


def test_public_source_maps_internal_types():
    assert public_source(hit("x", kind="definition", label="Definition 1.1.1")) == {
        "section": "test section", "page": 1, "type": "text", "label": ""}
    assert public_source(hit("x", kind="table", page=47, label="Table A.1.1")) == {
        "section": "test section", "page": 47, "type": "table", "label": "Table A.1.1"}


def test_answer_response_rejects_bad_source_type():
    from app.schemas import AnswerResponse
    with pytest.raises(ValidationError):
        AnswerResponse(answer="x", sources=[{"section": "s", "page": 3,
                                             "type": "definition", "label": ""}])
    with pytest.raises(ValidationError):
        AnswerResponse(answer="x", sources=[{"section": "s", "page": 99,
                                             "type": "text", "label": ""}])


def test_split_prose_keeps_sentences_and_limits_length():
    text = " ".join(f"This is sentence number {i}." for i in range(20))
    pieces = split_prose(text, limit=120)
    assert len(pieces) > 1
    assert all(len(piece) <= 160 for piece in pieces)
    assert "sentence number 0." in pieces[0]


@pytest.mark.parametrize("question,book_text,expected", [
    ("House-price model: 70 m², 5 years old. Price?",
     "A model for house prices learns an intercept of 40, a weight of 2.1 on area "
     "and a weight of −1.5 on age.", "179,500"),
    ("Medical test: disease affects 1%, sensitivity 95%, false positive rate 5%.",
     "A disease affects 1% of a population. A test detects it in 95% of people "
     "who have it, but also wrongly signals it in 5%.", "16%"),
    ("What is the sigmoid of z = 0?", "Sigmoid σ(z) = 1/(1 + e−z)", "0.5000"),
    ("With TP=80 and FP=40, what is precision?",
     "Precision TP / (TP + FP)", "0.667"),
    ("Gradient descent: old weight 2, learning rate 0.1, gradient 3.",
     "new weights = old weights − learning rate × gradient.", "1.7"),
])
def test_calculator_uses_only_retrieved_formulas(question, book_text, expected):
    hits = [hit(book_text)]
    result = try_calculate(question, hits)
    assert result is not None and expected in result["answer"]
    assert set(result) == {"answer", "sources"}


def test_calculator_refuses_unsupported_math():
    assert try_calculate("What is the square root of 17?", [hit("no formula here")]) is None

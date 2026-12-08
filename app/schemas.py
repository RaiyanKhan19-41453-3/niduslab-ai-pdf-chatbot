"""Declarative API contract. FastAPI validates output against this schema."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SourceType = Literal["text", "table", "figure", "formula"]


class Source(BaseModel):
    section: str
    page: int = Field(ge=1, le=48)  # PDF page, 1-48
    type: SourceType
    label: str = ""  # table/figure number, or empty


class AnswerResponse(BaseModel):
    answer: str
    sources: list[Source]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def clean(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value

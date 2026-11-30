"""Typed data models shared by every pipeline step."""
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field, field_validator

QuestionType = Literal["yes-no", "WH"]
AnswerLabel = Literal["yes", "no", "neutral", "N/A"]
DocType = Literal["product", "qa"]


class RawAnswer(BaseModel):
    answer_text: str = ""

    @field_validator("answer_text", mode="before")
    @classmethod
    def _none_to_empty(cls, v: Any) -> Any:
        return "" if v is None else v


class RawRecord(BaseModel):
    """One line of the raw file: a single question plus a copy of its product's info."""

    question_id: str = Field(min_length=1)
    question_text: str
    asin: str = Field(min_length=1)
    bullet_point1: str = ""
    bullet_point2: str = ""
    bullet_point3: str = ""
    bullet_point4: str = ""
    bullet_point5: str = ""
    product_description: str = ""
    brand_name: str = ""
    item_name: str = ""
    question_type: QuestionType
    answer_aggregated: AnswerLabel
    answers: List[RawAnswer]

    @field_validator(
        "question_text", "bullet_point1", "bullet_point2", "bullet_point3",
        "bullet_point4", "bullet_point5", "product_description", "brand_name",
        "item_name", mode="before",
    )
    @classmethod
    def _none_to_empty(cls, v: Any) -> Any:
        return "" if v is None else v


class Product(BaseModel):
    """Clean, deduplicated product info: exactly one per ASIN."""

    asin: str
    item_name: str
    brand_name: str
    bullet_points: List[str]
    description: str


class Question(BaseModel):
    """Clean question with all of its answers (duplicates merged)."""

    question_id: str
    asin: str
    question_text: str
    question_type: QuestionType
    answer_aggregated: AnswerLabel
    answers: List[str]
    merged_ids: List[str] = Field(default_factory=list)


class Document(BaseModel):
    """One searchable piece of text for the retrieval index."""

    id: str
    doc_type: DocType
    asin: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvalQuestion(BaseModel):
    """A held-out question with its gold answers, never present in the index."""

    question_id: str
    asin: str
    question_text: str
    question_type: QuestionType
    answer_aggregated: AnswerLabel
    gold_answers: List[str]

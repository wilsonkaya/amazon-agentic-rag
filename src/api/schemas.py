"""Request and response shapes of the API."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ProductSummary(BaseModel):
    asin: str
    title: str
    brand: Optional[str] = None
    n_questions: int


class ProductDocument(BaseModel):
    id: str
    doc_type: Literal["product", "qa"]
    text: str


class ProductDetail(ProductSummary):
    listing: Optional[str] = None
    questions: List[ProductDocument]
    example_questions: List[str]


class AskRequest(BaseModel):
    asin: str = Field(min_length=1, max_length=20)
    question: str = Field(max_length=2000)


class AnswerDocument(ProductDocument):
    cited: bool


class Timing(BaseModel):
    search: int
    generation: int
    total: int


class AskResponse(BaseModel):
    status: Literal["answered", "not_answered", "blocked"]
    answer: str
    yes_no: Optional[Literal["yes", "no", "mixed", "unclear"]] = None
    withdrawn_reason: Optional[str] = None
    documents: List[AnswerDocument]
    timing_ms: Timing
    cached: bool = False
    model: str
    prompt_version: str


class Health(BaseModel):
    status: Literal["ok"]
    products: int
    documents: int
    model: str
    prompt_version: str

"""Normalize text, split rows into products and questions, merge duplicates."""
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from src.pipeline.models import Product, Question, RawRecord

_WHITESPACE = re.compile(r"\s+")
_NON_WORD = re.compile(r"[\W_]+")


def normalize_text(text: str) -> str:
    """Unicode NFKC (e.g. full-width chars, ligatures) and collapse all whitespace."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text)).strip()


def dedupe_key(text: str) -> str:
    """Case, punctuation and spacing are ignored: "Does it work with 220-240 v ?" == "does it work with 220-240 V?"."""
    return _NON_WORD.sub(" ", normalize_text(text).lower()).strip()


@dataclass
class CleanStats:
    dropped_empty_question: int = 0
    dropped_empty_answers: int = 0
    dropped_no_answers: int = 0
    duplicates_merged: int = 0
    duplicate_label_conflicts: int = 0
    inconsistent_asins: List[str] = field(default_factory=list)


@dataclass
class CleanResult:
    products: Dict[str, Product]
    questions: List[Question]
    stats: CleanStats


def _product_from_record(r: RawRecord) -> Product:
    bullets = [r.bullet_point1, r.bullet_point2, r.bullet_point3, r.bullet_point4, r.bullet_point5]
    return Product(
        asin=r.asin,
        item_name=normalize_text(r.item_name),
        brand_name=normalize_text(r.brand_name),
        bullet_points=[b for b in (normalize_text(x) for x in bullets) if b],
        description=normalize_text(r.product_description),
    )


def _completeness(p: Product) -> Tuple[int, int]:
    """Rank product versions: more filled fields first, then more text."""
    filled = sum(bool(x) for x in (p.item_name, p.brand_name, p.description)) + len(p.bullet_points)
    length = len(p.item_name) + len(p.brand_name) + len(p.description) + sum(map(len, p.bullet_points))
    return filled, length


def _merge_answers(existing: List[str], new: List[str]) -> List[str]:
    seen = {a.lower() for a in existing}
    merged = list(existing)
    for a in new:
        if a.lower() not in seen:
            seen.add(a.lower())
            merged.append(a)
    return merged


def clean_records(records: List[RawRecord]) -> CleanResult:
    stats = CleanStats()

    versions: Dict[str, List[Product]] = defaultdict(list)
    for r in records:
        p = _product_from_record(r)
        if p not in versions[r.asin]:
            versions[r.asin].append(p)
    products: Dict[str, Product] = {}
    for asin, ps in versions.items():
        if len(ps) > 1:
            stats.inconsistent_asins.append(asin)
        products[asin] = max(ps, key=_completeness)

    by_key: Dict[Tuple[str, str], Question] = {}
    for r in records:
        q_text = normalize_text(r.question_text)
        if not q_text:
            stats.dropped_empty_question += 1
            continue

        answers: List[str] = []
        for a in r.answers:
            text = normalize_text(a.answer_text)
            if text:
                answers.append(text)
            else:
                stats.dropped_empty_answers += 1
        answers = _merge_answers([], answers)
        if not answers:
            stats.dropped_no_answers += 1
            continue

        key = (r.asin, dedupe_key(q_text))
        if key in by_key:
            kept = by_key[key]
            stats.duplicates_merged += 1
            if (kept.question_type, kept.answer_aggregated) != (r.question_type, r.answer_aggregated):
                stats.duplicate_label_conflicts += 1
            kept.answers = _merge_answers(kept.answers, answers)
            kept.merged_ids.append(r.question_id)
            continue

        by_key[key] = Question(
            question_id=r.question_id,
            asin=r.asin,
            question_text=q_text,
            question_type=r.question_type,
            answer_aggregated=r.answer_aggregated,
            answers=answers,
        )

    return CleanResult(products=products, questions=list(by_key.values()), stats=stats)

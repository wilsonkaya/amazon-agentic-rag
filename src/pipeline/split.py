"""Hold out a test set of questions that will never be put in the index.

Each question is placed by a hash of its own id, never by its position in the data,
so adding or removing other questions does not move it between index and test.

Only products with several questions contribute test questions, and every product
keeps at least one question in the index, so a test question is always "a new question
about a known product" -- the situation the system is built for.
"""
import hashlib
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from src.pipeline.models import EvalQuestion, Question


def split_score(question_id: str, seed: int) -> float:
    """A fixed pseudo-random number in [0, 1) for this question and seed."""
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_questions(
    questions: List[Question],
    test_fraction: float,
    min_questions_per_asin: int,
    seed: int,
) -> Tuple[List[Question], List[Question]]:
    """Return (index_questions, test_questions)."""
    per_asin = Counter(q.asin for q in questions)
    scores = {q.question_id: split_score(q.question_id, seed) for q in questions}

    test_by_asin: Dict[str, List[Question]] = defaultdict(list)
    for q in questions:
        if per_asin[q.asin] >= min_questions_per_asin and scores[q.question_id] < test_fraction:
            test_by_asin[q.asin].append(q)

    test_ids = set()
    for asin, picked in test_by_asin.items():
        if len(picked) == per_asin[asin]:
            picked = sorted(picked, key=lambda q: scores[q.question_id])[:-1]
        test_ids.update(q.question_id for q in picked)

    index_qs = [q for q in questions if q.question_id not in test_ids]
    test_qs = [q for q in questions if q.question_id in test_ids]
    return index_qs, test_qs


def to_eval_question(q: Question) -> EvalQuestion:
    return EvalQuestion(
        question_id=q.question_id,
        asin=q.asin,
        question_text=q.question_text,
        question_type=q.question_type,
        answer_aggregated=q.answer_aggregated,
        gold_answers=q.answers,
    )

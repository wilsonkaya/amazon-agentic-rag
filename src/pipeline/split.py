"""Hold out a test set of questions that will never be put in the index.

Only products with several questions contribute test questions, and every product
keeps at least one question in the index, so a test question is always "a new question
about a known product" -- the situation the system is built for.
"""
import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from src.pipeline.models import EvalQuestion, Question


def split_questions(
    questions: List[Question],
    test_fraction: float,
    min_questions_per_asin: int,
    seed: int,
) -> Tuple[List[Question], List[Question]]:
    """Return (index_questions, test_questions), stratified by question_type."""
    per_asin = Counter(q.asin for q in questions)
    eligible = [q for q in questions if per_asin[q.asin] >= min_questions_per_asin]

    by_type: Dict[str, List[Question]] = defaultdict(list)
    for q in sorted(eligible, key=lambda q: q.question_id):
        by_type[q.question_type].append(q)

    rng = random.Random(seed)
    remaining = dict(per_asin)
    test_ids = set()
    for qtype in sorted(by_type):
        pool = by_type[qtype]
        rng.shuffle(pool)
        target = round(len(pool) * test_fraction)
        taken = 0
        for q in pool:
            if taken >= target:
                break
            if remaining[q.asin] <= 1:
                continue
            test_ids.add(q.question_id)
            remaining[q.asin] -= 1
            taken += 1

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

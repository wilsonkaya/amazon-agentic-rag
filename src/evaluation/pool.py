"""Run every search mode on the test questions (product scope only) and pool the results for judging."""
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from src.pipeline.models import EvalQuestion
from src.pipeline.split import split_score
from src.retrieval.retriever import Retriever

Pair = Tuple[str, str]


def load_questions(path: Path) -> List[EvalQuestion]:
    with open(path, encoding="utf-8") as f:
        return [EvalQuestion.model_validate(json.loads(line)) for line in f if line.strip()]


def pilot_questions(
    questions: List[EvalQuestion], n: int, seed: int, always_include: Sequence[str] = ()
) -> List[EvalQuestion]:
    """A stable sample: the always_include products' questions, then the lowest hash scores."""
    pinned = [q for q in questions if q.asin in set(always_include)]
    rest = sorted(
        (q for q in questions if q.asin not in set(always_include)),
        key=lambda q: split_score(q.question_id, seed + 1),
    )
    return pinned + rest[: max(0, n - len(pinned))]


def rank_question(retriever: Retriever, q: EvalQuestion, k: int, modes: Sequence[str]) -> Dict[str, List[str]]:
    rankings = {}
    for mode in modes:
        own = retriever.search_product(q.question_text, q.asin, k=k, mode=mode)
        rankings[f"product/{mode}"] = [d.id for d in own]
    return rankings


def build_rankings(
    retriever: Retriever, questions: Iterable[EvalQuestion], k: int, modes: Sequence[str]
) -> List[Dict]:
    return [
        {"question_id": q.question_id, "asin": q.asin, "rankings": rank_question(retriever, q, k, modes)}
        for q in questions
    ]


def pool_pairs(rankings: Iterable[Dict]) -> Set[Pair]:
    """Unique (question_id, doc_id) pairs across all modes."""
    return {(r["question_id"], doc_id) for r in rankings for docs in r["rankings"].values() for doc_id in docs}


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

import json
from pathlib import Path

import pytest

from src.evaluation.judge import (
    JudgeItem, Judgment, JudgmentCache, judge_missing, parse_custom_id, custom_id, parse_response_body,
)
from src.evaluation.label import agreement, choose_sample, format_pair, product_sample
from src.evaluation.metrics import (
    bootstrap_ci, cohen_kappa, confusion_matrix, hit_at_k, ndcg_at_k, reciprocal_rank,
)
from src.evaluation.pool import pilot_questions, pool_pairs
from src.evaluation.run import score
from src.pipeline.models import Document, EvalQuestion
from src.retrieval.store import DocumentStore


def test_rank_metrics():
    labels = [0, 1, 2, 2]
    assert hit_at_k(labels, 2) == 0.0
    assert hit_at_k(labels, 3) == 1.0
    assert reciprocal_rank(labels, 10) == pytest.approx(1 / 3)
    assert reciprocal_rank(labels, 2) == 0.0
    assert ndcg_at_k([2, 2, 1], [2, 2, 1, 0], 3) == pytest.approx(1.0)
    assert 0 < ndcg_at_k([0, 1, 2], [2, 1, 0], 3) < 1
    assert ndcg_at_k([0, 0], [0, 0], 2) == 0.0


def test_bootstrap_ci_contains_mean():
    values = [1.0] * 30 + [0.0] * 70
    lo, hi = bootstrap_ci(values, n_resamples=500, seed=1)
    assert lo < 0.3 < hi


def test_kappa_and_confusion():
    assert cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert cohen_kappa([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(-1.0)
    assert confusion_matrix([0, 2, 2], [0, 1, 2]) == [[1, 0, 0], [0, 0, 0], [0, 1, 1]]


def test_pool_pairs_are_unique_across_modes():
    rankings = [{"question_id": "q1", "rankings": {"product/bm25": ["a", "b"], "product/dense": ["b", "c"]}}]
    assert pool_pairs(rankings) == {("q1", "a"), ("q1", "b"), ("q1", "c")}


def _eq(qid, asin, text="q?"):
    return EvalQuestion(question_id=qid, asin=asin, question_text=text, question_type="yes-no",
                        answer_aggregated="yes", gold_answers=["yes"])


def test_pilot_sample_is_stable_and_pins_products():
    questions = [_eq(f"q{i}", "PIN" if i < 3 else f"A{i}") for i in range(100)]
    first = pilot_questions(questions, 10, seed=42, always_include=["PIN"])
    again = pilot_questions(list(reversed(questions)), 10, seed=42, always_include=["PIN"])
    assert {q.question_id for q in first} == {q.question_id for q in again}
    assert {"q0", "q1", "q2"} <= {q.question_id for q in first}
    assert len(first) == 10


class FakeJudge:
    name = "fake"

    def __init__(self):
        self.sent = []

    def judge(self, items):
        self.sent.extend(i.key for i in items)
        return {i.key: Judgment(label=2 if "fragrance" in i.document else 0, reason="test") for i in items}


def _item(qid, doc_id, document):
    return JudgeItem(question_id=qid, doc_id=doc_id, question="Do these contain fragrance?",
                     product="Collagen mask", document=document)


def test_cache_means_no_pair_is_judged_twice(tmp_path):
    cache = JudgmentCache(tmp_path / "judgments.jsonl")
    judge = FakeJudge()
    items = [_item("q1", "qa:1", "Very light fragrance"), _item("q1", "qa:2", "Is there gluten? No")]
    assert judge_missing(judge, items, cache) == 2
    assert judge_missing(judge, items + [_item("q1", "qa:3", "fragrance free")], cache) == 1
    assert judge.sent == [("q1", "qa:1"), ("q1", "qa:2"), ("q1", "qa:3")]

    reloaded = JudgmentCache(tmp_path / "judgments.jsonl")
    assert len(reloaded) == 3 and reloaded.label(("q1", "qa:1")) == 2


def test_parse_response_body_and_custom_id():
    body = {"output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "content": [{"type": "output_text", "text": '{"reason": "says light", "label": 2}'}]},
    ]}
    assert parse_response_body(body) == Judgment(label=2, reason="says light")
    with pytest.raises(ValueError):
        parse_response_body({"output": [], "status": "incomplete"})
    assert parse_custom_id(custom_id(("q1", "qa:5|x"))) == ("q1", "qa:5|x")


def test_score_end_to_end(tmp_path):
    docs = [
        Document(id="product:P", doc_type="product", asin="P", text="Product: Collagen mask"),
        Document(id="qa:1", doc_type="qa", asin="P", text="Question: fragrance? Answer: light"),
        Document(id="qa:2", doc_type="qa", asin="P", text="Question: gluten? Answer: no"),
        ]
    store = DocumentStore(docs)
    questions = [_eq("q1", "P"), _eq("q2", "P")]
    rankings = [
        {"question_id": "q1", "asin": "P", "rankings": {"product/bm25": ["qa:2", "qa:1"], "product/dense": ["qa:1"]}},
        {"question_id": "q2", "asin": "P", "rankings": {"product/bm25": ["qa:2"], "product/dense": ["qa:2"]}},
    ]
    cache = JudgmentCache(tmp_path / "j.jsonl")
    cache.add({("q1", "qa:1"): Judgment(label=2, reason=""), ("q1", "qa:2"): Judgment(label=0, reason=""),
               ("q2", "qa:2"): Judgment(label=0, reason="")}, "fake")
    result = score(rankings, questions, store, cache, n_resamples=50, seed=0)
    assert result["unjudged_ranked_docs"] == 0
    assert result["answerable"] == 0.5 and result["n_answerable"] == 1
    product = result["overall"]["product/bm25"]
    assert product["hit@1"]["mean"] == 0.0
    assert product["hit@5"]["mean"] == 1.0
    assert product["mrr@10"]["mean"] == pytest.approx(0.5)
    assert result["first_hit_doc_type"]["product/bm25"] == {"qa": 1}
    assert result["overall"]["product/dense"]["hit@1"]["mean"] == 1.0


def test_human_sample_and_agreement(tmp_path):
    cache = JudgmentCache(tmp_path / "j.jsonl")
    cache.add({(f"q{i}", f"d{i}"): Judgment(label=i % 3, reason="") for i in range(30)}, "fake")
    cache.add({("q0", "other"): Judgment(label=2, reason="")}, "fake")
    asin_of = {f"q{i}": ("PIN" if i < 5 else "X") for i in range(30)}
    doc_asin = {f"d{i}": asin_of[f"q{i}"] for i in range(30)} | {"other": "Y"}
    sample = choose_sample(cache, asin_of, doc_asin, n=12, seed=0, pinned_asins=["PIN"], pinned_share=0.25)
    assert len(sample) == 12
    assert all(s["doc_id"] != "other" for s in sample)
    assert sum(asin_of[s["question_id"]] == "PIN" for s in sample) >= 3
    assert {cache.label((s["question_id"], s["doc_id"])) for s in sample} == {0, 1, 2}

    human = [{"question_id": s["question_id"], "doc_id": s["doc_id"],
              "label": cache.label((s["question_id"], s["doc_id"]))} for s in sample]
    result = agreement(human, cache)
    assert result["exact_agreement"] == 1.0 and result["kappa_3class"] == 1.0


def test_format_pair_numbers_answers():
    doc = Document(id="qa:1", doc_type="qa", asin="B1",
                   text="Question: Can it steam?\nAnswer: Yes,\n with water\nAnswer: No")
    screen = format_pair("1 of 5", "Mask A", "Does it expire?", doc)
    assert "Question: Does it expire?" in screen and "Old question: Can it steam?" in screen
    assert "1. Yes, with water" in screen and "2. No" in screen


def test_product_sample_takes_top_hybrid_result_per_question():
    rankings = [
        {"question_id": "q1", "asin": "LED", "rankings": {"product/bm25": ["a", "b"], "product/hybrid": ["c", "a"]}},
        {"question_id": "q2", "asin": "LED", "rankings": {"product/hybrid": ["d"]}},
        {"question_id": "q3", "asin": "OTHER", "rankings": {"product/hybrid": ["e", "f"]}},
    ]
    sample = product_sample(rankings, "LED", per_question=2, seed=0)
    by_q = {}
    for s in sample:
        by_q.setdefault(s["question_id"], []).append(s["doc_id"])
    assert set(by_q) == {"q1", "q2"}
    assert "c" in by_q["q1"] and len(by_q["q1"]) == 2
    assert by_q["q2"] == ["d"]
    assert product_sample(rankings, "LED", per_question=2, seed=0) == sample


def test_prompt_version_picks_prompt_and_cache_file(tmp_path):
    from src.evaluation.judge import PROMPT_VERSION, judgments_path
    assert "Be strict" in _item("q1", "qa:1", "doc").prompt()
    assert judgments_path(tmp_path).name == f"judgments_{PROMPT_VERSION}.jsonl"
    assert judgments_path(tmp_path, "v1").name == "judgments_v1.jsonl"

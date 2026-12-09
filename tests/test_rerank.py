import pytest
from qdrant_client import QdrantClient

from src.evaluation.judge import Judgment, JudgmentCache
from src.evaluation.metrics import paired_bootstrap
from src.evaluation.run import BASELINE, rerank_decision, rerank_question, score
from src.pipeline.models import Document, EvalQuestion
from src.retrieval.reranker import order_by_scores
from src.retrieval.retriever import Retriever
from src.retrieval.store import DocumentStore
from tests.test_retrieval import DOCS, HashingEmbedder


class KeywordReranker:
    """Scores a document by whether it contains a chosen word, so the expected order is known."""

    def __init__(self, word: str, name: str = "fake"):
        self.word, self.name = word, name
        self.seconds, self.truncated = [], 0

    def score(self, query, texts):
        self.seconds.append(0.01)
        return [1.0 if self.word in t else 0.0 for t in texts]


@pytest.fixture(scope="module")
def retriever():
    return Retriever.build(DocumentStore(DOCS), HashingEmbedder(), QdrantClient(location=":memory:"), "rr",
                           candidate_pool=10)


def test_order_by_scores_keeps_hybrid_order_on_ties():
    assert order_by_scores(["a", "b", "c", "d"], [0.1, 0.9, 0.1, 0.5], 3) == ["b", "d", "a"]
    with pytest.raises(ValueError):
        order_by_scores(["a"], [], 1)


def test_reranker_reorders_only_the_products_candidates(retriever):
    plain = retriever.search_product("is it washable", "A1", k=3)
    reranked = retriever.search_product("is it washable", "A1", k=2, reranker=KeywordReranker("kids"), candidates=3)
    assert {d.asin for d in reranked} == {"A1"}
    assert reranked[0].id == "qa:2" and [d.rank for d in reranked] == [1, 2]
    assert set(d.id for d in reranked) <= set(d.id for d in plain)


def test_rerank_question_shares_candidates_between_systems(retriever):
    q = EvalQuestion(question_id="q", asin="A1", question_text="is it washable", question_type="yes-no",
                     answer_aggregated="yes", gold_answers=["yes"])
    row = rerank_question(retriever, {"kids": KeywordReranker("kids")}, q, k=2, candidates=3)
    assert row["rankings"][BASELINE] == row["candidates"][:2]
    assert row["rankings"][f"{BASELINE}+kids"][0] == "qa:2"
    assert set(row["rankings"][f"{BASELINE}+kids"]) <= set(row["candidates"])
    assert row["seconds"]["kids"] == 0.01


def test_paired_bootstrap_sees_a_consistent_gain():
    a, b = [0.5] * 30, [1.0] * 30
    out = paired_bootstrap(a, b, n_resamples=200, seed=0)
    assert out["diff"] == pytest.approx(0.5) and out["ci_low"] > 0
    same = paired_bootstrap(a, a, n_resamples=200, seed=0)
    assert same["ci_low"] == same["ci_high"] == 0


def _setup(tmp_path, n=12):
    docs = [Document(id=f"qa:{i}", doc_type="qa", asin="P", text=f"Question: q{i}? Answer: a") for i in range(3)]
    questions = [EvalQuestion(question_id=f"q{i}", asin="P", question_text="?", question_type="yes-no",
                              answer_aggregated="yes", gold_answers=["yes"]) for i in range(n)]
    cache = JudgmentCache(tmp_path / "j.jsonl")
    cache.add({(q.question_id, d.id): Judgment(label=2 if d.id == "qa:2" else 0, reason="")
               for q in questions for d in docs}, "fake")
    rankings = [{"question_id": q.question_id, "asin": "P", "candidates": ["qa:0", "qa:1", "qa:2"],
                 "rankings": {BASELINE: ["qa:0", "qa:1", "qa:2"], f"{BASELINE}+a": ["qa:2", "qa:0", "qa:1"],
                              f"{BASELINE}+b": ["qa:2", "qa:1", "qa:0"]},
                 "seconds": {"a": 0.2, "b": 3.0}, "truncated": {"a": 0, "b": 1}} for q in questions]
    return DocumentStore(docs), questions, cache, rankings


def test_rerank_decision_follows_the_agreed_rules(tmp_path):
    store, questions, cache, rankings = _setup(tmp_path)
    result = score(rankings, questions, store, cache, n_resamples=100, seed=0)
    assert result["recall@candidates"]["answerable_questions"] == 12
    rules = {"metric": "mrr@10", "latency_median": 0.5, "latency_p95": 1.0}
    d = rerank_decision(result, rankings, rules, ["a", "b"], n_resamples=100, seed=0)
    assert d["rerankers"]["a"]["better_than_hybrid"] and d["rerankers"]["b"]["better_than_hybrid"]
    assert d["rerankers"]["a"]["within_budget"] and not d["rerankers"]["b"]["within_budget"]
    assert d["rerankers"]["b"]["latency"]["truncated_docs"] == 12
    assert d["winner"] == "a"
    assert d["three_documents_enough"]


def test_a_better_reranker_over_budget_is_not_adopted(tmp_path):
    store, questions, cache, rankings = _setup(tmp_path)
    for r in rankings:
        r["rankings"][f"{BASELINE}+a"] = list(r["rankings"][BASELINE])
    result = score(rankings, questions, store, cache, n_resamples=100, seed=0)
    rules = {"metric": "mrr@10", "latency_median": 0.5, "latency_p95": 1.0}
    d = rerank_decision(result, rankings, rules, ["a", "b"], n_resamples=100, seed=0)
    assert not d["rerankers"]["a"]["better_than_hybrid"]
    assert d["blocked_by_budget"] == ["b"] and d["winner"] is None

import hashlib
import json
from typing import Sequence

import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.pipeline.models import Document
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.retriever import MANIFEST, Retriever
from src.retrieval.store import DocumentStore


class HashingEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words get similar vectors."""

    name = "hashing-test"
    dim = 64

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().replace("?", " ").replace(".", " ").split():
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    def encode_documents(self, texts, show_progress=False):
        return self._encode(texts)

    def encode_queries(self, texts):
        return self._encode(texts)


def _doc(i, doc_type, asin, text):
    return Document(id=f"{doc_type}:{i}", doc_type=doc_type, asin=asin, text=text)


DOCS = [
    _doc("A1", "product", "A1", "Product: Black cotton face mask. Features: washable, adjustable ear loops"),
    _doc(1, "qa", "A1", "Question: Is it washable? Answer: Yes, machine washable"),
    _doc(2, "qa", "A1", "Question: Does it fit kids? Answer: Too big for my 5 year old"),
    _doc("A2", "product", "A2", "Product: Grey cotton face mask. Features: washable, ear loops"),
    _doc(3, "qa", "A2", "Question: Does it fog my glasses? Answer: A little fog with glasses"),
    _doc(4, "qa", "A2", "Question: Is the cotton soft? Answer: Very soft cotton"),
    _doc("A3", "product", "A3", "Product: Latex wolf head Halloween costume mask"),
    _doc(5, "qa", "A3", "Question: Can you see out of it? Answer: Eye holes are small"),
]


@pytest.fixture(scope="module")
def retriever():
    client = QdrantClient(location=":memory:")
    return Retriever.build(DocumentStore(DOCS), HashingEmbedder(), client, "test", candidate_pool=10)


def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    ids = [i for i, _ in fused]
    assert ids[:2] == [1, 3]
    assert set(ids) == {1, 2, 3, 4}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_mode_finds_the_obvious_match(retriever, mode):
    results = retriever.retrieve("does it fog glasses", k=3, mode=mode)
    assert results[0].id == "qa:3"
    assert [r.rank for r in results] == list(range(1, len(results) + 1))


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_filters_are_respected(retriever, mode):
    results = retriever.retrieve("washable cotton mask", k=10, mode=mode, asins=["A2"], doc_types=["qa"])
    assert results
    assert all(r.asin == "A2" and r.doc_type == "qa" for r in results)

    excluded = retriever.retrieve("washable cotton mask", k=10, mode=mode, exclude_asins=["A1"])
    assert all(r.asin != "A1" for r in excluded)


def test_bm25_returns_nothing_without_shared_words(retriever):
    assert retriever.retrieve("zzz qqq", k=5, mode="bm25") == []


def test_search_product_stays_on_one_product(retriever):
    results = retriever.search_product("is it washable", "A1", k=5)
    assert {r.asin for r in results} == {"A1"}
    assert results[0].id == "qa:1"


def test_similar_products_ranks_closest_product_first(retriever):
    neighbours = [asin for asin, _ in retriever.similar_products("A1", n=2)]
    assert neighbours[0] == "A2"
    assert "A1" not in neighbours


def test_search_similar_products_returns_other_products_qa(retriever):
    results = retriever.search_similar_products("does it fog my glasses", "A1", k=3, n_products=1)
    assert results
    assert all(r.asin == "A2" and r.doc_type == "qa" for r in results)
    assert results[0].id == "qa:3"


def test_from_config_rejects_a_stale_index(tmp_path):
    docs_path = tmp_path / "documents.jsonl"
    docs_path.write_text("\n".join(d.model_dump_json() for d in DOCS))
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / MANIFEST).write_text(json.dumps({"model_name": "m", "documents_sha256": "old"}))
    cfg = {
        "documents_path": str(docs_path),
        "index_dir": str(index_dir),
        "collection": "c",
        "embedding": {"model_name": "m"},
    }
    with pytest.raises(ValueError, match="changed since the index was built"):
        Retriever.from_config(cfg, embedder=HashingEmbedder())

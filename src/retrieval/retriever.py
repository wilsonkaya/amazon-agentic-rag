"""Retriever: one entry point for BM25, dense and hybrid search, scoped to one product."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from qdrant_client import QdrantClient

from src.observability.trace import step
from src.pipeline.models import Document
from src.retrieval.bm25_index import BM25Index
from src.retrieval.dense_index import DenseIndex, build_filter, make_client
from src.retrieval.embedder import Embedder, SentenceTransformerEmbedder
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import Reranker, order_by_scores
from src.retrieval.store import DocumentStore

Mode = Literal["bm25", "dense", "hybrid"]
MANIFEST = "manifest.json"


class RetrievedDocument(Document):
    score: float
    rank: int


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Retriever:
    def __init__(
        self,
        store: DocumentStore,
        bm25: BM25Index,
        dense: DenseIndex,
        embedder: Embedder,
        candidate_pool: int = 50,
        rrf_k: int = 60,
    ):
        self.store = store
        self.bm25 = bm25
        self.dense = dense
        self.embedder = embedder
        self.candidate_pool = candidate_pool
        self.rrf_k = rrf_k

    @classmethod
    def build(
        cls,
        store: DocumentStore,
        embedder: Embedder,
        client: QdrantClient,
        collection: str,
        show_progress: bool = False,
        **kwargs: Any,
    ) -> "Retriever":
        texts = [d.text for d in store.docs]
        vectors = embedder.encode_documents(texts, show_progress=show_progress)
        dense = DenseIndex.build(client, collection, vectors, store.asins.tolist(), store.doc_types.tolist())
        return cls(store, BM25Index.build(texts), dense, embedder, **kwargs)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], embedder: Optional[Embedder] = None) -> "Retriever":
        """Load a built index from disk, refusing to run if it is stale or from another model."""
        docs_path = Path(cfg["documents_path"])
        index_dir = Path(cfg["index_dir"])
        manifest_path = index_dir / MANIFEST
        if not manifest_path.exists():
            raise FileNotFoundError(f"No index at {index_dir}. Run: python -m src.retrieval.build_index")
        manifest = json.loads(manifest_path.read_text())

        emb_cfg = cfg["embedding"]
        if manifest["model_name"] != emb_cfg["model_name"]:
            raise ValueError(
                f"Index was built with {manifest['model_name']}, config asks for {emb_cfg['model_name']}. Rebuild it."
            )
        if manifest["documents_sha256"] != file_sha256(docs_path):
            raise ValueError(f"{docs_path} changed since the index was built. Rebuild it.")

        store = DocumentStore.load(docs_path)
        embedder = embedder or SentenceTransformerEmbedder(
            emb_cfg["model_name"], emb_cfg.get("query_prompt", ""), emb_cfg.get("batch_size", 64), emb_cfg.get("device")
        )
        client = make_client(cfg.get("qdrant_url"), str(index_dir / "qdrant"))
        dense = DenseIndex(client, cfg["collection"])
        try:
            n_vectors = dense.count()
        except Exception as e:
            raise ConnectionError(
                f"Cannot read collection '{cfg['collection']}' from Qdrant ({cfg.get('qdrant_url') or 'local'}). "
                "Is it running (docker compose up -d) and has the index been built?"
            ) from e
        if n_vectors != manifest["n_vectors"]:
            raise ValueError(f"Qdrant holds {n_vectors} vectors, manifest expects {manifest['n_vectors']}. Rebuild it.")

        return cls(
            store,
            BM25Index.load(index_dir / "bm25", len(store)),
            dense,
            embedder,
            candidate_pool=cfg.get("candidate_pool", 50),
            rrf_k=cfg.get("rrf_k", 60),
        )

    def retrieve(
        self,
        query: str,
        k: int = 10,
        mode: Mode = "hybrid",
        asins: Optional[Sequence[str]] = None,
        exclude_asins: Optional[Sequence[str]] = None,
        doc_types: Optional[Sequence[str]] = None,
    ) -> List[RetrievedDocument]:
        filters = dict(asins=asins, exclude_asins=exclude_asins, doc_types=doc_types)
        if mode == "bm25":
            ranked = self._bm25_search(query, k, **filters)
        elif mode == "dense":
            ranked = self._dense_search(self._embed(query), k, **filters)
        elif mode == "hybrid":
            pool = max(k, self.candidate_pool)
            with step("embed_query"):
                vector = self._embed(query)
            with step("bm25"):
                lexical = self._bm25_search(query, pool, **filters)
            with step("dense"):
                semantic = self._dense_search(vector, pool, **filters)
            with step("fusion"):
                ranked = reciprocal_rank_fusion(
                    [[i for i, _ in lexical], [i for i, _ in semantic]], k=self.rrf_k
                )[:k]
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return [self._result(i, score, rank) for rank, (i, score) in enumerate(ranked, start=1)]

    def search_product(self, question: str, asin: str, k: int = 5, mode: Mode = "hybrid",
                       reranker: Optional[Reranker] = None, candidates: int = 20) -> List[RetrievedDocument]:
        """Only the asked-about product's own documents: answers never come from another product.
        With a reranker, the top `candidates` are re-scored by it and the best k are kept."""
        if reranker is None:
            return self.retrieve(question, k=k, mode=mode, asins=[asin])
        pool = self.retrieve(question, k=max(k, candidates), mode=mode, asins=[asin])
        with step("rerank"):
            scores = reranker.score(question, [d.text for d in pool])
        kept = order_by_scores(pool, scores, k)
        by_id = dict(zip((d.id for d in pool), scores))
        return [d.model_copy(update={"score": by_id[d.id], "rank": r}) for r, d in enumerate(kept, start=1)]

    def _embed(self, query: str) -> np.ndarray:
        return self.embedder.encode_queries([query])[0]

    def _bm25_search(self, query: str, limit: int, **filters: Any) -> List[Tuple[int, float]]:
        scores = self.bm25.scores(query)
        allowed = self.store.mask(**filters) & (scores > 0)
        candidates = np.flatnonzero(allowed)
        if len(candidates) > limit:
            candidates = candidates[np.argpartition(-scores[candidates], limit - 1)[:limit]]
        order = candidates[np.argsort(-scores[candidates], kind="stable")]
        return [(int(i), float(scores[i])) for i in order]

    def _dense_search(self, vector: np.ndarray, limit: int, **filters: Any) -> List[Tuple[int, float]]:
        return self.dense.search(vector, limit, build_filter(**filters))

    def _result(self, i: int, score: float, rank: int) -> RetrievedDocument:
        return RetrievedDocument(**self.store[i].model_dump(), score=score, rank=rank)

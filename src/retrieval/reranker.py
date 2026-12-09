"""Cross-encoder rerankers: read the question and each candidate together and re-order the candidates."""
import time
from typing import Any, Dict, List, Optional, Protocol, Sequence, TypeVar

T = TypeVar("T")


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> List[float]: ...


def order_by_scores(items: Sequence[T], scores: Sequence[float], k: int) -> List[T]:
    """Highest score first; ties keep the incoming (hybrid) order."""
    if len(items) != len(scores):
        raise ValueError("One score per item")
    order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
    return [items[i] for i in order[:k]]


class CrossEncoderReranker:
    """Local cross-encoder; inputs longer than max_length tokens are cut, and counted in `truncated`."""

    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 32, device: Optional[str] = None):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)
        self.calls = 0
        self.pairs = 0
        self.truncated = 0
        self.seconds: List[float] = []

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        start = time.perf_counter()
        pairs = [(query, t) for t in texts]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        self.seconds.append(time.perf_counter() - start)
        self.calls += 1
        self.pairs += len(pairs)
        self.truncated += self._count_truncated(query, texts)
        return [float(s) for s in scores]

    def _count_truncated(self, query: str, texts: Sequence[str]) -> int:
        tokenizer = self.model.tokenizer
        lengths = tokenizer([query] * len(texts), list(texts), truncation=False)["input_ids"]
        return sum(len(ids) > self.max_length for ids in lengths)


def load_reranker(retrieval_cfg: Dict[str, Any], name: str) -> CrossEncoderReranker:
    cfg = retrieval_cfg["rerank"]
    if name not in cfg["models"]:
        raise ValueError(f"Unknown reranker '{name}'. Configured: {sorted(cfg['models'])}")
    return CrossEncoderReranker(cfg["models"][name], cfg.get("max_length", 512), cfg.get("batch_size", 32),
                                retrieval_cfg["embedding"].get("device"))

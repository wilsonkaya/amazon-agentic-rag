"""Text embedding models behind one small interface, so they can be swapped and compared."""
from typing import Optional, Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def encode_documents(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Local open-source embedding model. Vectors are L2-normalized, so dot product = cosine."""

    def __init__(
        self,
        model_name: str,
        query_prompt: str = "",
        batch_size: int = 64,
        device: Optional[str] = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.query_prompt = query_prompt
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_embedding_dimension()

    def encode_documents(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return self.model.encode_document(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode_query(
            list(texts),
            prompt=self.query_prompt or None,
            batch_size=self.batch_size,
            normalize_embeddings=True,
        )

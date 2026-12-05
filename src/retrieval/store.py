"""In-memory document store shared by the BM25 and dense indexes (row i = point id i)."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from src.pipeline.models import Document


class DocumentStore:
    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.asins = np.array([d.asin for d in docs])
        self.doc_types = np.array([d.doc_type for d in docs])
        self._product_index: Dict[str, int] = {
            d.asin: i for i, d in enumerate(docs) if d.doc_type == "product"
        }

    @classmethod
    def load(cls, path: Union[str, Path]) -> "DocumentStore":
        with open(path, encoding="utf-8") as f:
            return cls([Document.model_validate(json.loads(line)) for line in f if line.strip()])

    def __len__(self) -> int:
        return len(self.docs)

    def __getitem__(self, i: int) -> Document:
        return self.docs[i]

    def product_index(self, asin: str) -> Optional[int]:
        return self._product_index.get(asin)

    def mask(
        self,
        asins: Optional[Sequence[str]] = None,
        exclude_asins: Optional[Sequence[str]] = None,
        doc_types: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Boolean array marking the rows that pass the given filters."""
        keep = np.ones(len(self.docs), dtype=bool)
        if asins is not None:
            keep &= np.isin(self.asins, list(asins))
        if exclude_asins:
            keep &= ~np.isin(self.asins, list(exclude_asins))
        if doc_types is not None:
            keep &= np.isin(self.doc_types, list(doc_types))
        return keep

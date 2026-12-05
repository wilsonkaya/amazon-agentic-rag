"""Keyword search with BM25 (bm25s + English stemming)."""
from pathlib import Path
from typing import List, Sequence, Union

import bm25s
import numpy as np
import Stemmer

_STEMMER = Stemmer.Stemmer("english")


def tokenize(texts: Sequence[str]) -> List[List[str]]:
    return bm25s.tokenize(
        list(texts), stopwords="en", stemmer=_STEMMER, return_ids=False, show_progress=False
    )


class BM25Index:
    def __init__(self, model: bm25s.BM25, n_docs: int):
        self.model = model
        self.n_docs = n_docs

    @classmethod
    def build(cls, texts: Sequence[str]) -> "BM25Index":
        model = bm25s.BM25()
        model.index(tokenize(texts), show_progress=False)
        return cls(model, len(texts))

    def save(self, directory: Union[str, Path]) -> None:
        self.model.save(str(directory))

    @classmethod
    def load(cls, directory: Union[str, Path], n_docs: int) -> "BM25Index":
        return cls(bm25s.BM25.load(str(directory)), n_docs)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for the query (0 = no shared terms)."""
        tokens = tokenize([query])[0]
        if not tokens:
            return np.zeros(self.n_docs, dtype=np.float32)
        return self.model.get_scores(tokens)

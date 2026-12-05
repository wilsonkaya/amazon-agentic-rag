"""Reciprocal Rank Fusion: merge ranked lists using ranks only, so score scales never matter."""
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple


def reciprocal_rank_fusion(ranked_lists: Sequence[Sequence[int]], k: int = 60) -> List[Tuple[int, float]]:
    """score(d) = sum over lists of 1 / (k + rank), rank starting at 1. Ties keep first-seen order."""
    scores: Dict[int, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)

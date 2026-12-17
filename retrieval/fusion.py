"""Combine ranked search results with equal-weight reciprocal rank fusion."""

from collections import defaultdict
from dataclasses import dataclass

RRF_CONSTANT = 60
RRF_CANDIDATE_DEPTH = 20


@dataclass(frozen=True)
class RankedHit:
    chunk_id: str
    doc_id: str
    page: int
    score: float


def reciprocal_rank_fusion(*rankings, k: int) -> list[RankedHit]:
    scores = defaultdict(float)
    passages = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            passages[hit.chunk_id] = hit
            scores[hit.chunk_id] += 1 / (RRF_CONSTANT + rank)

    ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [
        RankedHit(chunk_id, passages[chunk_id].doc_id, passages[chunk_id].page, scores[chunk_id])
        for chunk_id in ranked_ids[:k]
    ]

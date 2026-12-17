"""Keyword search over the same passages stored in ChromaDB."""

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log1p
from typing import Sequence

TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+")
K1 = 1.2
B = 0.75


def tokenize(text: str) -> list[str]:
    """Match words case-insensitively and keep decimal numbers intact."""
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


@dataclass(frozen=True)
class BM25Hit:
    chunk_id: str
    doc_id: str
    page: int
    score: float


class BM25Index:
    def __init__(self, passages: Sequence[tuple[str, str, dict]]):
        self.passages = [(chunk_id, metadata) for chunk_id, _, metadata in passages]
        term_counts = [Counter(tokenize(content)) for _, content, _ in passages]
        lengths = [sum(counts.values()) for counts in term_counts]
        size = len(term_counts)
        average_length = sum(lengths) / size if size and any(lengths) else 1.0
        document_frequency = Counter(term for counts in term_counts for term in counts)
        inverse_frequency = {
            term: log1p((size - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

        self.postings = defaultdict(list)
        for index, (counts, length) in enumerate(zip(term_counts, lengths)):
            length_penalty = K1 * (1 - B + B * length / average_length)
            for term, frequency in counts.items():
                weight = inverse_frequency[term] * frequency * (K1 + 1) / (frequency + length_penalty)
                self.postings[term].append((index, weight))

    def search(self, question: str, k: int) -> list[BM25Hit]:
        scores = defaultdict(float)
        for term in dict.fromkeys(tokenize(question)):
            for index, weight in self.postings.get(term, ()):
                scores[index] += weight

        ranked = sorted(scores, key=lambda index: (-scores[index], self.passages[index][0]))
        hits = []
        for index in ranked[:k]:
            chunk_id, metadata = self.passages[index]
            hits.append(BM25Hit(chunk_id, metadata["doc_id"], int(metadata["page"]), scores[index]))
        return hits

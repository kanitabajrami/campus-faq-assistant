"""BM25 (rank_bm25): a component of V3 and a classical reference method."""
import numpy as np

from .base import Base, words


class Bm25Retriever(Base):
    name = "bm25"

    def __init__(self, docs, entry_ids):
        super().__init__(docs, entry_ids)
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([words(t) or ["_"] for t in self.texts])

    def rank(self, question):
        w = words(question)
        scores = self.bm25.get_scores(w) if w else np.zeros(len(self.texts))
        return self._rank(np.maximum(scores, 0.0))  # BM25 can go slightly negative on tiny corpora

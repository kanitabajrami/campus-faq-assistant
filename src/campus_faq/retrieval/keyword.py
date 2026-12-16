"""Keyword baseline (no AI): number of shared content words."""
from ..baseline import tokenize
from .base import Base


class KeywordRetriever(Base):
    name = "keyword_baseline"

    def __init__(self, docs, entry_ids):
        super().__init__(docs, entry_ids)
        self.tokens = [tokenize(t) for t in self.texts]

    def rank(self, question):
        q = tokenize(question)
        return self._rank([len(q & t) for t in self.tokens])

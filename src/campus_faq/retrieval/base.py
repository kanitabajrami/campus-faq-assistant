"""Shared building blocks of all retrieval methods.

Every method searches the same documents. A document is (faq_id, text). In the plain condition there is
one document per FAQ entry (its question). In the alias condition extra documents (aliases) point to the
same faq_id, and the score of an entry is the best score of any of its documents.
Every method has one interface:  method.rank(question) -> [(faq_id, score), ...]  best first.
"""
import re

from ..baseline import STOPWORDS, normalize


def build_docs(faq_rows, aliases=None):
    """[(faq_id, text)]. `aliases` is {faq_id: [alias, ...]} or None."""
    docs = [(r["faq_id"], r["question"]) for r in faq_rows]
    for fid, items in (aliases or {}).items():
        docs += [(fid, a) for a in items]
    return docs


def collapse(doc_ids, scores, entry_ids):
    """Best score per FAQ entry, ordered best first; ties -> smaller faq_id (deterministic)."""
    best = {}
    for fid, s in zip(doc_ids, scores):
        s = float(s)
        if fid not in best or s > best[fid]:
            best[fid] = s
    return sorted(((fid, best.get(fid, 0.0)) for fid in entry_ids), key=lambda x: (-x[1], x[0]))


def words(text):
    """Lower-case word list (with repeats) without the baseline stop-words, for BM25."""
    return [t for t in re.findall(r"[a-z0-9]+", normalize(text)) if t not in STOPWORDS]


class Base:
    def __init__(self, docs, entry_ids):
        self.doc_ids = [d[0] for d in docs]
        self.texts = [d[1] for d in docs]
        self.entry_ids = list(entry_ids)

    def _rank(self, scores):
        return collapse(self.doc_ids, scores, self.entry_ids)

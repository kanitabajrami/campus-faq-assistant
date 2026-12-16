"""Build one retriever by name (used by the prototype). Neural models are loaded lazily; if they cannot be
loaded (package missing, no internet) a ModelsUnavailable error says why, so the caller can fall back."""
from .base import build_docs
from .bm25 import Bm25Retriever
from .hybrid import HybridRerank
from .keyword import KeywordRetriever
from .semantic import SemanticRetriever
from .tfidf import TfidfRetriever

METHODS = ["keyword_baseline", "tfidf", "bm25", "semantic", "hybrid_rerank"]


class ModelsUnavailable(Exception):
    """The neural models could not be loaded."""


def build_retriever(method, faq_rows, encoder=None, cross=None):
    """encoder / cross: optional stand-ins for tests. Real models are used when they are None."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
    docs = build_docs(faq_rows)
    ids = [r["faq_id"] for r in faq_rows]
    try:
        if method == "keyword_baseline":
            return KeywordRetriever(docs, ids)
        if method == "tfidf":
            return TfidfRetriever(docs, ids)
        if method == "bm25":
            return Bm25Retriever(docs, ids)
        if method == "semantic":
            return SemanticRetriever(docs, ids, encoder=encoder)
        entry_text = {r["faq_id"]: f"{r['question']} {r['answer']}" for r in faq_rows}
        return HybridRerank(Bm25Retriever(docs, ids), SemanticRetriever(docs, ids, encoder=encoder), entry_text, cross=cross)
    except (ImportError, OSError) as e:        # sentence-transformers missing, or the model cannot be downloaded
        raise ModelsUnavailable(f"{type(e).__name__}: {e}") from e

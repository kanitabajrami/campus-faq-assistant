"""The retrieval methods compared in the experiment (and used by the prototype).

  KeywordRetriever   reference, no AI: number of shared content words
  TfidfRetriever     V1: TF-IDF + cosine similarity
  Bm25Retriever      component / classical reference: BM25
  SemanticRetriever  V2: sentence embeddings + cosine similarity
  HybridRerank       V3: BM25 + embeddings (reciprocal rank fusion) -> cross-encoder rerank
"""
from .base import Base, build_docs, collapse, words
from .bm25 import Bm25Retriever
from .factory import METHODS, ModelsUnavailable, build_retriever
from .hybrid import CROSS_MODEL, HybridRerank
from .keyword import KeywordRetriever
from .semantic import EMBED_MODEL, SemanticRetriever
from .stubs import hash_word, stub_cross, stub_encoder
from .tfidf import TfidfRetriever

__all__ = ["METHODS", "ModelsUnavailable", "build_retriever", "Base", "build_docs", "collapse", "words", "Bm25Retriever", "CROSS_MODEL", "HybridRerank",
           "KeywordRetriever", "EMBED_MODEL", "SemanticRetriever", "hash_word", "stub_cross", "stub_encoder",
           "TfidfRetriever"]

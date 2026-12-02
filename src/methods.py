"""Retrieval methods compared in the evaluation.

Every method has the same interface so that all of them are tested on the same
questions with the same accept rule:

    method.rank(question) -> [(faq_id, score), ...]   all FAQ entries, best first
    accept the best entry if  score >= threshold  and  score > 0,  otherwise fall back.

  KeywordBaseline  no AI: number of shared content words (integer score)
  TfidfRetriever   AI (classical): TF-IDF + cosine similarity (score 0..1)
  SemanticRetriever  AI (embeddings): sentence-embedding cosine similarity (Week 5 experiment)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import tokenize  # noqa: E402


def _order(scores, ids):
    """Best first; ties broken by the smaller faq_id so that results are deterministic."""
    idx = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))
    return [(ids[i], float(scores[i])) for i in idx]


class KeywordBaseline:
    name = "keyword_baseline"
    score_label = "shared words"

    def __init__(self, faq_rows):
        self.ids = [r["faq_id"] for r in faq_rows]
        self.tokens = [tokenize(r["question"]) for r in faq_rows]

    def rank(self, question):
        q = tokenize(question)
        return _order([len(q & t) for t in self.tokens], self.ids)


class TfidfRetriever:
    name = "tfidf"
    score_label = "cosine similarity"

    def __init__(self, faq_rows):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.ids = [r["faq_id"] for r in faq_rows]
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform([r["question"] for r in faq_rows])

    def rank(self, question):
        from sklearn.metrics.pairwise import cosine_similarity
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        return _order(scores, self.ids)


class SemanticRetriever:
    """Sentence-embedding retrieval. `encoder` may be injected (used by the plumbing test);
    otherwise the sentence-transformers model is loaded (needs internet and PyTorch, e.g. Colab)."""
    name = "semantic"
    score_label = "embedding cosine"

    def __init__(self, faq_rows, model_name="sentence-transformers/all-MiniLM-L6-v2", encoder=None):
        self.ids = [r["faq_id"] for r in faq_rows]
        self.model_name = model_name
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
            encoder = lambda texts: model.encode(list(texts), normalize_embeddings=True)  # noqa: E731
        self.encode = encoder
        self.matrix = np.asarray(self.encode([r["question"] for r in faq_rows]), dtype=float)

    def rank(self, question):
        v = np.asarray(self.encode([question]), dtype=float)[0]
        scores = self.matrix @ v / (np.linalg.norm(self.matrix, axis=1) * np.linalg.norm(v) + 1e-12)
        return _order(scores, self.ids)


def decide(ranked, threshold):
    """(accepted, predicted_faq_id) for a ranking and a threshold."""
    best_id, best = ranked[0]
    ok = best >= threshold and best > 0
    return ok, (best_id if ok else "OUT_OF_SCOPE")

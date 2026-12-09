"""Week 5 retrieval methods. All of them share one interface:

    method.rank(question) -> [(faq_id, score), ...]   best first

Every method searches the SAME documents. A document is (faq_id, text). In the plain condition
there is one document per FAQ entry (its question). In the alias condition extra documents (aliases)
point to the same faq_id and the score of an entry is the best score of any of its documents.

  KeywordRetriever   reference, no AI: number of shared content words
  TfidfRetriever     V1: TF-IDF + cosine similarity
  Bm25Retriever      component / ablation: BM25 (rank_bm25)
  SemanticRetriever  V2: sentence embeddings (all-MiniLM-L6-v2) + cosine similarity
  HybridRerank       V3: BM25 + embeddings (reciprocal rank fusion) -> cross-encoder rerank

Models that need internet/PyTorch are loaded lazily; an encoder / cross-encoder function can be
injected (used by the plumbing tests and the dry run). The stubs at the bottom are NOT AI results.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import STOPWORDS, normalize, tokenize  # noqa: E402

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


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


class _Base:
    def __init__(self, docs, entry_ids):
        self.doc_ids = [d[0] for d in docs]
        self.texts = [d[1] for d in docs]
        self.entry_ids = list(entry_ids)

    def _rank(self, scores):
        return collapse(self.doc_ids, scores, self.entry_ids)


class KeywordRetriever(_Base):
    name = "keyword_baseline"

    def __init__(self, docs, entry_ids):
        super().__init__(docs, entry_ids)
        self.tokens = [tokenize(t) for t in self.texts]

    def rank(self, question):
        q = tokenize(question)
        return self._rank([len(q & t) for t in self.tokens])


class TfidfRetriever(_Base):
    name = "tfidf"

    def __init__(self, docs, entry_ids):
        super().__init__(docs, entry_ids)
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(lowercase=True, stop_words="english")
        self.matrix = self.vec.fit_transform(self.texts)

    def rank(self, question):
        from sklearn.metrics.pairwise import cosine_similarity
        return self._rank(cosine_similarity(self.vec.transform([question]), self.matrix)[0])


class Bm25Retriever(_Base):
    name = "bm25"

    def __init__(self, docs, entry_ids):
        super().__init__(docs, entry_ids)
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([words(t) or ["_"] for t in self.texts])

    def rank(self, question):
        w = words(question)
        scores = self.bm25.get_scores(w) if w else np.zeros(len(self.texts))
        return self._rank(np.maximum(scores, 0.0))  # BM25 can go slightly negative on tiny corpora


class SemanticRetriever(_Base):
    name = "semantic"

    def __init__(self, docs, entry_ids, encoder=None, model_name=EMBED_MODEL):
        super().__init__(docs, entry_ids)
        self.model_name = model_name
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
            encoder = lambda texts: model.encode(list(texts), normalize_embeddings=True)  # noqa: E731
        self.encode = encoder
        self.matrix = _unit(np.asarray(self.encode(self.texts), dtype=float))
        self.dim = self.matrix.shape[1]

    def rank(self, question):
        v = _unit(np.asarray(self.encode([question]), dtype=float))[0]
        return self._rank(self.matrix @ v)


def _unit(m):
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / (n + 1e-12)


class HybridRerank:
    """V3. 1) BM25 and embeddings each rank the FAQ entries; 2) reciprocal rank fusion
    (score = sum 1/(k + rank), k = 60) gives `n_candidates`; 3) the cross-encoder re-reads
    (question, FAQ question + answer) for the top `n_rerank` and its sigmoid score decides.
    Entries that were not reranked get score 0, so only reranked entries can be accepted."""
    name = "hybrid_rerank"

    def __init__(self, bm25, semantic, entry_text, cross=None, n_candidates=10, n_rerank=5, rrf_k=60,
                 cross_model=CROSS_MODEL):
        self.bm25, self.semantic = bm25, semantic
        self.entry_text = entry_text            # {faq_id: "question answer"}
        self.n_candidates, self.n_rerank, self.rrf_k = n_candidates, n_rerank, rrf_k
        self.cross_model = cross_model
        if cross is None:
            from sentence_transformers import CrossEncoder
            ce = CrossEncoder(cross_model)
            cross = lambda pairs: ce.predict(list(pairs))  # noqa: E731
        self.cross = cross

    def candidates(self, question):
        fused = {}
        for ranked in (self.bm25.rank(question), self.semantic.rank(question)):
            for pos, (fid, _s) in enumerate(ranked, start=1):
                fused[fid] = fused.get(fid, 0.0) + 1.0 / (self.rrf_k + pos)
        order = sorted(fused, key=lambda f: (-fused[f], f))
        return order[: self.n_candidates]

    def rank(self, question):
        cand = self.candidates(question)
        top = cand[: self.n_rerank]
        logits = np.asarray(self.cross([(question, self.entry_text[f]) for f in top]), dtype=float)
        sig = 1.0 / (1.0 + np.exp(-logits))
        reranked = sorted(zip(top, sig), key=lambda x: (-x[1], x[0]))
        rest = [(f, 0.0) for f in cand[self.n_rerank:]]
        return [(f, float(s)) for f, s in reranked] + rest


# ---------------------------------------------------------------- stubs (plumbing only, NOT AI results)
def stub_encoder(dim=256):
    """Hashed bag-of-words embeddings. Lets the code path run without model downloads."""
    def enc(texts):
        out = np.zeros((len(texts), dim))
        for i, t in enumerate(texts):
            for w in words(t):
                out[i, hash_word(w) % dim] += 1.0
        return out
    return enc


def hash_word(w):
    h = 2166136261
    for ch in w:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h


def stub_cross(pairs):
    """Jaccard overlap mapped to a logit. Plumbing only."""
    out = []
    for q, d in pairs:
        a, b = set(words(q)), set(words(d))
        j = len(a & b) / (len(a | b) or 1)
        out.append(8 * j - 3)
    return out

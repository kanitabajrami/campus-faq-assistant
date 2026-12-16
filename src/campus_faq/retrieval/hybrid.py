"""V3: BM25 + embeddings (reciprocal rank fusion) -> cross-encoder rerank.
The cross-encoder is loaded lazily; a scoring function can be injected (plumbing tests and dry runs)."""
import numpy as np

CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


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
        return self._candidates(question)[0]

    def _candidates(self, question):
        """Candidates after reciprocal rank fusion, plus the embedding method's own top-1 (id, score)."""
        fused = {}
        semantic = self.semantic.rank(question)
        for ranked in (self.bm25.rank(question), semantic):
            for pos, (fid, _s) in enumerate(ranked, start=1):
                fused[fid] = fused.get(fid, 0.0) + 1.0 / (self.rrf_k + pos)
        order = sorted(fused, key=lambda f: (-fused[f], f))
        return order[: self.n_candidates], semantic[0]

    def rank(self, question):
        return self.rank_traced(question)[0]

    def rank_traced(self, question):
        """(ranking, semantic_top): the usual V3 ranking and the embedding method's top-1 (id, score)."""
        cand, semantic_top = self._candidates(question)
        top = cand[: self.n_rerank]
        logits = np.asarray(self.cross([(question, self.entry_text[f]) for f in top]), dtype=float)
        sig = 1.0 / (1.0 + np.exp(-logits))
        reranked = sorted(zip(top, sig), key=lambda x: (-x[1], x[0]))
        rest = [(f, 0.0) for f in cand[self.n_rerank:]]
        return [(f, float(s)) for f, s in reranked] + rest, semantic_top

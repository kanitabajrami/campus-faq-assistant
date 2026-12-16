"""V2: sentence embeddings (all-MiniLM-L6-v2) + cosine similarity ("semantic search").
The model is loaded lazily; an encoder function can be injected (plumbing tests and dry runs)."""
import numpy as np

from .base import Base

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SemanticRetriever(Base):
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

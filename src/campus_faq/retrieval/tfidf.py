"""V1: TF-IDF + cosine similarity (scikit-learn)."""
from .base import Base


class TfidfRetriever(Base):
    name = "tfidf"

    def __init__(self, docs, entry_ids):
        super().__init__(docs, entry_ids)
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(lowercase=True, stop_words="english")
        self.matrix = self.vec.fit_transform(self.texts)

    def rank(self, question):
        from sklearn.metrics.pairwise import cosine_similarity
        return self._rank(cosine_similarity(self.vec.transform([question]), self.matrix)[0])

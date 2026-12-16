"""Stand-in encoders for plumbing tests and dry runs. They are NOT AI results."""
import numpy as np

from .base import words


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

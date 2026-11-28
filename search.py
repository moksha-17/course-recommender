"""Query-based catalog discovery with lexical and character-level retrieval."""
from numbers import Integral
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class CatalogSearch:
    def __init__(self, texts):
        self.models = []
        texts = list(texts)
        for options, weight in [
            ({"stop_words": "english", "ngram_range": (1, 2)}, .7),
            ({"analyzer": "char_wb", "ngram_range": (3, 5)}, .3),
        ]:
            model = TfidfVectorizer(**options)
            try:
                matrix = model.fit_transform(texts)
            except ValueError as exc:
                if "empty vocabulary" not in str(exc):
                    raise
                continue
            self.models.append((model, matrix, weight))
        self.size = len(texts)

    def search(self, query, limit=10, allowed=None):
        if not isinstance(limit, Integral) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if not query.strip() or not self.models or not limit:
            return []
        scores = np.zeros(self.size)
        total = sum(weight for _, _, weight in self.models)
        for model, matrix, weight in self.models:
            scores += weight * cosine_similarity(model.transform([query]), matrix).ravel() / total
        candidates = range(self.size) if allowed is None else sorted(set(allowed))
        if any(not isinstance(i, Integral) or not 0 <= i < self.size for i in candidates):
            raise IndexError("candidate outside catalog")
        return sorted(((i, float(scores[i])) for i in candidates if scores[i] > 0),
                      key=lambda p: (-p[1], p[0]))[:limit]


def filter_rows(catalog, difficulty="", organization=""):
    mask = np.ones(len(catalog), dtype=bool)
    for column, value in [("Difficulty", difficulty), ("Organization", organization)]:
        if value:
            if column not in catalog:
                return []
            mask &= catalog[column].str.casefold().eq(value.casefold()).to_numpy()
    return np.flatnonzero(mask).tolist()

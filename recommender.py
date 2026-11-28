"""Content-based course discovery, independent of the UI."""
from numbers import Integral
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_CATALOG = Path(__file__).with_name("coursera_course_dataset_v3.csv")


def load_catalog(path=DEFAULT_CATALOG):
    """Read course records, not their Croissant metadata."""
    frame = pd.read_csv(path, dtype=str).fillna("")
    required = {"Title", "Skills"}
    if not required.issubset(frame.columns):
        raise ValueError("CSV must include Title and Skills columns")
    frame = frame.loc[frame["Title"].str.strip().ne("")].copy()
    if frame.empty:
        raise ValueError("Catalog has no titled courses")
    frame = frame.reset_index(drop=True)
    frame["text"] = frame["Title"] + " " + frame["Skills"]
    return frame


def build_index(texts):
    """Build a sparse index; empty vocabulary returns None."""
    try:
        return TfidfVectorizer(stop_words="english").fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return None


def recommend(index, selected, limit=5):
    """Rank related rows by cosine similarity, excluding the selected row."""
    if not isinstance(selected, Integral) or selected < 0:
        raise ValueError("selected must be a non-negative integer")
    if not isinstance(limit, Integral) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    if index is None:
        return []
    if selected >= index.shape[0]:
        raise IndexError("selected row is outside the catalog")
    if limit == 0:
        return []
    scores = cosine_similarity(index[selected], index).ravel()
    results = [(i, float(s)) for i, s in enumerate(scores) if i != selected and s > 0]
    return sorted(results, key=lambda pair: (-pair[1], pair[0]))[:limit]

"""Streamlit interface for course discovery."""
import streamlit as st
from recommender import DEFAULT_CATALOG, build_index, load_catalog, recommend
from search import CatalogSearch, filter_rows

st.set_page_config(page_title="Course Recommender", layout="wide")
st.title("Course Recommender")
st.caption("Discover related courses using titles and skills, without paid AI APIs.")


@st.cache_resource
def load_index(path, modified_ns):
    catalog = load_catalog(path)
    return catalog, build_index(catalog["text"]), CatalogSearch(catalog["text"])


try:
    catalog, index, search_index = load_index(str(DEFAULT_CATALOG), DEFAULT_CATALOG.stat().st_mtime_ns)
except (OSError, ValueError) as exc:
    st.error(f"Unable to load catalog: {exc}")
    st.stop()


def label(i):
    row = catalog.iloc[i]
    return f"{row['Title']} — {row.get('Organization', '')} (row {i + 1})"


mode = st.radio("Discovery mode", ["Search by topic or skill", "Find similar courses"])
limit = st.slider("Maximum recommendations", 1, 30, 10)
def options(column):
    return [""] + sorted(v for v in catalog[column].unique() if v) if column in catalog else [""]
difficulty = st.selectbox("Difficulty (blank = all)", options("Difficulty"))
organization = st.selectbox("Organization (blank = all)", options("Organization"))
allowed = filter_rows(catalog, difficulty, organization)
if mode == "Search by topic or skill":
    query = st.text_input("Search courses", placeholder="Python, cloud security, machine learning...")
    results = search_index.search(query, limit, allowed)
    if not query.strip():
        st.info("Enter a topic or skill to search.")
        st.stop()
else:
    selected = st.selectbox("Choose a course", range(len(catalog)), format_func=label)
    allowed_set = set(allowed)
    results = [(i, s) for i, s in recommend(index, selected, len(catalog)) if i in allowed_set][:limit]
st.caption(f"{len(catalog):,} catalog records. Similarity is not educational quality or a probability.")
if not results:
    st.info("No related courses found.")
for i, score in results:
    row = catalog.iloc[i]
    with st.container(border=True):
        st.subheader(row["Title"])
        st.text(f"{row.get('Organization', '')} | {row.get('Difficulty', '')}")
        st.metric("Text similarity", f"{score:.1%}")
        st.text(row["Skills"])
        url = row.get("course_url", "")
        if url.startswith("https://www.coursera.org/"):
            st.link_button("View course on Coursera", url)
st.caption("Catalog snapshot from 2024; verify current availability and fees with the provider.")

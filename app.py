"""Streamlit interface for course discovery."""
import streamlit as st
from recommender import DEFAULT_CATALOG, build_index, load_catalog, recommend

st.set_page_config(page_title="Course Recommender", layout="wide")
st.title("Course Recommender")
st.caption("Discover related courses using titles and skills, without paid AI APIs.")


@st.cache_resource
def load_index(path, modified_ns):
    catalog = load_catalog(path)
    return catalog, build_index(catalog["text"])


try:
    catalog, index = load_index(str(DEFAULT_CATALOG), DEFAULT_CATALOG.stat().st_mtime_ns)
except (OSError, ValueError) as exc:
    st.error(f"Unable to load catalog: {exc}")
    st.stop()


def label(i):
    row = catalog.iloc[i]
    return f"{row['Title']} — {row.get('Organization', '')} (row {i + 1})"


selected = st.selectbox("Choose a course", range(len(catalog)), format_func=label)
limit = st.slider("Maximum recommendations", 1, 10, 5)
st.caption(f"{len(catalog):,} catalog records. Similarity is not educational quality or a probability.")
results = recommend(index, selected, limit)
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

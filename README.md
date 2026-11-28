# Course Recommender

An early-stage content-based educational recommendation project using Python, pandas, scikit-learn and Streamlit. Explore related courses using TF-IDF and cosine similarity without an API key.

## Getting started

Use Python 3.11 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app uses the bundled v3 CSV catalog. The Croissant JSON describes the dataset, not course records.

## Recommendation method

The engine combines titles and skills into a sparse TF-IDF index and scores only the selected row against the catalog. It excludes the selected row explicitly, omits zero-similarity results and resolves ties by row order. Scores represent textual overlap, not learning outcomes or probability of success.

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests include synthetic edge cases, CSV validation and a bundled catalog smoke test. Full browser testing and dependency locking remain follow-up work.

## Data attribution and limitations

The bundled course data is **Coursera Courses & Skills dataset 2024**, published by Azrai Mahadan on [Kaggle](https://www.kaggle.com/datasets/azraimohamad/coursera-course-data/versions/3). Its supplied Croissant metadata declares Apache 2.0; that declaration is separate from the MIT licence for project code. Review upstream terms and third-party content rights before redistribution or production use. No affiliation with Coursera is claimed.

The catalog is a historical snapshot. A sample inspection found a potentially mismatched description for Google Cybersecurity, so descriptions are excluded from ranking until quality is reviewed. Verify course information, availability and pricing with the provider. The exploratory notebook is retained; its provenance and reproducibility still need review.

## Contributing

Report reproducible bugs with synthetic or non-personal sample data. Include regression tests for code changes. Do not submit personal learner information or credentials.

## Roadmap

Catalog provenance and quality checks, dependency locking, automated evaluation, learner goals and prerequisites, optional semantic embeddings, and a verified public demo. No external adoption or validated educational outcomes are claimed.

Project code: MIT (see LICENSE).

## Catalog search

Search by free-text topic or skill, or choose an anchor course. Both modes offer difficulty and organization filters. Search blends word unigram/bigram TF-IDF (70%) with character n-gram TF-IDF (30%) to tolerate some spelling variations; this is lexical retrieval, not semantic embeddings. Scores are relevance heuristics, not validated educational quality. The two weights are provisional.

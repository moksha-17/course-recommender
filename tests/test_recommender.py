import tempfile
import unittest
from pathlib import Path
from recommender import DEFAULT_CATALOG, build_index, load_catalog, recommend


class RecommendationTests(unittest.TestCase):
    def test_tied_self_exclusion(self):
        index = build_index(["python data", "python data", "sql"])
        self.assertEqual([i for i, _ in recommend(index, 1)], [0])

    def test_ties_and_limit(self):
        index = build_index(["python", "python", "python"])
        self.assertEqual([i for i, _ in recommend(index, 2, 1)], [0])

    def test_filter_applies_before_limit_and_excludes_selected(self):
        index = build_index(["python data", "python data", "data", "sql"])
        self.assertEqual([i for i, _ in recommend(index, 0, 1, [0, 2, 3])], [2])
        self.assertEqual(recommend(index, 0, 1, []), [])

    def test_unrelated_and_single(self):
        self.assertEqual(recommend(build_index(["python", "sql"]), 0), [])
        self.assertEqual(recommend(build_index(["python"]), 0), [])

    def test_empty(self):
        self.assertEqual(recommend(build_index([]), 0), [])
        self.assertEqual(recommend(build_index(["the", "and"]), 0), [])

    def test_invalid_arguments(self):
        index = build_index(["python"])
        with self.assertRaises(ValueError):
            recommend(index, -1)
        with self.assertRaises(IndexError):
            recommend(index, 1)
        with self.assertRaises(ValueError):
            recommend(index, 0, -1)
        self.assertEqual(recommend(index, 0, 0), [])

    def test_csv_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            path.write_text("Title,Skills\nPython,programming\n,sql\n", encoding="utf-8")
            self.assertEqual(len(load_catalog(path)), 1)
            path.write_text("wrong,columns\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_catalog(path)

    def test_bundled_catalog_smoke(self):
        catalog = load_catalog(DEFAULT_CATALOG)
        self.assertGreater(len(catalog), 1)
        index = build_index(catalog["text"])
        self.assertIsNotNone(index)
        results = recommend(index, 0)
        self.assertTrue(all(i != 0 and 0 < score <= 1.000001 for i, score in results))


if __name__ == "__main__":
    unittest.main()

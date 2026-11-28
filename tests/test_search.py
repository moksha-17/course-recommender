import unittest
import pandas as pd
from search import CatalogSearch, filter_rows


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.engine = CatalogSearch(["python data science", "sql databases", "python data science"])

    def test_relevant_search(self):
        self.assertEqual([i for i, _ in self.engine.search("python")], [0, 2])

    def test_typo(self):
        self.assertEqual(self.engine.search("pythn", 1)[0][0], 0)

    def test_allowed_and_limit(self):
        self.assertEqual([i for i, _ in self.engine.search("python", 1, [2])], [2])
        self.assertEqual(self.engine.search("python", allowed=[]), [])

    def test_empty(self):
        self.assertEqual(self.engine.search(" "), [])
        self.assertEqual(CatalogSearch([]).search("python"), [])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.engine.search("python", -1)
        with self.assertRaises(IndexError):
            self.engine.search("python", allowed=[99])

    def test_filters(self):
        catalog = pd.DataFrame({"Difficulty": ["Beginner", "Advanced"], "Organization": ["A", "B"]})
        self.assertEqual(filter_rows(catalog, "beginner", "a"), [0])
        self.assertEqual(filter_rows(catalog, "beginner", "b"), [])

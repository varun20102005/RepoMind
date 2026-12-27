import unittest
from backend.bm25 import BM25, fuse, tokenize


def doc(key, text):
    return dict(chunk_id=key, content=text, file_path='sample.py', start_line=1, end_line=2)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.a = doc("a", "def parse_args(ctx, args)")
        self.b = doc("b", "parse args")
        self.c = doc("c", "password_option hide_input")
        self.index = BM25([self.a, self.b, self.c])

    def test_snake(self):
        self.assertEqual(tokenize("parse_args()"), ["parse_args", "parse", "args"])

    def test_camel(self):
        self.assertIn("price", tokenize("totalPrice"))

    def test_exact(self):
        self.assertEqual(self.index.search("parse_args")[0]["chunk_id"], "a")

    def test_top_k(self):
        self.assertEqual(len(self.index.search("parse", 1)), 1)

    def test_empty(self):
        self.assertEqual(BM25([]).search("foo"), [])

    def test_missing(self):
        self.assertEqual(self.index.search("unrelatedword"), [])

    def test_metadata(self):
        self.assertEqual(self.index.search("password")[0]["file_path"], "sample.py")

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            self.index.search("args", 0)

    def test_rrf(self):
        hits = fuse([self.a, self.b], [self.c, self.b])
        self.assertEqual(hits[0]["chunk_id"], "b")
        self.assertAlmostEqual(hits[0]["score"], 2/62)

    def test_duplicate(self):
        self.assertAlmostEqual(fuse([self.a, self.a], [])[0]["score"], 1/61)

    def test_length(self):
        data = [doc("long","foo " + "bar "*10),doc("short","foo")]
        self.assertEqual(BM25(data).search("foo")[0]["chunk_id"], "short")

    def test_no_mutation(self):
        fuse(self.index.search("args"), [])
        self.assertNotIn("score", self.a)

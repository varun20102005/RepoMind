import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from backend.hybrid import Hybrid, ask_def, diversify, symbol_query
from backend.generator import build_prompt


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.docs = [dict(chunk_id=str(i), file_path="code.py", start_line=1, end_line=3,
                          content=text) for i,text in enumerate(("hide_input password","password prompt","progressbar"))]
        self.index = Hybrid(self.docs, np.eye(3))
        self.q = np.array([0.,1.,0.])
        self.dense = [dict(self.docs[1],score=1.0)]

    def test_routing(self):
        self.assertEqual(symbol_query("Where is the parse_args function defined?"), "parse_args")
        self.assertEqual(symbol_query("/def Command.parse_args"), "Command.parse_args")

    def test_concept(self):
        self.assertIsNone(symbol_query("How does Click handle arguments?"))

    def test_direct_citation(self):
        with TemporaryDirectory() as d, redirect_stdout(StringIO()) as out:
            (Path(d)/"code.py").write_text("def run(): pass")
            ask_def(Path(d), [dict(self.docs[0],start_char=0,end_char=15,content="def run(): pass")],"run")
            self.assertIn("code.py  lines 1-1", out.getvalue())

    def test_reject_weak_keywords(self):
        self.assertEqual(self.index.search("password",np.array([0.,0.,1.]),[]),[])

    def test_identifier_rescue(self):
        hit = self.index.search("hide_input",self.q,[])[0]
        self.assertEqual(hit["exact"],["hide_input"])
        self.assertEqual(hit["score"],0)

    def test_ignore_partial_identifier(self):
        self.assertFalse(self.index.search("hide_input_extra", np.array([0.,0.,1.]), []))

    def test_prompt(self):
        hits = self.index.search("password",self.q,self.dense)
        self.assertIn("password prompt",build_prompt("password",hits))
        self.assertEqual(hits[0]["score"],1)
        self.assertLess(hits[0]["rrf"],.04)

    def test_snapshot(self):
        with self.assertRaises(ValueError):
            self.index.search("password",self.q,[dict(self.dense[0],content="changed")])

    def test_diversity(self):
        hits = [dict(d,rrf=1-i*.01) for i,d in enumerate(self.docs)]
        vec = dict(self.index.vectors)
        vec["1"] = vec["0"]
        self.assertEqual(diversify(hits,vec)[1]["chunk_id"],"2")

    def test_unrelated(self):
        self.assertFalse(self.index.search("capital of France",self.q,[]))

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            Hybrid(self.docs,np.eye(2))

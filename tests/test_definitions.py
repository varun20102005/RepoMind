import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from backend.definitions import requested_name, find_in_source, locate, first_hit

SOURCE = """class Demo:
    def run(self):
        self.parse_args()

    def parse_args(self):
        pass
"""


class DefinitionTests(unittest.TestCase):
    def test_question(self):
        self.assertEqual(requested_name("Where is the parse_args function defined?"), "parse_args")

    def test_qualified(self):
        self.assertEqual(requested_name("Demo.parse_args()"), "Demo.parse_args")

    def test_skip_comments_and_strings(self):
        self.assertEqual(find_in_source('# def x():\n"def x():"', "x"), [])

    def test_method(self):
        self.assertEqual(find_in_source(SOURCE, 'parse_args'), [('Demo.parse_args',5,6)])

    def test_async(self):
        self.assertEqual(find_in_source('async def go(): pass', 'go'), [('go',1,1)])

    def test_exclude_calls(self):
        with TemporaryDirectory() as d:
            repo = Path(d)
            (repo/'x.py').write_text(SOURCE)
            parts = [dict(file_path='x.py', chunk_id=str(i), start_char=a, end_char=b,
                          content=SOURCE[a:b]) for i,(a,b) in enumerate([(0,55),(49,len(SOURCE))])]
            hits, skipped = locate(repo, parts, 'parse_args')
            self.assertFalse(skipped)
            self.assertEqual(hits[0][-1], ['1'])
            self.assertEqual(first_hit(parts, hits[0][-1]), 2)


def test_class_queries_and_nested_classes():
    from backend.hybrid import symbol_query
    assert symbol_query("Where is the class TimedSerializer defined?")=="TimedSerializer"
    assert symbol_query("Where is the Demo class?")=="Demo"
    assert find_in_source(SOURCE,"Demo")==[("Demo",1,6)]
    assert find_in_source("class A:\n    class B: pass","A.B")==[("A.B",2,2)]


def test_named_class_augments_hybrid_without_mutating_cache(tmp_path,monkeypatch):
    from backend import api, repositories as r
    monkeypatch.setattr(r,"BASE",tmp_path)
    r.write(tmp_path/"files.json",{"src/run.py":{"content":"class CodeRunner:\n    pass"}})
    hits=[dict(file_path="docs.md",start_line=1,end_line=1,content="guide")]
    monkeypatch.setattr(api,"hybrid_search",lambda *_:hits)
    route,actual=api.retrieve("a/b",{"snapshot":"."},"How can I test a CLI with CodeRunner?")
    assert route=="hybrid"
    assert [h["file_path"] for h in actual]==["docs.md","src/run.py"]
    assert len(hits)==1

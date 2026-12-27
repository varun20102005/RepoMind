import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from backend import repositories as r


def split(doc):
    return [dict(doc,chunk_id=doc["file_path"]+":0",start_line=1,end_line=1)]


def encode(chunks):
    return np.eye(384,dtype="float32")[:len(chunks)]


class RepoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        for p in (patch.object(r,"BASE",self.path), patch.object(r,"store"),redirect_stdout(StringIO())):
            p.__enter__()
            self.addCleanup(p.__exit__,None,None,None)
        self.docs = {"a.py":dict(oid="1",content="def start(): pass"),
                     "b.py":dict(oid="2",content="def other(): pass")}
        self.publish("o/one",self.docs)

    def publish(self,name,docs):
        r.publish(r.registry(),name,"abc",docs,*r.assemble(docs,None,split,encode))

    def update(self,docs):
        return r.assemble(docs,r.registry()["repos"]["o/one"],split,encode)

    def test_url(self):
        self.assertEqual(r.slug("https://github.com/Org/Test.git"),"org/test")

    def test_bad_url(self):
        for bad in ["../repo","org/..","https://github.com.evil.org/o/r","file:///tmp/dir","o/r/extra"]:
            with self.assertRaises(ValueError):
                r.slug(bad)

    def test_switch(self):
        self.publish("o/two",self.docs)
        self.assertEqual(r.active(r.registry()),"o/two")
        self.assertEqual(r.active(r.registry(),"o/one"),"o/one")
        self.assertNotEqual(r.key("a/b_c"),r.key("a-b/c"))

    def test_unknown(self):
        with self.assertRaises(ValueError):
            r.active(r.registry(),"o/missing")

    def test_reuse(self):
        chunks, vectors, fresh = self.update(self.docs)
        self.assertEqual(fresh,0)
        np.testing.assert_array_equal(vectors,encode(chunks))

    def test_changed(self):
        self.docs["a.py"] = dict(oid="3",content="changed")
        chunks,vectors,fresh = self.update(self.docs)
        self.assertEqual(fresh,1)
        self.assertEqual(chunks[-1]["content"],"changed")
        self.assertEqual(vectors[0,1],1)

    def test_deleted(self):
        del self.docs["a.py"]
        chunks,_,fresh = self.update(self.docs)
        self.assertEqual([c["file_path"] for c in chunks],["b.py"])
        self.assertEqual(fresh,0)

    def test_new(self):
        self.docs["c.md"] = dict(oid="3",content="new")
        self.assertEqual(self.update(self.docs)[2],1)

    def test_build_failure(self):
        old = r.registry()
        with patch.object(r,"store",side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.publish("o/two",self.docs)
        self.assertEqual(old,r.registry())

    def test_empty(self):
        with self.assertRaises(ValueError):
            self.update({})

    def test_ast(self):
        self.assertEqual(r.definitions(self.docs,"start"),[("start","a.py",1,1)])

    def test_git_snapshot(self):
        root = self.path/"git"
        root.mkdir()
        r.git(root,"init")
        for name in ("a.py","notes.md","credentials.json",".env","other.exe"):
            (root/name).write_text("text")
        r.git(root,"add",".")
        r.git(root,"-c","user.name=Test","-c","user.email=test@example.org",
              "-c","commit.gpgsign=false","commit","-m","fixture")
        data = r.read_tree(root,"HEAD")
        self.assertEqual(set(data),{"a.py","notes.md"})
        self.assertEqual(data["notes.md"]["content"],"text")

    def test_switch_in_chat(self):
        self.publish("o/two",self.docs)
        with patch("sys.argv",["repositories","chat"]), patch("builtins.input",
                side_effect=["/list","/use o/one","/def start","exit"]):
            r.main()
        self.assertEqual(r.active(r.registry()),"o/one")

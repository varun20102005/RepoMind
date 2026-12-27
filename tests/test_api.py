from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend import api


HIT = dict(file_path="a.py",start_line=1,end_line=3,content="def hello(): pass")


class ApiTests(TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        base = Path(ctx.enter_context(TemporaryDirectory()))
        ctx.enter_context(patch.object(api.r,"BASE",base))
        repos = {}
        for repo in ("one","two"):
            folder = base/repo
            folder.mkdir()
            api.r.write(folder/"files.json", {"src/a.py":{"content":f"def {repo}(): pass"}})
            repos["org/"+repo] = dict(snapshot=repo,commit=repo,files=1,chunks=1)
        api.r.write(base/"registry.json",dict(active="org/two",repos=repos))
        self.client = ctx.enter_context(TestClient(api.app))

    def chat(self,query="/def one",online=False):
        response = self.client.post("/api/chat",json=dict(repo="org/one",question=query,gemini=online))
        self.assertEqual(response.status_code,200)
        return [json.loads(line) for line in response.text.splitlines()]

    def test_console(self):
        self.assertIn("RepoMind",self.client.get("/").text)
        self.assertEqual(self.client.get("/api/health").json()["indexed"],2)

    def test_repo_list(self):
        self.assertIn("org/one",self.client.get("/api/repos").json())

    def test_isolated(self):
        result = self.chat()
        self.assertEqual(result[-1]["status"],"ast")
        self.assertIn("one",result[2]["text"])
        self.assertEqual(self.chat("/def two")[-1]["status"],"no_results")
        self.assertFalse(self.client.get("/api/history?repo=org/two").json())
        self.assertEqual(len(self.client.get("/api/history?repo=org/one").json()),2)

    def test_bad_repo(self):
        self.assertEqual(self.client.post("/api/index",json={"repo":"../oops"}).status_code,422)

    def test_missing(self):
        res = self.client.post("/api/chat",json=dict(repo="org/other",question="hi"))
        self.assertEqual(res.status_code,404)

    def test_empty(self):
        self.assertEqual(self.client.post("/api/chat",json=dict(repo="org/one",question=" ")).status_code,422)

    def test_missing_job(self):
        self.assertEqual(self.client.get("/api/jobs/bad").status_code,404)

    def test_background(self):
        wait = Event()
        def fake(name,full,progress):
            progress("running fixture")
            wait.wait(3)
            return "finished fixture"
        with patch.object(api,"build",fake):
            res = self.client.post("/api/index",json={"repo":"org/three"})
            self.assertEqual(res.status_code,202)
            url = "/api/jobs/"+res.json()["id"]
            self.assertNotEqual(self.client.get(url).json()["state"],"done")
            wait.set()
            for _ in range(100):
                if self.client.get(url).json()["state"]=="done":
                    return
                time.sleep(.01)
            self.fail("No completion")

    @patch.object(api,"retrieve",return_value=("hybrid",[HIT]))
    def test_incremental(self,_):
        with patch.object(api,"generate",return_value=(t for t in ["Answer ","[1]"])):
            result=self.chat("explain",True)
        self.assertEqual([x["type"] for x in result],["start","sources","text","text","done"])
        self.assertEqual(result[-1]["status"],"success")

    @patch.object(api,"retrieve",return_value=("hybrid",[HIT]))
    def test_invalid(self,_):
        with patch.object(api,"generate",return_value=(t for t in ["Answer [8]"])):
            self.assertEqual(self.chat("explain",True)[-1]["status"],"invalid_citations")

    @patch.object(api,"retrieve",return_value=("hybrid",[HIT]))
    def test_interrupted(self,_):
        def broken(*args):
            yield "started"
            raise TimeoutError()
        with patch.object(api,"generate",broken):
            self.assertEqual(self.chat("explain",True)[-1]["status"],"interrupted")

    @patch.object(api,"retrieve",return_value=("hybrid",[HIT]))
    def test_offline(self,_):
        with patch.object(api,"generate") as call:
            self.assertEqual(self.chat("explain")[-1]["status"],"local")
            call.assert_not_called()

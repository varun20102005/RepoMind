import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import api, evidence, fast_retrieval, repositories as r


@pytest.mark.parametrize("file,code,name", [
    ("run.js","export const runJob = job => job()","runJob"),
    ("run.jsx","export function View() { return <p/> }","View"),
    ("run.ts","class Worker {\n runJob(id: string) {}\n}","Worker.runJob"),
    ("run.tsx","const View = () => <p/>","View"),
    ("User.java","class User {\n void save() {}\n}","User.save"),
    ("main.go","package main\nfunc (x *Worker) Run() {}","Worker.Run"),
    ("main.rs","impl Worker {\n pub fn run(&self) {}\n}","Worker.run"),
])
def test_declarations(file, code, name):
    docs = {file: {"content": code}}
    line = 2 if "\n" in code else 1
    assert r.definitions(docs, name) == [(name,file,line,line)]
    assert r.definitions(docs, name.split(".")[-1]) == [(name,file,line,line)]
    assert not r.definitions(docs, "Unknown." + name)


def test_parsed_context_excludes_comment():
    code = "// function loadData() {}\n\nexport function loadData() {\n  return 1;\n}"
    hit, = evidence.supplement("Explain loadData", {"index.js":{"content":code}}, [])
    assert "return 1" in hit["content"] and "//" not in hit["content"]


def test_public_only_sample(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"BASE",tmp_path)
    monkeypatch.setenv("REPOMIND_ACCESS_TOKEN", "secret123"*3)
    with TestClient(api.app) as client:
        demo = client.get("/demo")
        assert demo.status_code == 200 and "secret123" not in demo.text
        data = json.loads(demo.text.split("/*DATA*/")[1])
        assert len(data["files"]) == len(data["results"]) == 6
        for i, row in enumerate(data["results"]):
            assert row["scores"].index(max(row["scores"])) == i
        for path in ["/","/api/repos","/api/files","/api/history","/api/health","/demo/"]:
            assert client.get(path).status_code == 401
        assert client.post("/demo").status_code == 401
        assert client.post("/api/chat", json={}).status_code == 401


@pytest.mark.parametrize("scores", [[],[float("nan")],[1,2]])
def test_bad_model_output_preserves_candidates(monkeypatch,scores):
    from unittest.mock import Mock
    ranker=Mock()
    ranker.predict.return_value=scores
    monkeypatch.setattr(fast_retrieval,"reranker",lambda:ranker)
    hits=[dict(file_path="file",content="data")]
    assert fast_retrieval.rerank_hits("q",hits)==hits

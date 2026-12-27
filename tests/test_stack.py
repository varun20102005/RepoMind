from unittest.mock import patch
import json
import pytest
from backend import api, stack, repositories as r


@pytest.mark.parametrize("question,expected", [
    ("what is the language used in building the frontend", "frontend"),
    ("What programming languages are used?", "languages"),
    ("Which frontend framework is used?", "ui"),
    ("What database is used?", "database"),
    ("Is this a full-stack project?", "full"),
    ("Explain the technology stack.", "stack"),
    ("Does this repository use React?", "named:React"),
    ("What dependencies are required?", "dependencies"),
    ("/stack", "stack"),
    ("How does the database handle failures?", None),
    ("How do I install dependencies?", None),
    ("Where is the database defined?", None),
    ("What does this project do?", None),
    ("Explain how Click processes command line arguments", None),
])
def test_intent(question, expected):
    assert stack.intent(question) == expected


def write(path, docs):
    r.write(path / "files.json", {k: {"content": v} for k,v in docs.items()})


def test_exact_question_skips_generation_and_retrieval(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "BASE", tmp_path)
    write(tmp_path, {"README.md": "React", "index.html": "<h1>Hello</h1>", "about.html": "test"})
    with patch.object(api, "sql"), patch.object(api, "generate") as cloud, \
            patch.object(api, "hybrid_search") as hybrid:
        events = list(api.events("org/site", dict(commit="abc", snapshot="."),
                      "what is the language used in building the frontend", True))
    assert events[1]["route"] == "stack"
    assert events[1]["items"][0]["url"].endswith("/abc/index.html#L1-L1")
    assert "HTML (2 files) [1]" in events[2]["text"]
    assert events[-1]["status"] == "stack"
    cloud.assert_not_called()
    hybrid.assert_not_called()


def test_stack_evidence(tmp_path):
    write(tmp_path, {
        "web/App.tsx": 'import React from "react";',
        "api/server.py": "from fastapi import FastAPI\nimport sqlite3",
        "requirements.txt": "fastapi>=1\n--index-url https://private.example",
        "pyproject.toml": '[project]\ndependencies=["numpy>=1"]',
        "package.json": json.dumps({"dependencies":{"react":"^18"}, "devDependencies":{"vue":"3"}})
    })
    hits = stack.report(tmp_path, "stack")
    answer = hits[0]["summary"]
    for term in ("TypeScript", "React", "FastAPI", "SQLite", "Python", "numpy", "Declared only", "Vue"):
        assert term in answer
    assert "private.example" not in answer
    assert any(h["file_path"] == "api/server.py" and h["start_line"] == 2 for h in hits)
    assert "Both frontend and backend" in stack.report(tmp_path, "full")[0]["summary"]


def test_weak_evidence_is_not_confirmation(tmp_path):
    write(tmp_path, {"README.md":"React MongoDB", "main.py":"# import flask",
                     "tests/mock.py":"import sqlite3", "package.json":"{broken", "app.js":"// import React from 'react'"})
    for topic in ("database", "ui", "backend"):
        assert "Unconfirmed" in stack.report(tmp_path, topic)[0]["summary"]
    assert "could not confirm React" in stack.report(tmp_path, "named:React")[0]["summary"]


def test_manifest_alone_does_not_prove_usage(tmp_path):
    write(tmp_path, {"package.json": '{"dependencies":{"react":"18","express":"4"}}'})
    assert "Runtime use is unconfirmed" in stack.report(tmp_path, "named:React")[0]["summary"]
    assert "does not confirm" in stack.report(tmp_path, "full")[0]["summary"]


def test_cache_by_snapshot(tmp_path):
    for name, source in [("a","a.py"), ("b","index.html")]:
        (tmp_path/name).mkdir()
        write(tmp_path/name, {source:"text"})
    assert "Python" in stack.report(tmp_path/"a", "languages")[0]["summary"]
    assert "Python" not in stack.report(tmp_path/"b", "languages")[0]["summary"]


def test_manifest_filters(tmp_path):
    names = ["package.json", "requirements.txt", "pyproject.toml", "passwords.txt", "settings.toml", "app.vue"]
    rows = b"".join(f"100644 blob {i} 1\t{name}\0".encode() for i,name in enumerate(names))
    blobs = b"".join(f"{i} blob 1\nx\n".encode() for i in [0,1,2,5])
    with patch.object(r, "git", side_effect=[rows,blobs]):
        assert set(r.read_tree(tmp_path, "abc")) == {names[i] for i in [0,1,2,5]}

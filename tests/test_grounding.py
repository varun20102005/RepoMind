import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from backend import api, repositories as r
from backend.grounding import evaluate

HITS = [
    dict(file_path="README.md", start_line=1, end_line=1, content="The project uses SQLite. Timeout is 12 seconds."),
    dict(file_path="app.py", start_line=5, end_line=5, content="import redis"),
]


@pytest.mark.parametrize("answer,expected", [
    ("The project uses SQLite [1].", "match"),
    ("The project uses Redis [1].", "weak"),
    ("Redis [2].", "match"),
    ("Redis [1] [2].", "match"),
    ("Redis [0].", "invalid"),
    ("Redis [2] [3].", "invalid"),
    ("The project uses SQLite.", "uncited"),
    ("The project does not use SQLite [1].", "negation"),
    ("Timeout is 25 seconds [1].", "number"),
    ("Timeout is 12 seconds. [1]", "match"),
    ("[REDACTED] [1]", "unclear"),
    ("[1]", "unclear"),
    ("Redis [1](https://example.org)", "uncited"),
])
def test_review_reasons(answer, expected):
    report = evaluate(answer, HITS)
    assert report["claims"][0]["result"] == expected
    assert report["needs_review"] == (expected != "match")


def test_each_sentence_needs_its_own_evidence():
    report = evaluate("SQLite [1]. Redis is used. Timeout is 15 seconds [1].", HITS)
    assert [c["result"] for c in report["claims"]] == ["match", "uncited", "number"]
    assert report["matched"] == 1


def test_code_cannot_borrow_citations():
    report = evaluate("~~~py\nprint([1])\n~~~\nRedis [2]", HITS)
    assert [c["result"] for c in report["claims"]] == ["code", "match"]
    assert report["needs_review"]


def test_limits():
    report = evaluate("SQLite [1].\n" * 51, HITS)
    assert len(report["claims"]) == 50
    assert report["truncated"] and report["needs_review"]


def test_previous_database_and_streamed_history(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "BASE", tmp_path)
    r.write(tmp_path/"registry.json", {"repos":{"a/b":{"snapshot":".","commit":"abc"}}})
    api.sql("""CREATE TABLE turns (id INTEGER PRIMARY KEY, repo TEXT, revision TEXT,
            question TEXT, answer TEXT, sources TEXT, status TEXT, created TEXT)""")
    api.sql("INSERT INTO turns VALUES(1,'a/b','abc','old','old','[]','local','today')")
    with TestClient(api.app) as client, patch.object(api, "retrieve", return_value=("hybrid",HITS)):
        assert client.get("/api/health").json()["grounding"]
        def ask():
            res = client.post("/api/chat",json={"repo":"a/b","question":"Which database?","gemini":True})
            return json.loads(res.text.splitlines()[-1])
        with patch.object(api,"generate",return_value=iter_stream(["SQLite [1]. ", "Redis [1]."])):
            done = ask()
        assert done["grounding"]["needs_review"]
        assert done["grounding"]["matched"] == 1
        new,old = client.get("/api/history?repo=a/b").json()
        assert old["grounding"] is None
        assert new["grounding"] == done["grounding"]
        assert new["revision"] == "abc"
        stats = client.get("/api/evaluation?repo=a/b").json()
        assert stats["reviews"]["assessed"]==stats["reviews"]["flagged"]==1
        assert stats["architecture"] is None
        with patch.object(api,"generate",return_value=iter_stream([api.NO_ANSWER])):
            assert ask()["grounding"] is None
    with TestClient(api.app) as client:
        assert len(client.get("/api/history?repo=a/b").json()) == 3


def iter_stream(parts):
    yield from parts


def test_reversed_dependency():
    source = [{"content":"Parser imports Lexer"}]
    assert evaluate("Parser imports Lexer [1]", source)["matched"] == 1
    assert evaluate("Lexer imports Parser [1]", source)["claims"][0]["result"] == "order"


def test_citation_on_next_line_does_not_cover_previous_sentence():
    rows = evaluate("SQLite.\n[2] Redis.", HITS)["claims"]
    assert [row["result"] for row in rows] == ["uncited", "match"]

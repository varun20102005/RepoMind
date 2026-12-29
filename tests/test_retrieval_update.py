import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import api, evidence, repositories as r, stack, workspace
from backend.hybrid import Hybrid
from backend.serve import port
from evaluation.chat_audit import inspect_events


@pytest.mark.parametrize("query,start", [
    ("How does Basket.remove work?", 4), ("What does the Basket constructor accept?", 2)])
def test_method_source(query, start):
    docs = {"src/shop.py": {"content": "class Basket:\n    def __init__(self):\n        pass\n    def remove(self):\n        pass"}}
    first = evidence.supplement(query, docs, [])[0]
    assert first["start_line"] == start
    assert first["end_line"] == start + 1
    assert evidence.supplement(query, docs, [first]) == [first]


def test_guide_intent():
    assert stack.intent("Which guide covers built in defaults?") is None
    assert stack.intent("What language is this built in?") == "languages"


def test_html_evidence():
    doc = dict(chunk_id="a", file_path="news.html", content="<p>Renewable energy</p>")
    engine = Hybrid([doc], np.array([[1., 0.]]))
    for query in ("Which page mentions renewable energy?", "Which page mentions satellite energy?"):
        hits = evidence.page_fallback(query, engine, np.array([0., 1.]))
        assert bool(hits) == ("renewable" in query)


def test_companion():
    docs = {"src/start_up.py": {"content": "def configure(): pass"}}
    hits = [{"file_path": "docs/start-up.md"}]
    assert evidence.supplement("Show the Python implementation", docs, hits)[1]["file_path"] == "src/start_up.py"
    assert len(hits) == 1


def test_railway(monkeypatch, tmp_path):
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_ID", "example")
    monkeypatch.delenv("REPOMIND_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("REPOMIND_USERS_FILE", raising=False)
    with pytest.raises(ValueError):
        workspace.accounts()
    monkeypatch.setattr(r, "BASE", tmp_path)
    monkeypatch.setenv("PORT", "9123")
    assert port() == 9123
    monkeypatch.setenv("REPOMIND_ACCESS_TOKEN", "temporary-test-only")
    with TestClient(api.app) as client:
        assert client.get("/readyz").json() == {"ready": True}
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/health", auth=("owner","temporary-test-only")).status_code == 200


def test_audit_detects_invalid_range():
    refs = [{"file":"x.md", "id":1, "start":1, "end":3}]
    events = [dict(type="sources", items=refs, route="hybrid", generating=True),
              dict(type="done", status="retrieval_only")]
    row = inspect_events({"expected":["x.md"]}, events, {"x.md":{"content":"only one line"}})
    assert row["passed"] and row["invalid_ranges"] == [1]
    assert row["matched"] is None

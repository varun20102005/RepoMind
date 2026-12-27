"""API path and optional real Bolt test (isolated CI service)."""
from unittest.mock import MagicMock, patch
import os
import pytest
from backend import api, graph, repositories as r
from backend.export_graph import export, sync_local


@pytest.fixture
def example(tmp_path, monkeypatch):
    r.write(tmp_path/"files.json", {"a.py":{"content":"import b"}, "b.py":{"content":"pass"}})
    monkeypatch.setenv("REPOMIND_NEO4J","1")
    return dict(snapshot=str(tmp_path),commit="abc")


def test_live_graph_generation(example, monkeypatch):
    monkeypatch.setenv("NEO4J_PASSWORD","fixture")
    driver = MagicMock()
    session = driver.__enter__.return_value.session.return_value.__enter__.return_value
    session.run.return_value = [dict(src="a.py",dest="b.py",line=1),dict(src="b.py",dest=None,line=None)]
    with patch("neo4j.GraphDatabase.driver",return_value=driver), patch.object(api,"sql"), \
            patch.object(graph,"build",side_effect=AssertionError), \
            patch.object(api,"generate",return_value=iter_text()) as generate:
        events = list(api.events("o/r", example,"Which files depend on b.py?",True))
        assert events[1]["graph_backend"] == "Neo4j"
        assert events[1]["items"][0]["file"] == "a.py"
        assert session.run.call_args.kwargs == {"repo":"o/r","revision":"abc"}
        assert "b.py" in generate.call_args.args[1][0]["content"]
        assert events[-1]["status"] == "success"


def iter_text():
    yield "a.py imports b.py [1]."


@pytest.mark.parametrize("rows",[[],[dict(src="outside",dest=None,line=None)],
    [dict(src="a.py",dest="b.py",line=99)],TimeoutError()])
def test_fallback(example,rows,monkeypatch):
    monkeypatch.setenv("NEO4J_PASSWORD","fixture")
    with patch("neo4j.GraphDatabase.driver") as driver:
        run = driver.return_value.__enter__.return_value.session.return_value.__enter__.return_value.run
        if isinstance(rows,Exception):
            run.side_effect = rows
        else:
            run.return_value = rows
        route,hits = api.retrieve("o/r",example,"/deps a.py")
        assert route == "graph" and hits[0]["graph_backend"] == "local fallback"
        assert "b.py" in hits[0]["content"]


@pytest.mark.skipif(os.getenv("CI_NEO4J_TEST")!="1",reason="requires disposable Neo4j service")
def test_real_bolt(example):
    from neo4j import GraphDatabase
    with GraphDatabase.driver("bolt://127.0.0.1:7687",auth=("neo4j",os.environ["NEO4J_PASSWORD"])) as d:
        sync_local(export("o/r",example),d)
    for q in ("/deps a.py","/impact b.py"):
        assert api.retrieve("o/r",example,q)[1][0]["graph_backend"] == "Neo4j"
    assert api.retrieve("o/r",dict(example,commit="other"),"/deps a.py")[1][0]["graph_backend"] == "local fallback"

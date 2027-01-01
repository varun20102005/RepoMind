from backend import api, graph, insights, repositories as r
from unittest.mock import patch


def test_review_and_callers(tmp_path):
    source = """from app import models  # register tables
import unused
def one(x):
    y = x + 1
    z = y * 2
    print(z)
    return z
"""
    r.write(tmp_path/"files.json",{"app.py":{"content":source+"one(2)"},
                                  "more.py":{"content":source.replace("one","two")}})
    hits = list(insights.candidates(tmp_path))
    assert any("Body matches" in h["content"] for h in hits)
    assert any("unused" in h["content"] for h in hits)
    assert all("models" not in h["content"] for h in hits)
    route,hits = api.retrieve("o/r",dict(snapshot=str(tmp_path),commit="abc"),"/callers one")
    assert route=="graph" and hits[0]["start_line"]==8


def test_mismatched_graph_with_valid_files(tmp_path,monkeypatch):
    docs = {"a.py":{"content":"import b"}, "b.py":{"content":"pass"}}
    monkeypatch.setenv("NEO4J_PASSWORD","fixture")
    with patch("neo4j.GraphDatabase.driver") as driver:
        session = driver.return_value.__enter__.return_value.session.return_value.__enter__.return_value
        session.run.return_value = [dict(src=name,dest=None,line=None) for name in docs]
        assert graph.read_snapshot("o/r","abc",docs,"a.py") is None


def test_trace_distinguishes_handlers_from_http_client(tmp_path):
    r.write(tmp_path/"files.json",{"client.py":{"content":"requests.get(url)"},
        "app.py":{"content":"from fastapi import FastAPI\napp = FastAPI()\n@app.post('/')\ndef handle(): pass"}})
    assert insights.trace(tmp_path,"request")[0]["start_line"]==3
    assert insights.trace(tmp_path,"backend")[0]["start_line"]==1

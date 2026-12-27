from unittest.mock import patch
from backend import api, repositories as r


def test_six_distinct_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "BASE", tmp_path)
    r.write(tmp_path/"files.json", {"index.html":{"content":"<h1>Welcome</h1>"}})
    questions = ["What database is used?", "Which frameworks are used?", "What dependencies are required?",
                 "Does this repository use React?", "Is this a full-stack project?", "What programming languages are used?"]
    with patch.object(api, "sql"):
        results = [list(api.events("a/b", {"snapshot":".","commit":"abc"}, q, False)) for q in questions]
    assert len({e[2]["text"] for e in results}) == 6
    assert not results[0][1]["items"]
    assert "HTML" not in results[0][2]["text"]
    assert "HTML" in results[-1][2]["text"]


def test_focus_and_dotted_symbol(tmp_path, monkeypatch):
    monkeypatch.setattr(r,"BASE",tmp_path)
    r.write(tmp_path/"files.json", {
        "solution.html":{"content":'<h1>Portfolio</h1><a href="movies.html">Movies</a><img src="a.png">'},
        "birthday-invite.html":{"content":"<h2>Party</h2>"},
        "demo.py":{"content":"class Command:\n    def parse_args(self): pass"}})
    def ask(q):
        return api.retrieve("a/b", {"snapshot":"."}, q)
    assert "Movies" in ask("Which projects are listed in solution.html?")[1][0]["local"]
    assert "a.png" in ask("What images does solution.html use?")[1][0]["local"]
    assert ask("What is the birthday invitation about?")[1][0]["file_path"]=="birthday-invite.html"
    assert ask("Command.parse_args")[0]=="ast"
    assert ask("Explain missing.html")==("file",[])


def test_cloud_evidence_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(r,"BASE",tmp_path)
    r.write(tmp_path/"files.json", {"app.py":{"content":"import sqlite3"}})
    with patch.object(api,"sql"), patch.object(api,"generate",return_value=(s for s in ["SQLite [1]"])) as gen:
        events = list(api.events("a/b",{"snapshot":".","commit":"a"},"What database is used?",True))
        assert events[-1]["status"]=="success"
        assert "SQLite" in gen.call_args.args[1][0]["content"]
    with patch.object(api,"sql"), patch.object(api,"generate",side_effect=TimeoutError()):
        events = list(api.events("a/b",{"snapshot":".","commit":"a"},"What database is used?",True))
        assert events[-1]["status"]=="retrieval_only"
        assert "SQLite" in events[2]["text"]


def test_context_isolation(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(r,"BASE",tmp_path)
    r.write(tmp_path/"files.json", {"a.html":{"content":'<img src="hello.png">'}})
    r.write(tmp_path/"registry.json",{"repos":{k:dict(snapshot=".",commit="abc") for k in ["a/b","a/c"]}})
    with TestClient(api.app) as client:
        def post(repo,q,**kw):
            import json
            response = client.post("/api/chat",json={"repo":repo,"question":q,**kw})
            return list(map(json.loads,response.text.splitlines()))
        first = post("a/b","/file a.html")[-1]["id"]
        second = post("a/b","Which images does it use?",previous_id=first)
        assert second[1]["context_used"] and "hello.png" in second[2]["text"]
        with patch.object(api,"hybrid_search",return_value=[]):
            assert not post("a/c","Which images does it use?",previous_id=first)[1]["context_used"]
        assert client.post("/api/chat",json={"repo":"a/b","question":"hi","revision":"old"}).status_code==409

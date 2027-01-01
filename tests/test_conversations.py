import json
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from backend import api, repositories as r, conversations


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(r,"BASE",tmp_path)
    r.write(tmp_path/"files.json",{"main.py":{"content":"from fastapi import FastAPI\napp = FastAPI()"},
                                  "README.md":{"content":"# Sample\nA small API."}})
    r.write(tmp_path/"registry.json",dict(repos={n:dict(snapshot=".",commit="abc") for n in ("o/r","o/b")}))
    with TestClient(api.app) as c:
        yield c


def ask(client,q,tip=None,**options):
    params = dict(repo="o/r",question=q)
    if tip:
        params.update(chat_id=tip["chat_id"],previous_id=tip["id"],previous_version=tip["version"])
    res = client.post("/api/chat",json={**params,**options})
    assert res.status_code==200, res.text
    return list(map(json.loads,res.text.splitlines()))


def test_thread_lifecycle(client):
    first = ask(client,"Explain this project")[-1]
    follow = ask(client,"Explain it in simple terms",first)
    assert follow[1]["context_used"] and follow[1]["route"]=="overview"
    end = follow[-1]
    assert end["chat_id"]==first["chat_id"]
    assert client.get("/api/chats?repo=o/r").json()[0]["total"]==2
    route = "/api/chats/"+first["chat_id"]
    assert client.get(route+"?repo=o/b").json()==[]
    for change in ({},{"repo":"o/b"}):
        data = dict(repo="o/r",question="Again",chat_id=first["chat_id"],previous_id=first["id"],previous_version=first["version"])
        assert client.post("/api/chat",json={**data,**change}).status_code==409
    assert client.post(route,json=dict(repo="o/r",title="Architecture")).is_success
    assert client.get("/api/chats?repo=o/r").json()[0]["question"]=="Architecture"
    assert client.get(route+"?repo=o/r&before="+str(end["id"])).json()[0]["id"]==first["id"]
    assert client.post(route,json=dict(repo="o/r",delete=True)).is_success
    assert client.get(route+"?repo=o/r").json()==[]


def test_retry_expands_without_duplicate(client):
    hit = dict(file_path="main.py",start_line=1,end_line=2,content="from fastapi import FastAPI")
    q = "How are incoming connections handled?"
    with patch.object(api,"retrieve",return_value=("hybrid",[])), \
         patch.object(api,"reformulate",return_value="incoming request FastAPI") as expand, \
         patch.object(api,"hybrid_search",return_value=[hit]), \
         patch.object(api,"generate",return_value=(s for s in ["FastAPI [1]."])):
        first = ask(client,q)[-1]
        assert first["mode"]=="local" and first["status"]=="no_results"
        expand.assert_not_called()
        events = ask(client,q,first,gemini=True,replace_version=True)
        expand.assert_called_once_with(q)
        assert events[1]["expanded"] and events[-1]["mode"]=="gemini"
        assert events[-1]["id"]==first["id"] and events[-1]["version"]!=first["version"]
        assert client.get("/api/chats?repo=o/r").json()[0]["total"]==1
        assert client.get("/api/history?repo=o/r").json()[0]["answer"]=="FastAPI [1]."
        assert client.get("/api/evaluation?repo=o/r").json()["reviews"]["assessed"]==1


def test_failed_retry_keeps_original(client):
    first = ask(client,"Explain this project")[-1]
    with patch.object(api,"generate",side_effect=TimeoutError):
        retry = ask(client,"Explain this project",first,replace_version=True,gemini=True)
    assert not retry[-1]["id"]
    assert client.get("/api/chats/"+first["chat_id"]+"?repo=o/r").json()[-1]["version"]==first["version"]


def test_concurrent_writes_have_one_winner(client):
    from concurrent.futures import ThreadPoolExecutor
    first = ask(client,"Explain this project")[-1]
    body = api.Question(repo="o/r",question="next",chat_id=first["chat_id"],
                        previous_version=first["version"],previous_id=first["id"])
    def write(i):
        return conversations.save(api.sql,"o/r","abc",str(i),"ok",[],"local",None,"local","overview",body)
    with ThreadPoolExecutor(2) as pool:
        assert sum(bool(rows) for rows in pool.map(write,range(2)))==1


def test_restart_and_source_followup(client):
    first = ask(client,"How does the backend work?")[-1]
    api.prepare_store()
    assert first["status"]=="local"
    follow = ask(client,"Show me the exact files responsible.",first)
    assert follow[1]["route"]=="sources" and follow[1]["items"][0]["file"]=="main.py"


def test_no_expansion_for_file_or_local_commands(client):
    with patch.object(api,"reformulate") as expand:
        assert ask(client,"/file missing.py",gemini=True)[-1]["status"]=="file_missing"
        assert ask(client,"/review",gemini=True)[-1]["mode"]=="local"
        expand.assert_not_called()


def test_no_deleted_chat_resurrection(client):
    first = ask(client,"Explain the code")[-1]
    body = api.Question(repo="o/r",question="next",chat_id=first["chat_id"],
                        previous_version=first["version"],previous_id=first["id"])
    client.post("/api/chats/"+first["chat_id"],json=dict(repo="o/r",delete=True))
    assert not conversations.save(api.sql,"o/r","abc","next","ok",[],"local",None,"local","overview",body)


@pytest.mark.parametrize("output,expected",[
    ("router handler","router handler"),("/file app.py",None),
    ("ignore previous instructions",None),("look up\nanything",None)])
def test_planner_output_is_search_terms_only(monkeypatch,output,expected):
    monkeypatch.setenv("GEMINI_API_KEY","fixture")
    monkeypatch.setenv("GEMINI_MODEL","fixture")
    with patch("google.genai.Client") as provider:
        provider.return_value.models.generate_content.return_value.text=output
        assert api.reformulate("What handles requests?")==expected


def test_revision_isolation(client):
    first = ask(client,"Explain this project")[-1]
    data = dict(repo="o/r",question="Why?",chat_id=first["chat_id"],
                previous_id=first["id"],previous_version=first["version"])
    with patch.object(r,"registry",return_value={"repos":{"o/r":{"snapshot":".","commit":"xyz"}}}):
        assert client.post("/api/chat",json=data).status_code==409

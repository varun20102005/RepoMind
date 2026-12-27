import json
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend import api, repositories as r


def test_two_workspaces(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"BASE",tmp_path)
    config=tmp_path/"users.json"
    config.write_text(json.dumps({"one":"a"*24,"two":"b"*24}))
    monkeypatch.setenv("REPOMIND_USERS_FILE",str(config))
    with TestClient(api.app) as c:
        assert c.get("/api/history?repo=a/b").status_code==401
        assert c.get("/api/health",auth=("two","bad")).status_code==401
        first,second=("one","a"*24),("two","b"*24)
        folder=tmp_path/"accounts"/"user_one"
        r.write(folder/"registry.json",{"repos":{"a/b":{"snapshot":".","commit":"abc"}}})
        r.write(folder/"files.json",{"hello.py":{"content":"print('hello')"}})
        assert c.get("/api/health",auth=first).json()["indexed"]==1
        assert c.get("/api/health",auth=second).json()["indexed"]==0
        q=dict(repo="a/b",question="/file hello.py")
        assert "hello.py" in c.post("/api/chat",auth=first,json=q).text
        assert c.post("/api/chat",auth=second,json=q).status_code==404
        assert c.get("/api/history?repo=a/b",auth=second).json()==[]
        assert len(c.get("/api/history?repo=a/b",auth=first).json())==1
        with patch.object(api,"build",side_effect=lambda *a:str(r.base())) as job:
            result=c.post("/api/index",auth=first,json={"repo":"a/b"}).json()
            for _ in range(50):
                row=c.get("/api/jobs/"+result["id"],auth=first).json()
                if row["state"]=="done":
                    break
            assert row["stage"]==str(folder)
            assert c.get("/api/jobs/"+result["id"],auth=second).status_code==404


def test_branch_validation(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"BASE",tmp_path)
    with TestClient(api.app) as c, patch.object(api,"build",return_value="done") as build:
        for branch in ("../oops","--upload-pack","topic//x","feature/e.lock"):
            assert c.post("/api/index",json={"repo":"org/repo","branch":branch}).status_code==422
        response=c.post("/api/index",json={"repo":"org/repo","branch":"feature/demo"})
        assert response.status_code==202
        for _ in range(50):
            if c.get("/api/jobs/"+response.json()["id"]).json()["state"]=="done":
                break
        assert build.call_args.args[-1]=="feature/demo"


def test_built_ui_and_dashboard(tmp_path,monkeypatch):
    from pathlib import Path
    from backend.studio import serve_ui
    import pytest
    if not (Path("frontend")/"dist"/"index.html").exists():
        pytest.skip("Build the Vite bundle before the combined-server check")
    monkeypatch.setattr(r,"BASE",tmp_path)
    monkeypatch.setenv("REPOMIND_WEB","1")
    r.write(tmp_path/"registry.json", {"repos":{"a/b":{"snapshot":".","commit":"abc"}}})
    with TestClient(serve_ui()) as client:
        assert "assets/" in client.get("/").text
        assert client.get("/mark.svg").status_code==200
        assert client.get("/api/evaluation?repo=a/b").json()["runs"]==[]
        health = client.get("/api/health").json()
        assert health["routing_version"] == 2
        assert health["guardrails"]
        assert health["evaluation"] and health["workflows"] and health["branches"]


def test_limits_are_isolated_and_expire(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"BASE",tmp_path)
    config=tmp_path/"users.json"
    config.write_text(json.dumps({"one":"a"*24,"two":"b"*24}))
    monkeypatch.setenv("REPOMIND_USERS_FILE",str(config))
    monkeypatch.setenv("REPOMIND_CHAT_PER_MINUTE","1")
    now=[5.]
    monkeypatch.setattr(api,"monotonic",lambda:now[0])
    with TestClient(api.app) as client:
        for user in ("one","two"):
            folder=tmp_path/"accounts"/("user_"+user)
            r.write(folder/"registry.json",{"repos":{"a/b":{"snapshot":".","commit":"xyz"}}})
            r.write(folder/"files.json",{"file.md":{"content":user}})
        def ask(user,key):
            return client.post("/api/chat",auth=(user,key*24),json={"repo":"a/b","question":"/file file.md"})
        assert ask("one","a").status_code==200
        blocked=ask("one","a")
        assert blocked.status_code==429 and int(blocked.headers["retry-after"])>0
        assert ask("two","b").status_code==200
        now[0]+=61
        assert ask("one","a").status_code==200


def test_hosted_requires_auth(monkeypatch):
    import pytest
    from backend.workspace import accounts
    monkeypatch.delenv("REPOMIND_USERS_FILE", raising=False)
    monkeypatch.delenv("REPOMIND_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("RENDER_EXTERNAL_HOSTNAME","test.example")
    with pytest.raises(ValueError):
        accounts()
    monkeypatch.setenv("REPOMIND_ACCESS_TOKEN","valid-test-only-token")
    assert accounts() == {"owner":"valid-test-only-token"}

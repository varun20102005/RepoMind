from unittest.mock import patch
from backend import api, deployment_check, repositories as r, workspace


def test_owner_only_once(tmp_path,monkeypatch,caplog):
    monkeypatch.setattr(r,"BASE",tmp_path)
    monkeypatch.delenv("REPOMIND_CHAT_DATABASE_URL",raising=False)
    token = workspace.current.set("owner")
    try:
        api.prepare_store()
        r.write(r.base()/"registry.json",dict(repos={"o/r":{"commit":"abc","snapshot":".","files":3}}))
        r.write(r.base()/"files.json",{"README.md":{"content":"A demo project that handles small inventory reports."},
                                      "app.py":{"content":"import lib"},"lib.py":{"content":"pass"}})
    finally:
        workspace.current.reset(token)
    caplog.set_level("INFO",logger="uvicorn.error")
    with patch.object(api,"build") as build,patch.object(deployment_check,"sync_index",return_value=""), \
         patch.object(api,"generate",return_value=(v for v in ["Inventory reports [1]."])) as gen:
        deployment_check.run("o/r")
        deployment_check.run("o/r")
        assert build.call_count==gen.call_count==1
    assert "readback passed turns=2" in caplog.text
    assert "mode=gemini status=success context=True" in caplog.text
    assert workspace.current.get() is None

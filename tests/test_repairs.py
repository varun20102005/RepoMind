from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from backend import api, repositories as r, repairs, workflows


@pytest.mark.parametrize("source",[
    "v = '''some  \ntext'''\n",
    "x = (\n",
    "x = 1\n",
    "x = 1\r\ny = 2\n",
    'password = "demo-secret"  \n',
])
def test_no_edit(source):
    assert repairs.corrected(source) is None


def test_preserve_crlf():
    assert repairs.corrected("x = 1  \r\ny = 2")=="x = 1\r\ny = 2\r\n"


def test_preview_select_and_download(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"BASE",tmp_path)
    docs={name:{"content":"x = 1  \n"} for name in ("a.py","lib/b.py","../escape.py","lib/CON.py","lib/.git/x.py")}
    docs["config.py"]={"content":'password = "fixture-secret"  \n'}
    r.write(tmp_path/"files.json",docs)
    r.write(tmp_path/"registry.json",dict(repos={"o/r":dict(snapshot=".",commit="abc")}))
    with TestClient(api.app) as client:
        def send(**args):
            return client.post("/api/repairs",json={"repo":"o/r","revision":"abc",**args})
        items=send().json()["items"]
        assert [x["file"] for x in items]==["a.py","lib/b.py"]
        assert all("clean" not in x and "@@" in x["preview"] for x in items)
        token = items[1]["token"]
        assert send(revision="old",approved=[token]).status_code==409
        assert send(approved=["invented"]).status_code==409
        assert send(approved=[token,token]).status_code==409
        res=send(approved=[token])
        assert res.headers["content-type"]=="application/zip"
        with ZipFile(BytesIO(res.content)) as z:
            assert z.namelist()==["lib/b.py"]
            assert z.read("lib/b.py")==b"x = 1\n"
        assert r.read(tmp_path/"files.json")==docs
        report=workflows.run(tmp_path,"review")
        assert "Defensive check" in str(report)
        assert "fixture-secret" not in str(report)

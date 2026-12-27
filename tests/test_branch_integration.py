"""Exercise branch refresh against an isolated local Git remote with real embeddings."""
from backend import api, repositories as r
from contextlib import closing
from qdrant_client import QdrantClient
import pytest


@pytest.fixture
def short_workspace():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=Path.cwd(),prefix=".rm-") as folder:
        yield Path(folder)


def test_real_branch_snapshot(short_workspace,monkeypatch):
    tmp_path=short_workspace
    source=tmp_path/"remote"
    source.mkdir()
    monkeypatch.setattr(r,"BASE",tmp_path/"workspace")
    r.BASE.mkdir()
    git=r.git
    git(source,"init","-b","main")

    def commit(message):
        git(source,"add","README.md","module.py")
        git(source,"-c","user.name=Fixture","-c","user.email=fixture@example.invalid",
            "-c","commit.gpgSign=false","commit","-m",message)
        return git(source,"rev-parse","HEAD").decode().strip()

    (source/"README.md").write_text("This is a small example project with a Python module.")
    (source/"module.py").write_text("class FirstVersion:\n    pass\n")
    first=commit("initial")
    git(source,"checkout","-b","feature/demo")
    (source/"module.py").write_text("class SecondVersion:\n    pass\n")
    second=commit("next")
    bundle=tmp_path/"fixture.bundle"
    git(source,"bundle","create",str(bundle),"--branches")
    name="example/local"
    def local(path,*args,**kw):
        if args[0]=="fetch":
            assert args[-2]=="https://github.com/example/local.git"
            args=("fetch","--no-tags",str(bundle),args[-1])
        return git(path,*args,**kw)
    monkeypatch.setattr(r,"git",local)
    api.build(name,False,print,"main")
    old=r.registry()["repos"][name]
    assert old["commit"]==first
    api.build(name,False,print,"feature/demo")
    new=r.registry()["repos"][name]
    assert new["commit"]==second and new["embedded"]==new["reused"]==1
    assert api.retrieve(name,new,"/def SecondVersion")[1]
    assert not api.retrieve(name,new,"/def FirstVersion")[1]
    assert api.retrieve(name,old,"/def FirstVersion")[1]
    with closing(QdrantClient(path=str(r.folder(new)/"db"))) as db:
        assert db.count(r.key(name),exact=True).count==2
    assert "Already indexed" in api.build(name,False,print,"feature/demo")
    with pytest.raises(RuntimeError):
        api.build(name,False,print,"missing")
    assert r.registry()["repos"][name]==new

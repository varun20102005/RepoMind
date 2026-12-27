from backend import graph, repositories as r, api


def test_multihop_and_cycles(tmp_path):
    r.write(tmp_path/"files.json",{f:{"content":c} for f,c in {
        "src/pkg/main.py":"from . import models",
        "src/pkg/models.py":"import pkg.db",
        "src/pkg/db.py":"import pkg.main",
        "web/app.jsx":"import C from './component'",
        "web/component.tsx":"export default 0",
        "index.html":'<a href="web/app.jsx">Open</a>'}.items()})
    edges = list(graph.traversal(tmp_path,"src/pkg/main.py"))
    assert edges[-1] == ("src/pkg/models.py","src/pkg/db.py",1,2)
    assert len(edges)==2
    route,hits=api.retrieve("a/b",dict(snapshot=str(tmp_path)),"/impact web/component.tsx")
    assert route=="graph" and hits[-1]["file_path"]=="index.html"
    assert graph.lookup(tmp_path,"/deps unknown.js")==("file",[])
    assert graph.lookup(tmp_path,"What are the dependencies?") is None


def test_graph_export_uses_parameters(tmp_path):
    from backend.export_graph import export
    r.write(tmp_path/"files.json",{"a.py":{"content":"import b"}, "b.py":{"content":"pass"}})
    items = export("o/r",{"commit":"abc","snapshot":str(tmp_path)})["statements"]
    assert items[1]["parameters"]["edges"] == [dict(src="a.py",dest="b.py",line=1)]
    assert "a.py" not in items[1]["statement"]


def test_review_and_docs(tmp_path):
    from unittest.mock import patch
    r.write(tmp_path/"files.json",{"index.html":{"content":'<a href="./public/a.html">A</a>'},
                                  "a.html":{"content":"A"},"a.py":{"content":"def f(x=[]): pass"}})
    with patch.object(api,"sql"),patch.object(api,"generate") as cloud:
        def result(q):
            return list(api.events("o/r",dict(snapshot=str(tmp_path),commit="abc"),q,True))[2]["text"]
        review = result("/review")
        assert "root" in review and "mutable" in review
        assert "Repository guide" in result("/docs")
        cloud.assert_not_called()


def test_sync_transaction():
    from unittest.mock import MagicMock
    from backend.export_graph import sync_local
    driver = MagicMock()
    tx = MagicMock()
    driver.session.return_value.__enter__.return_value.execute_write.side_effect = lambda write: write(tx)
    sync_local({"statements":[{"statement":"A","parameters":{"repo":"o/r"}},
                               {"statement":"B","parameters":{"repo":"o/r"}}]},driver)
    assert [c.args[0] for c in tx.run.call_args_list] == ["A","B"]
    assert tx.run.return_value.consume.call_count == 2


def test_workflow_fallback(tmp_path, monkeypatch):
    from backend import workflows
    from unittest.mock import patch
    r.write(tmp_path/"files.json", {"demo.py":{"content":"pass"}})
    monkeypatch.setenv("REPOMIND_LANGGRAPH","1")
    with patch.object(workflows,"compiled",side_effect=ImportError()):
        assert "Repository guide" in workflows.run(tmp_path,"docs")[0]["summary"]

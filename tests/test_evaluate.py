from backend.evaluate import score


def test_file_scores_count_duplicate_chunks_once():
    assert score(["a","b"],["x","x","a","b"],2)==dict(precision=.5,recall=.5,rr=.5)
    assert score([],[],5)==dict(abstained=True)
    assert score([],["a"],5)==dict(abstained=False)
    assert score(["f"],[],5)==dict(precision=0,recall=0,rr=0)

def test_rerank_preserves_cosine(monkeypatch):
    from backend import fast_retrieval as fast
    from unittest.mock import MagicMock
    model = MagicMock()
    model.predict.return_value = [0.2,0.9]
    monkeypatch.setattr(fast, "reranker", lambda: model)
    hits = [dict(file_path=f,score=.71,content=f) for f in ("a","b")]
    result = fast.rerank_hits("q", hits)
    assert result[0]["file_path"] == "b" and result[0]["score"] == .71
    assert fast.query_variants("How do I use CliRunner?")==["CliRunner"]


def test_dashboard_matches_exact_revision(monkeypatch):
    from backend import api
    from backend.evaluate import CASES
    sample=api.r.read(CASES.with_name("multi.json"))["cases"][0]
    repo=sample["repo"]
    entry={"commit":sample["revision"]}
    monkeypatch.setattr(api.r,"registry",lambda:{"repos":{repo:entry}})
    monkeypatch.setattr(api,"sql",lambda *args:[])
    assert len(api.evaluation(repo)["runs"])==4
    assert api.evaluation(repo)["architecture"]["revision"] == entry["commit"]
    entry["commit"]="different"
    assert not api.evaluation(repo)["runs"]
    assert api.evaluation(repo)["architecture"] is None

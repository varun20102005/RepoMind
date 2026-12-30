"""Exercise the same streaming chat route as the UI on pinned snapshots."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from backend import api, grounding, repositories as r
from backend.evaluate import score
from evaluation.pinned import INDEX

ROOT = Path(__file__).resolve().parent


def inspect_events(case, events, docs):
    sources = next(event for event in events if event["type"] == "sources")
    done = events[-1]
    if done["type"] != "done":
        raise ValueError("Stream did not finish")
    refs = sources["items"]
    bad = [item["id"] for item in refs if item["file"] not in docs or not
           1 <= item["start"] <= item["end"] <= docs[item["file"]]["content"].count("\n")+1]
    metrics = score(case["expected"], [item["file"] for item in refs], 5)
    report = done.get("grounding") or {}
    answer = "".join(event["text"] for event in events if event["type"] == "text")
    ids = set(grounding.citation_ids(answer))
    cited = {ref["file"] for ref in refs if ref["id"] in ids and ref["id"] not in bad}
    expected_cited = done["status"] == "success" and bool(cited.intersection(case["expected"]))
    return dict(status=done["status"], route=sources["route"], attempted=sources["generating"],
                passed=bool(metrics.get("abstained", metrics.get("recall"))),
                refs=len(refs), invalid_ranges=bad, matched=report.get("matched"),
                cited_expected=expected_cited if sources["generating"] else None,
                claims=len(report.get("claims", [])), review=report.get("needs_review"))


def run(offline, fresh=False, cross=False):
    entries = r.registry()["repos"]
    if cross:
        suite = "cross115"
        spec = r.read(ROOT / "cross115.json")
        revisions, cases, count = spec["revisions"], spec["cases"], 115
    else:
        suite = "fresh20" if fresh else "questions100"
        revisions = r.read(ROOT / "revisions.json")
        cases, count = r.read(ROOT / (suite + ".json")), 20 if fresh else 100
    if len(cases) != count or any(entries.get(n, {}).get("commit") != s for n, s in revisions.items()):
        raise SystemExit("Index the pinned snapshots for this suite first")
    # Redirect all SQLite writes to temporary storage. Absolute snapshot paths
    # still point to the original immutable indexes.
    original = r.BASE
    original_key = os.environ.get("GEMINI_API_KEY")
    indexed = {n: dict(entries[n], snapshot=str(r.folder(entries[n]))) for n in revisions}
    docs = {n: r.read(r.folder(e) / "files.json") for n, e in indexed.items()}
    rows = []
    with TemporaryDirectory() as temp:
        try:
            r.BASE = Path(temp)
            r.write(r.base() / "registry.json", dict(repos=indexed))
            with TestClient(api.app) as client:
                if api.app.state.accounts or api.app.state.limits["CHAT"]:
                    raise SystemExit("Use an isolated local evaluation process without accounts or chat limits")
                if offline:
                    os.environ["GEMINI_API_KEY"] = ""
                elif not all(os.getenv(k, "").strip() for k in ("GEMINI_API_KEY", "GEMINI_MODEL")):
                    raise SystemExit("Missing GEMINI_API_KEY or GEMINI_MODEL")
                for i, case in enumerate(cases, 1):
                    name = case["repo"]
                    response = client.post("/api/chat", json=dict(repo=name, question=case["question"],
                                           revision=revisions[name], gemini=not (cross and offline)))
                    response.raise_for_status()
                    events = [json.loads(line) for line in response.iter_lines() if line]
                    row = dict(id=i, **inspect_events(case, events, docs[name]))
                    if cross:
                        row.update(group=case["group"], sources=events[1]["items"])
                        if row["attempted"]:
                            row["answer"] = "".join(e["text"] for e in events if e["type"] == "text")
                    rows.append(row)
        finally:
            r.BASE = original
            if offline:
                if original_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = original_key
    return dict(offline=offline, suite=suite,
                cited_expected=sum(row["cited_expected"] is True for row in rows),
                statuses=dict(Counter(row["status"] for row in rows)),
                passed=sum(row["passed"] for row in rows), refs=sum(row["refs"] for row in rows),
                bad_ranges=sum(len(row["invalid_ranges"]) for row in rows),
                attempted=sum(row["attempted"] for row in rows), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Allow paid Gemini API calls")
    parser.add_argument("--out", type=Path, required=True)
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--cross", action="store_true", help="Use 115 questions on five public libraries, Local by default")
    suites.add_argument("--fresh", action="store_true", help="Use the 20 validation questions")
    args = parser.parse_args()
    r.BASE = INDEX
    result = run(not args.live, fresh=args.fresh, cross=args.cross)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf8")
    print({k:v for k,v in result.items() if k != "cases"})
    if args.live and ("success" not in result["statuses"] or any(
            row["attempted"] and row["status"] not in ("success", "insufficient_evidence")
            for row in result["cases"])):
        raise SystemExit("Incomplete generation or invalid citations. Review the report.")

"""Offline, file-level retrieval evaluation. Does not generate answers or write history."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from backend import api, repositories as r

CASES = Path(__file__).parents[1] / "evaluation/cases.json"


def score(expected, returned, k):
    relevant = set(expected)
    top = list(dict.fromkeys(returned))[:k]
    if not relevant:
        return {"abstained": not top}
    found = len(relevant.intersection(top))
    return {"precision": found/k, "recall": found/len(relevant),
            "rr": next((1/i for i,x in enumerate(top,1) if x in relevant), 0.)}


def evaluate(cases, k=5):
    if k < 1:
        raise ValueError("k must be positive")
    repos = r.registry()["repos"]
    results, missing = [], []
    for case in cases:
        name, q = case["repo"], case["question"]
        if name not in repos:
            missing.append(name)
            continue
        entry = repos[name]
        t = perf_counter()
        route, hits = api.retrieve(name, entry, q)
        ms = round(1000*(perf_counter()-t),2)
        paths = [h["file_path"] for h in hits if "file_path" in h]
        results.append(dict(**case, revision=entry["commit"], route=route, ms=ms,
                            returned=paths, **score(case["expected"], paths, k)))
    if not results:
        raise ValueError("Index a labeled repository first.")
    def average(field):
        values = [x[field] for x in results if field in x]
        return round(mean(values),4) if values else None
    return dict(k=k, evaluated=len(results), skipped=len(missing), missing=sorted(set(missing)),
                precision_at_k=average("precision"), recall_at_k=average("recall"),
                mrr_at_k=average("rr"), negative_accuracy=average("abstained"),
                median_ms=median(x["ms"] for x in results), cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases",type=Path,default=CASES)
    parser.add_argument("--out",type=Path)
    parser.add_argument("-k",type=int,default=5)
    args = parser.parse_args()
    result = evaluate(r.read(args.cases),args.k)
    if args.out:
        args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print({k:v for k,v in result.items() if k != "cases"})

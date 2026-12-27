"""Non-generating snapshot checks. No history writes or remote indexing."""
from pathlib import Path
from time import perf_counter
from statistics import median
import json
from backend import api, repositories as r
from backend.evaluate import evaluate

ROOT = Path(__file__).parent


def benchmark():
    entries = r.registry()["repos"]
    observations = {}
    for name in dict.fromkeys(case["repo"] for case in r.read(ROOT/"holdout.json")):
        if name not in entries:
            continue
        times = []
        for _ in range(6):
            start = perf_counter()
            route, hits = api.retrieve(name, entries[name], "Explain the complete architecture of this project")
            times.append(round((perf_counter()-start)*1000, 3))
            if route != "overview" or not hits:
                raise RuntimeError("Architecture retrieval failed for " + name)
        observations[name] = dict(revision=entries[name]["commit"], first_ms=times[0],
            warm_median_ms=median(times[1:]), hits=len(hits))
    return dict(architecture=observations, retrieval=evaluate(r.read(ROOT/"holdout.json")))


if __name__ == "__main__":
    report = benchmark()
    print(json.dumps(report,indent=2))

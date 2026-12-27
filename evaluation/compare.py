"""Compare local rankers on identical questions and immutable snapshots."""
import os
from pathlib import Path
from unittest.mock import patch
from backend import evaluate as ev, repositories as r

if __name__ == "__main__":
    cases = r.read(ev.CASES)
    for label, multi, rank in [("hybrid","0","0"), ("multi","1","0"), ("reranked","1","1")]:
        with patch.dict(os.environ,REPOMIND_RERANK=rank,REPOMIND_MULTI=multi):
            result = ev.evaluate(cases)
            r.write(Path(__file__).with_name(label+".json"),result)
            print(label,{k:v for k,v in result.items() if k!="cases"})

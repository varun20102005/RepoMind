"""Read-only planning, evidence collection and reporting for docs and review."""
import ast
from functools import lru_cache
import os
import posixpath
import re
from typing import TypedDict
from pathlib import Path
from urllib.parse import unquote

from backend import focus, graph, stack, guardrails
from backend.fast_retrieval import overview


class State(TypedDict, total=False):
    path: Path
    kind: str
    files: list
    hits: list


def plan(state):
    return {"files": sorted(focus.docs(state["path"]))}


def issues(file, source, files):
    if file.lower().endswith(".html"):
        for n,line in enumerate(source.splitlines(),1):
            for m in re.finditer(r"""\bhref\s*=\s*["']([^'"]+\.html)(?:[?#][^'"]*)?["']""",line,re.I):
                target = unquote(m[1])
                if ":" in target or target.startswith("/"):
                    continue
                resolved = posixpath.normpath(posixpath.join(posixpath.dirname(file),target))
                if resolved not in files:
                    alternative = posixpath.basename(resolved)
                    hint = f" Compare with {alternative} at the repository root." if alternative in files else ""
                    yield n, f"Link target {target} was not found in the index.{hint}"
    elif file.endswith(".py"):
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            yield exc.lineno or 1, "Python syntax could not be parsed on this interpreter."
            return
        except (ValueError,RecursionError):
            return
        for node in ast.walk(tree):
            if isinstance(node,ast.ExceptHandler) and len(node.body)==1 and isinstance(node.body[0],ast.Pass):
                yield node.lineno, "An exception is silently ignored. Check whether it should be logged or handled."
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                if any(isinstance(x,(ast.List,ast.Set,ast.Dict)) for x in node.args.defaults + node.args.kw_defaults):
                    yield node.lineno, "A mutable default can be shared across calls. Consider initializing it inside the function."


def collect(state):
    path = state["path"]
    docs = focus.docs(path)
    hits = []
    if state["kind"]=="review":
        from backend import insights
        from itertools import islice
        for f in state["files"]:
            if guardrails.redact(docs[f]["content"]) != docs[f]["content"]:
                hits.append(insights.hit(f,1,"Defensive check · Possible sensitive configuration in this file. "
                    "Values withheld. Verify privately, use environment variables and rotate any real exposed keys. "
                    "The file link points to the start, not the match."))
                if len(hits)>=20:
                    return {"hits":hits}
        for f in state["files"]:
            for line,detail in issues(f,docs[f]["content"],docs):
                hits.append(dict(file_path=f,start_line=line,end_line=line,content="Medium · " + detail))
                if len(hits)>=20:
                    return {"hits":hits}
        hits.extend(islice(insights.candidates(path),20-len(hits)))
        if len(hits)<20 and not any(insights.is_test(f) for f in docs):
            code = next((f for f in docs if f.endswith((".py",".js",".ts",".go",".java")) and docs[f]["content"].strip()),None)
            if code:
                hits.append(insights.hit(code,1,"Coverage unknown · No conventional test paths found in this index. Check for external tests and add a regression case for the main behavior."))
    else:
        hits = overview(path)
        out,_ = graph.build(path)
        for hit in hits:
            edges = sorted(out.get(hit["file_path"],{}))
            if edges:
                hit["content"] += "\n  References " + ", ".join(edges[:6])
    return {"hits":hits}


def summarize(state):
    hits = state["hits"]
    if state["kind"]=="review":
        if not hits:
            hits = [dict(inventory_only=True,summary="No findings in the supported checks for relative HTML page links, Python syntax, mutable defaults, sensitive configuration, ignored exceptions, repeated Python bodies, unused import candidates and test paths. This is a limited static review.")]
        else:
            hits[0]["summary"] = "Static review · up to 20 findings. Check unindexed paths against the deployed site."
    elif hits:
        _,counts,_ = stack.inventory(state["path"])
        hits[0]["summary"] = "# Repository guide\n\n" + hits[0]["summary"] + "\n\n## Source inventory\n\n" + ", ".join(
            f"{n} {k}" for k,n in counts.items()) + "\n\n## Selected files and references"
    return {"hits":hits}


@lru_cache(maxsize=1)
def compiled():
    from langgraph.graph import StateGraph, START, END
    pipeline = StateGraph(State)
    for fn in (plan, collect, summarize):
        pipeline.add_node(fn.__name__, fn)
    for a,b in ((START,"plan"),("plan","collect"),("collect","summarize"),("summarize",END)):
        pipeline.add_edge(a,b)
    return pipeline.compile()


def run(path,kind):
    state = State(path=path,kind=kind)
    if os.getenv("REPOMIND_LANGGRAPH")=="1":
        try:
            return compiled().invoke(state)["hits"]
        except ImportError:
            import logging
            logging.getLogger("uvicorn.error").warning("LangGraph unavailable. Running local workflow.")
    for step in (plan,collect,summarize):
        state.update(step(state))
    return state["hits"]


def review_question(question):
    return bool(re.fullmatch(
        r"(?:is (?:this|the) (?:project|repo|repository|app) over[ -]?engineered|"
        r"(?:which|what) code is (?:unnecessary|duplicated|unused)|"
        r"what improvements (?:would you suggest|can i make)|review (?:this|my|the) (?:code|project|repo))",
        question.strip(" ?.!"),re.I))

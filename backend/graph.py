"""Bounded local import and link graph, built only from indexed text."""
import ast
import logging
import os
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import PurePosixPath
import posixpath
import re

from backend.focus import docs, references
from backend.fast_retrieval import file_hits


def dependencies(file, source, modules):
    if file.endswith(".py"):
        try:
            tree = ast.parse(source)
        except (ValueError, SyntaxError, RecursionError):
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    yield modules.get(alias.name), node.lineno
            elif isinstance(node, ast.ImportFrom):
                parts = file.split("/")[:-node.level] if node.level else []
                base = ".".join(parts + ([node.module] if node.module else []))
                for name in node.names:
                    yield modules.get((base+"."+name.name).strip("."), modules.get(base)), node.lineno
    elif file.endswith((".js",".jsx",".ts",".tsx",".html",".vue",".svelte",".css")):
        for n,line in enumerate(source.splitlines(),1):
            if line.lstrip().startswith(("//","<!--","/*","*")):
                continue
            for match in re.finditer(r"""(?:\bfrom\s+|\bimport\s+|\b(?:import|require)\s*\(\s*|\b(?:href|src)\s*=\s*)["']([^'"]+)""",line):
                raw = re.split("[?#]",match[1])[0]
                if raw and not raw.startswith("//") and ":" not in raw:
                    yield posixpath.normpath(posixpath.join(posixpath.dirname(file),raw)).lstrip("/"),n


@lru_cache(maxsize=3)
def build(path):
    return adjacency_for(docs(path))


def adjacency_for(files):
    modules = {}
    for f in files:
        if f.endswith(".py"):
            module = f[:-3].replace("/",".").removesuffix(".__init__")
            modules[module] = f
            modules.setdefault(module.removeprefix("src."),f)
    out, incoming = defaultdict(dict), defaultdict(dict)
    for f,doc in files.items():
        for target,line in dependencies(f,doc["content"],modules):
            if not target:
                continue
            dest = next((target+s for s in ("",".ts",".tsx",".js",".jsx","/index.ts","/index.js","/index.tsx","/index.jsx")
                         if target+s in files),None)
            if dest and dest != f:
                out[f].setdefault(dest,line)
                incoming[dest].setdefault(f,line)
    return dict(out),dict(incoming)


def traversal(path, root, reverse=False, depth=2, limit=20, adjacency=None):
    edges = build(path)[int(reverse)] if adjacency is None else adjacency
    queue = deque([(root,0)])
    seen = {root}
    while queue and len(seen) <= limit:
        file, hops = queue.popleft()
        if hops >= depth:
            continue
        for other,line in sorted(edges.get(file,{}).items()):
            if other in seen:
                continue
            seen.add(other)
            src,dest = (other,file) if reverse else (file,other)
            yield src,dest,line,hops+1
            if len(seen)>limit:
                return
            queue.append((other,hops+1))


def read_snapshot(repo, revision, files, root):
    """Read a bounded, single-revision snapshot. Null targets retain isolated files."""
    from neo4j import GraphDatabase, Query, READ_ACCESS
    query = Query("""
        MATCH (a:RepoFile {repo:$repo, revision:$revision})
        OPTIONAL MATCH (a)-[r:REFERENCES]->(b:RepoFile {repo:$repo, revision:$revision})
        RETURN a.path AS src, b.path AS dest, r.line AS line LIMIT 5001
    """, timeout=2)
    auth = (os.getenv("NEO4J_USER","neo4j"), os.environ["NEO4J_PASSWORD"])
    uri = os.getenv("NEO4J_URI") or "bolt://127.0.0.1:7687"
    out, incoming = defaultdict(dict), defaultdict(dict)
    seen = set()
    with GraphDatabase.driver(uri, auth=auth, connection_timeout=2, connection_acquisition_timeout=3,
                              max_transaction_retry_time=0) as driver:
        with driver.session(database=os.getenv("NEO4J_DATABASE") or "neo4j", default_access_mode=READ_ACCESS) as session:
            rows = session.run(query, repo=repo, revision=revision)
            for index, row in enumerate(rows):
                src, dest, line = row["src"], row["dest"], row["line"]
                if index >= 5000 or src not in files:
                    return None
                seen.add(src)
                if dest is None:
                    continue
                if dest not in files or type(line) is not int or not 1 <= line <= files[src]["content"].count("\n")+1:
                    return None
                out[src][dest] = line
                incoming[dest][src] = line
    if root in seen and seen == files.keys() and out == adjacency_for(files)[0]:
        return out, incoming
    return None


def lookup(path, question, repo=None, revision=None):
    q = question.lower()
    reverse = bool(re.search(r"^/impact |who imports|depends? on|affected|impact of|imports this|uses this file",q))
    if not reverse and not re.search(r"^/deps |imports?\b|dependencies of|depend on|links to",q):
        return None
    names = references(question)
    if q.startswith(("/deps ","/impact ")):
        names = [question.split(" ",1)[1].strip()]
    if not names:
        return None
    matches = file_hits(path,names[0])
    if len(matches)!=1:
        return "file",matches
    root = matches[0]["file_path"]
    hits = []
    backend, adjacency = "local", None
    if repo and revision and os.getenv("REPOMIND_NEO4J") == "1":
        backend = "local fallback"
        try:
            snapshot = read_snapshot(repo, revision, docs(path), root)
            if snapshot is not None:
                adjacency = snapshot[int(reverse)]
                backend = "Neo4j"
        except Exception as exc:
            logging.getLogger(__name__).warning("Neo4j unavailable (%s)", type(exc).__name__)
    for src,dest,line,hops in traversal(path,root,reverse,adjacency=adjacency):
        content = f"{src} → {dest} ({hops} hop{'s' if hops>1 else ''})"
        hits.append(dict(file_path=src,start_line=line,end_line=line,content=content))
    if not hits:
        matches[0]["content"] = "No matching local import or link was resolved. Dynamic or external references may be missing."
        hits = matches
    return "graph", [dict(hit,graph_backend=backend) for hit in hits]


def check_connection():
    """One read-only connection check after startup. Never log driver messages."""
    log = logging.getLogger("uvicorn.error")
    try:
        from neo4j import GraphDatabase, Query, READ_ACCESS
        auth = (os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
        with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth, connection_timeout=4,
                                  connection_acquisition_timeout=8, max_transaction_retry_time=0) as driver:
            with driver.session(database=os.getenv("NEO4J_DATABASE") or "neo4j",
                                default_access_mode=READ_ACCESS) as session:
                if session.run(Query("RETURN 1 AS ok", timeout=3)).single()["ok"] != 1:
                    raise ValueError("Unexpected database response")
        log.info("Neo4j startup check passed")
        return True
    except Exception as exc:
        log.warning("Neo4j startup check failed (%s)", type(exc).__name__)
        return False

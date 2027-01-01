"""Fast paths for the local API. Published snapshot directories are immutable."""
from collections import Counter
from contextlib import closing
from functools import lru_cache
from html.parser import HTMLParser
import logging
import os
from pathlib import PurePosixPath
import posixpath
import re
from threading import Lock
from time import perf_counter
from urllib.parse import unquote

import numpy as np

from backend import ranking, repositories as r

log = logging.getLogger("uvicorn.error")
io_lock = Lock()
SMALL_INDEX = 512


def requested_file(question):
    """Only direct content requests bypass semantic search."""
    q = question.strip()
    if q.lower().startswith("/file "):
        return q[6:].strip()
    match = re.fullmatch(
        r"(?:(?:please |can you )?(?:show|open|read|display|print|give)(?: me)? "
        r"|what (?:are|is) |what's )?"
        r"(?:(?:the )?(?:file )?(?:contents?|source(?: code)?|code|text) (?:of|in|for) )?"
        r"(?:the file )?[\x60'\"]?((?:\./)?[\w@+.-]+(?:/[\w@+.-]+)*\.[\w-]+)[\x60'\"]?[?.!]?",
        q, re.I)
    return match[1] if match else None


def file_hits(path, target):
    docs = r.read(path / "files.json")
    key = target.removeprefix("./")
    if target.startswith("./") or "/" in key:
        matches = [key] if key in docs else []
    else:
        matches = sorted(p for p in docs if p.rsplit("/", 1)[-1] == key)
    hits = []
    for name in matches[:20]:
        content = docs[name]["content"]
        hits.append(dict(file_path=name, content=content, start_line=1,
                         end_line=max(1, len(content.splitlines()))))
    return hits


def wants_overview(question):
    q = " ".join(question.lower().split()).rstrip("?.!")
    repo = r"(?:(?:this|the|my|our) )?(?:repo(?:sitory)?|project|codebase|application|app)"
    # Match whole requests only. Leave targeted questions to file/symbol search.
    code = r"(?:(?:the|this|my|our) )?(?:(?:entire|whole|full|source) )?code"
    if re.fullmatch(
        rf"(?:please )?(?:(?:can|could|would) you )?(?:please )?"
        rf"(?:(?:explain|describe|summari[sz]e|walk me through) {code}(?: to me)?"
        rf"|what does {code} do|how does {code} work)", q
    ):
        return True
    return q == "/overview" or bool(re.fullmatch(
        rf"(?:please )?(?:(?:explain|describe|show|summarize|give me|what is) )?"
        rf"(?:(?:the|an?) )?(?:(?:complete|overall|high[- ]level|full) )?"
        rf"(?:{repo}['’]s? |{repo} )?(?:architecture|overview|(?:folder |file )?structure)"
        rf"(?: (?:of|for) {repo})?"
        rf"|what does {repo} do|what is {repo} (?:used for|for)"
        rf"|what is the purpose of {repo}|(?:summarize|describe|explain) {repo}"
        rf"|what (?:is )?{repo} (?:is )?about|how is {repo} (?:organized|structured)", q))


class References(HTMLParser):
    def __init__(self, path, docs):
        super().__init__()
        self.path, self.docs, self.links = path, docs, []

    def handle_starttag(self, tag, attrs):
        if tag not in ("a", "script", "link", "img") or len(self.links) >= 6:
            return
        attr = "href" if tag in ("a", "link") else "src"
        raw = dict(attrs).get(attr) or ""
        target = unquote(re.split(r"[?#]", raw.strip())[0])
        if not target or re.match(r"^(?:[a-zA-Z][\w+.-]*:|//)", target):
            return
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(self.path), target))
        label = "indexed" if resolved in self.docs else "unverified in index"
        self.links.append(f"L{self.getpos()[0]} {attr}={target[:120]!r} ({label})")


def project_intro(docs, paths, types):
    """Prefer project-authored prose. A title alone does not explain purpose."""
    for i, path in enumerate(paths, 1):
        if path.lower() != "readme.md":
            continue
        for block in re.split(r"\n\s*\n", docs[path]["content"][:4000]):
            plain = " ".join(block.split())
            if len(plain) >= 40 and plain[0].isalpha() and "<" not in plain:
                return (plain if len(plain) <= 380 else plain[:377] + "...") + f" [{i}]"
    if "index.html" in paths and types[".html"]:
        count = types[".html"]
        title = docs.get("README.md", {}).get("content", "").strip().split("\n")[0]
        kind = "portfolio site" if "portfolio" in title.lower() else "website"
        citation = f" [{paths.index('README.md')+1}]" if kind == "portfolio site" and "README.md" in paths else ""
        intro = (f"This looks like a {kind}{citation}. The index contains {count} HTML "
                 f"{'pages' if count != 1 else 'page'}, including index.html [{paths.index('index.html')+1}].")
        pages = [f"{PurePosixPath(name).stem.replace('-', ' ')} [{n}]"
                 for n, name in enumerate(paths, 1)
                 if name.lower().endswith(".html") and name != "index.html"][:6]
        return intro + (" Other pages include " + ", ".join(pages) + "." if pages else "")
    return "The indexed files show the project structure, but they do not give a clear description of its purpose."


def overview(path):
    docs = r.read(path / "files.json")
    if not docs:
        return []
    types = Counter(PurePosixPath(p).suffix.lower() or "other" for p in docs)
    folders = Counter(p.split("/", 1)[0] if "/" in p else "(root)" for p in docs)
    def counts(counter):
        return ", ".join(f"{k} × {v}" for k, v in counter.most_common(12))
    def priority(p):
        f = PurePosixPath(p)
        return (f.name.lower() not in {"index.html", "main.py", "app.py", "readme.md",
                                       "package.json", "__init__.py", "main.jsx", "main.tsx"},
                len(f.parts), p)
    paths = sorted(docs, key=priority)[:12]
    summary = (project_intro(docs, paths, types) + "\n\n" + f"Indexed snapshot · {len(docs)} files · showing {len(paths)}\n"
               f"File types: {counts(types)}\nTop locations: {counts(folders)}\n"
               "Static file map only. Runtime behavior and deployed URLs are unverified.")
    hits = []
    for p in paths:
        source = docs[p]["content"]
        lines = source.splitlines()
        detail = p
        if p.lower().endswith(".html"):
            refs = References(p, docs)
            refs.feed(source)
            detail += "".join("\n  " + link for link in refs.links)
        elif p.lower().endswith(".py"):
            symbols = re.findall(r"^(?:class|(?:async )?def) (\w+)", source, re.M)
            if symbols:
                detail += " · declarations: " + ", ".join(symbols[:6])[:240]
        elif lines:
            detail += " · " + lines[0][:120]
        hits.append(dict(file_path=p, start_line=1, end_line=max(1, len(lines)),
                         content=detail))
    hits[0]["summary"] = summary
    return hits


def dense_search(name, path, engine, vec, cutoff):
    if len(engine.docs) <= SMALL_INDEX:
        scores = np.stack(list(engine.vectors.values())) @ vec
        ids = list(engine.vectors)
        return [dict(engine.docs[ids[i]], score=float(scores[i]))
                for i in np.argsort(-scores, kind="stable")[:20] if scores[i] >= cutoff]
    from qdrant_client import QdrantClient
    with closing(QdrantClient(path=str(path / "db"))) as db:
        points = db.query_points(collection_name=r.key(name), query=vec.tolist(), limit=20,
                                 score_threshold=cutoff, with_payload=True).points
        return [dict(p.payload, score=float(p.score)) for p in points]


@lru_cache(maxsize=32)
def cached_search(name, path, question, rerank=False, multi=False):
    start = perf_counter()
    from backend.embeddings import generate_embedding
    from backend.retriever import SIMILARITY_THRESHOLD as cutoff
    imports = perf_counter()
    engine = r.load_engine(path)
    index = perf_counter()
    model = r.embedder()
    loaded = perf_counter()
    vec = generate_embedding(model, question)
    embedded = perf_counter()
    dense = dense_search(name, path, engine, vec, cutoff)
    hits = engine.search(question, vec, dense, cutoff, limit=5)
    if multi:
        from backend.bm25 import fuse
        variants = [hits]
        for query in query_variants(question):
            v = generate_embedding(model, query)
            d = dense_search(name, path, engine, v, cutoff)
            variants.append(engine.search(query, v, d, cutoff, limit=10))
        if len(variants) > 1:
            by_id = {h["chunk_id"]:h for group in reversed(variants) for h in group}
            merged = fuse(variants[0], variants[1], top_k=15)
            hits = [by_id[h["chunk_id"]] for h in merged]
    if not hits:
        from backend.evidence import page_fallback
        hits = page_fallback(question, engine, vec)
    # Retain the hybrid shortlist. A cross-encoder can prioritize a plausible
    # guide over exact code, so never let it remove a shortlisted source.
    hits = hits[:5]
    if rerank and hits:
        hits = rerank_hits(question, hits)
    log.info("hybrid backend=%s imports_ms=%.1f index_ms=%.1f model_ms=%.1f "
             "embed_ms=%.1f search_ms=%.1f",
             "numpy" if len(engine.docs) <= SMALL_INDEX else "qdrant",
             (imports-start)*1000, (index-imports)*1000, (loaded-index)*1000,
             (embedded-loaded)*1000, (perf_counter()-embedded)*1000)
    return hits


def hybrid_search(name, path, question):
    start = perf_counter()
    with io_lock:
        wait = (perf_counter()-start)*1000
        previous = cached_search.cache_info().hits
        hits = cached_search(name, path, question, ranking.enabled(),
                             os.getenv("REPOMIND_MULTI", "1") == "1")
        log.info("hybrid wait_ms=%.1f cache=%s", wait,
                 "hit" if cached_search.cache_info().hits > previous else "miss")
        return hits


def query_variants(question):
    terms = identifiers_for_query(question)
    return [terms] if terms and terms != question else []


def identifiers_for_query(question):
    from backend.hybrid import identifiers
    from backend.bm25 import tokenize
    terms = sorted(identifiers(question)) or [w for w in tokenize(question) if len(w) > 4]
    return " ".join(dict.fromkeys(terms[:8]))


@lru_cache(maxsize=1)
def reranker():
    if ranking.folder().is_dir():
        return ranking.LocalRanker(ranking.folder())
    from sentence_transformers import CrossEncoder
    from backend.tokenization import cached_model
    return CrossEncoder(cached_model("cross-encoder/ms-marco-MiniLM-L-6-v2"),
                        device="cpu",local_files_only=True,max_length=384)


def rerank_hits(question, hits):
    try:
        pairs = [(question, h["file_path"] + "\n" + h["content"]) for h in hits]
        scores = reranker().predict(pairs, show_progress_bar=False)
        if len(scores) != len(hits) or not np.isfinite(scores).all():
            raise ValueError("Invalid reranking scores")
        return [dict(h, rerank=float(score)) for score,h in
                sorted(zip(scores,hits), key=lambda pair: float(pair[0]), reverse=True)]
    except Exception as exc:
        # ONNX and tokenizer backends also raise native exceptions.
        log.warning("Cross-encoder unavailable (%s). Keeping hybrid ranking.", type(exc).__name__)
        return hits

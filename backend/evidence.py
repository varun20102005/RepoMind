"""Additional source evidence for natural-language searches."""
import re
from pathlib import PurePosixPath

from backend import repositories as r
from backend.hybrid import identifiers


def symbol(question):
    qualified = re.search(r"\b[A-Z]\w*\.\w+\b", question)
    if qualified:
        return qualified.group()
    constructor = re.search(r"\b([A-Z]\w+) (?:constructor|initializer)\b", question)
    if constructor:
        return constructor[1] + ".__init__"
    names = [t for t in identifiers(question) if t[0].isupper() and "_" not in t]
    return names[0] if len(names) == 1 else None


def source(docs, name):
    parts = name.split(".")
    code = {p: doc for p, doc in docs.items() if p.endswith(".py")
            and all(part in doc["content"] for part in parts)}
    found = r.definitions(code, name)
    if not found:
        return None
    _, file, start, last = min(found, key=lambda row: (
        not row[1].startswith("src/"), row[1].startswith("tests/"), row[1], row[2]))
    lines = code[file]["content"].splitlines()[start-1:min(last, start+24)]
    text = "\n".join(lines)[:1800]
    return dict(file_path=file, start_line=start, end_line=start+text.count("\n"), content=text)


def supplement(question, docs, hits):
    name = symbol(question)
    extra = source(docs, name) if name else None
    if extra and not any(h["file_path"] == extra["file_path"] and
                         h["start_line"] <= extra["start_line"] <= h["end_line"] for h in hits):
        hits = list(hits)
        hits.insert(0 if "." in name else 1, extra)
    if re.search(r"\b(?:Python|implementation|implemented|source code)\b", question, re.I):
        # A guide can outrank the corresponding implementation (foo-bar.md -> foo_bar.py).
        stems = {PurePosixPath(h["file_path"]).stem.replace("-", "_") for h in hits
                 if h["file_path"].endswith(".md")}
        candidates = [p for p in docs if p.endswith(".py") and PurePosixPath(p).stem in stems]
        if len(candidates) == 1 and not any(h["file_path"] in candidates for h in hits):
            file = candidates[0]
            lines = docs[file]["content"].splitlines()
            if lines:
                terms = set(re.findall(r"[a-z]{4,}", question.lower()))
                best = max(range(len(lines)), key=lambda i: len(terms & set(re.findall(r"[a-z]+", lines[i].lower()))))
                first = max(0, best - 6)
                text = "\n".join(lines[first:first+25])[:1800]
                hits = list(hits)
                hits.insert(1, dict(file_path=file, start_line=first+1,
                                   end_line=first+1+text.count("\n"), content=text))
    return hits[:5]


def page_fallback(question, engine, vector):
    """Require multiple matching content words before relaxing the semantic gate."""
    from backend.bm25 import tokenize
    generic = set("which page website file find show who when about mention mentions "
                  "said contains describe describes this that there has was have from".split())
    terms = {t for t in tokenize(question) if len(t) >= 3} - generic
    if len(terms) < 2:
        return []
    for row in engine.lexical.search(question, top_k=10):
        if not row["file_path"].endswith((".html", ".md")):
            continue
        visible = re.sub(r"<[^>]*>", " ", row["content"])
        overlap = terms.intersection(tokenize(visible))
        if len(overlap) >= 2 and len(overlap) / len(terms) >= 0.6:
            cosine = float(engine.vectors[row["chunk_id"]] @ vector)
            return [dict(row, score=cosine, exact=sorted(overlap))]
    return []

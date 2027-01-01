"""Additional source evidence for natural-language searches."""
import re
from pathlib import PurePosixPath

from backend import repositories as r
from backend.hybrid import identifiers


def symbol(question):
    qualified = re.search(r"\b[A-Z]\w*\.\w+\b", question)
    if qualified:
        return qualified.group()
    iteration = re.search(r"\biterat(?:ing|e|ion)\b[^?]{0,45}\b([A-Z]\w+)\b", question)
    if iteration:
        return iteration[1] + ".__iter__"
    constructor = re.search(r"\b([A-Z]\w+) (?:constructor|initializer)\b", question)
    if constructor:
        return constructor[1] + ".__init__"
    function = re.search(r"\b(?:the |level )([a-z_]\w+) (?:function|helper)\b", question)
    if function:
        return function[1]
    names = [t for t in identifiers(question) if t[0].isupper() and "_" not in t]
    if len(names) == 1:
        return names[0]
    classes = re.findall(r"\b[A-Z]\w*[A-Z][a-z]\w*\b", question)
    return classes[0] if len(classes) == 1 else None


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


SCRIPT = (".js", ".jsx", ".ts", ".tsx")
DECL = re.compile(
    r"^[ \t]*(?:(?:export|default|async|declare|public|private|static|readonly)\s+)*"
    r"(?:(?:const|let|var|function|class|interface|type|enum)\s+([$\w]+)"
    r"|([$\w]+)\s*(?::\s*\{|(?:<[^>\n]+>)?\([^()\n]*\)\s*(?::[^;\n{]+)?\{))", re.M)


def _window(path, lines, index, before, after):
    first = max(0, index-before)
    text = "\n".join(lines[first:index+after+1])[:2400]
    if len(text.splitlines()) <= index-first:
        return None
    return dict(file_path=path, start_line=first+1, end_line=first+1+text.count("\n"), content=text)


def named_passage(question, docs):
    """Prefer a matching declaration or section over incidental mentions."""
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    names = set(re.findall(r"\b[a-zA-Z_]\w{2,}\b", question))
    names -= set("for with and the how what when does that return function class new this try catch while switch".split())
    explicit = identifiers(question)
    candidates = []
    for path, doc in docs.items():
        content = doc["content"]
        if path.endswith(".md"):
            for m in re.finditer(r"^#{1,5}[ \t]+(.+)$", content, re.M):
                terms = set(re.findall(r"[a-z0-9]+", m[1].lower())) - {"and", "for", "the", "with", "using", "how"}
                if len(terms & words) >= 2 and len(terms & words) >= .65*len(terms):
                    candidates.append((2, -len(terms & words), path, m.start()))
        elif path.endswith(SCRIPT) and not re.search(r"(^|/)(__tests__|tests?|fixtures|scripts|benchmarks?)(/|\.)|\.(test|spec)\.", path):
            for m in DECL.finditer(content):
                name = m[1] or m[2]
                if name in names:
                    rank = 3 if path.endswith(".d.ts") else 0 if name in explicit else 1
                    candidates.append((rank, -len(name), path, m.start()))
    if candidates:
        _, _, path, offset = min(candidates)
        content = docs[path]["content"]
        return _window(path, content.splitlines(), content.count("\n", 0, offset), 1, 34)


def supplement(question, docs, hits):
    if re.search(r"\b(?:which|what) (?:guide|documentation|docs)\b", question, re.I):
        guides = [h for h in hits if h["file_path"].endswith((".md", ".html"))]
        if guides:
            return guides[:5]
    name = symbol(question)
    extra = source(docs, name) if name else None
    if not extra:
        from backend.syntax import lookup
        # Resolve a single explicit symbol before considering prose matches.
        terms = identifiers(question)
        target = name or (next(iter(terms)) if len(terms) == 1 else None)
        if target:
            match = min(lookup(docs, target), key=lambda row: (
                row[1].endswith(".d.ts"), "test" in row[1], row[1], row[2]), default=None)
            if match and not match[1].endswith(".d.ts") and not re.search(r"(^|/)(tests?[/\.]|__tests__/)", match[1]):
                name, path, start, end = match
                lines = docs[path]["content"].splitlines()
                extra = _window(path, lines, start-1, 1, min(60, end-start))
    if not extra:
        extra = named_passage(question, docs)
        if extra:
            # Preserve the original ranks after promoting the matching source.
            return [extra] + [h for h in hits if h["file_path"] != extra["file_path"] or
                              h["end_line"] < extra["start_line"] or
                              h["start_line"] > extra["end_line"]][:4]
    if extra:
        hits = [h for h in hits if h["file_path"] != extra["file_path"] or
                not h["start_line"] <= extra["start_line"] <= h["end_line"]]
        # Keep the top usage example for how-to questions.
        usage = re.match(r"how (?:can|do) (?:I|we)\b", question, re.I)
        hits.insert(1 if usage and "." not in name else 0, extra)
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


def _declaration(question, content):
    """Find the concrete definition, skipping overloads and unrelated names."""
    from backend.definitions import find_in_source
    qualified = symbol(question)
    candidates = set(re.findall(r"\b[A-Za-z_]\w{3,}\b", question))
    candidates -= {"does", "this", "that", "with", "from", "when", "what",
                   "which", "type", "where", "function", "class", "method"}
    declared = set(re.findall(r"^\s*(?:async +)?(?:def|class) +(\w+)", content, re.M))
    if qualified:
        candidates.add(qualified)
    for name in sorted(candidates, key=lambda n: (n != qualified, -len(n), n)):
        if name.split(".")[-1] not in declared:
            continue
        try:
            matches = find_in_source(content, name)
        except (SyntaxError, ValueError, RecursionError):
            return None
        if matches:
            # Prefer complete implementations over short typing stubs.
            _, start, end = max(matches, key=lambda row: row[2]-row[1])
            return start, end
    return None


def _best_line(lines, indices, words):
    # Prefer matches containing rare words to common terms in the same window.
    from collections import Counter
    matches = {i: words.intersection(re.findall(r"[a-z]+", lines[i].lower())) for i in indices}
    counts = Counter(t for group in matches.values() for t in group)
    return max((i for i in matches if len(matches[i]) >= 2),
               key=lambda i: (len(matches[i]), sum(1/counts[t] for t in matches[i])), default=None)


def generation_context(question, docs, hits):
    """Expand only previously retrieved files. Preserve their order and line provenance."""
    result = []
    expanded = set()
    words = {w for w in re.findall(r"[a-z]{4,}", question.lower())
             if w not in {"what", "which", "does", "from", "where", "this", "with"}}
    for hit in hits:
        file = hit["file_path"]
        content = docs.get(file, {}).get("content", "")
        if not content or not file.endswith((".py", ".md", *SCRIPT)):
            result.append(hit)
            continue
        lines = content.splitlines()
        a, b = hit["start_line"], hit["end_line"]
        start, end = max(1, a-12), min(len(lines), b+16)
        limit = 2500
        if file not in expanded and file.endswith(".py") and not file.startswith("tests/"):
            expanded.add(file)
            span = _declaration(question, content)
            if span:
                start, end = span
                # Include class-level documentation for methods near the class header.
                prefix = lines[max(0, start-81):start-1]
                if "." in (symbol(question) or "") and not lines[start-1].startswith("class "):
                    for offset, line in enumerate(reversed(prefix), 1):
                        if line.startswith("class "):
                            start -= offset
                            break
                limit = 10000
                if end-start > 225:
                    start, end = max(start, a-45), min(end, b+135)
            elif words:
                # Nearby docstrings can name an operation without naming its function.
                near = range(max(0, a-151), min(len(lines), b+150))
                best = _best_line(lines, near, words)
                if best is not None:
                    start, end = max(1, best-8), best+18
        elif file.endswith(SCRIPT):
            start, end = max(1, a-18), min(len(lines), b+32)
            limit = 6000
        elif file.endswith(".md"):
            headings = [i for i, line in enumerate(lines) if line.startswith("#")]
            best = _best_line(lines, headings, words)
            # Keep relevant retrieved paragraphs. Replacing every hit with one
            # heading can erase distinct evidence, including the end of a recipe.
            if best is not None:
                overlap = words.intersection(re.findall(r"[a-z]+", hit["content"].lower()))
                if a <= best+1 <= b:
                    start, end = a, max(b, best+40)
                    limit = 4000
                elif file not in expanded and len(overlap) < 2:
                    start, end = best+1, best+32
                expanded.add(file)
        text = "\n".join(lines[start-1:end])
        if not text or len(text) > limit:
            result.append(hit)
            continue
        result.append(dict(hit, content=text, start_line=start, end_line=start+text.count("\n")))
    return result

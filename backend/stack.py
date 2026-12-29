"""Local technology evidence from an immutable snapshot. Never execute repository code."""
import ast
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import PurePosixPath
import re
import tomllib

from backend import repositories as r

LANG = dict(py="Python", js="JavaScript", jsx="JavaScript (JSX)", ts="TypeScript",
            tsx="TypeScript (TSX)", html="HTML", css="CSS", java="Java", cpp="C++",
            c="C", go="Go", rs="Rust", sql="SQL", vue="Vue", svelte="Svelte")
UI = {"react": "React", "react-dom": "React", "vue": "Vue", "@angular/core": "Angular",
      "svelte": "Svelte", "next": "Next.js"}
SERVER = {"fastapi": "FastAPI", "flask": "Flask", "django": "Django", "express": "Express",
          "@nestjs/core": "NestJS", "koa": "Koa", "starlette": "Starlette"}
DB = {"sqlite3": "SQLite", "better-sqlite3": "SQLite", "aiosqlite": "SQLite",
      "pg": "PostgreSQL", "psycopg": "PostgreSQL", "psycopg2": "PostgreSQL",
      "psycopg2-binary": "PostgreSQL", "asyncpg": "PostgreSQL", "pymongo": "MongoDB",
      "mongodb": "MongoDB", "mongoose": "MongoDB", "mysql": "MySQL", "mysql2": "MySQL",
      "mysql-connector-python": "MySQL", "redis": "Redis", "qdrant-client": "Qdrant"}
KNOWN = {**UI, **SERVER, **DB}
WEB = {"html", "css", "jsx", "tsx", "vue", "svelte"}
JS = {"js", "jsx", "ts", "tsx", "vue", "svelte"}


def intent(question):
    q = " ".join(question.lower().split()).strip(" ?!.")
    q = re.sub(r"\b(front|back)[ -]end\b", r"\1end", q)
    if re.match(r"^(?:which|what) (?:guide|documentation|docs|tutorial)\b", q):
        return None
    if q in ("/stack", "stack"):
        return "stack"
    if re.search(r"\b(?:store|stores|stored|save|saved|persist|persists|persisted|storage)\b", q) and re.search(r"\b(?:data|records|information|permanently|storage)\b", q):
        return "database"
    if re.fullmatch(r"(?:what (?:is|about)|which|describe|explain) (?:the )?(backend|frontend)", q):
        return "backend" if q.endswith("backend") else "frontend"
    if re.match(r"^(?:how (?:do|does|can|to)|why|where|debug|fix|install|add|change)\b", q):
        return None
    if re.search(r"\b(?:frontend|backend)\b", q) and re.search(r"\b(?:built|made|developed|written)\b", q) and not re.search(r"\b(?:database|db|libraries|dependencies|frameworks?|stack|react|vue|angular|django|flask|fastapi|express)\b", q):
        return "frontend" if "frontend" in q else "backend"
    if re.search(r"\bfull[ -]?stack\b", q):
        return "full"
    if re.search(r"\b(?:technology|tech|software) stack\b|\btechnologies (?:are |were )?used\b|what technologies does .+ use$", q):
        return "stack"
    if re.search(r"\b(?:dependencies|packages|libraries)\b", q) and re.search(
            r"^(?:what|which|list|show|dependencies|required)\b", q):
        return "dependencies"
    if re.match(r"^(?:does|is|do|are|has|did)\b", q):
        for name in sorted(set(KNOWN.values()), key=len, reverse=True):
            if re.search(r"\b" + re.escape(name.lower()) + r"\b", q) and re.search(
                    r"\b(?:use[ds]?|using|built|written|installed|present|included)\b", q):
                return "named:" + name
    if re.search(r"\b(?:database|databases|db|dbms)\b", q) and re.search(
            r"(?:used|using|database$|databases$|db$|dbms$|built with|does .+ use$)", q):
        return "database"
    if re.search(r"\b(?:languages?|frameworks?|written in|built (?:with|in|using)|tech stack)\b", q):
        if "frontend" in q:
            return "ui" if "framework" in q else "frontend"
        if "backend" in q:
            return "backend"
        return "frameworks" if "framework" in q else "languages"
    return None


def packages(name, text):
    """Extract names only, never dependency URLs, credentials or commands."""
    try:
        if name == "package.json":
            data = json.loads(text)
            for field in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
                group = data.get(field, {})
                if isinstance(group, dict):
                    for pkg in group:
                        if re.fullmatch(r"(?:@[\w.-]+/)?[\w.-]+", pkg):
                            yield pkg, field
        elif name == "pyproject.toml":
            data = tomllib.loads(text)
            deps = data.get("project", {}).get("dependencies", [])
            if isinstance(deps, list):
                for dep in deps:
                    if isinstance(dep, str) and (m := re.match(r"[\w.-]+", dep.strip())):
                        yield m[0], "dependencies"
            poetry = data.get("tool", {}).get("poetry", {}).get("dependencies", {})
            if isinstance(poetry, dict):
                for pkg in poetry:
                    if pkg != "python" and re.fullmatch(r"[\w.-]+", pkg):
                        yield pkg, "dependencies"
        elif name == "requirements.txt":
            for line in text.splitlines():
                m = re.match(r"^\s*([\w][\w.-]*)(?=\s|$|[<>=!~\[])", line)
                if m:
                    yield m[1], "requirements"
    except (ValueError, AttributeError, RecursionError):
        return


def imports(ext, text):
    if ext == "py":
        try:
            tree = ast.parse(text)
        except (ValueError, SyntaxError, RecursionError):
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    yield item.name.split(".")[0], node.lineno
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                yield node.module.split(".")[0], node.lineno
    elif ext in JS:
        for n, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith(("//", "*", "/*")):
                continue
            for m in re.finditer(r"""(?:^\s*import\s+|\bfrom\s+|\b(?:require|import)\s*\(\s*)['"]((?:@[\w.-]+/)?[\w.-]+)(?:/[^'"]*)?['"]""", line):
                if not m[1].startswith("."):
                    yield m[1], n


@lru_cache(maxsize=4)
def inventory(path):
    docs = r.read(path / "files.json")
    facts = defaultdict(dict)
    counts = defaultdict(int)
    for file in sorted(docs, key=lambda p: (p.count("/"), PurePosixPath(p).name != "index.html", p)):
        p = PurePosixPath(file)
        ext = p.suffix.lower()[1:]
        text = docs[file]["content"]
        if ext in LANG:
            label = LANG[ext]
            counts[label] += 1
            facts["languages"].setdefault(label, (file, 1))
        if any(x in {"tests", "test", "examples", "fixtures", "docs"} for x in p.parts[:-1]):
            continue
        if ext in WEB or (ext in JS and ("frontend" in p.parts or "client" in p.parts)):
            facts["frontend"].setdefault(LANG[ext], (file, 1))
        if ext == "html":
            for label, pattern in (("CSS", r"<style\b"), ("JavaScript", r"<script\b(?![^>]*type\s*=\s*['\"]application/)")):
                m = re.search(pattern, text, re.I)
                if m:
                    facts["frontend"].setdefault(label, (file, 1 + text.count("\n", 0, m.start())))
        if ext in {"vue", "svelte"}:
            facts["ui"].setdefault(LANG[ext], (file, 1))
        for pkg, field in packages(p.name, text):
            facts["dependencies"].setdefault(f"{pkg} ({field})", (file, 0))
            key = pkg.lower().replace("_", "-")
            if key in KNOWN:
                facts["declared"].setdefault(KNOWN[key], (file, 0))
        for pkg, line in imports(ext, text):
            key = pkg.lower().replace("_", "-")
            if key in KNOWN:
                group = "ui" if key in UI else "backend" if key in SERVER else "database"
                facts[group].setdefault(KNOWN[key], (file, line))
                if group == "ui" and ext in JS:
                    facts["frontend"].setdefault(LANG[ext], (file, line))
                if group == "backend":
                    facts["server_language"].setdefault(LANG[ext], (file, line))
    return facts, counts, {f: max(1, len(d["content"].splitlines())) for f,d in docs.items()}


def report(path, topic):
    facts, counts, lengths = inventory(path)
    hits, refs = [], {}

    def cite(where):
        if where not in refs:
            file, line = where
            hits.append(dict(file_path=file, start_line=line or 1, end_line=line or lengths[file]))
            refs[where] = len(hits)
        return f"[{refs[where]}]"

    def listing(group, allowed=None):
        entries = [(label, loc) for label, loc in facts.get(group, {}).items()
                   if allowed is None or label in allowed]
        parts = []
        for label, loc in entries[:24]:
            count = counts[label] if group == "languages" or (group == "frontend" and label == "HTML") else 0
            suffix = f" ({count} {'file' if count == 1 else 'files'})" if count else ""
            parts.append(f"{label}{suffix} {cite(loc)}")
        if len(entries) > 24:
            parts.append(f"{len(entries)-24} more")
        return ", ".join(parts)

    def signals(group, names):
        evidence = listing(group)
        declared = listing("declared", set(names.values()) - set(facts.get(group, {})))
        if declared:
            evidence += (" • " if evidence else "") + "Declared only — " + declared
        return evidence or "Unconfirmed in indexed files"

    rows = []
    if topic.startswith("named:"):
        name = topic.split(":", 1)[1]
        loc = next((facts[g][name] for g in ("ui", "backend", "database") if name in facts.get(g, {})), None)
        if loc:
            rows.append(f"Source evidence for {name} was found in {loc[0]} {cite(loc)}.")
        elif name in facts.get("declared", {}):
            rows.append(f"{name} is declared {cite(facts['declared'][name])}. Runtime use is unconfirmed.")
        else:
            rows.append(f"I could not confirm {name} in the indexed imports or dependency manifests.")
    if topic == "full":
        client = facts.get("frontend") or facts.get("ui")
        server = facts.get("backend")
        rows.append("Both frontend and backend source signals were found." if client and server
                    else "The indexed source does not confirm a full-stack application.")
    if topic in ("frontend", "stack", "full"):
        rows.append("Frontend — " + (listing("frontend") or "Unconfirmed in indexed files"))
    if topic in ("ui", "frameworks", "stack", "full"):
        rows.append("Frontend frameworks and libraries — " + signals("ui", UI))
    if topic in ("backend", "frameworks", "stack", "full"):
        language = listing("server_language")
        rows.append("Backend — " + (language + " · " if language else "") + signals("backend", SERVER))
    if topic in ("database", "stack", "full"):
        drivers = signals("database", DB)
        if drivers.startswith("Unconfirmed"):
            rows.append("Database — Unconfirmed in indexed files. I found no recognized database driver or declared database package. An external service could still store data.")
        else:
            rows.append("Database drivers — " + drivers)
    if topic in ("dependencies", "stack"):
        rows.append("Declared dependencies — " + (listing("dependencies") or "No supported declarations found"))
    if topic in ("languages", "stack"):
        rows.append("Indexed languages and markup — " + (listing("languages") or "None recognized"))
    rows.append("Based on indexed files only. Declarations and imports do not prove runtime use.")
    if not hits:
        # A negative inventory finding has no file that proves absence.
        hits.append({"inventory_only": True})
    if hits:
        hits[0]["summary"] = "\n\n".join(rows)
    return hits

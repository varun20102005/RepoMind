"""Resolve explicit file references before ranking passages by semantic similarity."""
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import PurePosixPath
import re

from backend import repositories as r
from backend.fast_retrieval import file_hits

SUFFIXES = {s[1:] for s in r.EXT} | {"txt", "toml"}
TOKEN = re.compile(r"(?<![\w/])(?:\./)?(?:[\w@+-][\w@+.-]*/)*[\w@+-][\w@+.-]*\.([\w-]+)\b")


@lru_cache(maxsize=2)
def docs(path):
    return r.read(path / "files.json")


def references(question):
    return list(dict.fromkeys(m[0] for m in TOKEN.finditer(question) if m[1].lower() in SUFFIXES))


def inferred_file(question, path):
    # A unique multi-word filename stem provides a strong lexical signal.
    words = set(re.findall(r"\w+", question.lower()))
    if len(words) < 2:
        return None
    matches = []
    for file in docs(path):
        if re.search(r"(^|/)(__tests__|tests?|fixtures)/", file) and not words & {"test", "tests", "fixture"}:
            continue
        parts = set(re.findall("[a-z0-9]{3,}", PurePosixPath(file).stem.lower()))
        parts -= {"test", "tests", "example", "sample"}
        if len(parts) >= 2 and parts <= words:
            matches.append(file)
    return matches[0] if len(matches) == 1 else None


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.images, self.links, self.headings = [], [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img" and attrs.get("src"):
            self.images.append(attrs["src"])
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
        if tag in ("h1","h2","h3","a"):
            self.tags.append(tag)

    def handle_endtag(self, tag):
        if tag in self.tags:
            self.tags.remove(tag)

    def handle_data(self, data):
        if self.tags and data.strip():
            self.headings.append(" ".join(data.split())[:140])


def excerpt(question, hit):
    name, source = hit["file_path"], hit["content"]
    lines = source.splitlines() or [""]
    if name.lower().endswith(".html"):
        page = Page()
        page.feed(source)
        if re.search(r"\b(images?|pictures?|photos?|screenshots?)\b", question, re.I):
            label, items = "Image paths", page.images
        elif re.search(r"\b(links?|hrefs?|urls?)\b", question, re.I):
            label, items = "Link targets", page.links
        else:
            label, items = "Headings and links", page.headings
        if items:
            items = list(dict.fromkeys(items))
            hit["local"] = f"{label} in {name}\n" + "\n".join("• " + s[:240] for s in items[:20])
            if len(items) > 20:
                hit["local"] += f"\nShowing 20 of {len(items)}."
    # Bound the provider context and retain actual line numbers for larger files.
    if len(source) > 6000:
        terms = {w.lower() for w in re.findall(r"\w{4,}", question)}
        center = max(range(len(lines)), key=lambda i:len(terms.intersection(re.findall(r"\w+", lines[i].lower()))))
        start = max(0, center-5)
        section = "\n".join(lines[start:start+100])[:6000]
        hit.update(start_line=start+1, end_line=start+1+section.count("\n"), content=section)
    return hit


def resolve(path, question):
    names = references(question)
    if not names:
        stem = inferred_file(question, path)
        if not stem:
            return None
        names = ["./" + stem]
    hits = []
    for name in names[:5]:
        found = file_hits(path, name)
        if len(found) != 1:
            return "file", found
        hits.append(excerpt(question, found[0]))
    return "focused", hits


def rewrite(question):
    q = question.strip()
    aliases = {"invitation":"invite", "configuration":"config", "authentication":"auth",
               "documentation":"docs", "registration":"register"}
    q = re.sub(r"\b\w+\b", lambda m: aliases.get(m[0].lower(),m[0]), q)
    return q


def followup(question, prior):
    """Use the selected turn only, never a global most-recent conversation."""
    if not prior or question.startswith("/") or references(question):
        return question
    if not re.search(r"\b(it|its|that file|this file|that method|this method|that function|this function)\b",question,re.I):
        return question
    if prior["status"] not in ("file","local","success","ast","stack"):
        return question
    names = list(dict.fromkeys(ref["file"] for ref in prior["sources"]))
    if len(names) == 1:
        # Reuse only unambiguous, explicitly supported paths as query context.
        if references(names[0]) == names and len(names[0]) <= 512:
            return question + " (referring to ./" + names[0] + ")"
    return question

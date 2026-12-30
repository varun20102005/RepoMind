"""Bounded lexical evidence checks. A match does not establish entailment."""
import re
from backend import nli
from functools import lru_cache

CITE = re.compile(r"(?<![\w)])\[([0-9]{1,6})\](?!\()")
STOP = set("a an the is are was were be by from this that these those it its with of for in at on to as and or uses use used using has have does do file project repository code application".split())
NEG = set("no not never without cannot none false disabled".split())
MAX_CLAIMS = 50


def citation_ids(text):
    """Ignore Markdown code, links and expressions such as items[0]."""
    ids = []
    fence = None
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("~~~", chr(96)*3)):
            if not fence:
                fence = stripped[:3]
            elif stripped.startswith(fence):
                fence = None
        elif not fence:
            ids.extend(int(n) for n in CITE.findall(re.sub(r"`[^`]*`", "", line)))
    return ids


def review_level(report):
    """Separate concrete discrepancies from wording the lexical check cannot verify."""
    if not report["needs_review"]:
        return "matched"
    if (report.get("topic_mismatch") or report["truncated"] or not report["claims"] or report["nli"] == "unavailable"
            or any(row["result"] not in {"match", "weak"}
                   or row.get("semantic") in {"contradiction", "limit"}
                   for row in report["claims"])):
        return "priority"
    return "unverified"


def tokens(text):
    text = re.sub(r"([a-z])([A-Z][a-z])", r"\1 \2", text)
    return [word for word in re.findall(r"[^\W_]+(?:\.\d+)*", text.casefold().replace("n't", " not")) if word not in STOP]


def sentences(text):
    # Keep post-sentence citations with the preceding sentence.
    text = re.sub(r"([.!?])[ \t]*((?:\[\d{1,6}\][ \t]*)+)", r" \2\1 ", text)
    fence = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(("~~~", chr(96) * 3)):
            if not fence:
                fence = line[:3]
                yield "", "code"
            elif line.startswith(fence):
                fence = None
            continue
        if fence or not line:
            continue
        line = re.sub(r"^(?:[-*+•]|\d+[.)]|#+)\s+", "", line)
        for span in re.split(r"(?<=[.!?])\s+", line):
            if tokens(span):
                yield span, None


def evaluate(answer, hits, question=""):
    """Use only the numbered, model-visible content for each claim."""
    @lru_cache(maxsize=64)
    def passages(index):
        source = hits[index - 1]["content"][:24000]
        return [tokens(line) for line in re.split(r"\n|(?<=[.!?])\s+", source) if line.strip()]

    def check(span, ids):
        if not ids:
            return "uncited"
        if any(i < 1 or i > len(hits) for i in ids):
            return "invalid"
        if len(ids) > 12 or len(span) > 1500:
            return "limit"
        ordered = tokens(CITE.sub("", span))
        words = set(ordered)
        if not words - NEG or "[REDACTED]" in span:
            return "unclear"
        # Do not infer a contradiction from an unrelated line sharing one word.
        numbers = {w for w in words if any(c.isdigit() for c in w)}
        available = {w for i in ids for line in passages(i) for w in line}
        if numbers - available:
            return "number"
        reason = "weak"
        for i in ids:
            for sequence in passages(i):
                candidate = set(sequence)
                if not (words - NEG) & candidate:
                    continue
                if bool(words & NEG) != bool(candidate & NEG):
                    if words - NEG <= candidate:
                        reason = "negation"
                    continue
                if any(any(c.isdigit() for c in w) for w in words - candidate):
                    if reason != "negation" and words - numbers <= candidate:
                        reason = "number"
                    continue
                if words <= candidate:
                    # A reversed subject and object can share the exact same vocabulary.
                    remaining = iter(sequence)
                    if all(word in remaining for word in ordered):
                        return "match"
                    reason = "order"
        return reason

    rows = []
    truncated = len(answer) > 48000
    for span, kind in sentences(answer[:48000]):
        if len(rows) >= MAX_CLAIMS:
            truncated = True
            break
        ids = sorted(set(citation_ids(span)))
        result = kind or check(span, ids)
        rows.append(dict(claim=span[:240], shortened=len(span)>240, citations=ids[:12], result=result))
    matched = sum(row["result"] == "match" for row in rows)
    report = dict(method="lexical-v1", claims=rows, matched=matched, truncated=truncated,
                needs_review=truncated or not rows or matched != len(rows))
    report = nli.attach(report, hits, lambda text: CITE.sub("", text).strip())
    # A verbatim passage can still answer a different question. Only flag long
    # responses with no shared topic words. Short lookup answers need no restatement.
    terms = {t for t in tokens(question) if len(t) >= 4} - {"what", "when", "which", "where", "does"}
    response = tokens(CITE.sub("", answer))
    if len(terms) >= 3 and len(response) >= 6 and terms.isdisjoint(response):
        report.update(topic_mismatch=True, needs_review=True)
    report["review_level"] = review_level(report)
    return report

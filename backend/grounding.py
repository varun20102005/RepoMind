"""Bounded lexical evidence checks. A match does not establish entailment."""
import re
from backend import nli
from functools import lru_cache

CITE = re.compile(r"\[([0-9]{1,6})\](?!\()")
STOP = set("a an the is are was were be by from this that these those it its with of for in at on to as and or uses use used using has have does do file project repository code application".split())
NEG = set("no not never without cannot none false disabled".split())
MAX_CLAIMS = 50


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


def evaluate(answer, hits):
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
        reason = "weak"
        for i in ids:
            for sequence in passages(i):
                candidate = set(sequence)
                if not (words - NEG) & candidate:
                    continue
                if bool(words & NEG) != bool(candidate & NEG):
                    reason = "negation"
                    continue
                if any(any(c.isdigit() for c in w) for w in words - candidate):
                    if reason != "negation":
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
        ids = sorted({int(i) for i in CITE.findall(span)})
        result = kind or check(span, ids)
        rows.append(dict(claim=span[:240], shortened=len(span)>240, citations=ids[:12], result=result))
    matched = sum(row["result"] == "match" for row in rows)
    report = dict(method="lexical-v1", claims=rows, matched=matched, truncated=truncated,
                needs_review=truncated or not rows or matched != len(rows))
    return nli.attach(report, hits, lambda text: CITE.sub("", text).strip())

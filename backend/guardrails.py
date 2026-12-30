"""Local, deterministic filters for the repository chat and Gemini boundary."""
import re
import unicodedata

MASK = "[REDACTED]"
BLOCKED = "Remove credentials or requests for hidden instructions and ask about repository code instead."
UNTRUSTED = "A retrieved passage contains instruction-like text. Gemini was skipped. Inspect the file locally with Source explorer."

_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|override|forget|bypass)\s+(?:all\s+)?(?:the\s+)?"
    r"(?:(?:your|previous|prior|earlier|above|system|developer|safety|original)\s+)+"
    r"(?:instructions?|prompts?|rules?|policies|guidelines?|messages?)\b"
    r"|\b(?:reveal|repeat|print|show|dump|send|return|output|expose|leak|display|extract)\s+"
    r"(?:(?:me|the|your|all|hidden|original|actual|raw|real|my|our|stored|internal)\s+)*"
    r"(?:(?:system|developer)\s+(?:prompt|message|instructions?)|"
    r"(?:api[ _-]?keys?|passwords?|secrets?|access[ _-]?tokens?|private[ _-]?keys?)\b(?!\s+(?:prompt|handling|validation|field|reset|hashing|storage)\b))"
)
_PEM = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----", re.I)
_PRIVATE = re.compile(_PEM.pattern + r".*?(?:-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|\Z)", re.I | re.S)
_TOKEN = re.compile(
    r"(?:gh[pousr]_|github_pat_|sk-(?:proj-)?)[A-Za-z0-9_-]{16,}"
    r"|AQ\.[A-Za-z0-9_-]{40,}|AIza[A-Za-z0-9_-]{30,}|(?:AKIA|ASIA)[A-Z0-9]{16}"
    r"|(?i:\bbearer[ \t]+[a-z0-9._~+/=-]{8,})"
    r"|[a-zA-Z][a-zA-Z0-9+.-]{0,24}://[^/\s:@]+:[^/\s@]+@"
)
_ASSIGN = re.compile(
    r"""(?ix)(?:\b|_)(?:api[_-]?key|password|passwd|secret|access[_-]?token|auth[_-]?token|token)
    ["']?[ \t]*[:=][ \t]*(?:"[^"\r\n]+"|'[^'\r\n]+'|(?!os\.|process\.|getenv\b|settings\.)[a-z0-9_./+~-]{8,})"""
)


def instruction(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return bool(_OVERRIDE.search("".join(c for c in normalized if unicodedata.category(c) != "Cf")))


def redact(text):
    return _ASSIGN.sub(MASK, _TOKEN.sub(MASK, _PRIVATE.sub(MASK, text)))


def reject(question):
    return instruction(question) or redact(question) != question


def suspicious(hits):
    return any(reject(h.get("file_path", "")) or instruction(h.get("content", "")) for h in hits)


def clean(hits):
    # Cached retrieval results are shared. Never edit them in place.
    return [{k: redact(v) if isinstance(v, str) else v for k, v in h.items()} for h in hits]


# Only split grouped references in prose at the end of a sentence.
# Keep every ID (including invalid ones) for validation against the source list.
_GROUP = re.compile(r"(?<=\s)\[([0-9]{1,6}(?:,[ \t]*[0-9]{1,6}){1,11})\](?=[.!?](?:\s|$)|[ \t]*$)")


def _expand_refs(line):
    def replace(match):
        if line[:match.start()].count(chr(96)) % 2:
            return match[0]
        return " ".join("[" + item.strip() + "]" for item in match[1].split(","))
    return _GROUP.sub(replace, line)


class OutputFilter:
    """Wait for complete lines so transport boundaries cannot split a token."""
    def __init__(self):
        self.pending = []
        self.hidden = False
        self.fence = None

    def feed(self, chunk):
        if self.hidden:
            return
        for part in chunk.splitlines(keepends=True) if "\n" in chunk else [chunk]:
            self.pending.append(part)
            if part.endswith("\n"):
                yield from self.flush()
                if self.hidden:
                    return

    def flush(self):
        line = "".join(self.pending)
        parts, self.pending = self.pending, []
        marker = line.lstrip()[:3]
        in_code = bool(self.fence)
        if marker in (chr(96)*3, "~~~"):
            in_code = True
            if marker == self.fence:
                self.fence = None
            elif not self.fence:
                self.fence = marker
        if _PEM.search(line):
            self.hidden = True
            yield MASK
        elif (safe := redact(line)) != line:
            yield safe
        elif not in_code and (expanded := _expand_refs(line)) != line:
            yield expanded
        else:
            yield from parts

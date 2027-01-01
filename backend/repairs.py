"""Generate limited, reviewable formatting fixes from immutable Python snapshots."""
import ast
from difflib import unified_diff
from hashlib import sha256
from io import BytesIO
import re
from zipfile import ZipFile, ZIP_DEFLATED

from backend import guardrails


def corrected(source):
    """Keep the original newline convention and reject edits to literal values."""
    if not source.strip() or guardrails.reject(source):
        return None
    newline = "\r\n" if "\r\n" in source else "\n"
    if "\r" in source.replace("\r\n", "") or (newline == "\r\n" and "\n" in source.replace(newline, "")):
        return None
    lines = source.split(newline)
    clean = newline.join(line.rstrip(" \t") for line in lines).rstrip("\r\n") + newline
    if clean == source:
        return None
    try:
        before = ast.parse(source, type_comments=True)
        after = ast.parse(clean, type_comments=True)
        if ast.dump(before) != ast.dump(after):
            return None
    except (SyntaxError, RecursionError, ValueError):
        return None
    return clean


def proposals(docs):
    items = []
    for path, doc in sorted(docs.items()):
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_./-]{0,190}\.py", path):
            continue
        parts = path.split("/")
        if any(not p or p.startswith(".") or p.endswith(".") or
               re.fullmatch(r"(?:con|prn|aux|nul|com\d|lpt\d)(?:\..*)?",p,re.I) for p in parts):
            continue
        if guardrails.reject(path) or any(item["file"].casefold()==path.casefold() for item in items):
            continue
        source = doc["content"]
        if len(source)>100_000:
            continue
        clean = corrected(source)
        if not clean:
            continue
        diff = unified_diff(source.splitlines(True),clean.splitlines(True),"a/"+path,"b/"+path,n=2)
        preview = "".join(line if line.endswith("\n") else line+"\n\\ No newline at end of file\n" for line in diff)
        if len(preview)>8000 or guardrails.reject(preview):
            continue
        token = sha256((path+"\0"+source+"\0"+clean).encode()).hexdigest()
        items.append(dict(file=path,token=token,preview=preview,clean=clean))
        if len(items)==10:
            break
    return items


def archive(items):
    output = BytesIO()
    with ZipFile(output,"w",compression=ZIP_DEFLATED) as z:
        for item in items:
            z.writestr(item["file"],item["clean"])
    return output.getvalue()

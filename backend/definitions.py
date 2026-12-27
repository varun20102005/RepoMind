"""Find Python definitions without importing target code. Optional ranking audit."""
import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repositories/pallets/click"
DATA = ROOT / "data/pallets/click/chunks.json"


def requested_name(query):
    text = query.strip().replace(chr(96), "")
    pattern = r"(?:where is (?:the )?(?:(?:function|method|class) )?)?([a-z_]\w*(?:\.[a-z_]\w*)*)(?:\(\))?(?: (?:function|method|class))?(?: defined)?[?.]?"
    match = re.fullmatch(pattern, text, flags=re.I)
    return match.group(1) if match else None


def find_in_source(source, name):
    tree = ast.parse(source)
    found = []

    def visit(node, scope):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
            qualified = ".".join(scope)
            if (
                qualified == name or qualified.endswith("." + name)
            ):
                found.append((qualified, node.lineno, node.end_lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ())
    return found


def locate(repo, chunks, name):
    grouped = defaultdict(list)
    for chunk in chunks:
        if chunk["file_path"].endswith(".py"):
            grouped[chunk["file_path"]].append(chunk)
    found, skipped = [], []
    for path, group in sorted(grouped.items(), key=lambda item: (
        not item[0].startswith("src/"), item[0].startswith("tests/"), item[0]
    )):
        file = (repo / path).resolve()
        if not file.is_relative_to(repo.resolve()):
            skipped.append(path)
            continue
        try:
            source = file.read_text(encoding="utf-8")
            definitions = find_in_source(source, name)
        except (OSError, UnicodeError, SyntaxError, RecursionError):
            skipped.append(path)
            continue
        # Exact offsets prevent a call in a nearby overlapping chunk counting as a definition.
        lines = source.splitlines(keepends=True)
        for symbol, line, end in definitions:
            start = sum(map(len, lines[:line-1])) + re.search(r"\bdef\b", lines[line-1]).start()
            stop = start + re.match(r"def\s+\w+", source[start:]).end()
            ids = [c["chunk_id"] for c in group
                   if c["start_char"] <= start and c["end_char"] >= stop
                   and source[c["start_char"]:c["end_char"]] == c["content"]]
            found.append((path, symbol, line, end, ids))
    return found, skipped


def first_hit(ranked, ids):
    return next((i for i, chunk in enumerate(ranked, 1)
                 if chunk["chunk_id"] in ids), None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default="Where is the parse_args function defined?")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    name = requested_name(args.query)
    if not name:
        parser.error("Enter a function or method name, such as parse_args or Command.parse_args")
    if not DATA.is_file() or not REPO.is_dir():
        parser.error("Click repository or chunks.json missing. Check your project root.")
    chunks = json.loads(DATA.read_text(encoding="utf-8"))
    found, skipped = locate(REPO, chunks, name)
    if skipped:
        print("Skipped Python files:", ", ".join(skipped))
    if not found:
        print("No matching definition in the successfully parsed files.")
        return
    for path, symbol, line, end, ids in found:
        print(f"{symbol} | {path} | lines {line}-{end}")
        print("  Chunks:", ", ".join(ids) or "No matching span. Check chunk boundaries or reindex.")
    if not args.compare:
        return
    from backend.bm25 import BM25, fuse
    from backend.embeddings import generate_embedding, load_embedding_model
    from backend.vector_store import initialize_database
    from backend.qdrant_retriever import qdrant_search

    sparse = BM25(chunks).search(args.query, top_k=20)
    vec = generate_embedding(load_embedding_model(), args.query)
    db = initialize_database()
    try:
        dense = qdrant_search(db, vec, top_k=20)
    finally:
        db.close()
    ids = {i for path, _, _, _, group in found if path.startswith("src/") for i in group}
    if not ids:
        print("No matched src/ chunk to evaluate.")
        return
    print("First src/ definition rank (top 5)")
    for label, ranking in [('BM25', sparse), ('Qdrant', dense), ('Hybrid', fuse(sparse, dense))]:
        print(label, first_hit(ranking[:5], ids) or 'miss')


if __name__ == "__main__":
    main()

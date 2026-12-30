"""Rebuild immutable benchmark indexes separately from the user's workspace."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from backend import repositories as r

ROOT = Path(__file__).resolve().parent
INDEX = ROOT.parent / "data" / "benchmark"


def prepare(cross=False):
    from backend.chunking import chunk_document
    INDEX.mkdir(parents=True, exist_ok=True)
    r.BASE = INDEX
    revisions = r.read(ROOT / "cross115.json")["revisions"] if cross else r.read(ROOT / "revisions.json")
    for name, revision in revisions.items():
        if name != r.slug(name) or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Invalid benchmark source")
        state = r.registry()
        entry = state["repos"].get(name, {})
        if entry.get("commit") == revision and entry.get("profile") == r.PROFILE:
            continue
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            r.git(folder, "init", "--bare")
            r.git(folder, "fetch", "--no-tags", "--depth=1", f"https://github.com/{name}.git", revision)
            docs = r.read_tree(folder, revision)
        chunks, vectors, count = r.assemble(docs, None, chunk_document, r.encode)
        r.publish(state, name, revision, docs, chunks, vectors, count)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross", action="store_true", help="Index the five cross-repository snapshots")
    prepare(parser.parse_args().cross)

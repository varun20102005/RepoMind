"""Local keyword retrieval. Run python -m backend.bm25 or add --compare."""
import argparse
from collections import Counter, defaultdict
import json
from math import log1p
from pathlib import Path
import re
from time import perf_counter

CHUNKS = Path(__file__).resolve().parents[1] / "data/pallets/click/chunks.json"
STOP = set("a an the how does do is are i can where to in of for with it what and".split())


def tokenize(text):
    """Keep complete identifiers and index their snake_case and camelCase parts."""
    terms = []
    for word in re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+", text):
        full = word.lower()
        if full in STOP or not full.strip("_"):
            continue
        terms.append(full)
        split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", word)
        for part in split.lower().split("_"):
            if part and part != full and part not in STOP:
                terms.append(part)
    return terms


class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Use k1 > 0 and 0 <= b <= 1")
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        self.lengths = []
        for row, chunk in enumerate(self.chunks):
            tokens = tokenize(chunk["content"])
            self.lengths.append(len(tokens))
            for token, frequency in Counter(tokens).items():
                self.postings[token].append((row, frequency))
        self.avg = sum(self.lengths) / max(1, len(self.chunks))

    def search(self, query, top_k=5):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            matches = self.postings.get(term, [])
            df = len(matches)
            if not df:
                continue
            # Rare terms carry more weight. Frequent repetitions have diminishing returns.
            idf = log1p((len(self.chunks) - df + 0.5) / (df + 0.5))
            for row, tf in matches:
                length_factor = 1 - self.b + self.b * self.lengths[row] / self.avg
                scores[row] += idf * tf * (self.k1 + 1) / (tf + self.k1 * length_factor)
        rows = sorted(scores, key=lambda row: (-scores[row], row))[:top_k]
        return [dict(self.chunks[row], score=scores[row]) for row in rows]


def fuse(lexical, dense, top_k=5, k=60):
    """Reciprocal rank fusion uses ranks because the raw score scales differ."""
    if k < 0 or top_k < 1:
        raise ValueError("Invalid fusion settings")
    scores = defaultdict(float)
    records = {}
    for ranking in (lexical, dense):
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit["chunk_id"]
            if key in seen:
                continue
            seen.add(key)
            records[key] = hit
            scores[key] += 1 / (k + rank)
    keys = sorted(scores, key=lambda key: -scores[key])[:top_k]
    return [dict(records[key], score=scores[key]) for key in keys]


def display(label, hits):
    print(f"{label} | {len(hits[:5])} shown")
    for rank, hit in enumerate(hits[:5], 1):
        print(f"{rank}. {hit['chunk_id']}  lines {hit['start_line']}-{hit['end_line']}"
              f"  score {hit['score']:.5f}")
    if hits:
        print("Top excerpt:", " ".join(hits[0]["content"].split())[:240])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Also run Qdrant and fusion")
    parser.add_argument("--query", help="Ask once instead of entering interactive mode")
    parser.add_argument("--chunks", type=Path, default=CHUNKS, help="Alternate keyword-only test data")
    args = parser.parse_args()
    if args.compare and args.chunks != CHUNKS:
        parser.error("Compare mode requires the original Click dataset")
    if not args.chunks.is_file():
        parser.error(f"Missing {args.chunks}. Run from your existing RepoMind project.")
    index = BM25(json.loads(args.chunks.read_text(encoding="utf-8")))
    print(f"Indexed {len(index.chunks)} chunks | {len(index.postings)} unique terms")
    db = None
    if args.compare:
        from backend.embeddings import load_embedding_model, generate_embedding
        from backend.vector_store import initialize_database
        from backend.qdrant_retriever import qdrant_search
        model = load_embedding_model()
        db = initialize_database()
    try:
        while True:
            query = (args.query if args.query is not None else input("\nSearch (exit to quit): ")).strip()
            if query.lower() in ("exit", "quit"):
                break
            if query:
                start = perf_counter()
                lexical = index.search(query, top_k=20)
                print(f"BM25 search {(perf_counter()-start)*1000:.3f} ms")
                display("BM25", lexical)
                if db is not None:
                    dense = qdrant_search(db, generate_embedding(model, query), top_k=20)
                    display("Qdrant", dense)
                    display("Hybrid RRF", fuse(lexical, dense))
            if args.query is not None:
                break
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        if db is not None:
            db.close()


if __name__ == "__main__":
    main()

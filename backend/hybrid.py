"""Click assistant. Run python -m backend.hybrid --local to inspect retrieval."""
import argparse
from contextlib import ExitStack
import json
import os
import re
import time

import numpy as np
from backend.bm25 import BM25, fuse
from backend.definitions import DATA, REPO, ROOT, locate, requested_name

# Require explicit definition intent. "progressbar" alone is a normal search.
def symbol_query(query):
    q = query.strip()
    if q.startswith("/def "):
        return requested_name(q[5:].strip())
    if re.search(r"\bdefined\b|^where is (?:the )?.*\b(?:function|method|class)\b", q, re.I):
        return requested_name(q)
    return None


def identifiers(query):
    """Only explicit code-like terms can bypass the dense score gate."""
    terms = re.findall(r"\b[A-Za-z_]\w*\b", query)
    return {t for t in terms if "_" in t or re.search("[a-z][A-Z]", t)} | set(
        re.findall(r"\b([A-Za-z_]\w*)\(\)", query))


def diversify(ranked, vectors, limit=5, weight=0.8):
    """Greedy MMR over normalized RRF relevance and cosine redundancy."""
    if not ranked:
        return []
    chosen, remaining = [], list(ranked)
    peak = ranked[0]["rrf"]
    while remaining and len(chosen) < limit:
        def objective(hit):
            redundancy = max((float(vectors[hit["chunk_id"]] @ vectors[c["chunk_id"]])
                              for c in chosen), default=0.0)
            return weight * hit["rrf"] / peak - (1-weight) * max(0, redundancy)
        best = max(remaining, key=objective)
        remaining.remove(best)
        chosen.append(best)
    return chosen


class Hybrid:
    def __init__(self, chunks, matrix):
        if matrix.ndim != 2 or len(matrix) != len(chunks) or not len(chunks):
            raise ValueError("Check chunks.json and embeddings.npy counts.")
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
            raise ValueError("Expected normalized vectors.")
        self.docs = {c["chunk_id"]: c for c in chunks}
        if len(self.docs) != len(chunks):
            raise ValueError("Duplicate chunk IDs.")
        self.vectors = dict(zip(self.docs, matrix))
        self.lexical = BM25(chunks)

    def search(self, question, query_vector, dense_hits, threshold=0.35, limit=5):
        # Only use the same snapshot for the three retrieval inputs.
        for h in dense_hits:
            cid = h["chunk_id"]
            if cid not in self.docs or h["content"] != self.docs[cid]["content"]:
                raise ValueError("Qdrant and chunks.json disagree. Check the index snapshot.")
            if abs(float(self.vectors[cid] @ query_vector) - h["score"]) > 1e-4:
                raise ValueError("Dense score mismatch. Check the vectors and model.")
        lexical = self.lexical.search(question, top_k=20)
        dense = [h for h in dense_hits if h["score"] >= threshold]
        terms = identifiers(question)
        ranked = []
        for hit in fuse(lexical, dense, top_k=40):
            cid = hit["chunk_id"]
            doc = self.docs[cid]
            cosine = float(self.vectors[cid] @ query_vector)
            exact = terms.intersection(re.findall(r"\b\w+\b", doc["content"]))
            if cosine < threshold and not exact:
                continue
            # generator.show_sources expects cosine, never an RRF score.
            ranked.append(dict(doc, score=cosine, rrf=hit["score"], exact=sorted(exact)))
        return diversify(ranked, self.vectors, limit=limit)


def ask_def(repo, chunks, symbol):
    matches, skipped = locate(repo, chunks, symbol)
    if skipped:
        print(f"Skipped {len(skipped)} unreadable or unsupported Python files.")
    if not matches:
        print("No matching definition in the Python files parsed.")
    for path, name, line, end, _ in matches:
        print(f"{name}  {path}  lines {line}-{end}")
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Never call Gemini")
    parser.add_argument("--query", help="Run a single question")
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    chunks = json.loads(DATA.read_text(encoding="utf-8"))
    engine = db = model = client = None
    print("RepoMind | Click | /def Command.parse_args | exit")
    print("Local evidence only" if args.local else
          "Hybrid questions and selected excerpts go to Gemini. Use --local to opt out.")
    with ExitStack() as stack:
        while True:
            try:
                query = (args.query if args.query is not None else input("\nAsk: ")).strip()
                if query.lower() in ("exit", "quit"):
                    break
                if not query:
                    if args.query is not None:
                        break
                    continue
                start = time.perf_counter()
                symbol = symbol_query(query)
                if symbol:
                    print("Route: Python AST (local)")
                    ask_def(REPO, chunks, symbol)
                elif query.startswith("/def"):
                    print("Usage: /def Command.parse_args")
                else:
                    if engine is None:
                        from backend.embeddings import load_embedding_model, generate_embedding
                        from backend.vector_store import initialize_database
                        from backend.qdrant_retriever import qdrant_search
                        from backend.retriever import SIMILARITY_THRESHOLD
                        model = load_embedding_model()
                        matrix = np.load(DATA.with_name("embeddings.npy"), allow_pickle=False)
                        engine = Hybrid(chunks, matrix)
                        db = initialize_database()
                        stack.callback(db.close)
                    t = time.perf_counter()
                    q = generate_embedding(model, query)
                    dense = qdrant_search(db, q, top_k=20, threshold=SIMILARITY_THRESHOLD)
                    hits = engine.search(query, q, dense, SIMILARITY_THRESHOLD)
                    print(f"Route: BM25 + Qdrant + RRF + MMR | {(time.perf_counter()-t)*1000:.1f} ms")
                    for i, h in enumerate(hits, 1):
                        print(f"[{i}] {h['chunk_id']} lines {h['start_line']}-{h['end_line']} "
                              f"cosine={h['score']:.3f} RRF={h['rrf']:.5f} exact={h['exact']}")
                        if args.local:
                            print(h["content"][:350])
                    if not hits:
                        print("No qualifying evidence. Skipped generation.")
                    elif not args.local:
                        if client is None:
                            from backend.generator import SYSTEM, generate_streaming_answer
                            from google import genai
                            from google.genai import types, errors
                            names = [os.getenv(key, "").strip().removeprefix("models/")
                                     for key in ("GEMINI_MODEL", "GEMINI_FALLBACK_MODEL")]
                            names = list(dict.fromkeys(n for n in names if n))
                            key = os.getenv("GEMINI_API_KEY")
                            if not key or not names:
                                raise SystemExit("Configure .env or use --local.")
                            config = types.GenerateContentConfig(system_instruction=SYSTEM)
                            options = types.HttpOptions(timeout=int(os.getenv("GEMINI_TIMEOUT_MS","12000")),
                                                        retry_options=types.HttpRetryOptions(attempts=1))
                            client = genai.Client(api_key=key, http_options=options)
                            stack.callback(client.close)
                        status = generate_streaming_answer(client, names, query, hits, config, errors.APIError)
                        print("Status:", status)
                print(f"Elapsed {time.perf_counter()-start:.2f} s")
            except (KeyboardInterrupt, EOFError):
                print("Stopped. Any partial response is incomplete.")
                break
            if args.query is not None:
                break


if __name__ == "__main__":
    main()

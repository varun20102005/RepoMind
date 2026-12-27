from pathlib import Path
import json
import time

import numpy as np

from backend.embeddings import (
    load_embedding_model,
    generate_embedding
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

SIMILARITY_THRESHOLD = 0.35
TOP_K = 5


def load_vector_data(owner, repo_name):

    repo_path = DATA_DIR / owner / repo_name

    embedding_path = repo_path / "embeddings.npy"
    chunks_path = repo_path / "chunks.json"

    if not embedding_path.exists():
        raise FileNotFoundError("Embeddings file not found")

    if not chunks_path.exists():
        raise FileNotFoundError("Chunks file not found")

    embeddings = np.load(
        embedding_path,
        allow_pickle=False
    )

    with open(
        chunks_path,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("Invalid embedding matrix")

    if len(embeddings) != len(chunks):
        raise ValueError("Embedding and chunk count mismatch")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1
    ):
        raise ValueError("Embeddings are not normalized")

    print("\nVector data loaded successfully")

    print("Total embeddings:", len(embeddings))
    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    return embeddings, chunks


def cosine_similarity(vector_a, vector_b):

    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Zero magnitude vector")

    return np.dot(vector_a, vector_b) / (
        magnitude_a * magnitude_b
    )


def calculate_similarity(query_embedding, embeddings):

    if query_embedding.shape != (embeddings.shape[1],):
        raise ValueError("Embedding dimensions mismatch")

    return embeddings @ query_embedding


def filter_results(
    scores,
    threshold=SIMILARITY_THRESHOLD,
    top_k=TOP_K
):

    if not -1 <= threshold <= 1:
        raise ValueError("Threshold must be between -1 and 1")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    valid_indices = np.where(scores >= threshold)[0]

    sorted_indices = valid_indices[
        np.argsort(-scores[valid_indices])
    ]

    return sorted_indices[:top_k]


def semantic_search(
    query,
    model,
    embeddings,
    chunks,
    top_k=TOP_K,
    threshold=SIMILARITY_THRESHOLD
):

    if not query.strip():
        raise ValueError("Query cannot be empty")

    start_time = time.perf_counter()

    query_embedding = generate_embedding(
        model,
        query
    )

    embedding_end = time.perf_counter()

    scores = calculate_similarity(
        query_embedding,
        embeddings
    )

    top_indices = filter_results(
        scores,
        threshold,
        top_k
    )

    results = []

    for index in top_indices:

        chunk = chunks[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "file_path": chunk["file_path"],
            "start_line": chunk["start_line"],
            "end_line": chunk["end_line"],
            "content": chunk["content"],
            "score": float(scores[index])
        })

    end_time = time.perf_counter()

    embedding_time = (
        embedding_end - start_time
    ) * 1000

    retrieval_time = (
        end_time - embedding_end
    ) * 1000

    total_time = (
        end_time - start_time
    ) * 1000

    print("\n----- Retrieval Statistics -----")

    print("Vectors searched:", len(scores))

    print("Similarity threshold:", threshold)

    print("Highest similarity:", round(float(scores.max()), 4))

    print(
        "Chunks above threshold:",
        int(np.sum(scores >= threshold))
    )

    print("Results returned:", len(results))

    print(f"Embedding time: {embedding_time:.2f} ms")

    print(f"Retrieval time: {retrieval_time:.2f} ms")

    print(f"Total time: {total_time:.2f} ms")

    return results


def display_results(results):

    if not results:

        print("\n----- RepoMind -----")

        print(
            "I could not find sufficiently relevant "
            "information in this repository."
        )

        print(
            "Try rephrasing your question or asking "
            "about the repository's functionality."
        )

        return

    print("\n----- Search Results -----")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")

        print("File:", result["file_path"])

        print("Chunk ID:", result["chunk_id"])

        print(
            "Lines:",
            result["start_line"],
            "-",
            result["end_line"]
        )

        print(
            "Similarity score:",
            round(result["score"], 4)
        )

        print("\nContent preview:")

        print(result["content"][:500])

        print("-" * 60)


if __name__ == "__main__":

    model = load_embedding_model()

    embeddings, chunks = load_vector_data(
        "pallets",
        "click"
    )

    print("\nRepoMind Semantic Search")

    print("Similarity threshold:", SIMILARITY_THRESHOLD)

    print("Type 'exit' to stop.")

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Please enter a valid question")
            continue

        results = semantic_search(
            query,
            model,
            embeddings,
            chunks
        )

        display_results(results)
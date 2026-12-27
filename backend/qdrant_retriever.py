import time

from backend.embeddings import (
    load_embedding_model,
    generate_embedding
)

from backend.vector_store import (
    initialize_database,
    search_similar_points
)

from backend.retriever import (
    display_results,
    SIMILARITY_THRESHOLD,
    TOP_K
)


def qdrant_search(
    client,
    query_embedding,
    top_k=TOP_K,
    threshold=SIMILARITY_THRESHOLD
):

    points = search_similar_points(
        client,
        query_embedding,
        top_k=top_k,
        threshold=threshold
    )

    results = []

    for point in points:

        payload = point.payload

        results.append({
            "chunk_id": payload["chunk_id"],
            "file_path": payload["file_path"],
            "start_line": payload["start_line"],
            "end_line": payload["end_line"],
            "content": payload["content"],
            "score": float(point.score)
        })

    return results


def search_repository(client, model, query):

    if not query.strip():
        raise ValueError("Query cannot be empty")

    start_time = time.perf_counter()

    query_embedding = generate_embedding(
        model,
        query
    )

    embedding_end = time.perf_counter()

    results = qdrant_search(
        client,
        query_embedding
    )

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

    print("\n----- Qdrant Retrieval Statistics -----")

    print("Results returned:", len(results))

    print("Threshold:", SIMILARITY_THRESHOLD)

    print(f"Embedding time: {embedding_time:.3f} ms")

    print(f"Retrieval time: {retrieval_time:.3f} ms")

    print(f"Total time: {total_time:.3f} ms")

    return results


if __name__ == "__main__":

    model = load_embedding_model()

    client = initialize_database()

    try:

        print("\nRepoMind Qdrant Search")

        print("Type 'exit' to stop.")

        while True:

            query = input(
                "\nEnter your question: "
            ).strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            results = search_repository(
                client,
                model,
                query
            )

            display_results(results)

    except (KeyboardInterrupt, EOFError):

        print("\nSearch stopped.")

    finally:

        client.close()
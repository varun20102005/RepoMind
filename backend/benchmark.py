import time
import statistics

from backend.embeddings import (
    load_embedding_model,
    generate_embedding
)

from backend.retriever import (
    load_vector_data,
    calculate_similarity,
    filter_results,
    TOP_K,
    SIMILARITY_THRESHOLD
)

from backend.vector_store import initialize_database

from backend.qdrant_retriever import qdrant_search


QUERIES = [
    "How does Click handle command line arguments?",
    "How does Click display progress bars?",
    "How are exceptions and errors handled?",
    "How can a user enter a password without displaying it?",
    "How can I create a command group in Click?",
    "How does a neural network perform backpropagation?",
    "What is the capital of France?",
    "How does Click handle file input?",
    "How can I define a command line option?",
    "What is machine learning?"
]


REPETITIONS = 10


def numpy_search(query_embedding, embeddings, chunks):

    scores = calculate_similarity(
        query_embedding,
        embeddings
    )

    indices = filter_results(
        scores,
        threshold=SIMILARITY_THRESHOLD,
        top_k=TOP_K
    )

    results = []

    for index in indices:

        chunk = chunks[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "file_path": chunk["file_path"],
            "start_line": chunk["start_line"],
            "end_line": chunk["end_line"],
            "content": chunk["content"],
            "score": float(scores[index])
        })

    return results


def measure_latency(function, *args):

    start = time.perf_counter()

    results = function(*args)

    elapsed = (time.perf_counter() - start) * 1000

    return results, elapsed


def calculate_agreement(numpy_results, qdrant_results):

    numpy_ids = {
        result["chunk_id"]
        for result in numpy_results
    }

    qdrant_ids = {
        result["chunk_id"]
        for result in qdrant_results
    }

    if not numpy_ids and not qdrant_ids:
        return 100.0

    common = numpy_ids.intersection(qdrant_ids)

    total = max(len(numpy_ids), len(qdrant_ids))

    return len(common) / total * 100


def score_difference(numpy_results, qdrant_results):

    numpy_scores = {
        result["chunk_id"]: result["score"]
        for result in numpy_results
    }

    qdrant_scores = {
        result["chunk_id"]: result["score"]
        for result in qdrant_results
    }

    common_ids = numpy_scores.keys() & qdrant_scores.keys()

    if not common_ids:
        return None

    differences = [
        abs(numpy_scores[key] - qdrant_scores[key])
        for key in common_ids
    ]

    return max(differences)


def run_benchmark():

    model = load_embedding_model()

    embeddings, chunks = load_vector_data(
        "pallets",
        "click"
    )

    client = initialize_database()

    numpy_times = []
    qdrant_times = []
    agreements = []
    differences = []

    try:

        for number, query in enumerate(QUERIES, start=1):

            print("\n" + "=" * 60)

            print(f"Query {number}: {query}")

            query_embedding = generate_embedding(
                model,
                query
            )

            numpy_search(
                query_embedding,
                embeddings,
                chunks
            )

            qdrant_search(
                client,
                query_embedding
            )

            query_numpy_times = []
            query_qdrant_times = []

            for iteration in range(REPETITIONS):

                if iteration % 2 == 0:

                    numpy_results, numpy_time = measure_latency(
                        numpy_search,
                        query_embedding,
                        embeddings,
                        chunks
                    )

                    qdrant_results, qdrant_time = measure_latency(
                        qdrant_search,
                        client,
                        query_embedding
                    )

                else:

                    qdrant_results, qdrant_time = measure_latency(
                        qdrant_search,
                        client,
                        query_embedding
                    )

                    numpy_results, numpy_time = measure_latency(
                        numpy_search,
                        query_embedding,
                        embeddings,
                        chunks
                    )

                query_numpy_times.append(numpy_time)
                query_qdrant_times.append(qdrant_time)

            numpy_median = statistics.median(
                query_numpy_times
            )

            qdrant_median = statistics.median(
                query_qdrant_times
            )

            agreement = calculate_agreement(
                numpy_results,
                qdrant_results
            )

            difference = score_difference(
                numpy_results,
                qdrant_results
            )

            numpy_times.extend(query_numpy_times)
            qdrant_times.extend(query_qdrant_times)

            agreements.append(agreement)

            if difference is not None:
                differences.append(difference)

            print(f"NumPy latency: {numpy_median:.4f} ms")

            print(f"Qdrant latency: {qdrant_median:.4f} ms")

            print("NumPy results:", len(numpy_results))

            print("Qdrant results:", len(qdrant_results))

            print(f"Result agreement: {agreement:.2f}%")

            if difference is not None:
                print(f"Maximum score difference: {difference:.8f}")

        print("\n" + "=" * 60)

        print("FINAL BENCHMARK REPORT")

        print("=" * 60)

        print("Total queries:", len(QUERIES))

        print("Repetitions per query:", REPETITIONS)

        print("Total vectors:", len(embeddings))

        print(
            "NumPy average latency:",
            round(statistics.mean(numpy_times), 4),
            "ms"
        )

        print(
            "Qdrant average latency:",
            round(statistics.mean(qdrant_times), 4),
            "ms"
        )

        print(
            "NumPy median latency:",
            round(statistics.median(numpy_times), 4),
            "ms"
        )

        print(
            "Qdrant median latency:",
            round(statistics.median(qdrant_times), 4),
            "ms"
        )

        print(
            "Average result agreement:",
            round(statistics.mean(agreements), 2),
            "%"
        )

        if differences:

            print(
                "Maximum score difference:",
                round(max(differences), 8)
            )

    finally:

        client.close()


if __name__ == "__main__":

    run_benchmark()
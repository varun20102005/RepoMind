from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct
)

from backend.retriever import load_vector_data


BASE_DIR = Path(__file__).resolve().parent.parent

QDRANT_PATH = BASE_DIR / "data" / "qdrant"

COLLECTION_NAME = "pallets_click"

VECTOR_SIZE = 384

BATCH_SIZE = 100


def initialize_database():

    QDRANT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = QdrantClient(
        path=str(QDRANT_PATH)
    )

    print("\nQdrant database initialized")

    print("Storage path:", QDRANT_PATH)

    return client


def create_collection(client):

    if client.collection_exists(COLLECTION_NAME):

        print("Collection already exists")

        info = client.get_collection(
            collection_name=COLLECTION_NAME
        )

        config = info.config.params.vectors

        if (
            config.size != VECTOR_SIZE
            or config.distance != Distance.COSINE
        ):
            raise ValueError(
                "Existing collection configuration mismatch"
            )

        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )

    print("Collection created successfully")

    print("Collection name:", COLLECTION_NAME)


def insert_embeddings(client, embeddings, chunks):

    if len(embeddings) != len(chunks):

        raise ValueError(
            "Embedding and chunk count mismatch"
        )

    if embeddings.shape[1] != VECTOR_SIZE:

        raise ValueError(
            "Embedding dimension mismatch"
        )

    total_points = len(chunks)

    print("\nInserting vectors into Qdrant...")

    for start in range(0, total_points, BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            total_points
        )

        points = []

        for index in range(start, end):

            chunk = chunks[index]

            point = PointStruct(
                id=index,
                vector=embeddings[index].tolist(),
                payload=chunk
            )

            points.append(point)

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        print(
            f"Inserted {end}/{total_points} points"
        )

    print("\nAll embeddings inserted successfully")


def collection_statistics(client):

    info = client.get_collection(
        collection_name=COLLECTION_NAME
    )

    count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    )

    print("\n----- Collection Statistics -----")

    print("Collection:", COLLECTION_NAME)

    print("Total points:", count.count)

    print(
        "Vector dimensions:",
        info.config.params.vectors.size
    )

    print(
        "Distance metric:",
        info.config.params.vectors.distance
    )

    print("Collection status:", info.status)

    return count.count


def retrieve_sample_point(client):

    records = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[0],
        with_payload=True,
        with_vectors=True
    )

    if not records:
        raise ValueError("Sample point not found")

    point = records[0]

    print("\n----- Sample Point -----")

    print("Point ID:", point.id)

    print("Vector dimensions:", len(point.vector))

    print("First 10 values:", point.vector[:10])

    print("File:", point.payload["file_path"])

    print(
        "Lines:",
        point.payload["start_line"],
        "-",
        point.payload["end_line"]
    )

    print("Chunk ID:", point.payload["chunk_id"])

    print("\nContent preview:")

    print(point.payload["content"][:300])


def search_similar_points(
    client,
    query_embedding,
    top_k=5,
    threshold=0.35
):

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=top_k,
        score_threshold=threshold,
        with_payload=True,
        with_vectors=False
    )

    return response.points


if __name__ == "__main__":

    client = initialize_database()

    try:

        create_collection(client)

        embeddings, chunks = load_vector_data(
            "pallets",
            "click"
        )

        insert_embeddings(
            client,
            embeddings,
            chunks
        )

        total_points = collection_statistics(client)

        if total_points != len(chunks):

            raise ValueError(
                "Database point count mismatch"
            )

        retrieve_sample_point(client)

        print("\nDatabase verification successful")

    finally:

        client.close()
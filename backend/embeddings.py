from pathlib import Path
import json

import numpy as np
import os

from backend.ingestion import (
    clone_repository,
    load_repository_files
)

from backend.chunking import chunk_repository
from backend.tokenization import MODEL_NAME, cached_model


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


class MiniLM:
    """Local all-MiniLM-L6-v2 ONNX export with masked mean pooling."""
    max_seq_length = 256

    def __init__(self, folder):
        import onnxruntime as ort
        from backend.tokenization import tokenizer
        from tokenizers import Tokenizer
        ort.disable_telemetry_events()
        self.tokenizer = tokenizer
        self.batch_tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.batch_tokenizer.enable_truncation(max_length=self.max_seq_length)
        self.batch_tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(folder / "model.onnx"), options,
                                           providers=["CPUExecutionProvider"])

    def encode(self, texts, batch_size=16, **kwargs):
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        rows = []
        step = min(batch_size, 4)
        for offset in range(0, len(texts), step):
            encoded = self.batch_tokenizer.encode_batch(texts[offset:offset+step])
            fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
            batch = {i.name: np.asarray([getattr(row, fields[i.name]) for row in encoded], dtype=np.int64)
                     for i in self.session.get_inputs()}
            hidden = self.session.run(None, batch)[0]
            # L2 normalization cancels the mean denominator.
            pooled = (hidden * batch["attention_mask"][:, :, None].astype("float32")).sum(1)
            rows.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        matrix = np.concatenate(rows)
        return matrix[0] if single else matrix


def load_embedding_model():
    if os.getenv("REPOMIND_MINILM_DIR"):
        return MiniLM(Path(os.environ["REPOMIND_MINILM_DIR"]))
    from sentence_transformers import SentenceTransformer

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        cached_model(MODEL_NAME),
        device="cpu"
    )

    print("Embedding model loaded successfully")

    print(
        "Embedding dimensions:",
        model.get_embedding_dimension()
    )

    print(
        "Maximum sequence length:",
        model.max_seq_length
    )

    return model


def generate_embedding(model, text):

    embedding = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embedding


def validate_chunks(model, chunks):

    oversized_chunks = []

    for chunk in chunks:

        token_ids = model.tokenizer.encode(
            chunk["content"],
            add_special_tokens=True,
            truncation=False
        )

        if len(token_ids) > model.max_seq_length:

            oversized_chunks.append(
                chunk["chunk_id"]
            )

    if oversized_chunks:

        raise ValueError(
            f"{len(oversized_chunks)} chunks exceed "
            f"the model limit. Examples: "
            f"{oversized_chunks[:5]}"
        )

    print("All chunks within model token limit")


def generate_chunk_embeddings(model, chunks):

    if not chunks:
        raise ValueError("No chunks available")

    texts = [
        chunk["content"]
        for chunk in chunks
    ]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings


def embedding_statistics(embeddings):

    print("\n----- Embedding Statistics -----")

    print("Total embeddings:", embeddings.shape[0])

    print("Dimensions:", embeddings.shape[1])

    print("Matrix shape:", embeddings.shape)

    print("Data type:", embeddings.dtype)

    print("Total numerical values:", embeddings.size)

    print(
        "Memory usage:",
        round(embeddings.nbytes / (1024 ** 2), 2),
        "MiB"
    )

    print(
        "First 10 values:",
        embeddings[0][:10]
    )

    print(
        "First vector magnitude:",
        np.linalg.norm(embeddings[0])
    )


def save_embeddings(embeddings, chunks, repository):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    repo_data_dir = (
        DATA_DIR
        / repository.parent.name
        / repository.name
    )

    repo_data_dir.mkdir(parents=True, exist_ok=True)

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Embedding and chunk counts do not match"
        )

    np.save(
        repo_data_dir / "embeddings.npy",
        embeddings
    )

    with open(
        repo_data_dir / "chunks.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nEmbeddings saved successfully")

    print("Storage location:", repo_data_dir)


if __name__ == "__main__":

    model = load_embedding_model()

    sample_text = "RepoMind is an intelligent AI application."

    sample_embedding = generate_embedding(
        model,
        sample_text
    )

    print("\n----- Sample Embedding -----")

    print("Text:", sample_text)

    print("Vector shape:", sample_embedding.shape)

    print("First 10 values:", sample_embedding[:10])

    print(
        "Vector magnitude:",
        np.linalg.norm(sample_embedding)
    )

    url = input(
        "\nEnter GitHub repository URL: "
    ).strip()

    repository = clone_repository(url)

    documents = load_repository_files(repository)

    chunks = chunk_repository(documents)

    print("\nTotal chunks:", len(chunks))

    validate_chunks(model, chunks)

    embeddings = generate_chunk_embeddings(
        model,
        chunks
    )

    embedding_statistics(embeddings)

    save_embeddings(
        embeddings,
        chunks,
        repository
    )
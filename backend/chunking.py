import ast
from bisect import bisect_left, bisect_right

from backend.ingestion import (
    clone_repository,
    load_repository_files
)

from backend.tokenization import tokenizer


CHUNK_SIZE = 200
CHUNK_OVERLAP = 40


def chunk_document(
    document,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")

    content = document["content"]

    encoded = tokenizer(
        content,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    boundaries = []
    if document.get("extension") == ".py" and len(token_ids) > chunk_size:
        try:
            tree = ast.parse(content)
            starts = [0]
            starts.extend(i+1 for i,c in enumerate(content) if c == "\n")
            positions = [a for a,b in offsets]
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    line = min([node.lineno]+[d.lineno for d in node.decorator_list])
                    boundaries.append(bisect_left(positions, starts[line-1]))
            boundaries.sort()
        except (SyntaxError, ValueError, RecursionError):
            boundaries = []

    chunks = []

    start = 0
    chunk_index = 0

    while start < len(token_ids):

        end = min(start + chunk_size, len(token_ids))

        # End at a nearby declaration when possible. Fall back to overlapping
        # windows for long bodies or malformed code.
        aligned = False
        if boundaries and end < len(token_ids):
            i = bisect_right(boundaries, end)
            if i and boundaries[i-1] >= start + max(1,chunk_size//3):
                end, aligned = boundaries[i-1], True

        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        chunk_text = content[start_char:end_char]

        start_line = content.count(
            "\n", 0, start_char
        ) + 1

        end_line = content.count(
            "\n", 0, end_char
        ) + 1

        chunk = {
            "chunk_id": (
                f"{document['file_path']}:{chunk_index}"
            ),
            "file_path": document["file_path"],
            "extension": document["extension"],
            "chunk_index": chunk_index,
            "content": chunk_text,
            "token_count": end - start,
            "start_token": start,
            "end_token": end,
            "start_line": start_line,
            "end_line": end_line,
            "start_char": start_char,
            "end_char": end_char
        }

        chunks.append(chunk)

        if end == len(token_ids):
            break

        start = end if aligned else end - overlap

        chunk_index += 1

    return chunks


def chunk_repository(documents):

    all_chunks = []

    for document in documents:

        chunks = chunk_document(document)

        all_chunks.extend(chunks)

    return all_chunks


def chunk_statistics(chunks):

    if not chunks:
        print("No chunks generated")
        return

    token_counts = [
        chunk["token_count"]
        for chunk in chunks
    ]

    total_tokens = sum(token_counts)

    print("\n----- Chunk Statistics -----")

    print("Total chunks:", len(chunks))

    print("Chunk size:", CHUNK_SIZE)

    print("Chunk overlap:", CHUNK_OVERLAP)

    print("Maximum tokens:", max(token_counts))

    print("Minimum tokens:", min(token_counts))

    print(
        "Average tokens:",
        round(total_tokens / len(chunks), 2)
    )

    print(
        "Total tokens including overlap:",
        total_tokens
    )


if __name__ == "__main__":

    url = input("Enter GitHub repository URL: ").strip()

    repository = clone_repository(url)

    documents = load_repository_files(repository)

    chunks = chunk_repository(documents)

    chunk_statistics(chunks)

    print("\n----- Sample Chunks -----")

    for chunk in chunks[:3]:

        print("\nChunk ID:", chunk["chunk_id"])

        print("File:", chunk["file_path"])

        print("Tokens:", chunk["token_count"])

        print(
            "Lines:",
            chunk["start_line"],
            "-",
            chunk["end_line"]
        )

        print("Content preview:")

        print(chunk["content"][:300])

        print("-" * 50)
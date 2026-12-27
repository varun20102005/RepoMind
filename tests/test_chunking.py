import pytest

from backend.chunking import chunk_document
from backend.tokenization import tokenizer


def create_document(content):

    return {
        "file_path": "sample.py",
        "extension": ".py",
        "content": content
    }


def test_chunk_size():

    document = create_document("hello " * 1000)

    chunks = chunk_document(document)

    assert len(chunks) > 0

    assert all(
        chunk["token_count"] <= 200
        for chunk in chunks
    )


def test_overlap():

    document = create_document("hello " * 500)

    chunks = chunk_document(document)

    assert chunks[0]["start_token"] == 0
    assert chunks[1]["start_token"] == 160

    assert (
        chunks[0]["end_token"]
        - chunks[1]["start_token"]
    ) == 40


def test_small_document():

    document = create_document("Hello world")

    chunks = chunk_document(document)

    assert len(chunks) == 1


def test_empty_document():

    document = create_document("")

    chunks = chunk_document(document)

    assert len(chunks) == 0


def test_invalid_overlap():

    document = create_document("hello world")

    with pytest.raises(ValueError):

        chunk_document(
            document,
            chunk_size=200,
            overlap=200
        )


def test_original_content_preserved():

    document = create_document(
        "def HelloWorld():\n    return 'Success'"
    )

    chunks = chunk_document(document)

    assert chunks[0]["content"] == document["content"]


def test_no_missing_tokens():

    document = create_document("hello " * 550)

    chunks = chunk_document(document)

    assert len(chunks) == 4
    assert chunks[0]["start_token"] == 0
    assert chunks[-1]["end_token"] == 550

    for previous, current in zip(chunks, chunks[1:]):

        assert current["start_token"] <= previous["end_token"]


def test_embedding_token_limit():

    document = create_document(
        (
            "def calculateTotalPrice(value):\n"
            "    return value * 100\n"
        ) * 100
    )

    chunks = chunk_document(document)

    assert len(chunks) > 0

    for chunk in chunks:

        token_ids = tokenizer.encode(
            chunk["content"],
            add_special_tokens=True,
            truncation=False
        )

        assert len(token_ids) <= 256

def test_ast_keeps_decorated_declarations_together():
    content = "".join(f"@decorator\ndef run_{i}():\n    return {i}\n" for i in range(30))
    parts = chunk_document(create_document(content), 60, 10)
    assert len(parts) > 1
    assert all(p["content"].startswith("@decorator") for p in parts)
    assert all(a["end_token"] == b["start_token"] for a,b in zip(parts,parts[1:]))
    assert parts[-1]["end_token"] == len(tokenizer.encode(content,add_special_tokens=False))

import os
from pathlib import Path
from backend.ingestion import (
    clone_repository,
    load_repository_files
)


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def cached_model(name):
    """Use an installed snapshot when available, avoiding unnecessary network checks."""
    from huggingface_hub import try_to_load_from_cache
    from pathlib import Path
    config = try_to_load_from_cache(name, "config.json")
    if isinstance(config, str):
        folder = Path(config).parent
        if all((folder / file).is_file() for file in ("model.safetensors", "tokenizer.json")):
            return str(folder)
    return name


class LocalTokenizer:
    """Keep chunk offsets untruncated even if the exported tokenizer has defaults."""
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.engine = Tokenizer.from_file(str(path))
        self.engine.no_padding()
        self.engine.no_truncation()

    def __call__(self, text, *, add_special_tokens=False, **kwargs):
        row = self.engine.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": row.ids, "offset_mapping": row.offsets}

    def encode(self, text, *, add_special_tokens=True, **kwargs):
        return self.engine.encode(text, add_special_tokens=add_special_tokens).ids

    def tokenize(self, text):
        return self.engine.encode(text, add_special_tokens=False).tokens

    def convert_tokens_to_ids(self, tokens):
        return [self.engine.token_to_id(t) for t in tokens]


if os.getenv("REPOMIND_MINILM_DIR"):
    tokenizer = LocalTokenizer(Path(os.environ["REPOMIND_MINILM_DIR"]) / "tokenizer.json")
else:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cached_model(MODEL_NAME))


def tokenize_text(text):

    tokens = tokenizer.tokenize(text)

    return tokens


def convert_tokens_to_ids(tokens):

    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    return token_ids


def count_tokens(text):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )

    return len(token_ids)


def repository_token_statistics(documents):

    total_tokens = 0
    largest_file = None
    largest_token_count = 0
    files_above_limit = 0

    for document in documents:

        token_count = count_tokens(document["content"])

        total_tokens += token_count

        if token_count > 254:
            files_above_limit += 1

        if token_count > largest_token_count:
            largest_token_count = token_count
            largest_file = document["file_path"]

    average_tokens = (
        total_tokens / len(documents)
        if documents else 0
    )

    print("\n----- Token Statistics -----")

    print("Total files:", len(documents))
    print("Total tokens:", total_tokens)

    print(
        "Average tokens per file:",
        round(average_tokens, 2)
    )

    print("Largest file:", largest_file)

    print(
        "Largest file token count:",
        largest_token_count
    )

    print(
        "Files exceeding 254 content tokens:",
        files_above_limit
    )


if __name__ == "__main__":

    sample_text = "RepoMind is an intelligent AI application."

    tokens = tokenize_text(sample_text)

    token_ids = convert_tokens_to_ids(tokens)

    print("----- Tokenization Example -----")

    print("Original text:", sample_text)
    print("Tokens:", tokens)
    print("Token IDs:", token_ids)
    print("Token count:", len(tokens))

    url = input("\nEnter GitHub repository URL: ").strip()

    repository = clone_repository(url)

    documents = load_repository_files(repository)

    repository_token_statistics(documents)
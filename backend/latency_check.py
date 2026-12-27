"""Optional live comparison. Each model receives the same public Click excerpts."""
import os
from pathlib import Path
from time import perf_counter


def main():
    from dotenv import load_dotenv
    from backend.generator import SYSTEM, build_prompt
    from backend.embeddings import load_embedding_model
    from backend.qdrant_retriever import search_repository
    from backend.vector_store import initialize_database
    from google import genai
    from google.genai import types
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
    models = dict.fromkeys(value.strip().removeprefix("models/") for value in (
        os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.7-flash")) if value.strip())
    query = "How does Click display progress bars? Explain with an example."
    embedder = load_embedding_model()
    database = initialize_database()
    try:
        hits = search_repository(database, embedder, query)
    finally:
        database.close()
    if not hits:
        raise SystemExit("No passages retrieved. No requests sent.")
    prompt = build_prompt(query, hits)
    config = types.GenerateContentConfig(system_instruction=SYSTEM)
    options = types.HttpOptions(timeout=int(os.getenv("GEMINI_TIMEOUT_MS", "12000")),
                                retry_options=types.HttpRetryOptions(attempts=1))
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=options)
    try:
        for model in models:
            start = perf_counter()
            first = None
            state = "stream ended"
            try:
                stream = client.models.generate_content_stream(
                    model=model, contents=prompt, config=config
                )
                try:
                    for chunk in stream:
                        if first is None and (chunk.text or "").strip():
                            first = perf_counter() - start
                finally:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        close()
            except Exception as error:
                state = str(getattr(error, "code", type(error).__name__))
            elapsed = perf_counter() - start
            wait = f"{first:.2f}s" if first is not None else "none"
            print(f"{model} | first text {wait} | elapsed {elapsed:.2f}s | {state}")
    finally:
        client.close()


if __name__ == "__main__":
    main()

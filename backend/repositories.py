"""Versioned indexes for public GitHub repositories. Run with python -m backend.repositories."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from uuid import uuid4
from urllib.parse import quote

import numpy as np
from backend.workspace import current

BASE = Path(__file__).resolve().parents[1] / "data" / "multi"
VECTOR_PROFILE = "MiniLM-L6-v2:200:40:v1"
MANIFEST_PROFILE = VECTOR_PROFILE + ":manifests-v2"
PROFILE = MANIFEST_PROFILE + ":python-ast-v1"
MANIFESTS = {"requirements.txt", "pyproject.toml"}
EXT = set(".py .js .jsx .ts .tsx .vue .svelte .java .cpp .c .h .html .css .md .sql .json .yaml .yml .go .rs".split())
IGNORE = set("node_modules venv dist build vendor target __pycache__ package-lock.json credentials.json secrets.json".split())


def base():
    user = current.get()
    return BASE / "accounts" / ("user_" + user) if user else BASE


def slug(value):
    value = value.strip().rstrip("/").removesuffix(".git")
    match = re.fullmatch(r"(?:https://github\.com/)?([a-zA-Z0-9-]+)/([a-zA-Z0-9_.-]+)", value)
    if not match or match[2] in {".", ".."}:
        raise ValueError("Use owner/repo or https://github.com/owner/repo")
    return "/".join(match.groups()).lower()


def key(name):
    return "repo_" + hashlib.sha256(name.encode()).hexdigest()[:24]


def git(path, *args, payload=None):
    proc = subprocess.run(["git", "-C", str(path), "-c", "credential.helper=",
                           "-c", "core.longpaths=true",
                           "-c", "core.hooksPath=" + str(path / "disabled-hooks"),
                           *args], input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=240)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-600:])
    return proc.stdout


def read_tree(path, commit):
    # No checkout, imports or repository scripts. Read regular Git blobs only.
    records = []
    size = 0
    for row in git(path, "ls-tree", "-rlz", commit).split(b"\0"):
        if not row:
            continue
        header, raw = row.split(b"\t", 1)
        mode, _, oid, length = header.split()
        if mode not in (b"100644", b"100755") or int(length) > 500000:
            continue
        try:
            name = raw.decode("utf8")
        except UnicodeError:
            continue
        if not name.isprintable() or any(p.startswith(".") or p.lower() in IGNORE for p in name.split("/")):
            continue
        if Path(name).suffix.lower() not in EXT and Path(name).name not in MANIFESTS:
            continue
        size += int(length)
        if size > 32_000_000 or len(records) >= 10000:
            raise ValueError("Demo limit exceeded (32 MB or 10,000 eligible files).")
        records.append((name, oid))
    data = git(path, "cat-file", "--batch", payload=b"".join(oid+b"\n" for _,oid in records))
    docs, pos = {}, 0
    for name, oid in records:
        end = data.index(b"\n", pos)
        blob, kind, length = data[pos:end].split()
        if blob != oid or kind != b"blob":
            raise ValueError("Unexpected Git object")
        pos = end + 1
        raw = data[pos:pos+int(length)]
        pos += int(length)+1
        try:
            text = raw.decode("utf8")
        except UnicodeError:
            continue
        if text.strip() and "\0" not in text:
            docs[name] = {"oid": oid.decode(), "content": text}
    return docs


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else default


def write(path, obj):
    tmp = path.with_name(uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, path)


def registry():
    return read(base() / "registry.json", {"active": None, "repos": {}})


def active(state, given=None):
    name = slug(given) if given else state["active"]
    if name not in state["repos"]:
        raise ValueError("No matching index. Run add first.")
    return name


def folder(entry):
    return base() / entry["snapshot"]


@lru_cache(maxsize=1)
def embedder():
    from backend.embeddings import load_embedding_model
    return load_embedding_model()


def encode(chunks):
    from backend.embeddings import generate_chunk_embeddings, validate_chunks
    model = embedder()
    validate_chunks(model, chunks)
    return generate_chunk_embeddings(model, chunks)


def assemble(docs, previous, split, embed):
    old_docs, rows = {}, defaultdict(list)
    if previous and previous.get("profile") in (VECTOR_PROFILE, MANIFEST_PROFILE, PROFILE):
        path = folder(previous)
        old_docs = read(path / "files.json")
        chunks = read(path / "chunks.json")
        vectors = np.load(path / "vectors.npy", allow_pickle=False)
        if len(vectors) != len(chunks):
            raise ValueError("Index mismatch. Use refresh --full.")
        for c,v in zip(chunks, vectors):
            rows[c["file_path"]].append((c,v))
    kept, fresh = [], []
    for name, doc in sorted(docs.items()):
        migrate = (previous and previous.get("profile") != PROFILE
                   and name.endswith(".py") and len(rows[name]) > 1)
        if not migrate and old_docs.get(name, {}).get("oid") == doc["oid"]:
            kept.extend(rows[name])
        else:
            fresh.extend(split(dict(file_path=name, extension=Path(name).suffix.lower(),
                                    content=doc["content"])))
    if not kept and not fresh:
        raise ValueError("No indexable chunks. Previous index preserved.")
    chunks = [c for c,_ in kept] + fresh
    vectors = [v for _,v in kept]
    if fresh:
        vectors.extend(embed(fresh))
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(chunks), 384) or not np.allclose(np.linalg.norm(matrix, axis=1),1,atol=1e-4):
        raise ValueError("Unexpected embedding dimensions or normalization.")
    return chunks, matrix, len(fresh)


def store(path, collection, chunks, matrix):
    from qdrant_client import QdrantClient, models
    with closing(QdrantClient(path=str(path / "db"))) as db:
        db.create_collection(collection_name=collection, vectors_config=models.VectorParams(
            size=matrix.shape[1], distance=models.Distance.COSINE))
        for start in range(0,len(chunks),100):
            points = [models.PointStruct(id=i,vector=matrix[i].tolist(),payload=chunks[i])
                      for i in range(start,min(start+100,len(chunks)))]
            db.upsert(collection_name=collection,points=points,wait=True)
        if db.count(collection_name=collection, exact=True).count != len(chunks):
            raise ValueError("Incomplete Qdrant snapshot.")


def publish(state, name, commit, docs, chunks, matrix, fresh):
    # Publish the pointer last so a failed build cannot replace the working index.
    with tempfile.TemporaryDirectory(dir=base()) as temp:
        path = Path(temp)
        write(path / "files.json", docs)
        write(path / "chunks.json", chunks)
        np.save(path / "vectors.npy",matrix)
        store(path,key(name),chunks,matrix)
        dest = base() / (key(name)+"_"+uuid4().hex[:10])
        for attempt in range(4):
            try:
                path.rename(dest)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.05 * 2**attempt)
    entry = dict(snapshot=dest.name, profile=PROFILE, commit=commit, files=len(docs),
                 chunks=len(chunks), embedded=fresh, reused=len(chunks)-fresh,
                 extensions=dict(Counter(Path(f).suffix.lower() for f in docs)))
    updated = {"active": name, "repos": {**state["repos"], name:entry}}
    write(base() / "registry.json",updated)
    print(name, json.dumps(entry,indent=2))


def index(state, name, full=False):
    previous = state["repos"].get(name)
    path = base() / (key(name)+".git")
    path.mkdir(parents=True, exist_ok=True)
    if not (path/"HEAD").exists():
        git(path,"init","--bare")
    git(path,"fetch","--no-tags","--depth=1",f"https://github.com/{name}.git","HEAD")
    commit = git(path,"rev-parse","FETCH_HEAD").decode().strip()
    if not full and previous and previous["commit"] == commit and previous["profile"] == PROFILE:
        state["active"] = name
        write(base()/"registry.json",state)
        print(name,commit[:10],"unchanged. No embeddings generated.")
        return
    docs = read_tree(path,commit)
    from backend.chunking import chunk_document
    chunks, matrix, fresh = assemble(docs,None if full else previous,chunk_document,encode)
    publish(state,name,commit,docs,chunks,matrix,fresh)


def definitions(docs, symbol):
    from backend.definitions import find_in_source
    found, skipped = [], 0
    for path,doc in docs.items():
        if path.endswith(".py"):
            try:
                for qualified,a,b in find_in_source(doc["content"],symbol):
                    found.append((qualified,path,a,b))
            except (SyntaxError, RecursionError, ValueError):
                skipped += 1
    if skipped:
        print("Unparsed Python files:",skipped)
    from backend.syntax import lookup
    found.extend(lookup(docs, symbol))
    return found


def stream(query, hits):
    from dotenv import load_dotenv
    from google import genai
    from google.genai import errors, types
    from backend.generator import SYSTEM, generate_streaming_answer
    load_dotenv(BASE.parents[1]/".env")
    names = [os.getenv(k,"").strip().removeprefix("models/") for k in
             ("GEMINI_MODEL","GEMINI_FALLBACK_MODEL")]
    if not os.getenv("GEMINI_API_KEY") or not names[0]:
        raise ValueError("Configure GEMINI_API_KEY and GEMINI_MODEL in .env")
    opts = types.HttpOptions(timeout=int(os.getenv("GEMINI_TIMEOUT_MS","12000")),
                             retry_options=types.HttpRetryOptions(attempts=1))
    with closing(genai.Client(api_key=os.environ["GEMINI_API_KEY"],http_options=opts)) as client:
        config = types.GenerateContentConfig(system_instruction=SYSTEM)
        print(generate_streaming_answer(client,list(filter(None,names)),query,hits,config,errors.APIError))


@lru_cache(maxsize=1)
def load_engine(path):
    from backend.hybrid import Hybrid
    return Hybrid(read(path/"chunks.json"), np.load(path/"vectors.npy",allow_pickle=False))


def ask(name, entry, question, online):
    from backend.hybrid import symbol_query
    path = folder(entry)
    question = question.strip()
    if not question:
        raise ValueError("Enter a question.")
    print(name,entry["commit"][:10])
    symbol = symbol_query(question)
    if symbol:
        matches = definitions(read(path/"files.json"),symbol)
        for qualified,file,a,b in matches:
            print(f"{qualified} | {file} lines {a}-{b}")
        if not matches:
            print("No matching Python definition found.")
        return
    from backend.embeddings import generate_embedding
    from backend.retriever import SIMILARITY_THRESHOLD
    from qdrant_client import QdrantClient
    engine = load_engine(path)
    vector = generate_embedding(embedder(),question)
    with closing(QdrantClient(path=str(path/"db"))) as db:
        points = db.query_points(collection_name=key(name),query=vector.tolist(),limit=20,
                                 score_threshold=SIMILARITY_THRESHOLD,with_payload=True).points
        dense = [dict(p.payload,score=float(p.score)) for p in points]
    hits = engine.search(question,vector,dense,SIMILARITY_THRESHOLD)
    if not hits:
        print("No qualifying evidence.")
        return
    for i,h in enumerate(hits,1):
        link = f"https://github.com/{name}/blob/{entry['commit']}/{quote(h['file_path'])}#L{h['start_line']}-L{h['end_line']}"
        print(f"[{i}] {link}")
        if not online:
            print(h["content"][:350])
    if online:
        stream(question,hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd",required=True)
    for cmd in ("add","use"):
        commands.add_parser(cmd).add_argument("repo")
    commands.add_parser("list")
    refresh = commands.add_parser("refresh")
    refresh.add_argument("--full",action="store_true")
    chat = commands.add_parser("chat")
    chat.add_argument("--gemini", action="store_true", help="Send questions and excerpts to Gemini")
    ask_parser = commands.add_parser("ask")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--gemini",action="store_true",help="Send question and excerpts to Gemini")
    args = parser.parse_args()
    base().mkdir(parents=True,exist_ok=True)
    state = registry()
    if args.cmd == "add":
        index(state,slug(args.repo))
    elif args.cmd == "list":
        for name,entry in state["repos"].items():
            print("*" if name == state["active"] else " ",name,entry["commit"][:10],
                  entry["files"],"files",entry["chunks"],"chunks")
        if not state["repos"]:
            print("No repositories indexed yet.")
    elif args.cmd == "use":
        state["active"] = active(state,args.repo)
        write(base()/"registry.json",state)
        print("Active:",state["active"])
    elif args.cmd == "chat":
        name = active(state)
        print("Gemini enabled" if args.gemini else "Local retrieval only")
        print("/list | /use owner/repo | /def symbol | exit")
        while True:
            try:
                line = input(f"{name}> ").strip()
                if line.lower() in {"exit", "quit"}:
                    break
                if line == "/list":
                    print(*state["repos"], sep="\n")
                elif line.startswith("/use "):
                    name = active(state, line[5:])
                    state["active"] = name
                    write(base()/"registry.json",state)
                elif line:
                    ask(name,state["repos"][name],line,args.gemini)
            except ValueError as error:
                print(error)
            except (KeyboardInterrupt, EOFError):
                break
    elif args.cmd == "refresh":
        index(state,active(state),args.full)
    else:
        name = active(state)
        ask(name,state["repos"][name],args.question,args.gemini)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        raise SystemExit(str(error))

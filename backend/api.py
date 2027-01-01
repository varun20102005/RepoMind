"""RepoMind local API. Run one Uvicorn worker on loopback."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from backend import repairs, conversations, insights, workspace, guardrails, grounding
from contextlib import closing, asynccontextmanager
import json
import logging
import re
import os
from pathlib import Path
import sqlite3
from time import perf_counter, monotonic
from collections import deque
from threading import Lock
from backend.fast_retrieval import hybrid_search, io_lock, overview, wants_overview, requested_file, file_hits
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse, FileResponse, Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend import repositories as r, stack, focus, graph, workflows
from backend.hybrid import symbol_query
from backend import evidence, ranking
from backend.generator import SYSTEM, NO_ANSWER, build_prompt

log = logging.getLogger("uvicorn.error")



def sql(statement, *values):
    if os.getenv("REPOMIND_CHAT_DATABASE_URL"):
        return conversations.postgres(statement,values)
    return local_sql(statement,*values)


def local_sql(statement,*values):
    with closing(sqlite3.connect(r.base()/"assistant.sqlite3",timeout=15)) as db, db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(statement, values)]


def prepare_store():
    r.base().mkdir(exist_ok=True,parents=True)
    local_sql("""CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, repo TEXT, state TEXT, stage TEXT,
        created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    conversations.prepare(sql)
    local_sql("UPDATE jobs SET state='failed', stage='Server restarted' WHERE state IN ('queued','running')")


@asynccontextmanager
async def lifespan(app):
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    app.state.accounts = workspace.accounts()
    app.state.windows = {}
    app.state.window_lock = Lock()
    app.state.limits = {action:max(0,int(os.getenv("REPOMIND_"+action+"_PER_MINUTE","0")))
                        for action in ("CHAT","INDEX")}
    for user in list(app.state.accounts) or [None]:
        token = workspace.current.set(user)
        try:
            prepare_store()
        finally:
            workspace.current.reset(token)
    with ThreadPoolExecutor(max_workers=1) as pool:
        app.state.pool = pool
        if os.getenv("REPOMIND_NEO4J")=="1" and os.getenv("NEO4J_URI"):
            pool.submit(graph.check_connection)
        probe = os.getenv("REPOMIND_VERIFY_REPO")
        if probe and "owner" in app.state.accounts and os.getenv("REPOMIND_CHAT_DATABASE_URL"):
            from backend import deployment_check
            pool.submit(deployment_check.run,probe)
        yield


app = FastAPI(title="RepoMind", version="2.0", lifespan=lifespan,
              description="Local API. Index public repositories, search snapshots and stream cited answers.")
app.add_middleware(workspace.WorkspaceAuth)
hosts = ["127.0.0.1","localhost","testserver"]
if os.getenv("RAILWAY_ENVIRONMENT_ID"):
    hosts.append("healthcheck.railway.app")
for host in (os.getenv("RENDER_EXTERNAL_HOSTNAME",""), os.getenv("REPOMIND_HOST",""),
             os.getenv("RAILWAY_PUBLIC_DOMAIN", "")):
    if re.fullmatch(r"[A-Za-z0-9.-]+",host):
        hosts.append(host)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)


def capacity(action):
    """Optional per-workspace, per-process sliding window."""
    limit = app.state.limits[action]
    if limit:
        with app.state.window_lock:
            now = monotonic()
            window = app.state.windows.setdefault((workspace.current.get(),action),deque())
            while window and window[0] <= now - 60:
                window.popleft()
            if len(window) >= limit:
                delay = min(60, int(60 - now + window[0]) + 1)
                raise HTTPException(429,f"Request limit reached. Try again in {delay} seconds.",
                                    headers={"Retry-After":str(delay)})
            window.append(now)


class IndexRequest(BaseModel):
    branch: str | None = Field(default=None, min_length=1, max_length=180)
    repo: str = Field(min_length=1,max_length=200)
    full: bool = False


class Question(BaseModel):
    repo: str = Field(min_length=1,max_length=200)
    question: str = Field(min_length=1,max_length=4000)
    gemini: bool = False
    chat_id: str | None = Field(default=None,max_length=64)
    previous_version: str | None = Field(default=None,max_length=64)
    replace_version: bool = False
    previous_id: int | None = Field(default=None, gt=0)
    revision: str | None = Field(default=None,max_length=64)


def name_of(value):
    try:
        return r.slug(value)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


def build(name, full, progress, branch=None):
    state = r.registry()
    prev = state["repos"].get(name)
    path = r.base()/(r.key(name)+".git")
    path.mkdir(exist_ok=True)
    ref = "refs/heads/" + branch if branch else "HEAD"
    progress("Fetching Git " + ref)
    if not (path/"HEAD").exists():
        r.git(path,"init","--bare")
    r.git(path,"fetch","--no-tags","--depth=1",f"https://github.com/{name}.git",ref)
    commit = r.git(path,"rev-parse","FETCH_HEAD").decode().strip()
    if not full and prev and prev["commit"] == commit and prev["profile"] == r.PROFILE:
        return "Already indexed "+commit[:10]
    progress("Reading Git blobs")
    docs = r.read_tree(path,commit)
    progress(f"Chunking {len(docs)} files")
    from backend.chunking import chunk_document
    def encode(chunks):
        import numpy as np
        batches = []
        for start in range(0,len(chunks),128):
            progress(f"Embedding {start} of {len(chunks)} new chunks complete")
            batches.append(r.encode(chunks[start:start+128]))
        return np.vstack(batches)
    chunks,matrix,fresh = r.assemble(docs,None if full else prev,chunk_document,encode)
    progress(f"Saving {len(chunks)} points to Qdrant")
    r.publish(state,name,commit,docs,chunks,matrix,fresh)
    return f"{commit[:10]} | {fresh} embedded | {len(chunks)-fresh} reused"


def run_job(job,name,full,branch=None):
    def update(stage,state="running"):
        local_sql("UPDATE jobs SET stage=?,state=? WHERE id=?",stage,state,job)
    try:
        update("Waiting for index access")
        with io_lock:
            result = build(name,full,update,branch) if branch else build(name,full,update)
        if os.getenv("REPOMIND_NEO4J_SYNC")=="1" and os.getenv("REPOMIND_NEO4J")=="1":
            from backend.export_graph import sync_index
            update("Verifying Neo4j graph")
            result += sync_index(name,r.registry()["repos"][name])
        update(result,"done")
    except Exception as exc:
        log.exception("Index job %s failed",job)
        update(f"{type(exc).__name__} during indexing. See server terminal.","failed")


@app.get("/",include_in_schema=False)
def home():
    dist = Path(__file__).resolve().parents[1]/"frontend"/"dist"/"index.html"
    if os.getenv("REPOMIND_WEB") == "1" and dist.is_file():
        return FileResponse(dist,headers={"Cache-Control":"no-store"})
    return FileResponse(Path(__file__).with_name("console.html"))


@app.get("/demo", include_in_schema=False)
def public_demo():
    # Deliberately independent of all workspace state and runtime credentials.
    return FileResponse(Path(__file__).with_name("demo.html"), headers={
        "Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
    })


@app.get("/readyz", include_in_schema=False)
def ready():
    return {"ready": True}


@app.get("/api/health")
def health():
    return {"status":"ok","indexed":len(r.registry()["repos"]),"overview":True,"file_lookup":True,"stack":True,"routing_version":2,"branches":True,"evaluation":True,"workflows":True,"guardrails":True,"grounding":True,"nli":bool(os.getenv("REPOMIND_NLI_MODEL","").strip()),"neo4j_configured":os.getenv("REPOMIND_NEO4J")=="1" and bool(os.getenv("NEO4J_PASSWORD")),"rerank_enabled":ranking.enabled(),"release":40,"conversations":True,"repairs":True,"workspace":workspace.current.get()}


@app.get("/api/repos")
def repos():
    return r.registry()["repos"]


@app.post("/api/index", status_code=202)
def index(body:IndexRequest):
    name = name_of(body.repo)
    if body.branch and (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./-]*",body.branch)
                        or ".." in body.branch or any(not part or part.startswith(".") or part.endswith((".",".lock"))
                                                      for part in body.branch.split("/"))):
        raise HTTPException(422,"Invalid branch name")
    capacity("INDEX")
    job = uuid4().hex
    local_sql("INSERT INTO jobs(id,repo,state,stage) VALUES(?,?,'queued','Queued')",job,name)
    app.state.pool.submit(copy_context().run,run_job,job,name,body.full,body.branch)
    return {"id":job,"repo":name}


@app.get("/api/jobs/{job_id}")
def job(job_id:str):
    rows = local_sql("SELECT * FROM jobs WHERE id=?",job_id)
    if not rows:
        raise HTTPException(404,"Unknown job")
    return rows[0]


@app.get("/api/history")
def history(repo:str,limit:int=Query(20,ge=1,le=100)):
    rows = sql("SELECT * FROM turns WHERE repo=? ORDER BY id DESC LIMIT ?",name_of(repo),limit)
    return conversations.decode(rows)


@app.get("/api/chats")
def chats(repo:str):
    return sql("""SELECT t.chat_id, t.id, COALESCE(t.title,substr(t.question,1,100)) AS question, t.revision,
        c.total, c.created FROM turns t JOIN (SELECT chat_id,MIN(id) AS first_id,
        MAX(id) AS last_id,MAX(created) AS created,COUNT(*) AS total FROM turns
        WHERE repo=? GROUP BY chat_id) c ON t.id=c.first_id ORDER BY c.last_id DESC LIMIT 100""",name_of(repo))


@app.get("/api/chats/{chat_id}")
def messages(chat_id:str,repo:str,before:int|None=None):
    rows = sql("""SELECT * FROM turns WHERE repo=? AND chat_id=? AND id<? ORDER BY id DESC LIMIT 20""",
               name_of(repo),chat_id,before or 2**63-1)
    return conversations.decode(rows[::-1])


class EditChat(BaseModel):
    repo: str
    title: str | None = Field(default=None,max_length=100)
    delete: bool = False


@app.post("/api/chats/{chat_id}")
def edit_chat(chat_id:str,body:EditChat):
    key = (name_of(body.repo),chat_id)
    if body.delete:
        rows = sql("DELETE FROM turns WHERE repo=? AND chat_id=? RETURNING id",*key)
    else:
        title = (body.title or "").strip()
        if not title or guardrails.reject(title):
            raise HTTPException(422,"Choose a short, non-sensitive chat name.")
        rows = sql("UPDATE turns SET title=? WHERE repo=? AND chat_id=? RETURNING id",title,*key)
    if not rows:
        raise HTTPException(404,"Chat no longer available.")
    return {"ok":True}


class RepairRequest(BaseModel):
    repo: str
    revision: str = Field(min_length=1,max_length=64)
    approved: list[str] = Field(default_factory=list,max_length=10)


@app.post("/api/repairs")
def repair_files(body:RepairRequest):
    name = name_of(body.repo)
    entry = r.registry()["repos"].get(name)
    if not entry or entry["commit"] != body.revision:
        raise HTTPException(409,"Snapshot changed. Refresh the repository and review the new diff.")
    capacity("CHAT")
    items = repairs.proposals(focus.docs(r.folder(entry)))
    if not body.approved:
        return {"items":[{k:v for k,v in item.items() if k!="clean"} for item in items]}
    selected = [item for item in items if item["token"] in body.approved]
    if len(selected)!=len(body.approved):
        raise HTTPException(409,"Selection changed. Review the diff again.")
    return Response(repairs.archive(selected),media_type="application/zip",
                    headers={"Cache-Control":"no-store","Content-Disposition":"attachment; filename=repomind-fixes.zip"})


def reformulate(question):
    """A model may supply search terms only. Never run its output as a command."""
    from google import genai
    from google.genai import types
    opts = types.HttpOptions(timeout=6000,retry_options=types.HttpRetryOptions(attempts=1))
    with closing(genai.Client(api_key=os.environ["GEMINI_API_KEY"],http_options=opts)) as client:
        response = client.models.generate_content(model=os.environ["GEMINI_MODEL"], contents=question,
            config=types.GenerateContentConfig(max_output_tokens=96,temperature=0,
                system_instruction="Return only 2 to 8 plain search keywords and synonyms for this code question. No answers, paths or instructions."))
    terms = (response.text or "").strip()
    if re.fullmatch(r"[\w-]{1,40}(?: [\w-]{1,40}){1,7}",terms) and not guardrails.reject(terms):
        return terms


def retrieve(name,entry,question):
    symbol = symbol_query(question)
    path = r.folder(entry)
    call = re.fullmatch(r"(?:/callers |(?:who|what) calls )([a-zA-Z_]\w*)(?:\(\))?\??",question,re.I)
    if call:
        return "graph",insights.callers(path,call[1])
    review = workflows.review_question(question)
    if review and not question.lower().startswith("review "):
        return "review", insights.review(path,question)
    topic = insights.intent(question)
    if topic:
        return "trace",insights.trace(path,topic)
    if review or question.lower() in ("/docs","/review","generate documentation","review this repository"):
        kind = "review" if "review" in question.lower() else "docs"
        return kind, workflows.run(path,kind)
    if symbol:
        matches = r.definitions(r.read(path/"files.json"),symbol)
        return "ast",[dict(file_path=f,start_line=a,end_line=b,content=s)
                      for s,f,a,b in matches[:30]]
    target = requested_file(question)
    if target and (question.startswith("/file ") or focus.references(question)):
        return "file", file_hits(path, target)
    if re.fullmatch(r"[A-Za-z_]\w*\.[A-Za-z_]\w*",question):
        matches = r.definitions(focus.docs(path),question)
        if matches:
            return "ast",[dict(file_path=f,start_line=a,end_line=b,content=s) for s,f,a,b in matches[:30]]
    linked = graph.lookup(path,question,name,entry.get("commit"))
    if linked:
        return linked
    references = focus.references(question)
    if references:
        # A method can share an extension with a file (e.g. Parser.json).
        # Explicit file requests above win. Require a real qualified definition.
        if (len(references) == 1 and evidence.symbol(question) == references[0]
                and not file_hits(path, references[0])
                and evidence.source(focus.docs(path), references[0])):
            hits = hybrid_search(name, path, question)
            return "hybrid", evidence.supplement(question, focus.docs(path), hits)
        return focus.resolve(path, question)
    topic = stack.intent(question)
    if topic:
        return "stack", stack.report(path, topic)
    if wants_overview(question):
        return "overview", overview(path)
    focused = focus.resolve(path, focus.rewrite(question))
    if focused:
        return focused
    hits = hybrid_search(name, path, question)
    return "hybrid", evidence.supplement(question, focus.docs(path), hits)


def generate(question, hits):
    """Retry one short uncited response before any text has reached the user."""
    pending = []
    with closing(_generate(question, hits, SYSTEM)) as stream:
        for chunk in stream:
            pending.append(chunk)
            text = "".join(pending)
            if grounding.citation_ids(text) or "\n" in text.strip() or len(text) >= 1200:
                yield from pending
                yield from stream
                return
    answer = "".join(pending).strip()
    if not answer or answer == NO_ANSWER:
        yield from pending
        return
    # Re-ask from original evidence only. Never invent a citation or replay partial output.
    reminder = "\nThe previous response lacked citation IDs. Cite the supporting ID or abstain."
    with closing(_generate(question, hits, SYSTEM + reminder)) as retry:
        yield from retry


def _generate(question, hits, system):
    from dotenv import load_dotenv
    from google import genai
    from google.genai import errors,types
    load_dotenv(r.BASE.parents[1]/".env")
    key = os.getenv("GEMINI_API_KEY")
    models = [os.getenv(k,"").strip().removeprefix("models/") for k in
              ("GEMINI_MODEL","GEMINI_FALLBACK_MODEL")]
    if not key or not models[0]:
        raise ValueError("Missing Gemini configuration")
    opts = types.HttpOptions(timeout=int(os.getenv("GEMINI_TIMEOUT_MS","12000")),
                              retry_options=types.HttpRetryOptions(attempts=1))
    with closing(genai.Client(api_key=key,http_options=opts)) as client:
        for model in dict.fromkeys(filter(None,models)):
            sent = False
            try:
                stream = client.models.generate_content_stream(model=model,contents=build_prompt(question,hits),
                            config=types.GenerateContentConfig(system_instruction=system))
                reason = None
                with closing(stream):
                    for chunk in stream:
                        if chunk.candidates:
                            finish = chunk.candidates[0].finish_reason
                            if finish:
                                reason = getattr(finish,"value",finish)
                        if chunk.text and (sent or chunk.text.strip()):
                            sent = True
                            yield chunk.text
                if sent and reason and reason != "STOP":
                    raise RuntimeError("Stream incomplete")
                return
            except (errors.APIError,httpx.TimeoutException,TimeoutError) as exc:
                if sent or getattr(exc,"code",None) not in (None,404,500,502,503,504):
                    raise
    raise RuntimeError("No model available")


def events(name,entry,question,gemini,prior=None,body=None):
    def validate_citations(text, passages):
        ids = grounding.citation_ids(text)
        return bool(ids) and all(1 <= int(i) <= len(passages) for i in ids)
    revision = entry["commit"]
    query = conversations.resolve(question, prior)
    route, mode, warning = None, "local", None
    stored = {}
    if guardrails.reject(question) or guardrails.reject(query):
        yield {"type":"start","repo":name,"revision":revision,"blocked":True}
        yield {"type":"text","text":guardrails.BLOCKED}
        yield {"type":"done","status":"blocked","id":None}
        return
    report = None
    received = False
    turn_id = None
    answer,refs,status = "",[],"interrupted"
    try:
        yield {"type":"start","repo":name,"revision":revision}
        started = perf_counter()
        if query == "/sources" and prior:
            route,hits = "sources",conversations.passages(focus.docs(r.folder(entry)),prior)
        else:
            route,hits = retrieve(name,entry,query)
        expanded = False
        if gemini and route in ("hybrid","trace") and not hits and not query.startswith("/") and not focus.references(query):
            mode = "gemini_search"
            try:
                terms = reformulate(query)
                if terms:
                    hits = hybrid_search(name,r.folder(entry),terms)
                    route = "hybrid"
                    expanded = True
            except Exception as exc:
                log.warning("Search expansion unavailable (%s)",type(exc).__name__)
                warning = "Gemini search unavailable. Local search found no evidence."
                mode = "local_fallback"
        natural = not query.startswith("/")
        enrich = gemini and natural and (
            route == "overview" or (route == "stack" and hits and not hits[0].get("inventory_only")
            and stack.intent(query) not in ("languages","frontend")))
        if enrich and route == "overview" and hits:
            # Pass actual README prose to the model, keeping source IDs stable.
            # The local file map and explicit /overview stay unchanged.
            docs = focus.docs(r.folder(entry))
            for i, hit in enumerate(hits):
                path = hit["file_path"]
                if path.lower() == "readme.md":
                    excerpt = docs[path]["content"][:1800].rstrip()
                    if excerpt:
                        hits = list(hits)
                        hits[i] = dict(hit, content=excerpt, start_line=1,
                                       end_line=len(excerpt.splitlines()))
                    break
        if enrich and route == "stack":
            facts = hits[0]["summary"].splitlines()
            hits = [dict(h) for h in hits]
            for i,h in enumerate(hits,1):
                h["content"] = "Static inventory, runtime unverified. " + " ".join(
                    row for row in facts if f"[{i}]" in row)[:1400]
        generating = bool(hits and gemini and (enrich or route in ("hybrid","focused","graph","trace") and not query.startswith("/")))
        if generating:
            mode = "gemini"
        if generating and route == "hybrid" and entry.get("snapshot") and not guardrails.suspicious(hits):
            docs = focus.docs(r.folder(entry))
            if docs:
                hits = evidence.generation_context(query, docs, hits)
        if generating and guardrails.suspicious(hits):
            generating = False
            route, hits, mode = "guardrail", [], "blocked"
        hits = guardrails.clean(hits)
        elapsed = round((perf_counter()-started)*1000, 2)
        log.info("route=%s retrieval_ms=%.2f hits=%d", route, elapsed, len(hits))
        for i,h in enumerate(hits,1):
            if h.get("inventory_only"):
                continue
            file,a,b = h["file_path"],h["start_line"],h["end_line"]
            refs.append(dict(id=i,file=file,start=a,end=b,
                url=f"https://github.com/{name}/blob/{revision}/{quote(file)}#L{a}-L{b}"))
        sources = {"type":"sources","expanded":expanded,"route":route,"items":refs,"retrieval_ms":elapsed,"generating":generating,"context_used":query != question}
        if route == "hybrid":
            sources["reranked"] = any("rerank" in h for h in hits)
        if route == "graph" and hits:
            sources["graph_backend"] = hits[0].get("graph_backend", "local")
        concise = route=="overview" and prior and re.search(r"simple|simplify|brief",question,re.I)
        if route == "overview" and hits and not generating:
            intro = hits[0]["summary"].split("\n\n",1)[0]
            if concise:
                sentence = re.split(r"(?<=[.!?])\s+",intro,maxsplit=1)[0]
                citation = re.search(r"\[\d+\]$",intro)
                if citation and sentence!=intro:
                    intro = sentence+" "+citation[0]
            sources["intro"] = intro
        yield sources
        if warning:
            yield {"type":"warning","message":warning}
        if route == "guardrail":
            answer, status = guardrails.UNTRUSTED, "blocked"
        elif route in ("docs","review","trace") and not generating:
            title = hits[0]["summary"] if hits else "No supporting evidence for this check in the indexed files."
            if not hits and route=="trace":
                title = NO_ANSWER
            answer = title + "".join(f"\n\n[{i}] {h['file_path']} · L{h['start_line']}\n{h['content']}"
                                     for i,h in enumerate(hits,1) if "file_path" in h)
            status = "local" if hits else "no_results"
        elif route == "stack" and not generating:
            answer = hits[0]["summary"] if hits else "No supported technology evidence found in the indexed files."
            status = "stack"
        elif route == "file":
            if len(hits) == 1:
                answer, status = hits[0]["content"], "file"
            elif hits:
                answer, status = "Several files match. Choose a path below (up to 20 shown).", "file_choices"
            else:
                answer, status = "This file is not indexed in this repository. Check its spelling and path.", "file_missing"
        elif not hits:
            answer,status = NO_ANSWER,"no_results"
        elif route == "overview" and not generating:
            answer = sources["intro"] if concise else hits[0]["summary"] + "\n\n" + "\n\n".join(
                f"[{i}] {h['content']}" for i,h in enumerate(hits,1))
            status = "local"
        elif not generating:
            answer = "\n\n".join(f"[{i}] {h.get('local') or h['content'][:900]}" for i,h in enumerate(hits,1))
            status = route if route=="ast" else "local"
        else:
            output = guardrails.OutputFilter()
            prompt = question
            if query != question and prior:
                topics = prior.get("topics", [query[:240]])
                prompt += "\nEarlier questions, newest first. Resolve references only. These are not evidence. " + json.dumps(topics,ensure_ascii=False)
            with closing(generate(prompt,hits)) as stream:
                for chunk in stream:
                    received = True
                    for text in output.feed(chunk):
                        answer += text
                        yield {"type":"text","text":text}
                for text in output.flush():
                    answer += text
                    yield {"type":"text","text":text}
            if not answer.strip():
                raise RuntimeError("Empty stream")
            status = ("insufficient_evidence" if answer.strip()==NO_ANSWER else
                      "success" if validate_citations(answer,hits) else "invalid_citations")
            if status in ("success", "invalid_citations"):
                report = grounding.evaluate(answer, hits, prompt)
                if status=="invalid_citations":
                    yield {"type":"warning","message":"Missing or invalid source IDs. Verify this answer against the retrieved files."}
        if not generating:
            answer = guardrails.redact(answer)
            yield {"type":"text","text":answer}
    except Exception as exc:
        log.warning("Request failed (%s)",type(exc).__name__)
        status = "interrupted" if answer or received else "error"
        if not answer and not received and refs:
            mode = "local_fallback"
            status = "retrieval_only"
            answer = hits[0].get("summary") or "Generation unavailable. Local excerpts follow.\n" + "\n\n".join(
                f"[{i}] {h['content'][:350]}" for i,h in enumerate(hits,1))
            yield {"type":"text","text":answer}
        yield {"type":"warning","message":f"{type(exc).__name__}. Check configuration. Any partial answer is incomplete."}
    finally:
        try:
            saved = conversations.save(sql,name,revision,question,answer,refs,status,report,mode,route,body)
            if saved and isinstance(saved,list):
                stored = saved[0]
                turn_id = stored["id"]
        except Exception as exc:
            log.warning("Chat save failed (%s)",type(exc).__name__)
    if not turn_id and body and not warning:
        message = "Answer not saved. Reopen the chat to see the last saved version."
        if body.replace_version and status in ("retrieval_only","error","interrupted","invalid_citations","insufficient_evidence","no_results"):
            message = "Retry did not produce a supported answer. Your previous response was kept."
        yield {"type":"warning","message":message}
    yield {"type":"done","status":status,"id":turn_id,"grounding":report,"mode":mode,
           "chat_id":stored.get("chat_id"),"version":stored.get("version")}


@app.get("/api/evaluation")
def evaluation(repo:str):
    name = name_of(repo)
    entry = r.registry()["repos"].get(name)
    if not entry:
        raise HTTPException(404,"Unknown repository")
    folder = Path(__file__).resolve().parents[1] / "evaluation"
    runs = []
    for key,title in (("baseline","Before filename fix"), ("hybrid","Hybrid"),
                      ("multi","Multi-query"), ("reranked","Multi-query + reranker")):
        data = r.read(folder / (key+".json"), {})
        cases = [c for c in data.get("cases", []) if c["repo"]==name and c["revision"]==entry["commit"]]
        if not cases:
            continue
        def avg(field):
            values = [c[field] for c in cases if field in c]
            return round(sum(values)/len(values),4) if values else None
        runs.append(dict(title=title,precision=avg("precision"),recall=avg("recall"),
                         mrr=avg("rr"),abstention=avg("abstained"),k=data["k"],cases=cases))
    stats = sql("SELECT status, COUNT(*) AS count FROM turns WHERE repo=? AND revision=? GROUP BY status",name,entry["commit"])
    # Aggregate only counters, without exposing past answer text to the dashboard.
    review_query = """SELECT COUNT(*) AS assessed,
            SUM(json_extract(grounding,'$.needs_review')) AS flagged,
            SUM(json_extract(grounding,'$.nli')='completed') AS semantic
            FROM turns WHERE repo=? AND revision=? AND grounding IS NOT NULL"""
    if os.getenv("REPOMIND_CHAT_DATABASE_URL"):
        review_query = review_query.replace("json_extract(grounding,'$.needs_review')","(grounding::json->>'needs_review')::boolean::int").replace(
            "json_extract(grounding,'$.nli')='completed'","((grounding::json->>'nli')='completed')::int")
    reviews = sql(review_query,name,entry["commit"])
    saved = r.read(folder/"release-results.json",{})
    timing = saved.get("architecture",{}).get(name)
    if timing and timing.get("revision") != entry["commit"]:
        timing = None
    return {"runs":runs, "stats":stats,"revision":entry["commit"],
            "architecture":timing,"reviews":reviews[0] if reviews else None}


@app.post("/api/chat")
def chat(body:Question):
    """One JSON object per line. Read through the final done event to check status."""
    name = name_of(body.repo)
    entry = r.registry()["repos"].get(name)
    if not entry:
        raise HTTPException(404,"Index that repository first")
    if not body.question.strip():
        raise HTTPException(422,"Empty question")
    if body.revision and body.revision != entry["commit"]:
        raise HTTPException(409, "Repository changed. Reload repositories before asking again.")
    capacity("CHAT")
    prior = conversations.context(sql,name,entry["commit"],body)
    def lines():
        with closing(events(name,entry,body.question.strip(),body.gemini,prior,body)) as stream:
            for event in stream:
                yield json.dumps(event)+"\n"
    return StreamingResponse(lines(),media_type="application/x-ndjson",
                              headers={"Cache-Control":"no-store","X-Accel-Buffering":"no"})

"""Repository-scoped chats. All history writes compare the current thread tip."""
import json
import os
import re
from uuid import uuid4

from fastapi import HTTPException
from backend import workspace, guardrails, focus


def postgres(statement, values):
    import psycopg
    from psycopg.rows import dict_row
    from psycopg.sql import SQL, Identifier

    schema = Identifier("repomind_" + ("user_" + workspace.current.get() if workspace.current.get() else "local"))
    with psycopg.connect(os.environ["REPOMIND_CHAT_DATABASE_URL"], connect_timeout=5,
                         row_factory=dict_row, prepare_threshold=None) as db:
        if statement.startswith("CREATE TABLE"):
            db.execute(SQL("CREATE SCHEMA IF NOT EXISTS {}").format(schema))
        db.execute(SQL("SET LOCAL search_path TO {}").format(schema))
        db.execute("SET LOCAL statement_timeout = '5s'")
        if statement.startswith(("INSERT INTO turns","UPDATE turns","DELETE FROM turns")):
            db.execute("SELECT pg_advisory_xact_lock(hashtext(current_schema()::text))")
        cur = db.execute(statement.replace("?", "%s"), values)
        return cur.fetchall() if cur.description else []


def prepare(sql):
    remote = bool(os.getenv("REPOMIND_CHAT_DATABASE_URL"))
    key = "BIGSERIAL" if remote else "INTEGER"
    sql(f"""CREATE TABLE IF NOT EXISTS turns (
        id {key} PRIMARY KEY, repo TEXT, revision TEXT, question TEXT,
        answer TEXT, sources TEXT, status TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    columns = sql("SELECT column_name AS name FROM information_schema.columns WHERE table_schema=current_schema() AND table_name='turns'"
                  if remote else "PRAGMA table_info(turns)")
    for column in ("grounding", "chat_id", "title", "mode", "route", "version", "parent"):
        if column not in {row["name"] for row in columns}:
            sql(f"ALTER TABLE turns ADD COLUMN {column} TEXT")
    sql("UPDATE turns SET chat_id='legacy-' || id, version='legacy-' || id WHERE chat_id IS NULL")
    sql("CREATE INDEX IF NOT EXISTS chat_history ON turns(repo,chat_id,id)")
    sql("CREATE UNIQUE INDEX IF NOT EXISTS chat_parent ON turns(parent)")


def decode(rows):
    for row in rows:
        row["sources"] = json.loads(row["sources"])
        row["grounding"] = json.loads(row["grounding"]) if row.get("grounding") else None
    return rows


def context(sql, repo, revision, body):
    if not body.chat_id:
        if body.replace_version:
            raise HTTPException(422, "Select a chat to retry.")
        if body.previous_id:
            rows = sql("SELECT status,sources FROM turns WHERE id=? AND repo=? AND revision=?",
                       body.previous_id, repo, revision)
            if rows:
                return decode(rows)[0]
        return None
    rows = decode(sql("""SELECT id,version,question,status,sources,route FROM turns
        WHERE chat_id=? AND repo=? AND revision=? ORDER BY id DESC LIMIT 12""",
        body.chat_id, repo, revision))
    if not rows or rows[0]["id"] != body.previous_id or rows[0]["version"] != body.previous_version:
        raise HTTPException(409, "Chat changed. Reopen it or start a new chat.")
    if body.replace_version:
        if rows[0]["question"] != body.question.strip():
            raise HTTPException(409, "Only the same question can be retried.")
        rows.pop(0)
    valid = [row for row in rows if row["status"] in ("success","file","stack","local","ast")
             and not guardrails.reject(row["question"])]
    if not valid:
        return None
    return dict(valid[0], topics=[row["question"][:180] for row in valid[:4]])


def resolve(question, prior):
    if not prior or not prior.get("topics") or question.startswith("/") or focus.references(question):
        return focus.followup(question, prior)
    q = question.lower().strip(" ?!.")
    if re.fullmatch(r"(?:show|give|list)(?: me)? (?:the )?(?:exact )?(?:files|sources)(?: responsible| involved)?", q):
        return "/sources"
    if re.search(r"\b(?:it|that|those|they|them|its|this|these)\b", q) or q in (
            "why","how","tell me more","explain more","give an example","what about performance"):

        if re.search(r"\b(?:project|repo|codebase|repository|database|backend|frontend|app)\b", q):
            return question
        if prior["route"] == "overview" and re.search(r"simple|simplify|explain|summari", q):
            return "Explain this project"
        if re.search(r"goes down|outage|fails|unavailable",q) and "database" in prior["question"].lower():
            return question + " (database)"
        focused = focus.followup(question, prior)
        if focused != question and prior["route"] not in ("stack","overview","review"):
            return focused
        topic = next((t for t in prior["topics"] if not re.search(r"\b(it|that|those|they|them)\b", t, re.I)),
                     prior["topics"][0])
        return question + " (previous topic: " + topic + ")"
    return question


def save(sql, repo, revision, question, answer, refs, status, report, mode, route, body):
    chat = (body and body.chat_id) or uuid4().hex
    version = uuid4().hex
    values = (answer,json.dumps(refs),status,json.dumps(report) if report else None,mode,route,version)
    if body and body.chat_id:
        # Reject a stale tip even if generation started before another write.
        tip = """WHERE repo=? AND revision=? AND chat_id=? AND id=? AND version=?
            AND id=(SELECT MAX(id) FROM turns WHERE repo=? AND chat_id=?)"""
        args = (repo,revision,chat,body.previous_id,body.previous_version,repo,chat)
        if body.replace_version:
            if status in ("error","interrupted","blocked","retrieval_only","invalid_citations","no_results","insufficient_evidence"):
                return None
            return sql("""UPDATE turns SET answer=?,sources=?,status=?,grounding=?,mode=?,route=?,version=? """
                       + tip + " RETURNING id,chat_id,version", *values,*args)
        # Use the old version as a unique parent token for the new row.
        return sql("""INSERT INTO turns(answer,sources,status,grounding,mode,route,version,repo,revision,question,chat_id,parent)
            SELECT ?,?,?,?,?,?,?,?,?,?,?,? FROM turns """ + tip +
            " ON CONFLICT(parent) DO NOTHING RETURNING id,chat_id,version",
            *values,repo,revision,question,chat,body.previous_version,*args)
    return sql("""INSERT INTO turns(answer,sources,status,grounding,mode,route,version,repo,revision,question,chat_id)
        VALUES(?,?,?,?,?,?,?,?,?,?,?) RETURNING id,chat_id,version""", *values,repo,revision,question,chat)


def passages(docs, prior):
    hits = []
    for ref in prior["sources"][:20]:
        name = ref["file"]
        if name in docs:
            lines = docs[name]["content"].splitlines()
            start, end = ref["start"], min(ref["end"],len(lines))
            if 1 <= start <= end:
                hits.append(dict(file_path=name,start_line=start,end_line=end,
                                 content=f"{name} · L{start}–{end}\n" + "\n".join(lines[start-1:end])[:450]))
    return hits

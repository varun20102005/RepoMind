"""Opt-in, once-per-repository integration check for an owner workspace."""
import logging

from backend import graph, repositories, workspace
from backend.export_graph import sync_index

log = logging.getLogger("uvicorn.error")


def run(repo):
    from backend import api
    token = workspace.current.set("owner")
    stage = "reservation"
    try:
        name = repositories.slug(repo)
        api.sql("""CREATE TABLE IF NOT EXISTS deployment_checks
                   (repo TEXT PRIMARY KEY, started TEXT DEFAULT CURRENT_TIMESTAMP)""")
        if not api.sql("""INSERT INTO deployment_checks(repo) VALUES(?)
                          ON CONFLICT(repo) DO NOTHING RETURNING repo""",name):
            return
        stage = "index"
        with api.io_lock:
            api.build(name,False,lambda _:None)
            entry = repositories.registry()["repos"][name]
        log.info("Deployment check indexed files=%d revision=%.10s",entry["files"],entry["commit"])
        stage = "graph"
        result = sync_index(name,entry)
        edges = graph.build(repositories.folder(entry))[0]
        origin = max(edges,key=lambda x:len(edges[x]),default=None)
        backend = "none"
        if origin:
            route,hits = api.retrieve(name,entry,"/deps "+origin)
            if route=="graph" and hits:
                backend = hits[0].get("graph_backend","unknown")
        log.info("Deployment check graph verified=%s source=%s edges=%d",
                 "Neo4j verified" in result,backend,sum(map(len,edges.values())))
        stage = "chat"
        first = None
        for question,cloud in [("Explain this project",False),("Explain it in simple terms",True)]:
            request = api.Question(repo=name,question=question,gemini=cloud,revision=entry["commit"],
                **(dict(chat_id=first["chat_id"],previous_id=first["id"],
                        previous_version=first["version"]) if first else {}))
            context = api.conversations.context(api.sql,name,entry["commit"],request)
            events = list(api.events(name,entry,question,cloud,context,request))
            done = events[-1]
            log.info("Deployment check chat mode=%s status=%s context=%s",
                     done.get("mode"),done["status"],any(e.get("context_used") for e in events))
            if not done.get("id"):
                raise RuntimeError("Chat was not stored")
            first = first or done
        stage = "readback"
        saved = api.messages(first["chat_id"],name)
        if len(saved)!=2 or saved[-1]["id"]!=done["id"] or not all(row["answer"] for row in saved):
            raise RuntimeError("Incomplete conversation")
        log.info("Deployment check PostgreSQL readback passed turns=2")
    except Exception as exc:
        log.warning("Deployment check failed stage=%s type=%s",stage,type(exc).__name__)
    finally:
        workspace.current.reset(token)

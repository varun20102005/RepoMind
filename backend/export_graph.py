"""Export an immutable snapshot for explicit import into Neo4j. Network writes require explicit opt-in."""
import argparse
import os
import json
import logging
from pathlib import Path
from backend import graph, repositories as r
from backend.focus import docs

# Parameters keep repository-controlled file names out of the Cypher program.
NODES = """UNWIND $files AS path
MERGE (:RepoFile {repo:$repo, revision:$revision, path:path})"""
EDGES = """UNWIND $edges AS e
MATCH (a:RepoFile {repo:$repo, revision:$revision, path:e.src})
MATCH (b:RepoFile {repo:$repo, revision:$revision, path:e.dest})
MERGE (a)-[r:REFERENCES]->(b) SET r.line=e.line"""


def export(name, entry):
    path = r.folder(entry)
    out, _ = graph.build(path)
    params = dict(repo=name, revision=entry["commit"])
    edges = [dict(src=f,dest=d,line=n) for f,targets in out.items() for d,n in targets.items()]
    return {"statements":[dict(statement=NODES,parameters=dict(**params,files=sorted(docs(path)))),
                          dict(statement=EDGES,parameters=dict(**params,edges=edges))]}


def sync_local(payload, driver):
    """Run both parameterized statements as one transaction on a local instance."""
    def write(tx):
        for item in payload["statements"]:
            tx.run(item["statement"], item["parameters"]).consume()
    with driver.session(database=os.getenv("NEO4J_DATABASE") or "neo4j") as session:
        session.execute_write(write)


def sync_index(name, entry):
    """Export paths and import edges only. Never upload source text or chats."""
    if os.getenv("REPOMIND_NEO4J") != "1" or os.getenv("REPOMIND_NEO4J_SYNC") != "1":
        return ""
    try:
        from neo4j import GraphDatabase
        uri = os.environ["NEO4J_URI"]
        if not uri.startswith(("neo4j+s://","bolt+s://")) and uri not in (
                "bolt://127.0.0.1:7687","bolt://localhost:7687"):
            return " · Graph sync skipped (use TLS)"
        payload = export(name,entry)
        nodes,edges = (item["parameters"] for item in payload["statements"])
        files = nodes["files"]
        origins = {edge["src"] for edge in edges["edges"]}
        if not files or len(files)-len(origins)+len(edges["edges"])>5000:
            return " · Graph outside supported size"
        auth = (os.getenv("NEO4J_USER","neo4j"),os.environ["NEO4J_PASSWORD"])
        with GraphDatabase.driver(uri,auth=auth,connection_timeout=4,
                                  connection_acquisition_timeout=8,max_transaction_retry_time=0) as driver:
            sync_local(payload,driver)
        verified = graph.read_snapshot(name,entry["commit"],docs(r.folder(entry)),files[0])
        if verified is not None:
            return " · Neo4j verified"
    except Exception as exc:
        logging.getLogger(__name__).warning("Graph sync failed (%s)",type(exc).__name__)
    return " · Neo4j unverified, local graph available"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo",type=r.slug)
    parser.add_argument("output",type=Path)
    parser.add_argument("--sync-local", action="store_true",help="Also write to localhost Neo4j over Bolt")
    args = parser.parse_args()
    data = export(args.repo,r.registry()["repos"][args.repo])
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(data,stream)
    if args.sync_local:
        from dotenv import load_dotenv
        from getpass import getpass
        from neo4j import GraphDatabase
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        credentials = (os.getenv("NEO4J_USER","neo4j"),os.getenv("NEO4J_PASSWORD") or getpass("Neo4j password: "))
        with GraphDatabase.driver("bolt://127.0.0.1:7687",auth=credentials) as driver:
            sync_local(data,driver)

"""Start with python -m uvicorn backend.studio:app --host 127.0.0.1 --port 8001"""
from functools import lru_cache
from fastapi import HTTPException, Response
from backend.api import app, name_of, r


@lru_cache(maxsize=1)
def snapshot(path):
    data = r.read(path / "files.json")
    if data is None:
        raise HTTPException(409, "Missing snapshot. Refresh this repository.")
    return data


@app.get("/api/files")
def files(repo: str, path: str | None = None, revision: str | None = None):
    entry = r.registry()["repos"].get(name_of(repo))
    if not entry:
        raise HTTPException(404, "Unknown repository")
    if revision and revision != entry["commit"]:
        raise HTTPException(409, "Index changed. Refresh the repository list.")
    docs = snapshot(r.folder(entry))
    # Query a dictionary of indexed blobs. Never open a path supplied by the browser.
    if path is None:
        return {"revision": entry["commit"], "paths": sorted(docs)}
    if path not in docs:
        raise HTTPException(404, "File is outside the indexed snapshot")
    return {"revision": entry["commit"], "path": path, "content": docs[path]["content"]}


@app.get("/favicon.ico", include_in_schema=False)
def icon():
    return Response(status_code=204)


def serve_ui():
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse
    from pathlib import Path
    import os
    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if not (dist / "index.html").is_file():
        raise RuntimeError("Build frontend/dist with npm run build before starting the web server")
    os.environ["REPOMIND_WEB"] = "1"
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/mark.svg", include_in_schema=False)
    def logo():
        return FileResponse(dist / "mark.svg")

    @app.get("/console", include_in_schema=False)
    def console():
        return FileResponse(Path(__file__).with_name("console.html"))
    return app

FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm test && npm run build

FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/srv/data/models
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* && useradd -m app && mkdir /srv/data && chown app /srv/data
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY backend /srv/backend
ENV REPOMIND_RERANK_DIR=/srv/models/rank REPOMIND_RERANK=1
ENV REPOMIND_MINILM_DIR=/srv/models/embedding TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
RUN python -m backend.ranking && python -c "from pathlib import Path; from backend.ranking import install_embeddings; install_embeddings(Path('/srv/models/embedding'))"
COPY evaluation/*.json /srv/evaluation/
COPY --from=ui /ui/dist /srv/frontend/dist
USER app
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 CMD ["python", "-c", "import http.client; from backend.serve import port; c=http.client.HTTPConnection('127.0.0.1',port(),timeout=4); c.request('GET','/readyz'); assert c.getresponse().status==200"]
CMD ["python","-m","backend.serve"]

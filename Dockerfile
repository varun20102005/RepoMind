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
COPY evaluation/*.json /srv/evaluation/
COPY --from=ui /ui/dist /srv/frontend/dist
USER app
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 CMD ["python", "-c", "import http.client; c=http.client.HTTPConnection('127.0.0.1',8001,timeout=4); c.request('GET','/api/health'); assert c.getresponse().status in (200,401)"]
CMD ["python","-m","uvicorn","backend.studio:serve_ui","--factory","--host","0.0.0.0","--port","8001","--workers","1"]

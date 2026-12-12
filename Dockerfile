FROM python:3.10-slim-bookworm AS dependencies

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/campusiq/models \
    SENTENCE_TRANSFORMERS_HOME=/opt/campusiq/models

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4'
RUN pip install --no-cache-dir -r requirements.txt && pip check

FROM dependencies AS index
COPY data/download_corpus.py data/sources.csv ./data/
COPY ingestion/ ./ingestion/
COPY retrieval/ ./retrieval/
RUN python -c 'import csv; from data.download_corpus import download_corpus, SOURCES_CSV; expected = len(list(csv.DictReader(open(SOURCES_CSV, encoding="utf-8")))); downloaded = download_corpus(); assert expected and downloaded == expected, f"Verified {downloaded} of {expected} PDFs"' \
    && python -m ingestion.ingest \
    && python -m retrieval.index_corpus \
    && python -c 'import json; from pathlib import Path; assert json.loads(Path("data/processed/ingestion_summary.json").read_text())["total_chunks_produced"] > 0'

FROM dependencies AS runtime
ENV HF_HUB_OFFLINE=1
RUN groupadd --system campusiq && useradd --system --gid campusiq campusiq \
    && install -d -o campusiq -g campusiq /app/eval/results
COPY --from=index --chown=campusiq:campusiq /app/chroma_db ./chroma_db
COPY --from=index --chown=campusiq:campusiq /opt/campusiq/models /opt/campusiq/models
COPY agents/ ./agents/
COPY api/ ./api/
COPY mcp_server/ ./mcp_server/
COPY observability/ ./observability/
COPY rag/ ./rag/
COPY retrieval/ ./retrieval/
USER campusiq
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port \"${PORT:-8000}\""]

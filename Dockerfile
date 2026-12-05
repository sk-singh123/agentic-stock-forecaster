# Light-mode image: the Streamlit dashboard on port 7860 for a Hugging Face Docker Space.
#
# No database server, vector server or model server is needed. Prices, fundamentals
# and news come from the bundled snapshot, runs are stored in SQLite, Qdrant runs
# embedded, and LLM steps use a hosted provider if a key is set (otherwise they are
# skipped and marked). The full local stack is in docker-compose.yml, profile "full".

FROM python:3.12-slim

# curl is only for the HEALTHCHECK.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs Docker Spaces as uid 1000, so the app runs as that user here too.
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/src

COPY --chown=app:app requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY --chown=app:app . .
RUN mkdir -p data/runs && chown -R app:app data

USER app

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/home/app/src \
    DEMO_MODE=true \
    DATABASE_URL=sqlite:////home/app/src/data/runs/app.db \
    PERSIST_POSTGRES=true \
    QDRANT_MODE=local \
    EMBEDDING_PROVIDER=hash \
    LLM_PROVIDER=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:7860/_stcore/health || exit 1

CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]

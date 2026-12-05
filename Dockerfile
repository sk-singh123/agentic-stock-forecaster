# Agentic Stock Forecaster - application image.
#
# Contains this project's own Python code. Postgres/Qdrant/Ollama are
# separate service images, already defined in docker-compose.yml since
# Phase 3 - this image is NOT those, it's just the app.
#
# Used two ways:
#   1. As the "app" service - runs the Streamlit dashboard continuously.
#   2. As a one-off command runner for any CLI script:
#        docker compose run --rm app python scripts/run_agent.py AAPL MSFT --start 2024-01-01 --end 2026-08-06

FROM python:3.12-slim

WORKDIR /app

# curl: used by the HEALTHCHECK below.
# libgomp1: a common runtime dependency for numpy/torch's underlying linear
# algebra libraries (OpenMP) - often missing from slim images by default,
# and its absence shows up as a confusing import-time crash, not a clear
# "missing library" error, so it's included proactively rather than
# discovered the hard way.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# PyTorch's default PyPI wheel bundles full CUDA/cuDNN libraries (several
# GB) even though this container has no GPU access - Ollama, the only
# thing that needs GPU acceleration, runs natively on the host (see
# docker-compose.yml's comments on OLLAMA_HOST). Installing the CPU-only
# build from PyTorch's own wheel index FIRST means the huge CUDA wheels
# are never downloaded at all - when requirements.txt is installed next,
# pip sees torch==2.13.0 already satisfied and skips it rather than
# re-fetching the default (CUDA) version. This is what caused the earlier
# "Read-only file system" build failure: the Docker VM's disk filled up
# mid-download of the multi-GB CUDA wheels.
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default: run the dashboard. Override the command to run any CLI script
# instead - see the two usage patterns in the header comment above.
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
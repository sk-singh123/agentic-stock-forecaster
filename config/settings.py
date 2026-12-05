"""
Typed application configuration.

Every other module reads config through the `settings` singleton at the
bottom of this file instead of calling os.getenv() directly. Benefits:
  - Validation at startup: a malformed POSTGRES_PORT fails immediately
    with a clear error, not three modules deep at 2am.
  - Autocomplete + type checking in your editor.
  - One obvious place to see every configurable value in the app.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Literal


class Settings(BaseSettings):
    """Field names map to the UPPER_CASE variables in `.env` (matched case-insensitively)."""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    # --- Market Data APIs ---
    finnhub_api_key: str = ""
    alpha_vantage_api_key: str = ""

    # --- SEC EDGAR (requires a descriptive User-Agent per SEC's fair-access policy) ---
    sec_edgar_user_agent: str = "agentic-stock-forecaster contact@example.com"

    # --- Database (PostgreSQL / TimescaleDB) ---
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "stock_forecaster"
    postgres_user: str = "postgres"
    postgres_password: str = "changeme"

    # --- Vector Database (Qdrant) ---
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    # --- LLM (Ollama, local) ---
    # Default changed from bare "qwen3" (an ambiguous tag) to an explicit
    # small quantized variant sized for an 8GB-VRAM card that also has to
    # share room with the embedding model and CUDA's own overhead. If you
    # have more VRAM headroom, larger tags (qwen3:8b, qwen3:14b, ...) will
    # give better answers — just make sure you `ollama pull` it first.
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"
    # Caps the context window (and therefore KV-cache VRAM) the chat call
    # is allowed to use. The explainer's prompts are short — a handful of
    # retrieved one-line facts plus a question — so this is generous
    # headroom, not a tight squeeze; it exists to stop a pathological
    # long question from blowing the VRAM budget without warning.
    ollama_num_ctx: int = 4096
    # How long Ollama keeps the model resident in VRAM after a request
    # with no new requests. Shorter means the RAG explainer and any other
    # GPU-heavy step (e.g. NHITS, if you re-enable GPU for it) aren't
    # fighting the chat model for VRAM at the same time; longer avoids
    # reload latency on the next question. "5m" is Ollama's own default;
    # set to "0" to unload immediately after each response.
    ollama_keep_alive: str = "5m"

    # Which LLM every LLM step uses: ollama (local), groq or gemini (hosted free tiers), or none.
    # With none, the run still completes and LLM steps are reported as skipped.
    llm_provider: Literal["ollama", "groq", "gemini", "none"] = "ollama"
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    llm_timeout_s: float = 30.0
    llm_max_attempts: int = 2
    llm_retry_wait_s: float = 2.0
    # USD per million tokens, for the per-call cost log. Leave at 0 on free tiers.
    llm_price_in_per_1m: float = 0.0
    llm_price_out_per_1m: float = 0.0
    llm_call_log: str = "data/runs/llm_calls.jsonl"
    # Temperature-0 answers are reused for identical prompts; stored in the provider cache file.
    llm_cache_enabled: bool = True
    llm_cache_ttl_s: int = 7 * 24 * 3600

    # Light mode (the Hugging Face Space): bundled data, SQLite, local vector store.
    # DEMO_MODE makes the bundled snapshot the default price, fundamentals and news source.
    demo_mode: bool = False
    data_snapshot_dir: str = ""          # empty = newest folder under data/snapshots/
    # DATABASE_URL overrides the PostgreSQL settings above, e.g. sqlite:///data/runs/app.db
    database_url_override: str = Field("", validation_alias="DATABASE_URL")
    # server = Qdrant at QDRANT_HOST:QDRANT_PORT, local = embedded on disk, off = skip vector retrieval
    qdrant_mode: Literal["server", "local", "off"] = "server"
    qdrant_local_path: str = "data/runs/qdrant_local"
    # ollama = nomic-embed-text via Ollama; hash = offline hashed word features (lexical, not semantic)
    embedding_provider: Literal["ollama", "hash"] = "ollama"

    # Provider response cache (Yahoo, Finnhub, Alpha Vantage), see data_collection/provider_cache.py
    provider_cache_enabled: bool = True
    provider_cache_path: str = "data/cache/providers.sqlite"

    # REST API (api/app.py). API_KEYS is a comma-separated list; empty means no key needed.
    api_keys: str = ""
    api_rate_limit_per_minute: int = 60
    api_max_concurrent_runs: int = 1
    api_cache_ttl_s: int = 6 * 3600

    # --- NHITS accelerator (forecasting/models/neural_model.py) ---
    # "auto" lets PyTorch Lightning pick the GPU when one's available. On
    # a shared 8GB card that also runs an Ollama chat model, this can
    # compete for VRAM — but NHITSForecaster.fit() already falls back to
    # CPU automatically on any GPU failure and frees cached GPU memory
    # after every fit/predict, so "auto" is safe to leave as the default
    # rather than a hard requirement to pick one or the other up front.
    # Set to "cpu" to never touch the GPU for this model at all, or "gpu"
    # to require it (no auto-fallback to a slower CPU-only mode).
    nhits_accelerator: str = "auto"

    # --- App Settings ---
    environment: str = "development"
    persist_postgres: bool = False
    log_level: str = "INFO"

    # --- Forecasting concurrency ---
    # Number of models fit concurrently in ForecastingEngine.run_default_suite().
    # All 7 models are CPU-bound EXCEPT NHITS, which defaults to
    # accelerator="auto" (see forecasting/models/neural_model.py) — GPU when
    # available, with automatic fallback to CPU on any GPU failure. On 16GB
    # total RAM, running this alongside Postgres + Qdrant containers and a
    # loaded Ollama model leaves less headroom than a dedicated machine would.
    # Lower to 2 if you see memory pressure; raise if you have more free RAM/cores.
    forecasting_max_workers: int = 4

    # Number of SYMBOLS forecast concurrently by agents/nodes/forecasting_node.py
    # (each symbol still internally runs forecasting_max_workers models
    # concurrently — total concurrent model fits is roughly the product of
    # the two settings). Default is 1 (fully sequential, the original,
    # tested behavior) rather than defaulting to parallel, deliberately:
    # if NHITS is GPU-capable (the "auto" default above), running MULTIPLE
    # symbols' NHITS fits concurrently means multiple overlapping GPU
    # allocations BEFORE any single fit's post-fit torch.cuda.empty_cache()
    # cleanup has run — on a shared 8GB card also running an Ollama chat
    # model, this is a real path back to the exact VRAM contention this
    # project already spent real effort diagnosing and fixing once (see
    # nhits_accelerator's docstring and forecasting/models/neural_model.py).
    # Safe to raise if nhits_accelerator="cpu", or if you have a dedicated
    # GPU with real headroom to spare — just don't raise it blindly on a
    # memory-constrained shared setup.
    forecasting_symbol_parallelism: int = 1

    @property
    def database_url(self) -> str:
        """Sync SQLAlchemy URL: DATABASE_URL if set, otherwise PostgreSQL via psycopg2."""
        if self.database_url_override:
            return self.database_url_override
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def async_database_url(self) -> str:
        """Async SQLAlchemy connection string (asyncpg driver) — for later async agent nodes."""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


# Import this singleton everywhere: `from config.settings import settings`
settings = Settings()

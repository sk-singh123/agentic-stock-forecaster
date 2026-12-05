"""Versioned system prompts, loaded from prompts/<name>.<version>.txt."""

from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
CURRENT = {"news_sentiment": "v1", "rag_explainer": "v1", "ask_assistant": "v1", "chat_router": "v1"}


@lru_cache(maxsize=None)
def load(name: str, version: str | None = None) -> str:
    version = version or CURRENT[name]
    return (PROMPT_DIR / f"{name}.{version}.txt").read_text(encoding="utf-8").strip()


def tag(name: str) -> str:
    """Label for the call log, e.g. 'rag_explainer@v1'."""
    return f"{name}@{CURRENT[name]}"

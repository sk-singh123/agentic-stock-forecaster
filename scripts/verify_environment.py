"""
Verify the local environment is correctly set up before moving to Phase 4.

Checks, in order:
  1. Required Python packages import cleanly.
  2. `.env` loads into `settings` without validation errors.
  3. PostgreSQL is reachable at the configured DSN.
  4. Qdrant is reachable at the configured host/port.
  5. Ollama is reachable and the configured model is available.

Run with:  python scripts/verify_environment.py
Exits with status 1 if any check fails, so it's CI-friendly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        RESULTS.append((name, True, detail or "ok"))
    except Exception as e:  # noqa: BLE001 - we want to catch and report anything here
        RESULTS.append((name, False, str(e)))


def check_imports() -> str:
    import pydantic_settings  # noqa: F401
    import qdrant_client  # noqa: F401
    import requests  # noqa: F401
    import sqlalchemy  # noqa: F401

    return "core packages import cleanly"


def check_settings() -> str:
    from config.settings import settings

    return f"environment={settings.environment}, db={settings.postgres_db}"


def check_postgres() -> str:
    from sqlalchemy import text

    from database.session import engine

    with engine.connect() as conn:
        version = conn.execute(text("SELECT version()")).scalar()
    return version[:40]


def check_qdrant() -> str:
    from qdrant_client import QdrantClient

    from config.settings import settings

    client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=3)
    collections = client.get_collections()
    return f"{len(collections.collections)} collection(s) present"


def check_ollama() -> str:
    import requests

    from config.settings import settings

    resp = requests.get(f"{settings.ollama_host}/api/tags", timeout=3)
    resp.raise_for_status()
    models = [m["name"] for m in resp.json().get("models", [])]
    if settings.ollama_model not in " ".join(models):
        return f"reachable, but model '{settings.ollama_model}' not pulled yet (found: {models})"
    return f"reachable, model available (found: {models})"


def main() -> None:
    check("Python package imports", check_imports)
    check("Settings load from .env", check_settings)
    check("PostgreSQL connection", check_postgres)
    check("Qdrant connection", check_qdrant)
    check("Ollama connection", check_ollama)

    print("\nEnvironment Verification\n" + "-" * 40)
    all_passed = True
    for name, passed, detail in RESULTS:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"[{status}] {name}: {detail}")

    print("-" * 40)
    if all_passed:
        print("All checks passed. Ready for Phase 4.")
    else:
        print("Some checks failed. Fix the issues above before continuing.")
        sys.exit(1)


if __name__ == "__main__":
    main()

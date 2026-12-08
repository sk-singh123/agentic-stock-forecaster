"""
End-to-end smoke run of the dashboard in whatever mode the environment sets,
driven through Streamlit's AppTest harness with no mocks:

  select stocks -> forecasts -> risk -> critics -> news (+ sentiment) -> Ask

Prints a JSON summary (timings, selected stocks, skipped LLM steps) and
exits non-zero if any section raised or showed an error.

    DEMO_MODE=true LLM_PROVIDER=none QDRANT_MODE=local EMBEDDING_PROVIDER=hash \
        python scripts/demo_smoke.py --out data/runs/demo_smoke.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from config.settings import settings  # noqa: E402


def button(app, label):
    return next(b for b in app.button if b.label == label)


def timed(summary, name, action):
    started = time.perf_counter()
    app = action()
    summary["seconds"][name] = round(time.perf_counter() - started, 2)
    problems = [e.value for e in app.exception] + [e.value for e in app.error]
    if problems:
        summary["problems"][name] = [str(p)[:300] for p in problems]
    return app


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", default="US")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--models", default="naive,arima,rolling_std,garch,mc_gbm,mc_bootstrap")
    parser.add_argument("--out")
    args = parser.parse_args()

    summary = {"mode": {"demo_mode": settings.demo_mode, "llm_provider": settings.llm_provider,
                        "qdrant_mode": settings.qdrant_mode, "embedding_provider": settings.embedding_provider,
                        "database": settings.database_url.split(":")[0]},
               "seconds": {}, "problems": {}}
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=300)
    timed(summary, "load", app.run)
    if args.country != "US":
        app.selectbox[0].set_value(args.country)
        app.run()
    app.number_input[0].set_value(args.n)
    timed(summary, "select_and_analyze", lambda: button(app, "Select and Analyze Stocks").click().run())
    ctx = app.session_state["context"]
    summary.update(run_id=ctx.run_id, symbols=list(ctx.symbols),
                   weights={s: round(w, 4) for s, w in ctx.allocations.items()},
                   data_through=min(ctx.data_timestamps.values()), source=ctx.settings["source"])

    app.sidebar.radio[0].set_value("Forecasting").run()
    app.multiselect[0].set_value(args.models.split(","))
    timed(summary, "forecasts", lambda: button(app, "Run forecasts and held-out evaluation").click().run())
    forecasts = app.session_state["context"].get("forecasting")
    summary["forecasts"] = {s: {"selected": r.get("selected_model"), "volatility": r.get("volatility", {}).get("selected_model"),
                                "distribution": r.get("distribution", {}).get("selected_model"),
                                "fitted": sorted(r.get("models", {})), "skipped": r.get("skipped"),
                                "failed": r.get("failures") or r.get("error"),
                                "holdout_mase": {m: round(v["mase"], 3) for m, v in r.get("models", {}).items()
                                                 if v.get("mase") is not None}}
                            for s, r in forecasts.items()}

    for section in ("Risk", "Critics"):
        timed(summary, section.lower(), lambda: app.sidebar.radio[0].set_value(section).run())
    critics = app.session_state["context"].get("critics") or {}
    summary["critics"] = {s: {"buy_reasons": len(c["Reasons to consider buying"]),
                              "wait_reasons": len(c["Reasons to avoid or wait"]),
                              "missing_evidence": len(c["Conflicting signals and missing evidence"])}
                          for s, c in critics.items()}

    app.sidebar.radio[0].set_value("News").run()
    next(c for c in app.checkbox if c.label.startswith("Score news sentiment")).check()
    timed(summary, "news", lambda: button(app, "Refresh news").click().run())
    news = app.session_state["context"].get("news") or {}
    summary["news"] = {s: {"articles": r.get("actual"), "sentiment_status": r.get("sentiment_status")}
                       for s, r in news.items()}

    app.sidebar.radio[0].set_value("Ask").run()
    app.text_area[0].set_value("Which selected stock has the highest allocation and why?")
    timed(summary, "ask", lambda: button(app, "Ask").click().run())
    _, answer = app.session_state["assistant_response"]
    summary["ask"] = {"status": answer["status"], "answer": answer["answer"][:300]}

    summary["skipped_llm_steps"] = sorted(
        {"news_sentiment" for r in news.values() if str(r.get("sentiment_status", "")).startswith("Sentiment skipped")}
        | ({"ask"} if answer["status"] == "unavailable" else set()))
    summary["ok"] = not summary["problems"]
    text = json.dumps(summary, indent=1, default=str)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

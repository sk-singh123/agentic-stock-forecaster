"""
Agent eval: 20 scripted runs of the real LangGraph pipeline with faults injected,
plus 20 follow-up questions scored for tool selection.

For every run it checks three things:
  completed     the run returned a result instead of crashing the caller
  right branch  the path the graph took (or the status) is the one this scenario calls for
  clear message the user-facing reason contains the words that tell someone what happened and what to do

    python evals/agent_eval.py                      # synthetic prices, fixed seed
    python evals/agent_eval.py --snapshot real      # the bundled market-data snapshot

Results go to evals/results/agent_eval.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import database.models  # noqa: E402,F401
from agents.runtime import AgentRequest, run_agent  # noqa: E402
from analysis import snapshot  # noqa: E402
from config.settings import settings  # noqa: E402
from database.session import Base  # noqa: E402

UNIVERSE = ["AAPL", "MSFT", "JPM", "KO", "XOM"]
FULL_PATH = ["data", "screening", "correlation", "graph_build", "forecasting", "portfolio", "risk", "critic",
             "rag_check"]


def setting(stack, **values):
    for key, value in values.items():
        stack.enter_context(patch.object(settings, key, value))


def fake_ollama(text="AAPL's net margin is 21.0% according to the stored facts. Context is limited to this run."):
    class Reply:
        status_code = 200

        def json(self):
            return {"message": {"content": text}, "prompt_eval_count": 410, "eval_count": 38}
    return lambda *a, **k: Reply()


def llm_down(*a, **k):
    raise requests.ConnectionError("connection refused")


def http_status(code):
    class Reply:
        status_code = code
        text = "denied"

        def json(self):
            return {}
    return lambda *a, **k: Reply()


def once_then_ok(real, exc):
    state = {"raised": False}

    def wrapper(*a, **k):
        if not state["raised"]:
            state["raised"] = True
            raise exc
        return real(*a, **k)
    return wrapper


def bullish_model_suite():
    """Adds a model that always predicts +15%, so the suite disagrees by far more than the critic's 3% rule."""
    import forecasting.engine as fe

    from forecasting.models.arima_model import ARIMAForecaster

    class Bullish(ARIMAForecaster):
        def _predict(self, horizon, n_paths=None):
            result = super()._predict(horizon, n_paths)
            result.point[:] = math.log(1.15)
            return result
    return {**fe.DEFAULT_MODELS, "arima": lambda horizon: Bullish()}


def slow(seconds):
    def node(*a, **k):
        time.sleep(seconds)
    return node


def all_reasons(out):
    result = out.get("result") or {}
    portfolio = result.get("portfolio") or {}
    objections = [f"{o['criterion']}: {o['evidence']}" for c in (result.get("critiques") or {}).values()
                  for o in c["objections"]]
    parts = [*objections, *(result.get("skipped_steps") or {}).values(), *(result.get("errors") or []), *(result.get("log") or []),
             portfolio.get("reason", "")]
    return " | ".join(str(p) for p in parts)


# name, category, request overrides, setup(stack), expectation
SCENARIOS = [
    ("baseline, LLM off", "happy path", {}, lambda s: None,
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "LLM steps are turned off"}),
    ("LLM up and grounded", "happy path", {},
     lambda s: (setting(s, llm_provider="ollama"), s.enter_context(patch("llm.client.requests.post", fake_ollama()))),
     {"status": "completed", "path": FULL_PATH + ["explainer", "finalize"], "message": "explainer_node: explained",
      "llm_calls": "one per shortlisted stock"}),
    ("unknown ticker in universe", "missing data", {"universe": UNIVERSE[:4] + ["ZZZZ"]}, lambda s: None,
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "ZZZZ is not in the bundled snapshot"}),
    ("every ticker unknown", "missing data", {"universe": ["ZZZZ", "YYYY"]}, lambda s: None,
     {"status": "completed_no_candidates", "path": ["data", "screening", "no_candidates"],
      "message": "no symbols passed screening"}),
    ("benchmark missing", "missing data", {"benchmark": "QQQQ"}, lambda s: None,
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "QQQQ is not in the bundled snapshot"}),
    ("fundamentals missing", "missing data", {},
     lambda s: s.enter_context(patch("data_collection.sources.snapshot_source.seed_metrics_from_snapshot",
                                     lambda db, symbol: 0)),
     # By design a missing ratio is "not checked", not "failed", so RSI alone can pass a stock;
     # the critic is the safeguard and must flag every such stock as incomplete.
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "completeness", "critic": "incomplete_data"}),
    ("price provider down", "provider down", {},
     lambda s: s.enter_context(patch("data_collection.sources.snapshot_source.SnapshotCollector.fetch",
                                     side_effect=ConnectionError("price provider unreachable"))),
     {"status": "completed_no_candidates", "path": ["data", "screening", "no_candidates"],
      "message": "price provider unreachable"}),
    ("database locked once during screening", "provider down", {},
     lambda s: s.enter_context(patch("screening.screener.StockScreener.store_results", once_then_ok(
         __import__("screening.screener", fromlist=["StockScreener"]).StockScreener.store_results,
         OperationalError("insert", {}, Exception("database is locked"))))),
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "LLM steps are turned off",
      "retried": "screening"}),
    ("LLM server down", "LLM down", {},
     lambda s: (setting(s, llm_provider="ollama", llm_retry_wait_s=0),
                s.enter_context(patch("llm.client.requests.post", llm_down))),
     {"status": "completed", "path": FULL_PATH + ["explainer", "finalize"], "message": "did not answer after 2 attempts"}),
    ("hosted LLM key rejected", "LLM down", {},
     lambda s: (setting(s, llm_provider="groq", groq_api_key="expired-key"),
                s.enter_context(patch("llm.client.requests.post", http_status(401)))),
     {"status": "completed", "path": FULL_PATH + ["explainer", "finalize"], "message": "rejected the API key"}),
    ("hosted LLM key missing", "LLM down", {},
     lambda s: setting(s, llm_provider="gemini", gemini_api_key=""),
     {"status": "completed", "path": FULL_PATH + ["explainer", "finalize"], "message": "GEMINI_API_KEY is empty"}),
    ("LLM budget of zero", "LLM down", {"llm_call_budget": 0},
     lambda s: (setting(s, llm_provider="ollama"), s.enter_context(patch("llm.client.requests.post", fake_ollama()))),
     {"status": "completed", "path": FULL_PATH + ["explainer", "finalize"], "message": "budget of 0 LLM calls"}),
    ("vector store off", "LLM down", {},
     lambda s: (setting(s, llm_provider="ollama", qdrant_mode="off"),
                s.enter_context(patch("llm.client.requests.post", fake_ollama()))),
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "vector store unreachable"}),
    ("explanation not requested", "happy path", {"skip_rag": True}, lambda s: None,
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "explanation not requested"}),
    ("all stocks fail strict screening", "all fail screening", {},
     lambda s: s.enter_context(patch("screening.criteria.default_criteria", lambda: __import__(
         "screening.criteria", fromlist=["ScreeningCriteria"]).ScreeningCriteria(min_roe=5.0))),
     {"status": "completed_no_candidates", "path": ["data", "screening", "no_candidates"],
      "message": "no symbols passed screening"}),
    ("conflicting forecasts", "conflicting forecasts", {},
     lambda s: s.enter_context(patch("forecasting.engine.DEFAULT_MODELS", bullish_model_suite())),
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "LLM steps are turned off",
      "critic": "forecast_dispersion"}),
    ("forecasting stuck", "timeout", {},
     lambda s: (s.enter_context(patch.dict("agents.runtime.NODE_TIMEOUT_S", {"forecasting": 1})),
                s.enter_context(patch("forecasting.engine.ForecastingEngine.run_default_suite", slow(5)))),
     {"status": "stopped_timeout", "path": ["data", "screening", "correlation", "graph_build"],
      "message": "forecasting took longer than 1 s"}),
    ("weight cap too tight", "portfolio", {"max_weight": 0.15}, lambda s: None,
     {"status": "completed", "path": FULL_PATH + ["finalize"], "message": "can't add up to 100%"}),
    ("invalid ticker in request", "bad input", {"universe": ["AAPL", "DROP TABLE"]}, None,
     {"status": "rejected", "message": "not valid ticker"}),
    ("history window too short", "bad input", {"start_date": date(2026, 6, 1)}, None,
     {"status": "rejected", "message": "400 calendar days"}),
]

# question, expected tool, expected symbol (or None)
CHAT_QUESTIONS = [
    ("What's the risk on JPM?", "risk", "JPM"),
    ("How volatile is KO?", "risk", "KO"),
    ("What was XOM's worst drawdown?", "risk", "XOM"),
    ("Is MSFT safe to hold?", "risk", "MSFT"),
    ("Show me Apple's VaR", "risk", "AAPL"),
    ("Forecast AAPL for the next 2 weeks", "forecast", "AAPL"),
    ("Where will MSFT be next month?", "forecast", "MSFT"),
    ("Predict KO over 15 trading days", "forecast", "KO"),
    ("What's the price target for JPM next week?", "forecast", "JPM"),
    ("Give me a 5 day forecast for XOM", "forecast", "XOM"),
    ("Would KO pass if max debt to equity was 0.5?", "screen", "KO"),
    ("Which stocks pass the screen with ROE above 20%?", "screen", None),
    ("Does JPM still qualify under the default thresholds?", "screen", "JPM"),
    ("Filter out anything with debt above 1x", "screen", None),
    ("Why was AAPL picked?", "explain", "AAPL"),
    ("Explain XOM's results in plain words", "explain", "XOM"),
    ("What does the analysis say about MSFT's margins?", "explain", "MSFT"),
    ("Summarise what you know about KO", "explain", "KO"),
    ("Tell me about JPM", "explain", "JPM"),
    ("Is NVDA in this run?", "refuse", None),
]


def fresh_db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def run_scenario(name, category, overrides, setup, expect, base_request, trace_dir):
    record = {"scenario": name, "category": category}
    started = time.perf_counter()
    try:
        request = AgentRequest(**{**base_request, **overrides})
    except ValidationError as exc:
        message = str(exc)
        record.update(status="rejected", completed=True, right_branch=expect["status"] == "rejected",
                      clear_message=expect["message"] in message, nodes=0, seconds=0.0, message=message[:200])
        return record
    with ExitStack() as stack:
        setting(stack, llm_provider="none", qdrant_mode="local", embedding_provider="hash", llm_cache_enabled=False,
                qdrant_local_path=str(trace_dir / f"qdrant_{abs(hash(name))}"))
        if setup:
            setup(stack)
        try:
            out = run_agent(request, fresh_db(), run_id=f"eval-{len(name)}-{abs(hash(name)) % 10**6}",
                            trace_dir=trace_dir)
        except Exception as exc:  # noqa: BLE001 - a crash is exactly what this eval counts
            record.update(status="crashed", completed=False, right_branch=False, clear_message=False,
                          nodes=0, seconds=round(time.perf_counter() - started, 2), message=repr(exc)[:200])
            return record
    trace, reasons = out["trace"], all_reasons(out)
    path = trace["path"]
    right = out["status"] == expect["status"] and path == expect.get("path", path)
    if "retried" in expect:
        right &= any(n["node"] == expect["retried"] and n["status"] == "retrying" for n in trace["nodes"])
    if "llm_calls" in expect:
        shortlisted = len(out["result"].get("shortlist") or [])
        right &= shortlisted > 0 and trace["llm"]["calls"] == shortlisted
        right &= len(out["result"].get("explanations") or {}) == shortlisted
    if "critic" in expect:
        critiques = (out["result"].get("critiques") or {}).values()
        right &= bool(critiques) and all(any(o["criterion"] == expect["critic"] for o in c["objections"])
                                         for c in critiques)
        right &= all(c["confidence_level"] != "high" for c in critiques)
    record.update(status=out["status"], completed=out["status"] not in ("failed", "crashed"), right_branch=right,
                  clear_message=expect["message"] in reasons, nodes=len(trace["nodes"]),
                  seconds=round(time.perf_counter() - started, 2), path=path,
                  llm=trace["llm"], message=next((m for m in reasons.split(" | ") if expect["message"] in m), "")[:200])
    return record


def chat_eval(db, universe):
    from agents.chat import ChatSession
    results = []
    for question, tool, symbol in CHAT_QUESTIONS:
        session = ChatSession(db, universe)
        turn = session.ask(question)
        if tool == "refuse":
            ok = turn["tool"] is None and "isn't in this run" in turn["answer"]
        else:
            args = turn["args"] or {}
            chosen = args.get("symbol") or (args.get("symbols") or [None])[0] if len(args.get("symbols") or []) == 1 \
                else args.get("symbol")
            ok = turn["tool"] == tool and (symbol is None or chosen == symbol)
        results.append({"question": question, "expected": tool, "chosen": turn["tool"], "router": turn["router"],
                        "steps": turn["steps"], "correct": ok})
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--out", default=str(ROOT / "evals/results"))
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="agent_eval_"))
    stack = ExitStack()
    if args.snapshot == "synthetic":
        from tests.snapshot_fixture import write_snapshot
        folder = write_snapshot(work / "snap", {s: "Technology" for s in UNIVERSE} | {"SPY": "Benchmark", "NVDA": "Technology"},
                                start="2023-06-01")
        setting(stack, data_snapshot_dir=str(folder))
    setting(stack, demo_mode=True, llm_call_log=str(work / "llm_calls.jsonl"), provider_cache_path=str(work / "cache.sqlite"))
    snapshot._load.cache_clear()
    end = snapshot.end_date().date()
    base_request = {"universe": UNIVERSE, "start_date": date(end.year - 2, end.month, 1), "end_date": end,
                    "max_weight": 0.35}

    records = []
    for name, category, overrides, setup, expect in SCENARIOS:
        record = run_scenario(name, category, overrides, setup, expect, base_request, work / "traces")
        records.append(record)
        print(f"{'OK ' if record['right_branch'] and record['clear_message'] else 'BAD'} {name}: {record['status']} "
              f"({record['seconds']} s)")

    with ExitStack() as s:
        setting(s, llm_provider=settings.llm_provider if args.snapshot == "real" else "none", llm_cache_enabled=False)
        db = fresh_db()
        run_agent(AgentRequest(**base_request), db, trace_dir=None)
        chat = chat_eval(db, UNIVERSE)
    stack.close()

    n = len(records)
    ran = [r for r in records if r["nodes"]]
    summary = {
        "date": time.strftime("%Y-%m-%d"), "snapshot": args.snapshot, "scenarios": n,
        "completion_rate": sum(r["completed"] for r in records) / n,
        "right_branch_rate": sum(r["right_branch"] for r in records) / n,
        "clear_message_rate": sum(r["clear_message"] for r in records) / n,
        "mean_nodes_per_run": round(statistics.mean(r["nodes"] for r in ran), 2),
        "median_seconds_per_run": round(statistics.median(r["seconds"] for r in ran), 2),
        "chat_questions": len(chat), "chat_router": sorted({c["router"] for c in chat if c["router"]}),
        "chat_tool_accuracy": sum(c["correct"] for c in chat) / len(chat),
        "chat_mean_steps": round(statistics.mean(c["steps"] for c in chat), 2),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "agent_eval.json").write_text(json.dumps({"summary": summary, "runs": records, "chat": chat},
                                                    indent=1, default=str), encoding="utf-8")
    lines = [f"# Agent eval ({summary['date']}, {args.snapshot} prices)", "",
             "| Measure | Result |", "|---|---|",
             f"| Scenarios | {n} |",
             f"| Completed without crashing | {summary['completion_rate']:.0%} |",
             f"| Took the right branch | {summary['right_branch_rate']:.0%} |",
             f"| Clear user-facing message | {summary['clear_message_rate']:.0%} |",
             f"| Nodes per run (mean) | {summary['mean_nodes_per_run']} |",
             f"| Seconds per run (median) | {summary['median_seconds_per_run']} |",
             f"| Chat tool selection ({', '.join(summary['chat_router'])} router) | "
             f"{summary['chat_tool_accuracy']:.0%} of {len(chat)} |", "",
             "| Scenario | Category | Status | Branch | Message |", "|---|---|---|---|---|"]
    lines += [f"| {r['scenario']} | {r['category']} | {r['status']} | {'yes' if r['right_branch'] else 'NO'} | "
              f"{'yes' if r['clear_message'] else 'NO'} |" for r in records]
    lines += ["", "| Question | Expected | Chosen | Correct |", "|---|---|---|---|"]
    lines += [f"| {c['question']} | {c['expected']} | {c['chosen']} | {'yes' if c['correct'] else 'NO'} |" for c in chat]
    (out / "agent_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

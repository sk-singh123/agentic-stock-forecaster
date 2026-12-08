"""
Follow-up questions about a finished run, answered by calling one existing tool
instead of re-running the agent.

Each tool has a typed argument model, so whatever picks the tool (the LLM, or
the keyword router when no LLM is configured) is validated before anything
runs. A session remembers the last stock it talked about, so "and its risk?"
works as a follow-up. At most MAX_STEPS tool calls per question.
"""

from __future__ import annotations

import json
import re
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from llm import LLMUnavailable, chat, prompts
from llm.guards import as_untrusted

MAX_STEPS = 2
ToolName = Literal["screen", "forecast", "risk", "explain"]


class ScreenArgs(BaseModel):
    symbols: list[str] = Field(min_length=1, max_length=30)
    max_debt_to_equity: float | None = Field(None, gt=0, le=20)
    min_roe: float | None = Field(None, ge=-1, le=2)
    min_net_margin: float | None = Field(None, ge=-1, le=1)


class ForecastArgs(BaseModel):
    symbol: str
    horizon: int = Field(10, ge=1, le=63)


class RiskArgs(BaseModel):
    symbol: str


class ExplainArgs(BaseModel):
    symbol: str
    question: str = Field(max_length=500)


TOOL_ARGS = {"screen": ScreenArgs, "forecast": ForecastArgs, "risk": RiskArgs, "explain": ExplainArgs}


class ToolCall(BaseModel):
    tool: ToolName
    args: dict


class ChatSession:
    def __init__(self, db, universe: list[str], run_result: dict | None = None):
        self.db = db
        self.universe = list(universe)
        self.run_result = run_result or {}
        self.last_symbol: str | None = None
        self.history: list[dict] = []

    # ---- choosing a tool ----

    def route(self, question: str) -> tuple[ToolCall, str]:
        """Returns (validated tool call, which router chose it)."""
        try:
            return self._route_with_llm(question), "llm"
        except (LLMUnavailable, ValueError, ValidationError):
            return self._route_with_rules(question), "rules"

    def _route_with_llm(self, question: str) -> ToolCall:
        context = (f"Run universe: {', '.join(self.universe)}. Previous stock: {self.last_symbol or 'none'}.\n"
                   f"Question: {as_untrusted(question, 500)}")
        reply = chat([{"role": "system", "content": prompts.load("chat_router")},
                      {"role": "user", "content": context}],
                     purpose=prompts.tag("chat_router"), json_mode=True, num_ctx=2048)
        match = re.search(r"\{.*\}", reply.text, re.DOTALL)
        if not match:
            raise ValueError("router reply had no JSON object")
        return self._validate(ToolCall.model_validate(json.loads(match.group(0))))

    def _route_with_rules(self, question: str) -> ToolCall:
        q = question.lower()
        outside = self._known_symbols_outside_run(question)
        if outside:
            raise ValueError(f"{', '.join(outside)} isn't in this run (it covers {', '.join(self.universe)}). "
                             "Start a new run to analyse it.")
        symbols = self._symbols_in(question)
        symbol = symbols[0] if symbols else self.last_symbol or self.universe[0]
        if any(w in q for w in ("forecast", "predict", "next week", "next month", "price target", "where will")):
            days = re.search(r"(\d+)\s*(?:trading\s*)?(day|session)", q)
            weeks = re.search(r"(\d+)\s*week", q)
            horizon = int(days.group(1)) if days else int(weeks.group(1)) * 5 if weeks else (
                5 if "next week" in q else 21 if "month" in q else 10)
            return self._validate(ToolCall(tool="forecast", args={"symbol": symbol, "horizon": min(63, horizon)}))
        if any(w in q for w in ("pass", "screen", "threshold", "debt", "roe", "margin", "filter", "qualify")):
            args = {"symbols": symbols or self.universe}
            number = re.search(r"(\d+(?:\.\d+)?)\s*(%|x)?", q)
            if number and "debt" in q:
                args["max_debt_to_equity"] = float(number.group(1))
            elif number and "roe" in q:
                args["min_roe"] = float(number.group(1)) / (100 if number.group(2) == "%" else 1)
            return self._validate(ToolCall(tool="screen", args=args))
        if any(w in q for w in ("risk", "volatil", "drawdown", "var", "sharpe", "beta", "safe", "crash")):
            return self._validate(ToolCall(tool="risk", args={"symbol": symbol}))
        return self._validate(ToolCall(tool="explain", args={"symbol": symbol, "question": question[:500]}))

    def _symbols_in(self, text: str) -> list[str]:
        upper = text.upper()
        return [s for s in self.universe if re.search(rf"(?<![A-Z]){re.escape(s.split('.')[0])}(?![A-Z])", upper)]

    def _known_symbols_outside_run(self, text: str) -> list[str]:
        from config.market_universe import MARKET_METADATA, all_candidates
        upper = text.upper()
        known = {s for country in MARKET_METADATA for s in all_candidates(country)} - set(self.universe)
        return sorted(s for s in known if re.search(rf"(?<![A-Z]){re.escape(s.split('.')[0])}(?![A-Z])", upper))

    def _validate(self, call: ToolCall) -> ToolCall:
        args = TOOL_ARGS[call.tool].model_validate(call.args)
        for symbol in getattr(args, "symbols", None) or [getattr(args, "symbol", None)]:
            if symbol and symbol not in self.universe:
                raise ValueError(f"{symbol} is not in this run")
        return ToolCall(tool=call.tool, args=args.model_dump())

    # ---- running a tool ----

    def run_tool(self, call: ToolCall) -> dict:
        return getattr(self, f"_tool_{call.tool}")(TOOL_ARGS[call.tool](**call.args))

    def _tool_screen(self, args: ScreenArgs) -> dict:
        from dataclasses import replace

        from screening.criteria import default_criteria
        from screening.screener import StockScreener
        criteria = default_criteria()
        overrides = {k: v for k, v in {"max_debt_to_equity": args.max_debt_to_equity, "min_roe": args.min_roe,
                                       "min_net_margin": args.min_net_margin}.items() if v is not None}
        criteria = replace(criteria, **overrides)
        results = [StockScreener(self.db).evaluate(s, criteria) for s in args.symbols]
        return {"thresholds_changed": overrides,
                "results": {r.symbol: {"passed": r.passed, "reasons": r.reasons} for r in results}}

    def _tool_forecast(self, args: ForecastArgs) -> dict:
        from database.queries import get_price_series
        from forecasting.workflow import evaluate
        series = get_price_series(self.db, args.symbol)
        series.index = pd.to_datetime(series.index)
        country = "India" if args.symbol.endswith((".NS", ".BO")) else "US"
        result = evaluate(series, args.horizon, ("naive", "arima", "garch"), 6, country)
        best = result["selected_model"]
        model = result["models"][best]
        volatility = result["volatility"]
        return {"symbol": args.symbol, "horizon": args.horizon, "selected_model": best,
                "last_close": round(float(series.iloc[-1]), 2), "forecast_end": round(model["future"][-1], 2),
                "band": [round(model["lower"][-1], 2), round(model["upper"][-1], 2)],
                "volatility_model": volatility["selected_model"],
                "forecast_volatility": round(volatility["models"][volatility["selected_model"]]["annualized_volatility"], 4),
                "holdout_mase": round(model["mase"], 3) if model["mase"] is not None else None,
                "dates": [result["dates"][0], result["dates"][-1]], "calendar_warning": result["calendar_warning"]}

    def _tool_risk(self, args: RiskArgs) -> dict:
        from database.queries import get_latest_risk_metrics, get_price_series
        from risk import metrics as rm
        stored = get_latest_risk_metrics(self.db, args.symbol)
        if stored:
            return {"symbol": args.symbol, "source": "stored by the run",
                    "metrics": {k: round(v, 4) for k, v in stored.items()}}
        # Stocks that failed screening never reach the risk node; their prices are still stored.
        prices = get_price_series(self.db, args.symbol).iloc[-252:]
        if len(prices) < 60:
            raise LookupError(f"Not enough price history for {args.symbol} to measure risk.")
        returns = prices.pct_change().dropna()
        computed = {"volatility": rm.annualized_volatility(returns), "max_drawdown": rm.max_drawdown(prices),
                    "var_95": rm.historical_var(returns), "cvar_95": rm.historical_cvar(returns),
                    "sharpe_ratio": rm.sharpe_ratio(returns)}
        return {"symbol": args.symbol, "source": "computed now from the last year of prices (it failed screening)",
                "metrics": {k: round(v, 4) for k, v in computed.items() if v is not None}}

    def _tool_explain(self, args: ExplainArgs) -> dict:
        from rag.documents import build_fact_documents
        from rag.explainer import StockExplainer
        # Only the stored-facts half of the explainer is needed; no vector store or embedder.
        explainer = StockExplainer.__new__(StockExplainer)
        explainer.db = self.db
        facts = [d["text"] for d in build_fact_documents(args.symbol, **explainer.gather_symbol_data(args.symbol))]
        if not facts:
            raise LookupError(f"No stored facts for {args.symbol} in this run.")
        return {"symbol": args.symbol, "facts": facts[:15]}

    # ---- one question ----

    def ask(self, question: str) -> dict:
        steps, router, call, output = 0, None, None, None
        error, attempt_question = None, question
        while steps < MAX_STEPS:
            steps += 1
            try:
                call, router = self.route(attempt_question)
                output = self.run_tool(call)
                break
            except (LookupError, ValueError, ValidationError) as exc:
                error = str(exc)
                # Only an LLM router can use the error to fix its choice; the keyword router would just
                # pick from the error text. And no retry puts a missing stock into the run.
                if router != "llm" or "isn't in this run" in error:
                    break
                attempt_question = f"{question} (previous attempt failed: {error})"
        if output is None:
            answer = f"I couldn't answer that from this run: {error}"
        else:
            self.last_symbol = call.args.get("symbol") or (call.args.get("symbols") or [None])[0]
            answer = self._answer(question, call, output)
        turn = {"question": question, "tool": call.tool if call else None, "args": call.args if call else None,
                "router": router, "steps": steps, "result": output, "answer": answer}
        self.history.append(turn)
        return turn

    def _answer(self, question: str, call: ToolCall, output: dict) -> str:
        try:
            reply = chat([{"role": "system", "content": prompts.load("rag_explainer")},
                          {"role": "user", "content": f"Tool {call.tool} returned:\n{json.dumps(output, default=str)}"
                                                      f"\n\nQuestion: {question}\n\nAnswer using only the tool output:"}],
                         purpose=prompts.tag("rag_explainer"))
            return reply.text
        except LLMUnavailable:
            return describe(call.tool, output)


def describe(tool: str, output: dict) -> str:
    """Plain-language answer straight from tool output, used when no LLM is configured."""
    if tool == "forecast":
        warning = f" {output['calendar_warning']}" if output.get("calendar_warning") else ""
        return (f"{output['symbol']}: the {output['selected_model']} model, chosen on held-out data, puts the price "
                f"near {output['forecast_end']} on {output['dates'][1]} ({output['horizon']} sessions), with a 95% "
                f"interval of {output['band'][0]} to {output['band'][1]}. Volatility forecast: "
                f"{output['forecast_volatility']:.1%} a year ({output['volatility_model']}). Last close {output['last_close']}. "
                f"Held-out MASE {output['holdout_mase']}: error relative to a one-day naive step in training, so "
                f"multi-day forecasts sit above 1 even for good models; compare it across models.{warning}")
    if tool == "risk":
        parts = ", ".join(f"{k} {v}" for k, v in output["metrics"].items())
        return f"Risk for {output['symbol']} ({output['source']}): {parts}."
    if tool == "screen":
        lines = [f"{s}: {'passes' if r['passed'] else 'fails'}" + (f" ({'; '.join(r['reasons'])})" if r["reasons"] else "")
                 for s, r in output["results"].items()]
        changed = f" with {output['thresholds_changed']}" if output["thresholds_changed"] else ""
        return f"Screening{changed}: " + "; ".join(lines) + "."
    return f"What this run knows about {output['symbol']}: " + " ".join(output["facts"][:6])

"""Chat mode: typed tool calls, follow-ups, refusals and the no-LLM path."""

import numpy as np
import pandas as pd
import pytest

from agents.chat import ChatSession, describe
from config.settings import settings
from database.models.price import PriceBar

UNIVERSE = ["AAPL", "MSFT", "KO"]


@pytest.fixture
def session(db_session, monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "none")
    rng = np.random.default_rng(3)
    dates = pd.bdate_range(end="2026-12-04", periods=320)
    for symbol in UNIVERSE + ["SPY"]:
        close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(dates))))
        db_session.add_all(PriceBar(symbol=symbol, date=d.date(), open=c, high=c * 1.01, low=c * 0.99, close=c,
                                    adj_close=c, volume=1_000_000, source="snapshot") for d, c in zip(dates, close))
    db_session.commit()
    return ChatSession(db_session, UNIVERSE)


def test_forecast_question_becomes_a_typed_forecast_call(session):
    turn = session.ask("Where will MSFT be in 2 weeks?")
    assert (turn["tool"], turn["args"], turn["router"]) == ("forecast", {"symbol": "MSFT", "horizon": 10}, "rules")
    assert turn["result"]["dates"][0] > "2026-12-04"
    assert "MSFT" in turn["answer"]


def test_follow_up_uses_the_previous_stock(session):
    session.ask("Where will KO be next week?")
    follow_up = session.ask("and how risky is it?")
    assert (follow_up["tool"], follow_up["args"]["symbol"]) == ("risk", "KO")


def test_risk_is_computed_from_prices_when_the_run_stored_none(session):
    turn = session.ask("What's the drawdown risk on AAPL?")
    assert turn["result"]["source"].startswith("computed now")
    assert turn["result"]["metrics"]["max_drawdown"] < 0
    assert turn["result"]["metrics"]["volatility"] > 0


def test_stock_outside_the_run_is_refused_without_running_a_tool(session):
    turn = session.ask("forecast NVDA instead")
    assert turn["tool"] is None
    assert turn["answer"].startswith("I couldn't answer that from this run: NVDA isn't in this run")


def test_screen_what_if_changes_only_the_named_threshold(session):
    turn = session.ask("Would KO pass if max debt to equity was 0.5?")
    assert turn["tool"] == "screen"
    assert turn["result"]["thresholds_changed"] == {"max_debt_to_equity": 0.5}


def test_llm_router_choice_is_validated_and_falls_back_to_rules(session, monkeypatch):
    class Reply:
        status_code = 200

        def json(self):
            return {"message": {"content": '{"tool": "forecast", "args": {"symbol": "TSLA", "horizon": 500}}'}}

    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr("llm.client.requests.post", lambda *a, **k: Reply())
    call, router = session.route("Forecast AAPL for 5 days")
    assert router == "rules"  # TSLA and horizon 500 both fail validation, so the LLM's pick is discarded
    assert (call.tool, call.args) == ("forecast", {"symbol": "AAPL", "horizon": 5})


def test_answer_without_llm_reads_straight_from_tool_output():
    text = describe("screen", {"thresholds_changed": {}, "results": {"KO": {"passed": False,
                                                                              "reasons": ["roe 0.04 below minimum 0.05"]}}})
    assert text == "Screening: KO: fails (roe 0.04 below minimum 0.05)."


def test_session_keeps_history(session):
    session.ask("risk on MSFT")
    session.ask("risk on AAPL too")
    assert [(t["tool"], t["args"]["symbol"]) for t in session.history] == [("risk", "MSFT"), ("risk", "AAPL")]

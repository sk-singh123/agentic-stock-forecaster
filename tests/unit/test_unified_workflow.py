from datetime import date, datetime, timezone
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
import pytest
import requests

from analysis.context import AnalysisContext
from analysis.analytics import correlation, risk_analysis
from analysis.fundamentals import metric_rows, health_summary
from analysis.workflow import analyze
from portfolio.constrained import bounds, round_weights, allocate
from screening.selection import candidates, select
from forecasting.workflow import evaluate, future_dates, future_trading_days
from news.scoped import curate, score_articles
from rag.context_assistant import retrieve, compare, ask
from database.run_store import persist


@pytest.fixture
def prices():
    rng = np.random.default_rng(8)
    dates = pd.bdate_range(end="2026-09-29", periods=1580)
    return pd.DataFrame(100*np.exp(np.cumsum(rng.normal(.0003,.012,(len(dates),6)),axis=0)),
                        index=dates, columns=["AAPL","MSFT","GOOGL","NVDA","AVGO","ORCL"])


def make_context(prices, n=4):
    selection = select(prices, "US", ["Technology"], ["1 year","6 months"], n, .4, "Balanced")
    ctx = AnalysisContext(tuple(selection["symbols"]), selection["weights"], "US", ("Technology",),
                          ("1 year","6 months"), 10, "SPY", {"test":True},
                          {s:str(prices.index[-1].date()) for s in selection["symbols"]})
    ctx.put("selection", selection, ctx.run_id, ctx.symbols)
    return ctx


def test_country_sector_and_duplicates():
    assert all(s.endswith(".NS") for s in candidates("India", ["Banking"]))
    stocks = candidates("US", ["Technology", "Communication Services"])
    assert list(stocks).count("GOOGL") == 1
    with pytest.raises(ValueError):
        candidates("US", ["Banking"])
    with pytest.raises(ValueError):
        candidates("India", [])


@pytest.mark.parametrize("preference", ["Conservative","Balanced","Growth"])
def test_exact_n_and_repeatability(prices, preference):
    args = (prices,"US",["Technology"],["5 years","3 years","1 year","6 months"],4,.3,preference)
    result = select(*args)
    assert len(set(result["symbols"])) == 4
    assert select(*args) == result
    assert sum(round(w*10000) for w in result["weights"].values()) == 10000
    assert all(.01<=w<=.3 for w in result["weights"].values())


def test_shortfall_and_ipo(prices):
    prices.loc[prices.index[:-80], "AAPL"] = np.nan
    with pytest.raises(ValueError, match="only 5 eligible"):
        select(prices,"US",["Technology"],["1 year"],6,.3,"Balanced")
    result = select(prices,"US",["Technology"],["1 year"],5,.3,"Balanced")
    assert "AAPL" in result["excluded"]
    assert "AAPL" not in result["symbols"]


@pytest.mark.parametrize("n,cap", [(4,.2),(0,.5),(2,float("nan")),(101,1)])
def test_infeasibility(n, cap):
    with pytest.raises(ValueError):
        bounds(n,cap)


@pytest.mark.parametrize("n,cap", [(3,.34),(4,.25),(7,.2),(50,.05),(1,1)])
def test_rounding_constraints(n,cap):
    weights = round_weights(pd.Series(np.linspace(.001,2,n)),cap)
    lo,hi = bounds(n,cap)
    units = np.rint(weights*10000).astype(int)
    assert units.sum()==10000
    assert units.min()>=lo and units.max()<=hi


def test_solver_fallback_valid(prices):
    with patch("portfolio.constrained.min_variance", side_effect=RuntimeError("failed")):
        weights, warning = allocate(prices.iloc[:,:4].pct_change().dropna(),.3,"Balanced")
    assert warning and weights.sum()==1 and weights.max()<=.3


def test_selection_cutoff_excludes_later_observations(prices):
    cutoff = prices.index[-30]
    original = select(prices.loc[:cutoff],"US",["Technology"],["1 year"],4,.3,"Balanced",cutoff)
    changed = prices.copy()
    changed.loc[changed.index>cutoff,"AAPL"] *= 100
    assert select(changed,"US",["Technology"],["1 year"],4,.3,"Balanced",cutoff)==original


def test_context_isolation_and_missing(prices):
    ctx = make_context(prices)
    with pytest.raises(ValueError, match="stale"):
        ctx.put("forecasting", {}, "different-run", ctx.symbols)
    with pytest.raises(ValueError):
        ctx.put("news", {}, ctx.run_id, ["TSLA"])
    assert ctx.get("news") is None
    with pytest.raises(ValueError):
        retrieve(ctx,["news"],["TSLA"])
    assert "news" in retrieve(ctx,["news"],ctx.symbols)["missing"]
    with pytest.raises(ValueError, match="payload"):
        ctx.put("news", {"TSLA": {}}, ctx.run_id, ctx.symbols)
    outside = ctx.get("selection")
    outside["symbols"].append("TSLA")
    assert "TSLA" not in ctx.get("selection")["symbols"]


def test_missing_financials_not_zero():
    rows = metric_rows({"revenueGrowth":0, "profitMargins":None, "currentRatio":1.2},"Banking")
    values = {r["metric"]:r for r in rows}
    assert values["Revenue growth"]["value"] == 0
    assert values["Net profit margin"]["value"] is None
    assert values["Current ratio"]["value"] is None
    assert "capital adequacy" in health_summary(rows,"Banking")
    assert all("reporting_period" in r and "source" in r and "units" in r for r in rows)


def test_correlations_missing_overlap(prices):
    partial = prices.iloc[:100,:2].copy()
    partial.iloc[:50,0] = np.nan
    matrix, counts = correlation(partial)
    assert pd.isna(matrix.iloc[0,1])
    assert counts.iloc[0,1]<60


def test_joint_risk_respects_dependence(prices):
    same = pd.DataFrame({"A":prices.AAPL,"B":prices.AAPL})
    result = risk_analysis(same,{"A":.5,"B":.5},horizon=10)
    assert result["scenarios"]["A"]["p05_return"] == pytest.approx(result["scenarios"]["Weighted basket"]["p05_return"])
    assert sum(result["risk_contribution"].values())==pytest.approx(1)


MODELS = ["naive", "arima", "rolling_std", "garch", "mc_gbm", "mc_bootstrap"]


def test_forecast_holdout_never_changes_selection(prices):
    series = prices.AAPL.iloc[-400:]
    original = evaluate(series,10,MODELS,6)
    changed = series.copy()
    changed.iloc[-10:] *= 2
    altered = evaluate(changed,10,MODELS,6)
    assert original["failures"] == altered["failures"] == {}
    assert original["cutoffs"] == altered["cutoffs"]
    assert pd.Timestamp(original["cutoffs"][-1]) < pd.Timestamp(original["holdout_dates"][0])
    for a, b, key in ((original, altered, "selection_mae"), (original["volatility"], altered["volatility"], "selection_qlike"),
                      (original["distribution"], altered["distribution"], "selection_crps")):
        assert a["selected_model"] == b["selected_model"]
        for name in a["models"]:
            assert a["models"][name][key] == b["models"][name][key]
    for name, model in original["models"].items():
        assert model["predicted"] == altered["models"][name]["predicted"]
        assert model["hold_lower"] == altered["models"][name]["hold_lower"]
        assert len(model["future"])==10


def test_evaluate_keeps_target_groups_apart(prices):
    result = evaluate(prices.AAPL.iloc[-400:],10,MODELS,6)
    assert set(result["models"]) == {"naive","arima"} and result["selected_model"] in result["models"]
    assert set(result["volatility"]["models"]) == {"rolling_std","garch"}
    assert set(result["distribution"]["models"]) == {"mc_gbm","mc_bootstrap"}
    for model in result["models"].values():
        assert all(l95<=l80<=f<=u80<=u95 for l95,l80,f,u80,u95 in zip(model["lower"],model["lower_80"],model["future"],model["upper_80"],model["upper"]))


def test_evaluate_adds_each_groups_baseline(prices):
    result = evaluate(prices.AAPL.iloc[-400:],10,["garch"],4)
    assert set(result["models"]) == {"naive"} and set(result["volatility"]["models"]) == {"garch","rolling_std"}
    assert result["distribution"] == {"models":{},"selected_model":None}


def test_evaluate_reports_heavy_models_as_skipped_in_light_mode(prices):
    result = evaluate(prices.AAPL.iloc[-400:],10,["naive","cnn_lstm"],4)
    assert "light mode" in result["skipped"]["cnn_lstm"] and result["failures"] == {}


def test_forecast_insufficient_history(prices):
    with pytest.raises(ValueError,match="Insufficient history"):
        evaluate(prices.AAPL.iloc[-100:],20)


def test_exchange_holidays():
    dates = future_dates("US","2026-07-02",2)
    assert str(dates[0].date())=="2026-07-06"
    dates = future_dates("India","2026-10-01",2)
    assert str(dates[0].date())=="2026-10-05"
    assert pd.Timestamp("2026-11-08") in future_dates("India","2026-11-06",3)


def test_india_forecast_into_2027_falls_back_to_weekdays_with_warning():
    dates, warning = future_trading_days("India", "2026-12-30", 5)
    assert [str(d.date()) for d in dates] == ["2026-12-31", "2027-01-01", "2027-01-04", "2027-01-05", "2027-01-06"]
    assert all(d.weekday() < 5 for d in dates)
    assert "NSE holidays are only verified through 2026" in warning


def test_india_dates_inside_verified_year_carry_no_warning():
    _, warning = future_trading_days("India", "2026-10-01", 5)
    assert warning is None


def test_us_2027_dates_use_nyse_rules_without_warning():
    dates, warning = future_trading_days("US", "2027-06-30", 3)
    # 2 Jul 2027 is a Friday; NYSE observes Independence Day (Sunday 4 Jul) on Monday 5 Jul.
    assert [str(d.date()) for d in dates] == ["2027-07-01", "2027-07-02", "2027-07-06"]
    assert warning is None


def test_evaluate_reports_calendar_warning_for_2027_india_horizon():
    prices = pd.Series(100 + np.arange(400) * 0.1, index=pd.bdate_range(end="2026-12-24", periods=400))
    result = evaluate(prices, 10, ["naive", "arima"], 8, country="India")
    assert result["dates"][-1].startswith("2027-")
    assert "verified through 2026" in result["calendar_warning"]


def test_news_per_stock_dedup_ambiguity():
    stamp = int(datetime(2026,9,29,tzinfo=timezone.utc).timestamp())
    rows = [{"datetime":stamp,"headline":"Apple earnings","url":"https://a.test/x?tracking=1","related":"AAPL","summary":"Apple results"},
            {"datetime":stamp,"headline":"Apple earnings","url":"https://b.test/y","related":"AAPL"},
            {"datetime":stamp,"headline":"Unrelated company","url":"https://a.test/z","related":"CAT"},
            {"datetime":stamp,"headline":"Apple guidance","url":"https://a.test/y","related":"AAPL"}]
    result = curate(rows,"AAPL","Apple Inc",date(2026,9,1),date(2026,9,30),10)
    assert result["actual"]==2 and result["requested"]==10
    assert curate(rows,"AAPL","Apple Inc",date(2026,9,1),date(2026,9,30),1)["actual"]==1
    assert curate(rows,"MSFT","Microsoft",date(2026,9,1),date(2026,9,30),10)["actual"]==0
    assert "+00:00" in result["articles"][0]["published_at"]


def test_ollama_unavailable_and_comparison(prices):
    ctx = make_context(prices)
    computed = compare(ctx,"selection","allocation",ctx.symbols)
    assert computed["range"] == pytest.approx(max(ctx.allocations.values())-min(ctx.allocations.values()))
    with patch("llm.client.requests.post",side_effect=requests.ConnectionError), \
            patch("config.settings.settings.llm_retry_wait_s", 0):
        result = ask(ctx,"Compare allocations",["selection"],ctx.symbols)
    assert result["status"]=="unavailable"
    assert ctx.get("selection") is not None


def test_optional_news_sentiment_failure():
    class Broken:
        def score(self,*args):
            raise ConnectionError()
    result = {"AAPL":{"articles":[{"headline":"h","summary":"s","sentiment":"Not scored"}]}}
    assert "unavailable" in score_articles(result,Broken())["AAPL"]["sentiment_status"]


def test_end_to_end_scoped_pipeline_and_persistence(prices,tmp_path,monkeypatch):
    ctx = make_context(prices)
    frames = {s:pd.DataFrame({"open":prices[s],"high":prices[s]*1.01,"low":prices[s]*.99,
                             "close":prices[s],"adj_close":prices[s],"volume":1000}) for s in ctx.symbols}
    calls = []
    def financials(s,sector):
        calls.append(s)
        return {"company":s,"rows":metric_rows({},sector),"health":"Missing financials"}
    result = analyze(ctx,frames,financial_provider=financials)
    assert set(calls)==set(ctx.symbols)
    assert set(result["context"].get("critics"))==set(ctx.symbols)
    assert "SPY" not in result["context"].get("correlation")["matrix"]
    monkeypatch.setenv("PERSIST_POSTGRES","false")
    path = persist(ctx,tmp_path)
    assert json.loads(open(path,encoding="utf-8").read())["run_id"]==ctx.run_id
    with pytest.raises(ValueError):
        analyze(ctx,{**frames,"SPY":frames[ctx.symbols[0]]},financial_provider=financials)


def test_navigation_and_empty_dashboard():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file("dashboard/app.py",default_timeout=20).run()
    assert not app.exception
    assert app.sidebar.radio[0].options == ["Stock Selection","Fundamentals","Technicals","Correlation & Graph","Forecasting","Risk","Critics","News","Ask"]
    app.sidebar.radio[0].set_value("Fundamentals").run()
    assert not app.exception and "Start in Stock Selection" in app.info[0].value


def test_qdrant_run_revision_isolation(prices):
    from rag.run_documents import search_run, revision, index_run
    ctx = make_context(prices)
    ctx.put("critics", {s:{"text":"test evidence"} for s in ctx.symbols}, ctx.run_id, ctx.symbols)
    class Embed:
        def embed(self,texts):
            return [[0.1]*3 for _ in texts]
    class Store:
        def ensure_collection(self):
            pass
        def upsert(self,points):
            self.points = points
        def search(self,vector,**kwargs):
            assert kwargs["run_id"]==ctx.run_id and kwargs["revision"]==revision(ctx)
            return [{"payload":{"run_id":"old","symbol":kwargs["symbol_filter"],"revision":revision(ctx)}}]
    store = Store()
    assert index_run(ctx,store,Embed())["documents"]==len(ctx.symbols)
    assert all(p["payload"]["run_id"]==ctx.run_id for p in store.points)
    assert search_run(ctx,"question",ctx.symbols,store,Embed()) == []


def test_postgres_price_provider_preserves_ohlcv(db_session, monkeypatch):
    from analysis.providers import load_prices
    from database.models.price import PriceBar
    from contextlib import contextmanager
    db_session.add(PriceBar(symbol="AAPL",date=date(2026,9,29),open=10,high=12,low=9,close=11,adj_close=10.5,volume=100,source="yfinance"))
    db_session.commit()
    @contextmanager
    def session():
        yield db_session
    # Keep SQLite fixture on its owning thread for this provider unit test.
    from concurrent.futures import Future
    class InlinePool:
        def __init__(self,**kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
        def submit(self,fn,*args):
            f = Future()
            try:
                f.set_result(fn(*args))
            except Exception as exc:
                f.set_exception(exc)
            return f
    monkeypatch.setattr("database.session.SessionLocal",session)
    monkeypatch.setattr("analysis.providers.ThreadPoolExecutor",InlinePool)
    frames,errors = load_prices(["AAPL"],date(2026,1,1),date(2026,9,30),"PostgreSQL")
    assert not errors
    assert frames["AAPL"].adj_close.iloc[0]==10.5
    assert frames["AAPL"].open.iloc[0]==10


def test_news_sentiment_marked_skipped_when_llm_is_off(monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "llm_provider", "none")
    result = {"AAPL": {"articles": [{"headline": "Apple beats estimates", "summary": "", "sentiment": "Not scored"}]},
              "TCS.NS": {"articles": [{"headline": "TCS wins deal", "summary": "", "sentiment": "Not scored"}]}}
    scored = score_articles(result)
    for symbol in ("AAPL", "TCS.NS"):
        assert scored[symbol]["sentiment_status"].startswith("Sentiment skipped: LLM steps are turned off")
        assert scored[symbol]["articles"][0]["sentiment"] == "Not scored"


def test_ask_reports_the_reason_when_llm_is_off(prices, monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "llm_provider", "none")
    ctx = make_context(prices)
    result = ask(ctx, "Compare allocations", ["selection"], ctx.symbols)
    assert result["status"] == "unavailable"
    assert "LLM_PROVIDER=none" in result["answer"]

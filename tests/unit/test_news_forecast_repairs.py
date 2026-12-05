import builtins
import json
from datetime import date
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from analysis.serialization import dumps
from analysis.context import AnalysisContext
from database.run_store import persist
from forecasting.workflow import future_dates, future_trading_days, evaluate
from news.scoped import fetch_news


def without_calendar(real_import):
    def importing(name,*args,**kwargs):
        if name == "pandas_market_calendars":
            raise ModuleNotFoundError("No module named pandas_market_calendars", name=name)
        return real_import(name,*args,**kwargs)
    return importing


def test_forecasts_work_without_calendar_package():
    prices = pd.Series(100+np.arange(400)*.1, index=pd.bdate_range(end="2026-09-29",periods=400))
    with patch("builtins.__import__",side_effect=without_calendar(builtins.__import__)):
        result = evaluate(prices,20,["naive","drift","lag_ridge"],8)
        assert set(result["models"]) >= {"naive","drift","lag_ridge"}
        assert result["dates"][0]=="2026-09-30"
        assert future_dates("US","2026-07-02",1)[0]==pd.Timestamp("2026-07-06")
        assert future_dates("India","2026-10-01",1)[0]==pd.Timestamp("2026-10-05")
        dates, warning = future_trading_days("US","2026-12-31",2)
        assert [str(d.date()) for d in dates] == ["2027-01-01","2027-01-04"]
        assert "only verified through 2026" in warning


def test_persistence_handles_missing_numbers(tmp_path,monkeypatch):
    monkeypatch.setenv("PERSIST_POSTGRES","false")
    ctx = AnalysisContext(("AAPL",),{"AAPL":1.0},"US",("Technology",),("1 year",),20,"SPY",{}, {})
    ctx.put("old_results", {"nan":float("nan"),"infinity":np.float64("inf"),"missing":pd.NA,"array":np.array([1,np.nan])},ctx.run_id,ctx.symbols)
    raw = json.loads(dumps(ctx.snapshot()))
    values = raw["results"]["old_results"]["data"]
    assert values=={"nan":None,"infinity":None,"missing":None,"array":[1,None]}
    assert json.loads(open(persist(ctx,tmp_path),encoding="utf-8").read())==raw


def test_news_works_without_finnhub_key_and_deduplicates(monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings,"finnhub_api_key","")
    article = {"content":{"title":"Apple earnings rise","summary":"Apple reports results","pubDate":"2026-09-29T12:00:00Z",
        "canonicalUrl":{"url":"https://example.com/article"},"provider":{"displayName":"Example Publisher"}}}
    with patch("yfinance.Ticker") as ticker, patch("news.scoped.yahoo_rss",return_value=[]):
        ticker.return_value.get_news.return_value = [article,article]
        result = fetch_news("AAPL","Apple Inc.",date(2026,9,16),date(2026,9,30),10)
    assert result["provider"]=="Yahoo Finance"
    assert result["actual"]==1 and result["requested"]==10
    assert result["articles"][0]["publisher"]=="Example Publisher"


def test_explicit_finnhub_requires_key_but_auto_falls_back(monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings,"finnhub_api_key","")
    with pytest.raises(ValueError,match="FINNHUB_API_KEY"):
        fetch_news("AAPL","Apple",date(2026,9,1),date(2026,9,30),10,"Finnhub")
    monkeypatch.setattr(settings,"finnhub_api_key","test-placeholder")
    with patch("news.scoped.fetch_finnhub",side_effect=RuntimeError()), patch("news.scoped.fetch_yahoo",return_value={"actual":0}):
        assert "used Yahoo" in fetch_news("AAPL","Apple",date(2026,9,1),date(2026,9,30),10)["notice"]


def test_rss_fallback_when_yahoo_api_returns_empty():
    from unittest.mock import Mock
    response = Mock()
    response.content = b'<rss><channel><item><title>Apple earnings</title><description>Apple results</description><link>https://example.com/apple</link><pubDate>Tue, 29 Sep 2026 12:00:00 GMT</pubDate></item></channel></rss>'
    with patch("yfinance.Ticker") as ticker, patch("news.scoped.requests.get",return_value=response):
        ticker.return_value.get_news.return_value=[]
        result=fetch_news("AAPL","Apple Inc.",date(2026,9,16),date(2026,9,30),10,"Yahoo Finance")
    assert result["actual"]==1
    assert result["articles"][0]["url"]=="https://example.com/apple"

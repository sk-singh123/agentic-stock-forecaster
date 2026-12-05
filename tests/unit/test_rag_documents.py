from datetime import date

from rag.documents import build_fact_documents, _make_id


def test_build_fact_documents_from_metrics():
    docs = build_fact_documents("AAPL", metrics={"net_margin": 0.245, "debt_to_equity": 1.5})
    texts = {d["text"] for d in docs}
    assert "AAPL's net margin is 24.5%." in texts
    assert "AAPL's debt-to-equity ratio is 1.50." in texts


def test_build_fact_documents_from_indicators():
    docs = build_fact_documents("AAPL", indicators={"rsi_14": 62.348})
    assert docs[0]["text"] == "AAPL's 14-day RSI is currently 62.35."


def test_build_fact_documents_from_risk():
    docs = build_fact_documents("AAPL", risk={"volatility": 0.284, "beta": 1.12})
    texts = {d["text"] for d in docs}
    assert "AAPL's annualized volatility is 28.4%." in texts
    assert "AAPL's beta relative to the benchmark is 1.12." in texts


def test_build_fact_documents_from_screening_passed():
    docs = build_fact_documents(
        "AAPL", screening={"passed": True, "data_completeness": 1.0, "reasons": [], "score": 0.812}
    )
    texts = {d["text"] for d in docs}
    assert "AAPL passed the stock screening criteria (data completeness 100%)." in texts
    assert "AAPL received a composite screening score of 0.812 relative to its peers." in texts
    assert not any("screening notes" in t for t in texts)


def test_build_fact_documents_from_screening_failed_includes_reasons():
    docs = build_fact_documents(
        "AAPL",
        screening={"passed": False, "data_completeness": 0.8, "reasons": ["roe 3.0% below minimum 5.0%"], "score": None},
    )
    texts = {d["text"] for d in docs}
    assert "AAPL did not pass the stock screening criteria (data completeness 80%)." in texts
    assert any("roe 3.0% below minimum 5.0%" in t for t in texts)
    assert not any("composite screening score" in t for t in texts)


def test_build_fact_documents_from_forecasts_with_backtest_mae():
    docs = build_fact_documents(
        "AAPL",
        forecasts={
            "arima": {
                "as_of_date": date(2026, 7, 1),
                "target_date": date(2026, 7, 15),
                "horizon_days": 10,
                "predicted_value": 215.32,
            }
        },
        backtest_maes={"arima": 3.21},
    )
    assert "backtested MAE of $3.21" in docs[0]["text"]
    assert "$215.32" in docs[0]["text"]
    assert "2026-07-15" in docs[0]["text"]


def test_build_fact_documents_forecast_without_backtest_mae_omits_it():
    docs = build_fact_documents(
        "AAPL",
        forecasts={
            "naive": {
                "as_of_date": date(2026, 7, 1),
                "target_date": date(2026, 7, 15),
                "horizon_days": 10,
                "predicted_value": 200.00,
            }
        },
    )
    assert "backtested MAE" not in docs[0]["text"]


def test_build_fact_documents_handles_all_none_gracefully():
    docs = build_fact_documents("AAPL")
    assert docs == []


def test_build_fact_documents_unknown_metric_falls_back_to_readable_name():
    docs = build_fact_documents("AAPL", metrics={"some_new_metric": 0.5})
    assert "some new metric" in docs[0]["text"]


def test_document_ids_are_deterministic():
    id1 = _make_id("AAPL", "metric", "net_margin")
    id2 = _make_id("AAPL", "metric", "net_margin")
    assert id1 == id2


def test_document_ids_differ_across_symbols_and_categories():
    id_a = _make_id("AAPL", "metric", "net_margin")
    id_b = _make_id("MSFT", "metric", "net_margin")
    id_c = _make_id("AAPL", "indicator", "net_margin")
    assert len({id_a, id_b, id_c}) == 3


def test_all_document_ids_within_one_symbol_are_unique():
    docs = build_fact_documents(
        "AAPL",
        metrics={"net_margin": 0.2, "roe": 0.15},
        indicators={"rsi_14": 55.0},
        risk={"volatility": 0.3},
    )
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids))


def test_build_fact_documents_skips_news_when_no_sentiment_available():
    docs = build_fact_documents("AAPL", news={"mean_sentiment": None, "n_articles": 0, "notable_statements": []})
    assert not any(d["payload"]["category"] == "news" for d in docs)


def test_build_fact_documents_default_news_kwarg_produces_no_news_docs():
    """Distinct from test_build_fact_documents_news_none_produces_no_news_docs
    below: this checks the OMITTED-kwarg default behaves the same as an
    explicit news=None, rather than just checking explicit None again."""
    docs = build_fact_documents("AAPL", metrics={"net_margin": 0.2})
    assert not any(d["payload"]["category"].startswith("news") for d in docs)


# --- news sentiment / notable statement documents ---


def test_build_fact_documents_from_news_sentiment():
    docs = build_fact_documents(
        "AAPL",
        news={"mean_sentiment": 0.42, "n_articles": 5, "notable_statements": []},
    )
    texts = {d["text"] for d in docs}
    assert any("positive" in t and "0.42" in t and "5 recent article" in t for t in texts)


def test_build_fact_documents_from_negative_news_sentiment():
    docs = build_fact_documents(
        "AAPL",
        news={"mean_sentiment": -0.5, "n_articles": 3, "notable_statements": []},
    )
    texts = {d["text"] for d in docs}
    assert any("negative" in t for t in texts)


def test_build_fact_documents_from_neutral_news_sentiment():
    docs = build_fact_documents(
        "AAPL",
        news={"mean_sentiment": 0.05, "n_articles": 2, "notable_statements": []},
    )
    texts = {d["text"] for d in docs}
    assert any("neutral" in t for t in texts)


def test_build_fact_documents_includes_notable_statements():
    docs = build_fact_documents(
        "AAPL",
        news={
            "mean_sentiment": 0.1,
            "n_articles": 1,
            "notable_statements": [
                {"headline": "CEO announces new strategy", "published_at": date(2026, 7, 1), "reason": "Major strategic pivot announced"}
            ],
        },
    )
    texts = {d["text"] for d in docs}
    assert any("CEO announces new strategy" in t and "Major strategic pivot announced" in t and "2026-07-01" in t for t in texts)


def test_build_fact_documents_news_none_produces_no_news_docs():
    docs = build_fact_documents("AAPL", news=None)
    assert not any(d["payload"]["category"] in ("news", "news_notable") for d in docs)


def test_build_fact_documents_news_with_no_scored_articles_produces_no_docs():
    """mean_sentiment=None (e.g. articles collected but not yet scored) should
    produce no sentiment document — we don't want to claim a sentiment reading
    that doesn't actually exist yet."""
    docs = build_fact_documents("AAPL", news={"mean_sentiment": None, "n_articles": 0, "notable_statements": []})
    assert not any(d["payload"]["category"] == "news" for d in docs)
from unittest.mock import patch
from datetime import date, timedelta
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from config.market_universe import all_candidates


def test_selection_navigation_forecasts_and_reselection(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_POSTGRES","false")
    dates = pd.bdate_range(end=date.today()-timedelta(days=1), periods=1580)
    rng = np.random.default_rng(11)
    frames = {}
    for symbol in all_candidates("US")+["SPY"]:
        close = pd.Series(100*np.exp(np.cumsum(rng.normal(.0002,.01,len(dates)))),index=dates)
        frames[symbol] = pd.DataFrame({"open":close,"high":close*1.01,"low":close*.99,"close":close,"adj_close":close,"volume":1000})
    with patch("analysis.providers.collect_candidates",return_value=(frames,{})), \
         patch("analysis.fundamentals.fetch_fundamentals",return_value={"company":"Fixture company","rows":[],"health":"Unavailable test financials"}), \
         patch("database.run_store.persist",return_value=str(tmp_path/"run.json")):
        app = AppTest.from_file("dashboard/app.py",default_timeout=120).run()
        app.button[0].click().run()
        assert not app.exception
        assert not app.error
        ctx = app.session_state["context"]
        first_run = ctx.run_id
        assert len(ctx.symbols)==5
        for section in ["Fundamentals","Technicals","Correlation & Graph","Risk","Critics","News","Ask"]:
            app.sidebar.radio[0].set_value(section).run()
            assert not app.exception, section
            assert not app.error, section
            assert app.session_state["context"].run_id==first_run
        app.sidebar.radio[0].set_value("Forecasting").run()
        app.multiselect[0].set_value(["naive","arima","garch","mc_bootstrap"])
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert set(app.session_state["context"].get("forecasting"))==set(ctx.symbols)
        app.sidebar.radio[0].set_value("Stock Selection").run()
        app.number_input[0].set_value(4)
        app.button[0].click().run()
        assert not app.exception and not app.error
        newer = app.session_state["context"]
        assert len(newer.symbols)==4 and newer.run_id!=first_run
        assert newer.get("forecasting") is None
        assert newer.get("news") is None

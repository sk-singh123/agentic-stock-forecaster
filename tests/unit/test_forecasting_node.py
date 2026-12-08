from unittest.mock import MagicMock, patch


from agents.nodes.forecasting_node import make_forecasting_node


def _fake_suite(symbol: str, has_error: bool = False) -> dict:
    if has_error:
        return {"arima": {"error": "boom"}, "naive": {"backtest": {"mae": 1.0}, "n_forecasted": 14}}
    return {"arima": {"backtest": {"mae": 1.0}, "n_forecasted": 14}, "naive": {"backtest": {"mae": 2.0}, "n_forecasted": 14},
            "garch": {"backtest": {"qlike": -8.0}}, "cnn_lstm": {"skipped": "cnn_lstm is skipped in light mode"}}


# --- default (parallelism=1) path: must behave EXACTLY as before this feature existed ---

def test_sequential_path_used_when_parallelism_is_one():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL", "MSFT"], "horizon": 14}

    with patch("config.settings.settings.forecasting_symbol_parallelism", 1), \
         patch("forecasting.engine.ForecastingEngine") as MockEngine:
        MockEngine.return_value.run_default_suite.side_effect = lambda symbol, horizon: _fake_suite(symbol)
        node = make_forecasting_node(fake_db)
        result = node(state)

    # The engine must be constructed with the SHARED db (not a fresh per-thread session)
    MockEngine.assert_called_once_with(fake_db)
    assert set(result["forecasts"]) == {"AAPL", "MSFT"}
    assert result["errors"] == []
    assert "ran model suite for 2 symbols" in result["log"][-1]
    MockEngine.return_value.load_panel.assert_called_once_with(["AAPL", "MSFT"])


def test_one_model_is_selected_per_target_and_skips_are_not_errors():
    with patch("config.settings.settings.forecasting_symbol_parallelism", 1), \
         patch("forecasting.engine.ForecastingEngine") as MockEngine:
        MockEngine.return_value.run_default_suite.side_effect = lambda symbol, horizon: _fake_suite(symbol)
        result = make_forecasting_node(MagicMock())({"shortlist": ["AAPL"]})
    assert result["selected_models"]["AAPL"] == {"return": "arima", "price_paths": None, "volatility": "garch"}
    assert "light mode" in result["skipped_steps"]["cnn_lstm"] and result["errors"] == []


def test_naive_fallback_is_reported_as_a_skipped_step():
    with patch("config.settings.settings.forecasting_symbol_parallelism", 1), \
         patch("forecasting.engine.ForecastingEngine") as MockEngine:
        MockEngine.return_value.run_default_suite.side_effect = lambda symbol, horizon: _fake_suite(symbol, has_error=True)
        result = make_forecasting_node(MagicMock())({"shortlist": ["AAPL"]})
    assert result["selected_models"]["AAPL"]["return"] == "naive"
    assert "using naive" in result["skipped_steps"]["forecast_model/AAPL"]


def test_sequential_path_collects_per_model_errors():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL"], "horizon": 14}

    with patch("config.settings.settings.forecasting_symbol_parallelism", 1), \
         patch("forecasting.engine.ForecastingEngine") as MockEngine:
        MockEngine.return_value.run_default_suite.side_effect = lambda symbol, horizon: _fake_suite(symbol, has_error=True)
        node = make_forecasting_node(fake_db)
        result = node(state)

    assert len(result["errors"]) == 1
    assert "forecasting_node/AAPL/arima" in result["errors"][0]


# --- parallel path (parallelism > 1) ---

def test_parallel_path_uses_a_fresh_session_per_symbol_not_the_shared_one():
    fake_shared_db = MagicMock()
    state = {"shortlist": ["AAPL", "MSFT", "JPM"], "horizon": 14}
    created_sessions = []

    def fake_session_local():
        s = MagicMock()
        created_sessions.append(s)
        return s

    with patch("config.settings.settings.forecasting_symbol_parallelism", 3), \
         patch("database.session.SessionLocal", side_effect=fake_session_local), \
         patch("forecasting.engine.ForecastingEngine") as MockEngine:
        MockEngine.return_value.run_default_suite.side_effect = lambda symbol, horizon: _fake_suite(symbol)
        node = make_forecasting_node(fake_shared_db)
        result = node(state)

    assert set(result["forecasts"]) == {"AAPL", "MSFT", "JPM"}
    # Every symbol got its OWN session — never the shared one passed into the node.
    assert len(created_sessions) == 3
    for call_args in MockEngine.call_args_list:
        engine_db_arg = call_args[0][0]
        assert engine_db_arg is not fake_shared_db
    # Each per-symbol session must be closed, whether or not its work succeeded.
    for s in created_sessions:
        s.close.assert_called_once()


def test_parallel_path_one_symbol_failing_does_not_stop_the_others():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL", "BROKEN", "MSFT"], "horizon": 14}

    def run_default_suite(symbol, horizon):
        if symbol == "BROKEN":
            raise RuntimeError("simulated total failure for this symbol")
        return _fake_suite(symbol)

    with patch("config.settings.settings.forecasting_symbol_parallelism", 3), \
         patch("database.session.SessionLocal", side_effect=lambda: MagicMock()), \
         patch("forecasting.engine.ForecastingEngine") as MockEngine:
        MockEngine.return_value.run_default_suite.side_effect = run_default_suite
        node = make_forecasting_node(fake_db)
        result = node(state)

    assert set(result["forecasts"]) == {"AAPL", "MSFT"}  # BROKEN excluded, others still present
    assert any("forecasting_node/BROKEN" in e for e in result["errors"])


def test_parallel_path_collects_per_model_errors_same_as_sequential():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL"], "horizon": 14}

    with patch("config.settings.settings.forecasting_symbol_parallelism", 2), \
         patch("database.session.SessionLocal", side_effect=lambda: MagicMock()), \
         patch("forecasting.engine.ForecastingEngine") as MockEngine:
        MockEngine.return_value.run_default_suite.side_effect = lambda symbol, horizon: _fake_suite(symbol, has_error=True)
        node = make_forecasting_node(fake_db)
        result = node(state)

    assert len(result["errors"]) == 1
    assert "forecasting_node/AAPL/arima" in result["errors"][0]


def test_parallel_path_preserves_existing_errors_from_state():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL"], "horizon": 14, "errors": ["screening_node: some earlier problem"]}

    with patch("config.settings.settings.forecasting_symbol_parallelism", 2), \
         patch("database.session.SessionLocal", side_effect=lambda: MagicMock()), \
         patch("forecasting.engine.ForecastingEngine") as MockEngine:
        MockEngine.return_value.run_default_suite.side_effect = lambda symbol, horizon: _fake_suite(symbol)
        node = make_forecasting_node(fake_db)
        result = node(state)

    assert "screening_node: some earlier problem" in result["errors"]
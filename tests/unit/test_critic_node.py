from unittest.mock import MagicMock, patch

from agents.nodes.critic_node import make_critic_node


def _fake_critique(symbol: str, confidence: str = "high", n_obj: int = 0) -> dict:
    return {
        "symbol": symbol,
        "objections": [{"criterion": "x", "severity": "low", "evidence": "e", "explanation": "x"}] * n_obj,
        "confidence_level": confidence,
        "confidence_score": {"high": 3, "medium": 2, "low": 0}[confidence],
        "n_objections": n_obj,
    }


def test_critic_node_challenges_every_shortlisted_symbol():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL", "MSFT"]}

    with patch("critic.engine.CriticEngine") as MockEngine:
        MockEngine.return_value.challenge.side_effect = lambda s: _fake_critique(s)
        node = make_critic_node(fake_db)
        result = node(state)

    MockEngine.assert_called_once_with(fake_db)
    assert set(result["critiques"]) == {"AAPL", "MSFT"}


def test_critic_node_logs_low_confidence_symbols():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL", "MSFT"]}

    def fake_challenge(symbol):
        return _fake_critique(symbol, confidence="low" if symbol == "MSFT" else "high", n_obj=4 if symbol == "MSFT" else 0)

    with patch("critic.engine.CriticEngine") as MockEngine:
        MockEngine.return_value.challenge.side_effect = fake_challenge
        node = make_critic_node(fake_db)
        result = node(state)

    assert "MSFT" in result["log"][-1]
    assert "LOW CONFIDENCE" in result["log"][-1]
    assert "AAPL" not in result["log"][-1].split("LOW CONFIDENCE")[-1]  # AAPL shouldn't be listed as low-confidence


def test_critic_node_no_low_confidence_symbols_logs_cleanly():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL"]}

    with patch("critic.engine.CriticEngine") as MockEngine:
        MockEngine.return_value.challenge.side_effect = lambda s: _fake_critique(s, confidence="high")
        node = make_critic_node(fake_db)
        result = node(state)

    assert "no low-confidence flags" in result["log"][-1]


def test_critic_node_preserves_existing_log_entries():
    fake_db = MagicMock()
    state = {"shortlist": ["AAPL"], "log": ["data_node: did something"]}

    with patch("critic.engine.CriticEngine") as MockEngine:
        MockEngine.return_value.challenge.side_effect = lambda s: _fake_critique(s)
        node = make_critic_node(fake_db)
        result = node(state)

    assert "data_node: did something" in result["log"]
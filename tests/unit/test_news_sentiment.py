import pytest

from news.sentiment import OllamaNewsSentimentClient


def test_parse_response_clean_json():
    text = '{"sentiment_score": 0.7, "sentiment_label": "positive", "is_notable_statement": false, "notable_reason": ""}'
    result = OllamaNewsSentimentClient._parse_response(text)
    assert result == {
        "sentiment_score": 0.7,
        "sentiment_label": "positive",
        "is_notable_statement": False,
        "notable_reason": "",
    }


def test_parse_response_tolerates_markdown_code_fences():
    text = '```json\n{"sentiment_score": -0.5, "sentiment_label": "negative", "is_notable_statement": true, "notable_reason": "CEO resigned"}\n```'
    result = OllamaNewsSentimentClient._parse_response(text)
    assert result["sentiment_score"] == -0.5
    assert result["is_notable_statement"] is True
    assert result["notable_reason"] == "CEO resigned"


def test_parse_response_tolerates_surrounding_text():
    text = 'Here is my analysis: {"sentiment_score": 0.1, "sentiment_label": "neutral", "is_notable_statement": false, "notable_reason": ""} Hope that helps!'
    result = OllamaNewsSentimentClient._parse_response(text)
    assert result["sentiment_score"] == 0.1


def test_parse_response_returns_none_for_no_json_at_all():
    assert OllamaNewsSentimentClient._parse_response("I cannot analyze this.") is None


def test_parse_response_returns_none_for_malformed_json():
    assert OllamaNewsSentimentClient._parse_response('{"sentiment_score": 0.5, invalid}') is None


def test_parse_response_returns_none_for_missing_required_keys():
    text = '{"sentiment_score": 0.5, "sentiment_label": "positive"}'  # missing is_notable_statement, notable_reason
    assert OllamaNewsSentimentClient._parse_response(text) is None


def test_parse_response_clamps_out_of_range_score():
    text = '{"sentiment_score": 5.0, "sentiment_label": "positive", "is_notable_statement": false, "notable_reason": ""}'
    result = OllamaNewsSentimentClient._parse_response(text)
    assert result["sentiment_score"] == 1.0  # clamped to the documented max


def test_parse_response_clamps_negative_out_of_range_score():
    text = '{"sentiment_score": -5.0, "sentiment_label": "negative", "is_notable_statement": false, "notable_reason": ""}'
    result = OllamaNewsSentimentClient._parse_response(text)
    assert result["sentiment_score"] == -1.0


def test_parse_response_normalizes_unexpected_label_to_neutral():
    text = '{"sentiment_score": 0.0, "sentiment_label": "SOMETHING_WEIRD", "is_notable_statement": false, "notable_reason": ""}'
    result = OllamaNewsSentimentClient._parse_response(text)
    assert result["sentiment_label"] == "neutral"


def test_parse_response_returns_none_for_non_numeric_score():
    text = '{"sentiment_score": "very positive", "sentiment_label": "positive", "is_notable_statement": false, "notable_reason": ""}'
    assert OllamaNewsSentimentClient._parse_response(text) is None


# --- retry behavior on transient connection failures ---


def test_score_retries_once_and_recovers_from_a_transient_failure(monkeypatch):
    """First call raises (simulating a connection blip), second succeeds —
    proves the retry decorator actually gives a transient failure a second chance."""
    import types

    call_count = {"n": 0}

    class FakeMessage:
        content = '{"sentiment_score": 0.3, "sentiment_label": "positive", "is_notable_statement": false, "notable_reason": ""}'

    class FakeResponse:
        message = FakeMessage()

    class FakeClient:
        def __init__(self, host=None, timeout=None):
            assert timeout == 30

        def chat(self, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ConnectionError("simulated transient connection failure")
            return FakeResponse()

    fake_ollama = types.SimpleNamespace(Client=FakeClient)
    monkeypatch.setitem(__import__("sys").modules, "ollama", fake_ollama)

    from news.sentiment import OllamaNewsSentimentClient
    client = OllamaNewsSentimentClient()
    result = client.score("Some headline", "Some summary")

    assert call_count["n"] == 2  # failed once, retried, succeeded on the second attempt
    assert result["sentiment_score"] == 0.3


def test_score_raises_after_exhausting_retries_on_persistent_failure(monkeypatch):
    import types

    class FakeClient:
        def __init__(self, host=None, timeout=None):
            assert timeout == 30

        def chat(self, **kwargs):
            raise ConnectionError("server is down")

    fake_ollama = types.SimpleNamespace(Client=FakeClient)
    monkeypatch.setitem(__import__("sys").modules, "ollama", fake_ollama)

    from news.sentiment import OllamaNewsSentimentClient
    client = OllamaNewsSentimentClient()

    with pytest.raises(Exception):  # tenacity wraps/re-raises after exhausting attempts
        client.score("Some headline", "Some summary")

"""The RAG eval's scoring rules, checked on hand-written answers."""

from evals.rag_eval import INSUFFICIENT, grounded, numbers

CONTEXT = "TCS.NS's net margin is 21.0%.\nTCS.NS's maximum drawdown is -11.7%.\nTCS.NS's 14-day RSI is currently 60.73."


def test_answer_using_only_context_numbers_is_grounded():
    assert grounded("TCS.NS has a 21.0% net margin and its 14-day RSI is 60.73.", CONTEXT)


def test_an_invented_number_is_not_grounded():
    assert not grounded("TCS.NS's net margin is 23.5%, up from last year.", CONTEXT)


def test_answer_with_no_numbers_counts_as_grounded():
    assert grounded("The context does not mention the CEO's remarks.", CONTEXT)


def test_refusal_wording_is_recognised():
    for answer in ("The context is insufficient to answer this.", "The provided facts do not contain employee counts.",
                   "I cannot determine the largest shareholder from this context.",
                   "That information isn't available in the context."):
        assert INSUFFICIENT.search(answer), answer
    assert not INSUFFICIENT.search("TCS.NS's net margin is 21.0%.")


def test_number_parsing_handles_currency_commas_and_signs():
    assert numbers("₹1,745.20 and -11.7% and $0.55") == {1745.2, -11.7, 0.55}


def test_offline_search_matches_word_forms():
    import numpy as np

    from rag.embeddings import HashEmbeddingClient
    question, right, wrong = HashEmbeddingClient().embed(
        ["How volatile has KO been?", "KO's annualized volatility is 18.9%.", "KO's current ratio is 1.46."])
    assert np.dot(question, right) > np.dot(question, wrong) + 0.1


def test_gold_answers_about_past_volatility_are_not_forecasts():
    import json

    from evals.rag_eval import GOLD
    items = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines()]
    volatile = [i for i in items if i["question"].startswith("How volatile")]
    assert volatile and not any("forecast" in i["gold_fact"] for i in volatile)

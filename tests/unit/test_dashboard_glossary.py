from dashboard.glossary import GLOSSARY, explain


def test_explain_exact_lowercase_key():
    assert explain("roe") == GLOSSARY["roe"]


def test_explain_is_case_insensitive():
    assert explain("ROE") == GLOSSARY["roe"]
    assert explain("Roe") == GLOSSARY["roe"]


def test_explain_handles_title_case_with_spaces():
    # dashboard code often does name.replace("_", " ").title() before display —
    # explain() needs to reverse that to find the underlying key.
    assert explain("Debt To Equity") == GLOSSARY["debt_to_equity"]


def test_explain_returns_none_for_unknown_key():
    assert explain("not_a_real_metric") is None


def test_every_glossary_entry_is_a_non_empty_string():
    for key, value in GLOSSARY.items():
        assert isinstance(value, str) and len(value) > 0, f"empty/invalid explanation for '{key}'"
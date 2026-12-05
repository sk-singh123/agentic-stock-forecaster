from screening.criteria import ScreeningCriteria, default_criteria


def test_default_criteria_has_sane_values():
    c = default_criteria()
    assert c.min_net_margin == 0.0
    assert c.min_roe > 0
    assert c.max_debt_to_equity > 0
    assert c.min_current_ratio >= 1.0
    assert c.require_positive_fcf is True


def test_criteria_fields_can_be_individually_disabled():
    c = ScreeningCriteria(min_net_margin=None, min_roe=None)
    assert c.min_net_margin is None
    assert c.min_roe is None
    assert c.max_debt_to_equity is not None  # untouched fields keep their defaults
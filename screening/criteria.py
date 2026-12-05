"""
Configurable screening thresholds.

Every field is Optional[float] - set a field to None to skip that check
entirely (rather than deleting code or special-casing "0 means off",
which would be ambiguous for thresholds where 0 is a meaningful value).
"""

from dataclasses import dataclass


@dataclass
class ScreeningCriteria:
    min_net_margin: float | None = 0.0
    min_roe: float | None = 0.05
    max_debt_to_equity: float | None = 2.0
    min_current_ratio: float | None = 1.0
    require_positive_fcf: bool = True
    # Avoid names at momentum extremes: not deeply oversold (breakdown risk),
    # not deeply overbought (chasing a top) - both configurable, either can be None.
    min_rsi: float | None = 25.0
    max_rsi: float | None = 75.0


def default_criteria() -> ScreeningCriteria:
    """A reasonable general-purpose starting point - tune per strategy."""
    return ScreeningCriteria()

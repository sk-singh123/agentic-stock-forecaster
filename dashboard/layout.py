"""
Pure graph layout math — no networkx dependency. Nodes placed evenly on
a circle; good enough for the small symbol counts this dashboard shows
(dozens, not thousands), and one fewer dependency to install/explain.
"""

import math


def circular_layout(symbols: list[str], radius: float = 1.0) -> dict[str, tuple[float, float]]:
    """Returns {symbol: (x, y)}, evenly spaced around a circle of the given radius."""
    n = len(symbols)
    if n == 0:
        return {}
    if n == 1:
        return {symbols[0]: (0.0, 0.0)}

    positions = {}
    for i, symbol in enumerate(symbols):
        angle = 2 * math.pi * i / n
        positions[symbol] = (radius * math.cos(angle), radius * math.sin(angle))
    return positions
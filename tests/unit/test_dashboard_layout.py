import math

import pytest

from dashboard.layout import circular_layout


def test_circular_layout_empty_list():
    assert circular_layout([]) == {}


def test_circular_layout_single_symbol_at_origin():
    positions = circular_layout(["AAPL"])
    assert positions == {"AAPL": (0.0, 0.0)}


def test_circular_layout_returns_one_position_per_symbol():
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN"]
    positions = circular_layout(symbols)
    assert set(positions.keys()) == set(symbols)


def test_circular_layout_all_points_on_the_circle():
    symbols = ["A", "B", "C", "D", "E"]
    radius = 2.0
    positions = circular_layout(symbols, radius=radius)
    for x, y in positions.values():
        dist = math.sqrt(x**2 + y**2)
        assert dist == pytest.approx(radius)


def test_circular_layout_points_are_evenly_spaced():
    symbols = ["A", "B", "C", "D"]
    positions = circular_layout(symbols, radius=1.0)
    # For 4 points, adjacent points should be 90 degrees apart -> equal pairwise
    # distance between consecutive points (a property of even spacing).
    pts = [positions[s] for s in symbols]
    dists = []
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        dists.append(math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2))
    assert max(dists) - min(dists) < 1e-9
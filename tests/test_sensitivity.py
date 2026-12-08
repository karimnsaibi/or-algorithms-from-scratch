"""Sensitivity ranges, checked by perturbing the problem and re-solving with SciPy."""
import numpy as np
import pytest
from scipy.optimize import linprog

from or_algorithms import solve_lp


def scipy_max(c, A, b):
    res = linprog(-c, A_ub=A, b_ub=b, bounds=(0, None), method='highs')
    assert res.status == 0
    return -res.fun


def inside(value, low, high):
    """A point well inside [low, high], capping infinite ends."""
    low, high = max(low, value - 10), min(high, value + 10)
    return low + 0.9 * (high - low), low + 0.1 * (high - low)


def random_lp(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(2, 6, size=2)
    c = rng.integers(1, 20, n).astype(float)
    A = rng.integers(1, 10, (m, n)).astype(float)    # positive rows: bounded and feasible
    b = rng.integers(10, 100, m).astype(float)
    return c, A, b


def test_zenith_ranges():
    r = solve_lp([70, 50], [[4, 3], [2, 1], [1, 1]], [240, 100, 60])
    np.testing.assert_allclose(r.c_ranges, [[50, 100], [35, 70]])
    np.testing.assert_allclose(r.b_ranges, [[220, np.inf], [60, 120], [50, 70]])


@pytest.mark.parametrize('seed', range(60))
def test_cost_inside_range_keeps_the_plan(seed):
    c, A, b = random_lp(seed)
    r = solve_lp(c, A, b)
    for j, (low, high) in enumerate(r.c_ranges):
        for value in inside(c[j], low, high):
            changed = c.copy()
            changed[j] = value
            assert changed @ r.x == pytest.approx(scipy_max(changed, A, b), abs=1e-6)


@pytest.mark.parametrize('seed', range(60))
def test_rhs_inside_range_keeps_the_shadow_price(seed):
    c, A, b = random_lp(seed)
    r = solve_lp(c, A, b)
    for i, (low, high) in enumerate(r.b_ranges):
        for value in inside(b[i], low, high):
            changed = b.copy()
            changed[i] = value
            expected = r.objective + r.shadow_prices[i] * (value - b[i])
            assert scipy_max(c, A, changed) == pytest.approx(expected, abs=1e-6)

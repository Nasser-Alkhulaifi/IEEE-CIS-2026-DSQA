"""Properties of the submitted fuzzy measure and Choquet integral (paper Eq. 2, Table I)."""
import itertools
import random

import fuzzy_measure as fm
from dsqa_index import _MU, choquet


def test_measure_is_normalised_and_monotone():
    assert _MU[frozenset()] == 0.0 and _MU[frozenset([0, 1, 2])] == 1.0
    for a, b in itertools.product(_MU, repeat=2):
        if a <= b:
            assert _MU[a] <= _MU[b] + 1e-12


def test_indices_match_table_one():
    assert [round(fm.shapley(i), 3) for i in range(3)] == [0.642, 0.127, 0.232]
    assert round(fm.interaction(0, 1), 3) == -0.005
    assert round(fm.interaction(0, 2), 3) == 0.105
    assert round(fm.interaction(1, 2), 3) == -0.025


def test_choquet_is_bounded_idempotent_and_monotone():
    rng = random.Random(0)
    for _ in range(2000):
        x = [rng.random() for _ in range(3)]
        c = choquet(x)
        assert min(x) - 1e-12 <= c <= max(x) + 1e-12
        y = [v + rng.random() * (1 - v) for v in x]
        assert choquet(y) >= c - 1e-12
    for v in (0.0, 0.3, 1.0):
        assert abs(choquet([v, v, v]) - v) < 1e-12

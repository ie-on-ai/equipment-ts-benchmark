"""Unit tests for the frozen battery protocol: life, points, valid cycles, rivals, splits."""

from __future__ import annotations

import numpy as np
import pytest

from eqbench import battery as B
from eqbench import splits


def test_life_from_q_recorded_at_stop_and_censored():
    assert B.life_from_q([1.0, 0.9, 0.87, 0.8], 0.88, 0.89) == 3
    assert B.life_from_q([1.0, 0.9, 0.885], 0.88, 0.89) == 4  # stopped at the limit
    assert B.life_from_q([1.0, 0.95], 0.88, 0.89) is None  # censored
    assert B.life_from_q([1.0, 0.7], 0.80, None) == 2


def test_warn_points_and_context():
    assert B.warn_points(None) == []
    assert B.warn_points(100) == []
    assert B.warn_points(105) == [100]
    assert B.warn_points(130) == [100, 110, 120]
    q = [float(i) for i in range(1, 2001)]
    c = B.context(q, 1500)
    assert len(c) == 1024 and c[-1] == 1500.0 and c[0] == 477.0


def test_tj_valid_keeps_only_confirmed_jumps():
    q = [1.0, 0.99, 0.98, 0.6, 0.97, 0.96]
    ok = B._tj_valid(q)
    assert ok[:3] == [True, True, True]
    assert ok[3] is False  # a single jump is not kept
    assert ok[4] is True  # back within the band is accepted at once
    q = [1.0, 0.99, 0.98, 0.6, 0.61, 0.62, 0.97]
    ok = B._tj_valid(q)
    assert ok[3:6] == [True, True, True]  # three consecutive jumps keep the run
    assert ok[6] is False
    assert B._tj_valid([1.0, 0.4, 0.99])[1] is False  # below half nominal dropped


def test_ref_forecast_line_recovers_a_straight_line():
    y = 2.0 - 0.001 * np.arange(1, 301)
    q = B.ref_forecast(y.astype(np.float32), "line", horizon=100)
    assert q.shape == (100, 9)
    expect = 2.0 - 0.001 * np.arange(301, 401)
    assert np.max(np.abs(q[:, 4] - expect)) < 1e-6


def test_raw_warnings_path_and_min_head():
    limit = 0.88
    path = np.full((1, 100, 11), 1.0)
    path[0, 50, 5] = 0.87
    assert B.raw_warnings(path, limit, min_head=False) == [True]
    assert B.raw_warnings(np.full((1, 100, 11), 1.0), limit, min_head=False) == [False]
    mn = np.full((1, 1, 11), 1.0)
    mn[0, 0, 5] = 0.87
    assert B.raw_warnings(mn, limit, min_head=True) == [True]


def test_split_manifests_counts_and_order():
    m = splits.load_held("matr")
    h = splits.load_held("hust")
    t = splits.load_held("tongji")
    assert (len(m), len(h), len(t)) == (68, 50, 69)
    assert m[0]["barcode"] == "EL150800453113"
    assert h[0]["cell"] == "1-2"
    assert t[0]["cell"] == "NCA CY25-025_1 #2"
    with pytest.raises(ValueError):
        splits.check_manifest("hust", {"1-1"})
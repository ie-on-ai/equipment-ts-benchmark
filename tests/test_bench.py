"""Unit tests for leakage guards, license gates, scoring invariants, and ridge rival."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from eqbench import models as M
from eqbench.score import classify_early_warning, score_probabilistic_horizon


def test_apache_only_blocks_timestral_and_allows_chronos3():
    assert "timestral" not in M.allowed_models(apache_only=True)
    assert "timestral" in M.allowed_models(apache_only=False)
    assert "chronos3-base" in M.allowed_models(apache_only=True)
    with pytest.raises(PermissionError, match="apache-only"):
        M.check_license_gate("timestral", apache_only=True)
    assert M.check_license_gate("timestral", apache_only=False)["repo"] == "mistralai/Timestral-209M"


def test_chronos3_forces_cross_learning_false(monkeypatch):
    calls = []

    class FakePipe:
        @classmethod
        def from_pretrained(cls, repo, revision=None, device_map="cpu"):
            calls.append(("load", repo, revision, device_map))
            return cls()

        def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kw):
            calls.append(("predict", len(inputs), prediction_length, kw))
            # Return fake tensors with .float().numpy()
            class Arr:
                def __init__(self, a):
                    self._a = a
                def __getitem__(self, idx):
                    return Arr(self._a[idx])
                def float(self):
                    return self
                def numpy(self):
                    return self._a
            if kw.get("aggregation"):
                return [Arr(np.arange(len(quantile_levels), dtype=np.float32)[None, :]) for _ in inputs], None
            return [Arr(np.zeros((1, prediction_length, len(quantile_levels)), dtype=np.float32)) for _ in inputs], None

    fake_chronos = types.ModuleType("chronos")
    fake_chronos.Chronos3Pipeline = FakePipe
    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda n: None
    fake_torch.manual_seed = lambda s: None
    fake_torch.tensor = lambda a: a
    monkeypatch.setitem(sys.modules, "chronos", fake_chronos)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    out = M.forecast_chronos3("chronos3-small", [np.ones(50), np.ones(60)], horizon=10, apache_only=True)
    assert out.shape == (2, 10, 5)
    assert calls[-1][3]["cross_learning"] is False

    out_agg = M.forecast_chronos3("chronos3-base", [np.ones(50)], horizon=10, aggregation="max", apache_only=True)
    assert out_agg.shape == (1, 5)
    assert calls[-1][3]["cross_learning"] is False and calls[-1][3]["aggregation"] == "max"


def test_classify_early_warning_edge_cases():
    # Two consecutive warnings at t=110, 120 for life_k=200 -> lead=80 -> in time
    assert classify_early_warning([100, 110, 120, 130], [False, True, True, True], life_k=200) == {
        "class": "in time",
        "t_issue": 120,
        "lead": 80,
    }
    # Isolated single warning does not issue
    assert classify_early_warning([100, 110, 120], [True, False, True], life_k=200)["class"] == "missed"
    # Lead > 100 is early; lead < 20 is late
    assert classify_early_warning([100, 110], [True, True], life_k=220)["class"] == "early"
    assert classify_early_warning([180, 190], [True, True], life_k=200)["class"] == "late"


def test_ridge_recovers_linear_covariate_relationship():
    rng = np.random.default_rng(0)
    ctx_len, horizon = 200, 20
    x = rng.normal(size=(2, ctx_len + horizon))
    y = 3.0 * x[0] - 1.5 * x[1] + 10.0
    q = M.forecast_ridge([y[:ctx_len]], [x], horizon=horizon)
    metrics = score_probabilistic_horizon(y[ctx_len:], q[0])
    assert metrics["mae"] < 0.05
    assert metrics["cov98"] >= 0.8

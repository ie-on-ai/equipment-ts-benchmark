"""Unit tests for the pre-registered verdict rules, context-only z-scoring, and
Timestral's equal-length batching (no cross-series batches)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from eqbench.battery_run import decide_verdicts
from eqbench.models import forecast_timestral, zscore_with_context


def test_h1_boundaries():
    assert decide_verdicts(0.0, 0.5, 0, 0, 0, 0, 0, 0, 0)["H1"] == "supported"
    assert decide_verdicts(-0.10, 0.5, 0, 0, 0, 0, 0, 0, 0)["H1"] == "rejected"
    assert decide_verdicts(-0.05, 0.5, 0, 0, 0, 0, 0, 0, 0)["H1"] == "cannot_tell"


def test_h2_boundaries():
    assert decide_verdicts(0, 0.10, 0, 0, 0, 0, 0, 0, 0)["H2"] == "supported"
    assert decide_verdicts(0, 0.20, 0, 0, 0, 0, 0, 0, 0)["H2"] == "rejected"
    assert decide_verdicts(0, 0.169, 0, 0, 0, 0, 0, 0, 0)["H2"] == "cannot_tell"


def test_h3_rules():
    ok = decide_verdicts(0, 0.5, -0.04, -0.04, 0, 10, 0, 0, 0)["H3"]
    assert ok == "supported"
    assert decide_verdicts(0, 0.5, -0.041, 0, 0, 10, 0, 0, 0)["H3"] == "rejected"
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, 0, 0, 0)["H3"] == "rejected"
    assert decide_verdicts(0, 0.5, 0, 0, 0, 5, 0, 0, 0)["H3"] == "cannot_tell"


def test_h4_rules():
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, -0.05, 0, 0)["H4"] == "supported"
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, -0.051, 0, 0)["H4"] == "rejected"
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, 0, 0.06, 0)["H4"] == "rejected"
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, 0, 0.05, 0)["H4"] == "cannot_tell"


def test_h5_rules_and_apache_only():
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, 0, 0, -0.02)["H5"] == "supported"
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, 0, 0, -0.05)["H5"] == "rejected"
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, 0, 0, -0.03)["H5"] == "cannot_tell"
    assert decide_verdicts(0, 0.5, 0, 0, 0, 0, 0, 0, None)["H5"] == "cannot_tell"


def test_zscore_uses_context_only():
    a = np.arange(100, dtype=np.float32)
    b = a.copy()
    b[60:] = 1e6  # future values must not change the context z-scores
    za, zb = zscore_with_context(a, 60), zscore_with_context(b, 60)
    assert np.array_equal(za[:60], zb[:60])
    assert not np.array_equal(za[60:], zb[60:])


def test_timestral_batches_are_equal_length(monkeypatch):
    calls = []

    class FakeFC:
        quantile_levels = [0.01, 0.1, 0.5, 0.9, 0.99]

        def __init__(self, n, h):
            self.quantiles = np.zeros((n, 1, h, 5), dtype=np.float32)

    class FakeModel:
        @classmethod
        def from_pretrained(cls, repo, revision=None, device="cpu"):
            return cls()

        def forecast(self, batch, prediction_length, **kw):
            calls.append(batch.shape)
            return FakeFC(batch.shape[0], prediction_length)

    fake = types.ModuleType("timestral")
    fake.TimestralForecaster = FakeModel
    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda n: None
    fake_torch.manual_seed = lambda s: None
    monkeypatch.setitem(sys.modules, "timestral", fake)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    targets = [np.ones(5, dtype=np.float32), np.ones(5, dtype=np.float32), np.ones(7, dtype=np.float32)]
    out = forecast_timestral(targets, 4, apache_only=False)
    assert out.shape == (3, 4, 5)
    assert calls == [(2, 5), (1, 7)]  # equal-length groups, never mixed
"""Oracle gates for V7 signal analysis.

Each signal must pass on synthetic data before venue results are trusted.
Key gates:
  - On a true martingale, VRP should produce ~zero excess return.
  - Lead-lag recovers a planted cross-venue delay.
  - Gap MR recovers a planted AR(1) gap process.
  - Infrastructure (Sharpe, drawdown, permutation) gives known answers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.signals_v7 import (
    max_drawdown, permutation_test, sharpe,
    _walk_forward_indices, _market_vrp,
    run_leadlag, run_gapmr,
)


RNG = np.random.default_rng(7)


# ---------------------------------------------------------------- infra tests

def test_sharpe_known():
    ret = np.array([0.01, 0.01, 0.01, 0.01])
    # mean=0.01, std=0, should be nan (degenerate)
    assert np.isnan(sharpe(ret, 252))
    ret2 = np.array([0.02, -0.01, 0.03, -0.005])
    s = sharpe(ret2, 252)
    assert s > 0  # positive mean => positive Sharpe


def test_max_drawdown_known():
    equity = np.array([1.0, 1.1, 0.9, 1.05])
    dd = max_drawdown(equity)
    # peak at 1.1, trough at 0.9 => dd = 0.2/1.1
    assert abs(dd - 0.2 / 1.1) < 1e-6


def test_max_drawdown_monotone_up():
    equity = np.array([1.0, 2.0, 3.0, 4.0])
    assert max_drawdown(equity) == 0.0


def test_permutation_null():
    """Under the null (mean-zero returns), p-value should not be tiny."""
    rng = np.random.default_rng(42)
    ret = rng.normal(0, 1, 500)
    p = permutation_test(ret, n_perm=500, seed=42)
    assert p > 0.05  # should not reject at 5% under null


def test_permutation_signal():
    """With a strong positive signal, p-value should be small."""
    ret = np.ones(200) * 0.1 + RNG.normal(0, 0.01, 200)
    p = permutation_test(ret, n_perm=500, seed=7)
    assert p < 0.05


def test_walk_forward_basic():
    dates = np.arange(100, dtype=float)
    folds = _walk_forward_indices(dates, n_folds=3)
    assert len(folds) == 3
    # no overlap between train and test in each fold
    for tr, te in folds:
        assert not (tr & te).any()
        assert tr.sum() > 0
        assert te.sum() > 0
    # training window expands
    train_sizes = [tr.sum() for tr, _ in folds]
    assert train_sizes == sorted(train_sizes)


def test_walk_forward_no_lookahead():
    """Test dates in each fold are strictly after all training dates."""
    dates = RNG.uniform(0, 100, 50)
    folds = _walk_forward_indices(dates, n_folds=3)
    for tr, te in folds:
        max_train = dates[tr].max()
        min_test = dates[te].min()
        assert min_test > max_train


# ---------------------------------------------------------------- VRP oracle

def test_vrp_martingale_near_one():
    """On an exact martingale, realized/implied ratio ~ 1."""
    from analysis.core import simulate
    mkts = simulate(500, seed=99)
    ratios = [_market_vrp(m.closes, m.final) for m in mkts]
    ratios = [r for r in ratios if not np.isnan(r)]
    mean_ratio = np.mean(ratios)
    # the budget identity says E[ratio] = 1; allow sampling noise
    assert abs(mean_ratio - 1.0) < 0.15, f"mean ratio {mean_ratio:.3f}"


def test_vrp_noisy_above_one():
    """With bid-ask noise, realized/implied > 1 (bounce inflates variance)."""
    from analysis.core import simulate
    mkts = simulate(500, noise=0.03, seed=99)
    ratios = [_market_vrp(m.closes, m.final) for m in mkts]
    ratios = [r for r in ratios if not np.isnan(r)]
    mean_ratio = np.mean(ratios)
    assert mean_ratio > 1.05, f"noisy mean ratio {mean_ratio:.3f}"


# ---------------------------------------------------------------- lead-lag oracle

def _make_leadlag_panel(n_pairs: int = 30, n_hours: int = 200,
                        coef: float = 0.5, seed: int = 7
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic hourly panel where K copies PM with a 1-hour delay.

    Pairs get staggered end dates so the walk-forward split works.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_pairs):
        # stagger: each pair gets a different number of hours
        n_h = n_hours - pid * 2  # earlier pairs end sooner
        if n_h < 20:
            n_h = 20
        p_pm = 0.5 + np.cumsum(rng.normal(0, 0.01, n_h))
        p_pm = np.clip(p_pm, 0.01, 0.99)
        p_k = p_pm.copy()
        p_k[1:] = p_pm[:-1] * coef + p_pm[1:] * (1 - coef) + rng.normal(0, 0.002, n_h - 1)
        p_k = np.clip(p_k, 0.01, 0.99)
        # stagger start so end dates differ
        start = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(hours=pid * 10)
        ts = pd.date_range(start, periods=n_h, freq="h")
        for i in range(n_h):
            rows.append({"pair_id": pid, "ts": ts[i],
                         "p_k": p_k[i], "p_pm": p_pm[i]})
    panel = pd.DataFrame(rows)
    pairs = pd.DataFrame({"k_key": [f"k{i}" for i in range(n_pairs)],
                           "pm_key": [f"p{i}" for i in range(n_pairs)],
                           "domain": "sim", "quality": "exact"},
                          index=range(n_pairs))
    return pairs, panel


def test_leadlag_detects_planted_signal():
    pairs, panel = _make_leadlag_panel(coef=0.6, n_pairs=40, n_hours=300)
    result = run_leadlag(pairs, panel)
    assert result["n_trades"] > 100
    assert result["sharpe_gross"] > 0
    assert result["hit_rate"] > 0.5
    # clean up test artifacts
    import os
    f = "results_v2/signals_v7_leadlag.csv"
    if os.path.exists(f):
        os.remove(f)


def test_leadlag_null_no_signal():
    """With no planted delay, gross Sharpe should be near zero."""
    pairs, panel = _make_leadlag_panel(coef=0.0, n_pairs=30, n_hours=200)
    result = run_leadlag(pairs, panel)
    if result["n_trades"] > 50:
        assert abs(result["sharpe_gross"]) < 3.0  # generous bound
    import os
    f = "results_v2/signals_v7_leadlag.csv"
    if os.path.exists(f):
        os.remove(f)


# ---------------------------------------------------------------- gap MR oracle

def _make_gapmr_panel(n_pairs: int = 40, n_days: int = 200,
                      rho: float = 0.85, gap_sd: float = 0.03,
                      seed: int = 7
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic daily panel with a known AR(1) gap process.

    Pairs get staggered end dates so the walk-forward split works.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_pairs):
        # stagger lengths so end dates differ
        n_d = n_days - pid * 3
        if n_d < 30:
            n_d = 30
        p_base = 0.5 + np.cumsum(rng.normal(0, 0.005, n_d))
        p_base = np.clip(p_base, 0.1, 0.9)
        gap = np.zeros(n_d)
        for t in range(1, n_d):
            gap[t] = rho * gap[t - 1] + rng.normal(0, gap_sd * np.sqrt(1 - rho**2))
        p_pm = np.clip(p_base + gap / 2, 0.01, 0.99)
        p_k = np.clip(p_base - gap / 2, 0.01, 0.99)
        start = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=pid * 5)
        ts = pd.date_range(start, periods=n_d, freq="D")
        for i in range(n_d):
            rows.append({"pair_id": pid, "ts": ts[i],
                         "p_k": p_k[i], "p_pm": p_pm[i]})
    panel = pd.DataFrame(rows)
    pairs = pd.DataFrame({"k_key": [f"k{i}" for i in range(n_pairs)],
                           "pm_key": [f"p{i}" for i in range(n_pairs)],
                           "domain": "sim", "quality": "exact"},
                          index=range(n_pairs))
    return pairs, panel


def test_gapmr_detects_planted_ar1():
    pairs, panel = _make_gapmr_panel(rho=0.85, gap_sd=0.04, n_pairs=50)
    result = run_gapmr(pairs, panel)
    assert result["n_trades"] > 10
    assert result["sharpe_gross"] > 0
    assert result["hit_rate"] > 0.5
    import os
    f = "results_v2/signals_v7_gapmr.csv"
    if os.path.exists(f):
        os.remove(f)


# ---------------------------------------------------------------- cost model

def test_cost_monotone():
    """Net Sharpe must be <= gross Sharpe (costs can only hurt)."""
    pairs, panel = _make_leadlag_panel(coef=0.5, n_pairs=30, n_hours=200)
    result = run_leadlag(pairs, panel)
    if result["n_trades"] > 10:
        # net can't exceed gross
        assert result["sharpe_net"] <= result["sharpe_gross"] + 0.01  # tolerance
    import os
    f = "results_v2/signals_v7_leadlag.csv"
    if os.path.exists(f):
        os.remove(f)

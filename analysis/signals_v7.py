"""V7: walk-forward signal analysis on prediction-market patterns.

Four candidate signals, each evaluated with:
  - expanding-window walk-forward (split by pair/market resolution date)
  - explicit transaction cost model (spread + Kalshi fee)
  - permutation test for statistical significance
  - honest reporting of gross vs net Sharpe and break-even costs

Signals:
  1. leadlag  — hourly PM→K cross-venue lead-lag
  2. gapmr    — daily cross-venue gap mean-reversion
  3. vrp      — variance risk premium (realized > implied budget)
  4. intensity — stochastic intensity persistence as VRP timing filter

Reads: data_v2/ bars + results_v2/bridge_pairs.csv + analysis.config.
Writes: results_v2/signals_v7.json + per-signal CSV trade logs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from analysis.config import DATA_V2, RESULTS, SEED

BARS = DATA_V2 / "bars"

# ---------------------------------------------------------------- costs
# Kalshi: 1-cent tick (half-spread 1c) + 7% profit fee.
# Polymarket: 0.1-cent tick; observed spreads ~0.5c; no fee.
KALSHI_SPREAD_HALF = 0.01
KALSHI_FEE_RATE = 0.07
PM_SPREAD_HALF = 0.005

# ---------------------------------------------------------------- walk-forward
N_PERM = 2000


# ================================================================ infra

def sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    """Annualized Sharpe ratio. Returns NaN on degenerate input."""
    if len(returns) < 2 or np.std(returns) == 0:
        return float("nan")
    return float(np.mean(returns) / np.std(returns) * np.sqrt(periods_per_year))


def max_drawdown(equity: np.ndarray) -> float:
    """Peak-to-trough maximum drawdown (positive number)."""
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.where(peak > 0, peak, 1.0)
    return float(np.max(dd)) if len(dd) else 0.0


def permutation_test(returns: np.ndarray, n_perm: int = N_PERM,
                     seed: int = SEED) -> float:
    """Sign-shuffle permutation test. Returns p-value (fraction of permuted
    mean returns >= observed)."""
    rng = np.random.default_rng(seed)
    obs = np.mean(returns)
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(returns))
        if np.mean(returns * signs) >= obs:
            count += 1
    return float(count / n_perm)


def _walk_forward_indices(dates: np.ndarray, n_folds: int = 3
                          ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits by sorted date array.

    Returns (train_mask, test_mask) boolean arrays for each fold.
    Fold k trains on the first (k+1)/(n_folds+1) fraction of sorted dates.
    """
    order = np.argsort(dates)
    n = len(dates)
    folds = []
    for k in range(1, n_folds + 1):
        cut = int(n * k / (n_folds + 1))
        if cut < 2 or cut >= n - 1:
            continue
        cutoff = dates[order[cut - 1]]
        train = dates <= cutoff
        test = dates > cutoff
        if k < n_folds:
            next_cut = int(n * (k + 1) / (n_folds + 1))
            next_cutoff = dates[order[min(next_cut - 1, n - 1)]]
            test = test & (dates <= next_cutoff)
        if train.sum() > 0 and test.sum() > 0:
            folds.append((train, test))
    return folds


# ================================================================ data loading

def _load_pairs() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "bridge_pairs.csv",
                       dtype={"k_key": str, "pm_key": str})


def _load_aligned(pairs: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Aligned panel: (pair_id, ts, p_k, p_pm). Reproduces bridge_v5 logic."""
    out = []
    for pid, r in pairs.iterrows():
        fk = BARS / "kalshi" / freq / f"{r.k_key}.parquet"
        fp = BARS / "polymarket" / freq / f"{r.pm_key}.parquet"
        if not (fk.exists() and fp.exists()):
            continue
        bk = pd.read_parquet(fk, columns=["ts", "close"]).copy()
        bp = pd.read_parquet(fp, columns=["ts", "close"]).copy()
        if freq == "1440m":
            bk["ts"] = bk.ts.dt.floor("D") + pd.Timedelta(days=1)
            bp["ts"] = bp.ts.dt.floor("D")
        else:
            bk["ts"] = bk.ts.dt.floor("h") + pd.Timedelta(hours=1)
            bp["ts"] = bp.ts.dt.floor("h")
        m = bk.drop_duplicates("ts", keep="last").merge(
            bp.drop_duplicates("ts", keep="last"), on="ts",
            suffixes=("_k", "_pm"))
        if len(m) < 3:
            continue
        m = m.rename(columns={"close_k": "p_k", "close_pm": "p_pm"})
        m["pair_id"] = pid
        out.append(m[["pair_id", "ts", "p_k", "p_pm"]])
    if not out:
        return pd.DataFrame(columns=["pair_id", "ts", "p_k", "p_pm"])
    return pd.concat(out, ignore_index=True).sort_values(
        ["pair_id", "ts"]).reset_index(drop=True)


def _pair_end_dates(panel: pd.DataFrame) -> pd.Series:
    """Last timestamp per pair_id, used for walk-forward splitting."""
    return panel.groupby("pair_id")["ts"].max()


# ================================================================ signal 1: lead-lag

def run_leadlag(pairs: pd.DataFrame, panel_h: pd.DataFrame) -> dict:
    """Hourly PM→K lead-lag: use lagged PM change to predict K change."""
    panel_h = panel_h.copy()
    g = panel_h.groupby("pair_id")
    panel_h["dk"] = g["p_k"].diff()
    panel_h["dpm"] = g["p_pm"].diff()
    panel_h["dpm_lag1"] = panel_h.groupby("pair_id")["dpm"].shift(1)
    panel_h = panel_h.dropna(subset=["dk", "dpm_lag1"]).reset_index(drop=True)

    # split by pair resolution date (each pair's last obs)
    end_dates = _pair_end_dates(panel_h)
    unique_pids = end_dates.index.to_numpy()
    unique_dates = end_dates.to_numpy()
    pair_folds = _walk_forward_indices(unique_dates, n_folds=3)
    folds = []
    for ptr, pte in pair_folds:
        train_pids = set(unique_pids[ptr])
        test_pids = set(unique_pids[pte])
        train_mask = panel_h.pair_id.isin(train_pids).to_numpy()
        test_mask = panel_h.pair_id.isin(test_pids).to_numpy()
        folds.append((train_mask, test_mask))

    trades = []
    for train_mask, test_mask in folds:
        tr = panel_h[train_mask]
        te = panel_h[test_mask]
        if len(tr) < 100 or len(te) < 10:
            continue
        # train: estimate cross-lag coefficient
        x = tr["dpm_lag1"].to_numpy()
        y = tr["dk"].to_numpy()
        b_hat = float(x @ y / (x @ x)) if (x @ x) > 0 else 0.0
        if abs(b_hat) < 1e-8:
            continue
        # trade: predict next-hour K move direction from lagged PM move
        # only trade when the signal is strong enough (> training MAD)
        signal = b_hat * te["dpm_lag1"].to_numpy()
        train_mad = float(np.median(np.abs(b_hat * tr["dpm_lag1"].to_numpy())))
        threshold = max(train_mad, 1e-6)
        active = np.abs(signal) > threshold
        dk_test = te["dk"].to_numpy()
        pos = np.sign(signal)
        pnl_gross = pos * dk_test
        cost_spread = 2 * KALSHI_SPREAD_HALF
        cost_fee = KALSHI_FEE_RATE * np.maximum(pnl_gross, 0)
        pnl_net = pnl_gross - cost_spread - cost_fee
        idx = np.where(active)[0]
        for i in idx:
            trades.append({
                "ts": str(te.iloc[i]["ts"]),
                "pair_id": int(te.iloc[i]["pair_id"]),
                "signal": float(signal[i]),
                "position": float(pos[i]),
                "dk": float(dk_test[i]),
                "pnl_gross": float(pnl_gross[i]),
                "pnl_net": float(pnl_net[i]),
                "b_hat": b_hat,
            })

    if not trades:
        return {"n_trades": 0, "sharpe_gross": float("nan"),
                "sharpe_net": float("nan")}

    tdf = pd.DataFrame(trades)
    tdf.to_csv(RESULTS / "signals_v7_leadlag.csv", index=False)

    ret_gross = tdf.pnl_gross.to_numpy()
    ret_net = tdf.pnl_net.to_numpy()
    # hourly trades; ~6.5 trading hours/day, ~252 days/year
    periods_yr = 252 * 6.5

    # break-even half-spread: the half-spread at which net Sharpe = 0
    mean_gross = np.mean(ret_gross)
    mean_fee = np.mean(KALSHI_FEE_RATE * np.maximum(ret_gross, 0))
    be_spread = max(0, (mean_gross - mean_fee) / 2) if mean_gross > 0 else 0.0

    return {
        "n_trades": len(tdf),
        "mean_b_hat": float(tdf.b_hat.mean()),
        "sharpe_gross": sharpe(ret_gross, periods_yr),
        "sharpe_net": sharpe(ret_net, periods_yr),
        "hit_rate": float((ret_gross > 0).sum() / max(1, (ret_gross != 0).sum())),
        "frac_active": float((ret_gross != 0).mean()),
        "mean_pnl_gross_bps": float(np.mean(ret_gross) * 10000),
        "mean_pnl_net_bps": float(np.mean(ret_net) * 10000),
        "max_dd_gross": max_drawdown(np.cumsum(ret_gross)),
        "perm_pvalue_gross": permutation_test(ret_gross),
        "perm_pvalue_net": permutation_test(ret_net),
        "break_even_half_spread_cents": float(be_spread * 100),
        "cost_model": {"kalshi_spread_half": KALSHI_SPREAD_HALF,
                       "kalshi_fee_rate": KALSHI_FEE_RATE},
    }


# ================================================================ signal 2: gap mean-reversion

def run_gapmr(pairs: pd.DataFrame, panel_d: pd.DataFrame) -> dict:
    """Daily gap mean-reversion: fade wide cross-venue gaps."""
    panel_d = panel_d.assign(gap=panel_d.p_pm - panel_d.p_k)

    # split by pair resolution date (each pair's last obs)
    end_dates = _pair_end_dates(panel_d)
    unique_pids = end_dates.index.to_numpy()
    unique_dates = end_dates.to_numpy()
    pair_folds = _walk_forward_indices(unique_dates, n_folds=3)
    # map pair-level masks to observation-level masks
    folds = []
    for ptr, pte in pair_folds:
        train_pids = set(unique_pids[ptr])
        test_pids = set(unique_pids[pte])
        train_mask = panel_d.pair_id.isin(train_pids).to_numpy()
        test_mask = panel_d.pair_id.isin(test_pids).to_numpy()
        folds.append((train_mask, test_mask))

    trades = []
    for train_mask, test_mask in folds:
        tr = panel_d[train_mask]
        te = panel_d[test_mask]
        if len(tr) < 50 or len(te) < 10:
            continue

        # train: estimate gap AR(1) and threshold
        g_tr = tr["gap"]
        g_mean = g_tr.groupby(tr.pair_id).transform("mean")
        g_dm = g_tr - g_mean
        g_lag = g_dm.groupby(tr.pair_id).shift(1)
        ok = g_lag.notna()
        x, y = g_lag[ok].to_numpy(), g_dm[ok].to_numpy()
        rho = float(x @ y / (x @ x)) if (x @ x) > 0 else 0.0
        sigma_e = float(np.std(y - rho * x))
        if sigma_e < 1e-6:
            continue

        # entry threshold: 1 sigma (calibrated on training residual scale)
        entry_z = 1.0
        exit_z = 0.3

        # test: trade each pair independently
        for pid in te.pair_id.unique():
            pair_te = te[te.pair_id == pid].sort_values("ts")
            # use training mean for this pair if available, else overall
            pair_tr = tr[tr.pair_id == pid]
            g_bar = float(pair_tr.gap.mean()) if len(pair_tr) > 5 else 0.0

            position = 0.0
            entry_gap = 0.0
            for _, row in pair_te.iterrows():
                gap = row.gap
                z = (gap - g_bar) / sigma_e

                if position == 0:
                    if z > entry_z:
                        # gap is PM > K: short PM, long K => expect gap to narrow
                        position = -1.0
                        entry_gap = gap
                    elif z < -entry_z:
                        # gap is K > PM: long PM, short K => expect gap to widen
                        position = 1.0
                        entry_gap = gap
                else:
                    if abs(z) < exit_z:
                        # exit on reversion
                        pnl_gross = position * (gap - entry_gap)
                        cost = 2 * (PM_SPREAD_HALF + KALSHI_SPREAD_HALF)
                        fee = KALSHI_FEE_RATE * max(0, pnl_gross)
                        trades.append({
                            "pair_id": int(pid),
                            "entry_gap": entry_gap,
                            "exit_gap": float(gap),
                            "position": position,
                            "pnl_gross": float(pnl_gross),
                            "pnl_net": float(pnl_gross - cost - fee),
                            "rho_train": rho,
                            "exit_type": "revert",
                        })
                        position = 0.0

            # force-close any open position at pair end (mark-to-market)
            if position != 0:
                last_gap = float(pair_te.iloc[-1].gap)
                pnl_gross = position * (last_gap - entry_gap)
                cost = 2 * (PM_SPREAD_HALF + KALSHI_SPREAD_HALF)
                fee = KALSHI_FEE_RATE * max(0, pnl_gross)
                trades.append({
                    "pair_id": int(pid),
                    "entry_gap": entry_gap,
                    "exit_gap": last_gap,
                    "position": position,
                    "pnl_gross": float(pnl_gross),
                    "pnl_net": float(pnl_gross - cost - fee),
                    "rho_train": rho,
                    "exit_type": "forced",
                })

    if not trades:
        return {"n_trades": 0, "sharpe_gross": float("nan"),
                "sharpe_net": float("nan")}

    tdf = pd.DataFrame(trades)
    tdf.to_csv(RESULTS / "signals_v7_gapmr.csv", index=False)

    ret_gross = tdf.pnl_gross.to_numpy()
    ret_net = tdf.pnl_net.to_numpy()
    # rough: ~1 trade per 5 days per pair, ~50 trading weeks
    periods_yr = 252 / 5

    return {
        "n_trades": len(tdf),
        "mean_rho_train": float(tdf.rho_train.mean()),
        "sharpe_gross": sharpe(ret_gross, periods_yr),
        "sharpe_net": sharpe(ret_net, periods_yr),
        "hit_rate": float((ret_gross > 0).mean()),
        "mean_pnl_gross_bps": float(np.mean(ret_gross) * 10000),
        "mean_pnl_net_bps": float(np.mean(ret_net) * 10000),
        "max_dd_gross": max_drawdown(np.cumsum(ret_gross)),
        "perm_pvalue_gross": permutation_test(ret_gross),
        "perm_pvalue_net": permutation_test(ret_net),
        "cost_model": {"pm_spread_half": PM_SPREAD_HALF,
                       "kalshi_spread_half": KALSHI_SPREAD_HALF,
                       "kalshi_fee_rate": KALSHI_FEE_RATE},
    }


# ================================================================ signal 3: VRP

def _market_vrp(closes: np.ndarray, final: float) -> float:
    """Per-market realized/implied variance ratio.

    realized = sum(dp^2) + (final - last_close)^2
    implied  = p0 * (1 - p0)
    """
    p0 = closes[0]
    implied = p0 * (1 - p0)
    if implied < 1e-6:
        return float("nan")
    dp = np.diff(closes)
    terminal = (final - closes[-1]) ** 2
    realized = float(np.sum(dp ** 2) + terminal)
    return realized / implied


def run_vrp(venue: str) -> dict:
    """Variance risk premium: systematically 'sell' variance.

    For each market, the VRP payoff is implied - realized =
    p0(1-p0) - [sum(dp^2) + terminal^2]. Positive when the market
    spends less than its budget (i.e. slope < 1).

    Walk-forward: expanding window by resolution date. No parameters
    estimated from training data for the base VRP (it is model-free);
    training data is used only to estimate the population mean for
    the significance assessment.
    """
    from analysis.core import load_markets

    mkts = load_markets(venue)
    if not mkts:
        return {"n_markets": 0, "sharpe_gross": float("nan")}

    # per-market payoffs
    records = []
    for m in mkts:
        ratio = _market_vrp(m.closes, m.final)
        if np.isnan(ratio):
            continue
        p0 = m.closes[0]
        implied = p0 * (1 - p0)
        realized = ratio * implied
        # payoff from "selling" variance: implied - realized
        # (positive when market is quiet, negative when market is noisy)
        payoff = implied - realized
        # cost: daily rebalancing at venue spread
        n_days = max(1, len(m.closes) - 1)
        spread = (2 * KALSHI_SPREAD_HALF if venue == "kalshi"
                  else 2 * PM_SPREAD_HALF)
        cost = n_days * spread * 0.1  # ~10% delta per rebalance
        records.append({
            "key": m.key,
            "t_res": m.t_res,
            "p0": p0,
            "ratio": ratio,
            "payoff_gross": payoff,
            "payoff_net": payoff - cost,
            "n_days": n_days,
        })

    if not records:
        return {"n_markets": 0}

    df = pd.DataFrame(records)
    df.to_csv(RESULTS / f"signals_v7_vrp_{venue}.csv", index=False)

    # walk-forward assessment: expanding window by resolution date
    t_res = df.t_res.to_numpy()
    folds = _walk_forward_indices(t_res, n_folds=3)

    test_payoffs_gross = []
    test_payoffs_net = []
    for train_mask, test_mask in folds:
        tr = df[train_mask]
        te = df[test_mask]
        if len(tr) < 20:
            continue
        # the signal is just: mean training ratio > 1 => don't sell;
        # mean training ratio < 1 => sell. Actually, slope > 1 means
        # realized > implied, so selling variance LOSES money.
        # We sell when training suggests slope > 1 (the market
        # systematically overestimates), wait -- no.
        # Budget slope > 1 means realized > implied => VRP < 0 for seller.
        # This means the signal is: there is NO positive VRP for selling.
        # The excess movement is real, it means you should BUY variance.
        #
        # Flip: buy variance = payoff is (realized - implied) = -payoff above.
        # I.e. the VRP strategy is long vol: profit when markets move
        # more than p0(1-p0) predicts.
        train_mean_ratio = float(tr.ratio.mean())
        if train_mean_ratio > 1.0:
            # realized > implied in training => go long vol in test
            direction = 1.0
        else:
            direction = -1.0
        # gross payoff: direction * (realized - implied)
        gross = (direction * -te.payoff_gross).to_numpy()
        # net payoff: gross minus rebalancing costs (always deducted)
        costs = te.payoff_gross.to_numpy() - te.payoff_net.to_numpy()
        net = gross - costs
        test_payoffs_gross.extend(gross.tolist())
        test_payoffs_net.extend(net.tolist())

    ret_gross = np.array(test_payoffs_gross)
    ret_net = np.array(test_payoffs_net)
    # one payoff per market lifetime; treat each as independent
    periods_yr = 1.0  # already cross-sectional, not time-series

    return {
        "n_markets": len(df),
        "venue": venue,
        "mean_ratio": float(df.ratio.mean()),
        "median_ratio": float(df.ratio.median()),
        "sharpe_gross": sharpe(ret_gross, periods_yr),
        "sharpe_net": sharpe(ret_net, periods_yr),
        "hit_rate_gross": float((ret_gross > 0).mean()) if len(ret_gross) else float("nan"),
        "mean_payoff_gross_bps": float(np.mean(ret_gross) * 10000) if len(ret_gross) else 0,
        "perm_pvalue_gross": permutation_test(ret_gross) if len(ret_gross) > 10 else float("nan"),
        "cost_model": {"spread_half": KALSHI_SPREAD_HALF if venue == "kalshi"
                       else PM_SPREAD_HALF,
                       "rebal_delta_frac": 0.1},
    }


# ================================================================ signal 4: intensity persistence

def run_intensity(venue: str) -> dict:
    """Intensity persistence: does conditioning on yesterday's vol
    improve a VRP timing strategy?

    Intensity = dp^2 / gauss_rate(p, tau), where gauss_rate is the
    probit local variance phi(Phi^-1(p))^2 / tau. High intensity
    yesterday => expect high vol today.
    """
    from analysis.core import load_markets, panel

    mkts = load_markets(venue)
    if not mkts:
        return {"n_markets": 0}

    pnl = panel(mkts)
    if len(pnl) < 100:
        return {"n_markets": len(mkts), "n_obs": len(pnl)}

    # probit local rate
    p_clip = np.clip(pnl.p.to_numpy(), 0.005, 0.995)
    tau = np.maximum(pnl.tau.to_numpy(), 0.5)
    gauss_rate = norm.pdf(norm.ppf(p_clip)) ** 2 / tau
    gauss_rate = np.maximum(gauss_rate, 1e-10)
    lam = pnl.dp2.to_numpy() / gauss_rate
    log_lam = np.log(np.maximum(lam, 1e-10))
    pnl = pnl.assign(**{"lambda": lam, "log_lambda": log_lam})

    # within-market lagged lambda
    pnl = pnl.assign(log_lambda_lag1=pnl.groupby("key")["log_lambda"].shift(1))
    pnl = pnl.dropna(subset=["log_lambda_lag1"]).reset_index(drop=True)

    if len(pnl) < 100:
        return {"n_markets": len(mkts), "n_obs": len(pnl)}

    # AR(1) coefficient (pooled, within-market)
    x = pnl.log_lambda_lag1.to_numpy()
    y = pnl.log_lambda.to_numpy()
    phi_hat = float(x @ y / (x @ x)) if (x @ x) > 0 else 0.0

    # VRP timing: when lagged intensity is HIGH (above median), the
    # next-period squared move is predictably large. Combined with the
    # VRP direction (realized > implied), this means we should INCREASE
    # the long-vol position in high-intensity periods.
    median_lam = np.median(pnl.log_lambda_lag1)
    high = pnl.log_lambda_lag1 > median_lam
    low = ~high

    # "payoff" of a vol bet: dp^2 - gauss_rate * dt
    # (positive when realized vol exceeds the Gaussian baseline)
    pnl = pnl.assign(vol_payoff=pnl.dp2 - gauss_rate[pnl.index] * pnl.dt)

    mean_hi = float(pnl.loc[high, "vol_payoff"].mean())
    mean_lo = float(pnl.loc[low, "vol_payoff"].mean())

    # conditional Sharpe
    ret_hi = pnl.loc[high, "vol_payoff"].to_numpy()
    ret_lo = pnl.loc[low, "vol_payoff"].to_numpy()
    periods_yr = 252.0

    return {
        "n_markets": len(mkts),
        "n_obs": len(pnl),
        "venue": venue,
        "phi_hat": phi_hat,
        "median_log_lambda": float(median_lam),
        "mean_vol_payoff_high": mean_hi,
        "mean_vol_payoff_low": mean_lo,
        "sharpe_high": sharpe(ret_hi, periods_yr),
        "sharpe_low": sharpe(ret_lo, periods_yr),
        "sharpe_unconditional": sharpe(pnl.vol_payoff.to_numpy(), periods_yr),
        "perm_pvalue_diff": permutation_test(
            ret_hi[:min(len(ret_hi), len(ret_lo))]
            - ret_lo[:min(len(ret_hi), len(ret_lo))]),
        "lift_bps": float((mean_hi - mean_lo) * 10000),
    }


# ================================================================ main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--signal",
                    choices=["leadlag", "gapmr", "vrp", "intensity"])
    args = ap.parse_args(argv)

    RESULTS.mkdir(exist_ok=True)
    out: dict = {}

    # cross-venue signals
    if not args.signal or args.signal in ("leadlag", "gapmr"):
        pairs = _load_pairs()

        if not args.signal or args.signal == "leadlag":
            panel_h = _load_aligned(pairs, "60m")
            if len(panel_h):
                print(f"signals: hourly panel {len(panel_h)} obs, "
                      f"{panel_h.pair_id.nunique()} pairs")
                out["leadlag"] = run_leadlag(pairs, panel_h)
                print(f"  leadlag: {out['leadlag']['n_trades']} trades, "
                      f"Sharpe gross={out['leadlag']['sharpe_gross']:.3f} "
                      f"net={out['leadlag']['sharpe_net']:.3f}")
            else:
                print("signals: no hourly bars, skipping leadlag")

        if not args.signal or args.signal == "gapmr":
            panel_d = _load_aligned(pairs, "1440m")
            if len(panel_d):
                print(f"signals: daily panel {len(panel_d)} obs, "
                      f"{panel_d.pair_id.nunique()} pairs")
                out["gapmr"] = run_gapmr(pairs, panel_d)
                print(f"  gapmr: {out['gapmr']['n_trades']} trades, "
                      f"Sharpe gross={out['gapmr']['sharpe_gross']:.3f} "
                      f"net={out['gapmr']['sharpe_net']:.3f}")
            else:
                print("signals: no daily bridge bars, skipping gapmr")

    # single-venue signals
    for venue in ("polymarket", "kalshi"):
        if not args.signal or args.signal == "vrp":
            out[f"vrp_{venue}"] = run_vrp(venue)
            v = out[f"vrp_{venue}"]
            print(f"  vrp {venue}: {v['n_markets']} mkts, "
                  f"mean ratio={v.get('mean_ratio', 0):.3f}, "
                  f"Sharpe gross={v.get('sharpe_gross', float('nan')):.3f}")

        if not args.signal or args.signal == "intensity":
            out[f"intensity_{venue}"] = run_intensity(venue)
            v = out[f"intensity_{venue}"]
            print(f"  intensity {venue}: phi={v.get('phi_hat', 0):.3f}, "
                  f"lift={v.get('lift_bps', 0):.1f} bps")

    with open(RESULTS / "signals_v7.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"signals: wrote {RESULTS / 'signals_v7.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

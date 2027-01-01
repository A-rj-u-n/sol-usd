"""
Phase 4D — Off-VM Calibrated LightGBM Meta-Labeler Trainer (CLI + Importable Module).

Uses LightGBM (exporting booster.dump_model() trees into JSON for zero-dependency VM inference)
when installed, with a clean pure-NumPy regularized Logistic Regression fallback when lightgbm
is absent so offline tests & lightweight laptops work cleanly.

Strictly samples ONLY bars where an actual strategy signal fires (v6.1, early_ifvg, donchian_trend),
with purged walk-forward splits (embargo_bars gap) and out-of-fold Platt sigmoid calibration.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

import analog_search
import mimir_ood
import mimir_sync
import ml_scorer
import state_io
import strategies
import strategy_registry

MAKER_FEE_RATE = 0.0002  # 0.02% VIP 0 maker (limit entry / TP)
TAKER_FEE_RATE = 0.0005  # 0.05% VIP 0 taker (SL / TIMEOUT)


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))

DEFAULT_LGBM_PARAMS = {
    "max_depth": 3,
    "num_leaves": 7,
    "min_child_samples": 100,
    "learning_rate": 0.02,
    "n_estimators": 1500,
    "early_stopping_rounds": 50,
    "colsample_bytree": 0.6,
    "subsample": 0.7,
    "subsample_freq": 1,
    "reg_alpha": 1.0,
    "reg_lambda": 10.0,
}


def _coerce_inf_to_nan(X: np.ndarray) -> np.ndarray:
    """Replaces +/-inf with np.nan while preserving genuine NaN values natively."""
    arr = np.asarray(X, dtype=np.float64).copy()
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _compute_funding_drag_pct(
    entry_ts: int,
    exit_ts: int,
    sgn: float,
    funding_ts: np.ndarray | None,
    funding_rates: np.ndarray | None,
) -> float:
    """
    Sums funding settlements crossed strictly in `(entry_ts, exit_ts]` in fractional
    return units (LONG pays positive funding, SHORT receives positive funding).
    Fail-open to 0.0 when funding arrays are missing.
    """
    if funding_ts is None or funding_rates is None or len(funding_ts) == 0 or len(funding_rates) == 0:
        return 0.0
    if exit_ts <= entry_ts:
        return 0.0
    lo = int(np.searchsorted(funding_ts, int(entry_ts), side="right"))
    hi = int(np.searchsorted(funding_ts, int(exit_ts), side="right"))
    if hi <= lo:
        return 0.0
    rates = funding_rates[lo:hi]
    valid = np.isfinite(rates)
    if not np.any(valid):
        return 0.0
    return float(sgn * np.sum(rates[valid]))


def compute_sample_weights(realized_r: np.ndarray, weighting: str = "abs_r") -> np.ndarray:
    """Expectancy sample weights clipped cleanly to `[0.25, 3.0]`."""
    r = np.asarray(realized_r, dtype=np.float64)
    if len(r) == 0:
        return np.zeros(0, dtype=np.float64)
    mode = str(weighting or "abs_r").lower().strip()
    if mode == "none":
        return np.ones(len(r), dtype=np.float64)
    mag = np.abs(np.nan_to_num(r, nan=0.0, posinf=3.0, neginf=3.0))
    if mode == "sqrt_r":
        mag = np.sqrt(np.maximum(mag, 0.0))
    return np.clip(mag, 0.25, 3.0)


def _resolve_fee_pct(
    taker_fee_bps: float,
    maker_fee_bps: float,
    entry_fee_mode: str,
    strategy_name: str,
    is_tp_exit: bool,
) -> float:
    mode = str(entry_fee_mode or "taker").lower().strip()
    if mode == "strategy_default":
        use_maker_entry = str(strategy_name or "").lower().strip() == "early_ifvg"
    elif mode == "maker":
        use_maker_entry = True
    else:
        use_maker_entry = False
    entry_bps = max(0.0, float(maker_fee_bps if use_maker_entry else taker_fee_bps))
    exit_bps = max(0.0, float(maker_fee_bps if (use_maker_entry and is_tp_exit) else taker_fee_bps))
    return (entry_bps + exit_bps) / 10_000.0


def _triple_barrier_label(
    i: int,
    side: str,
    entry_px: float,
    sl_dist: float,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    forward_bars: int = 48,
    tp_r: float = 2.0,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 4.0,
    funding_drag: bool = True,
    bar_ts: np.ndarray | None = None,
    funding_ts: np.ndarray | None = None,
    funding_rates: np.ndarray | None = None,
    maker_fee_bps: float = 2.0,
    entry_fee_mode: str = "taker",
    strategy_name: str = "",
) -> tuple[int, float]:
    """
    Returns (y: 1 if fee/slippage/funding-adjusted realized_r > 0 else 0, realized_r).
    Conservative same-bar tie-breaker: ALWAYS SL_HIT.

    Cost model:
      entry/exit fee bps follow `entry_fee_mode` (`taker` | `maker` | `strategy_default`).
      funding_cost_pct = sgn * sum(funding_rates crossed in (entry_ts, exit_ts])
      cost_r = (fee_pct + slippage_pct + funding_cost_pct) / (sl_dist / entry_px)
      realized_r = gross_r - cost_r
    """
    n = len(c)
    end_j = min(n, i + 1 + forward_bars)
    if i + 1 >= end_j or sl_dist <= 0.0 or entry_px <= 0.0:
        return 0, 0.0

    is_long = str(side).upper() == "LONG"
    sgn = 1.0 if is_long else -1.0
    sl = entry_px - sgn * sl_dist
    tp = entry_px + sgn * (tp_r * sl_dist)
    exit_px = float(c[end_j - 1])
    exit_j = end_j - 1
    is_tp_exit = False

    for j in range(i + 1, end_j):
        sl_hit = (l[j] <= sl) if is_long else (h[j] >= sl)
        tp_hit = (h[j] >= tp) if is_long else (l[j] <= tp)
        if sl_hit and tp_hit:
            exit_px = sl
            exit_j = j
            is_tp_exit = False
            break
        if sl_hit:
            exit_px = sl
            exit_j = j
            is_tp_exit = False
            break
        if tp_hit:
            exit_px = tp
            exit_j = j
            is_tp_exit = True
            break

    gross_r = (sgn * (exit_px - entry_px)) / sl_dist
    risk_pct = sl_dist / entry_px
    fee_pct = _resolve_fee_pct(taker_fee_bps, maker_fee_bps, entry_fee_mode, strategy_name, is_tp_exit)
    slip_pct = max(0.0, float(slippage_bps)) / 10_000.0
    fee_slip_pct = fee_pct + slip_pct
    fund_cost_pct = 0.0
    if funding_drag and bar_ts is not None and len(bar_ts) == n:
        fund_cost_pct = _compute_funding_drag_pct(
            int(bar_ts[i]),
            int(bar_ts[exit_j]),
            sgn,
            funding_ts,
            funding_rates,
        )
    cost_r = (fee_slip_pct + fund_cost_pct) / max(risk_pct, 1e-12)
    realized_r = gross_r - cost_r
    y = 1 if realized_r > 0.0 else 0
    return y, float(realized_r)


def _extract_v61_signals(df: pd.DataFrame, atr: np.ndarray, start_i: int = 55) -> list[dict[str, Any] | None]:
    """Fast causal proxy for v6.1 EMA-pullback/breakout candidate setups."""
    n = len(df)
    out: list[dict[str, Any] | None] = [None] * n
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    ema21 = pd.Series(c).ewm(span=21, adjust=False).mean().to_numpy(dtype=np.float64)
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy(dtype=np.float64)
    prev_hi = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy(dtype=np.float64)
    prev_lo = pd.Series(l).rolling(20, min_periods=20).min().shift(1).to_numpy(dtype=np.float64)

    for i in range(max(55, start_i), n):
        if atr[i] <= 0.0 or np.isnan(prev_hi[i]):
            continue
        pb_l = (c[i - 1] <= ema21[i - 1] and c[i] > ema21[i] and ema21[i] > ema50[i] and c[i] > o[i])
        pb_s = (c[i - 1] >= ema21[i - 1] and c[i] < ema21[i] and ema21[i] < ema50[i] and c[i] < o[i])
        bo_l = c[i] > prev_hi[i] and c[i] > ema50[i]
        bo_s = c[i] < prev_lo[i] and c[i] < ema50[i]
        if pb_l or bo_l:
            out[i] = {"side": "LONG", "strategy": "v6.1"}
        elif pb_s or bo_s:
            out[i] = {"side": "SHORT", "strategy": "v6.1"}
    return out


def _tf_to_bar_ms(tf: str) -> int:
    return int(ml_scorer._TF_MS.get(str(tf or "15m").lower().strip(), 900_000))


def _ts_unit_span(ts: np.ndarray, bar_ms: int) -> int:
    """Returns bar spacing in the same unit (ms or s) as `ts`."""
    if len(ts) > 0 and int(np.max(np.abs(ts))) > 10**11:
        return int(bar_ms)
    return max(1, int(bar_ms) // 1000)


def _feature_names_for_version(feature_version: str) -> list[str]:
    fv = str(feature_version or "v2.1").lower().strip()
    if fv == "v1":
        return list(ml_scorer.ML_FEATURE_NAMES)
    if fv == "v2":
        return list(ml_scorer.ML_V2_FEATURE_NAMES)
    if fv == "v2.5":
        return list(ml_scorer.ML_V25_FEATURE_NAMES)
    if fv == "v2.6":
        return list(ml_scorer.ML_V26_FEATURE_NAMES)
    return list(ml_scorer.ML_V21_FEATURE_NAMES)


def _extract_funding_arrays(df_funding: pd.DataFrame | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    if df_funding is None or df_funding.empty:
        return None, None
    ts_col = "ts" if "ts" in df_funding.columns else ("fundingTime" if "fundingTime" in df_funding.columns else None)
    fr_col = "funding_rate" if "funding_rate" in df_funding.columns else ("fundingRate" if "fundingRate" in df_funding.columns else None)
    if ts_col is None or fr_col is None:
        return None, None
    fdf = df_funding[[ts_col, fr_col]].copy()
    fdf[ts_col] = pd.to_numeric(fdf[ts_col], errors="coerce")
    fdf[fr_col] = pd.to_numeric(fdf[fr_col], errors="coerce")
    fdf = fdf.dropna().drop_duplicates(subset=[ts_col], keep="last").sort_values(ts_col).reset_index(drop=True)
    if fdf.empty:
        return None, None
    return fdf[ts_col].to_numpy(dtype=np.int64), fdf[fr_col].to_numpy(dtype=np.float64)


def align_funding_zscore_causal(
    bar_ts: np.ndarray,
    df_funding: pd.DataFrame | None,
    window: int = 90,
) -> np.ndarray:
    """
    Computes a strictly causal rolling funding-rate z-score (default 90-period window)
    and aligns it to each bar timestamp with funding_ts <= bar_ts (zero lookahead).
    Guarded against NaN, missing history, and zero standard deviation.
    """
    n = len(bar_ts)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or df_funding is None or df_funding.empty:
        return out
    ts_col = "ts" if "ts" in df_funding.columns else ("fundingTime" if "fundingTime" in df_funding.columns else None)
    fr_col = "funding_rate" if "funding_rate" in df_funding.columns else ("fundingRate" if "fundingRate" in df_funding.columns else None)
    if ts_col is None or fr_col is None:
        return out

    fdf = df_funding[[ts_col, fr_col]].copy()
    fdf[ts_col] = pd.to_numeric(fdf[ts_col], errors="coerce")
    fdf[fr_col] = pd.to_numeric(fdf[fr_col], errors="coerce")
    fdf = fdf.dropna().drop_duplicates(subset=[ts_col]).sort_values(ts_col).reset_index(drop=True)
    if fdf.empty:
        return out

    f_ts = fdf[ts_col].to_numpy(dtype=np.int64)
    fr = fdf[fr_col].to_numpy(dtype=np.float64)
    s_fr = pd.Series(fr)
    win = max(2, int(window))
    roll_mean = s_fr.rolling(win, min_periods=2).mean().to_numpy(dtype=np.float64)
    roll_std = s_fr.rolling(win, min_periods=2).std(ddof=0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        fz_series = np.where((roll_std > 1e-12) & np.isfinite(roll_std), (fr - roll_mean) / roll_std, 0.0)
    fz_series = np.nan_to_num(fz_series, nan=0.0, posinf=0.0, neginf=0.0)

    # Strictly causal: latest funding timestamp <= setup bar timestamp
    idx = np.searchsorted(f_ts, np.asarray(bar_ts, dtype=np.int64), side="right") - 1
    valid = idx >= 0
    out[valid] = fz_series[idx[valid]]
    return out


def _triple_barrier_exit_idx(
    i: int,
    side: str,
    entry_px: float,
    sl_dist: float,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    forward_bars: int = 48,
    tp_r: float = 2.0,
) -> tuple[float, int]:
    n = len(c)
    end_j = min(n, i + 1 + forward_bars)
    is_long = str(side).upper() == "LONG"
    sgn = 1.0 if is_long else -1.0
    sl = entry_px - sgn * sl_dist
    tp = entry_px + sgn * (tp_r * sl_dist)
    exit_px = float(c[end_j - 1])
    exit_j = end_j - 1
    for j in range(i + 1, end_j):
        sl_hit = (l[j] <= sl) if is_long else (h[j] >= sl)
        tp_hit = (h[j] >= tp) if is_long else (l[j] <= tp)
        if sl_hit and tp_hit:
            return sl, j
        if sl_hit:
            return sl, j
        if tp_hit:
            return tp, j
    return exit_px, exit_j


def _collect_symbol_samples(
    df: pd.DataFrame,
    df_4h: pd.DataFrame | None,
    tf: str,
    forward_bars: int,
    sl_r: float,
    tp_r: float,
    feature_version: str = "v2.1",
    df_btc: pd.DataFrame | None = None,
    df_btc_4h: pd.DataFrame | None = None,
    is_btc: bool = False,
    cooldown_bars: int = 12,
    min_adx_4h: float = 18.0,
    min_atr_rank: float = 15.0,
    df_funding: pd.DataFrame | None = None,
    df_metrics: pd.DataFrame | None = None,
    strategies_filter: list[str] | set[str] | None = None,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 4.0,
    funding_drag: bool = True,
    ts_close_out: list[int] | None = None,
    maker_fee_bps: float = 2.0,
    entry_fee_mode: str = "taker",
    min_atr_fee_ratio: float = 0.0,
    symbol: str = "",
    basket_klines: dict[str, pd.DataFrame] | None = None,
    basket_funding: dict[str, pd.DataFrame] | None = None,
    basket_4h: dict[str, pd.DataFrame] | None = None,
    btc_symbol: str = "BTC-USDT",
    skipped_low_atr_out: list[int] | None = None,
) -> tuple[list[np.ndarray], list[int], list[int], list[float], list[float]]:
    n = len(df)
    if n < 120:
        return [], [], [], [], []
    bar_ms = _tf_to_bar_ms(tf)
    ts = df["ts"].to_numpy(dtype=np.int64) if "ts" in df.columns else np.arange(n, dtype=np.int64) * bar_ms
    fz_arr = align_funding_zscore_causal(ts, df_funding, window=90)
    f_ts_arr, f_rate_arr = _extract_funding_arrays(df_funding)
    X_base, atr = analog_search.compute_feature_matrix(df, df_4h=df_4h, tf=tf, funding_z=fz_arr)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    fv = str(feature_version or "v2.1").lower().strip()
    use_v2_or_newer = fv != "v1"
    use_v21 = fv not in ("v1", "v2")
    use_v25 = fv in ("v2.5", "v2.6")
    use_v26 = (fv == "v2.6")
    vet_by_entry: dict[str, np.ndarray] = {}
    if use_v2_or_newer:
        for em in ("maker", "taker"):
            vet_by_entry[em] = ml_scorer.compute_veteran_context_matrix(
                df,
                df_btc=df_btc,
                df_btc_4h=df_btc_4h,
                tf=tf,
                atr=atr,
                sl_atr_mult=float(sl_r),
                entry_mode=em,
                is_btc=is_btc,
            )

    # Derive causal regime_4h_code from adx_4h column (+1 TREND if >= 20, -1 CHOP if < 20)
    adx_col = X_base[:, 0]
    atr_rank_col = X_base[:, 1]
    drv_by_side: dict[int, np.ndarray] = {}
    if use_v25:
        for sf_i in (1, -1):
            drv_by_side[sf_i] = ml_scorer.compute_derivatives_feature_matrix(
                df,
                df_metrics=df_metrics,
                side_flags=float(sf_i),
                atr=atr,
                atr_rank=atr_rank_col,
                funding_z=fz_arr,
                df_funding=df_funding,
                tf=tf,
            )

    breadth_by_side: dict[int, np.ndarray] = {}
    if use_v26:
        eval_ts_arr = ts + int(bar_ms) - 1
        for sf_i in (1, -1):
            breadth_by_side[sf_i] = ml_scorer.compute_basket_breadth_matrix(
                eval_ts=eval_ts_arr,
                symbol=symbol,
                kline_map=basket_klines,
                funding_map=basket_funding,
                df_4h_map=basket_4h,
                btc_symbol=btc_symbol,
                tf=tf,
                side_flags=float(sf_i),
            )

    bias = np.where(c >= pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy(dtype=np.float64), 1, -1).astype(np.int64)

    allowed_strats = {str(s).lower().strip() for s in strategies_filter if str(s).strip()} if strategies_filter else None
    all_sig_specs = [
        ("v6.1", lambda: _extract_v61_signals(df, atr, start_i=55), "taker"),
        ("early_ifvg", lambda: strategies.generate_early_ifvg_signals(df, {}, atr15=atr, start_i=55), "maker"),
        ("donchian_trend", lambda: strategy_registry.generate_donchian_trend_signals(df, params={"adx_min": 18.0, "min_atr_fee_ratio": 1.0}, htf_bias=bias), "taker"),
    ]
    sig_sets = [
        (name, builder(), em)
        for name, builder, em in all_sig_specs
        if (allowed_strats is None or name.lower() in allowed_strats)
    ]

    xs: list[np.ndarray] = []
    ys: list[int] = []
    t_out: list[int] = []
    r_out: list[float] = []
    sf_out: list[float] = []
    usable_end = n - max(1, int(forward_bars))
    cd = max(0, int(cooldown_bars))
    adx_floor = float(min_adx_4h)
    atr_rank_floor = float(min_atr_rank)

    for strat_name, sig_list, em in sig_sets:
        if not sig_list:
            continue
        s_id = ml_scorer.strategy_to_id(strat_name)
        vet_mat = vet_by_entry.get(em) if use_v2_or_newer else None
        last_taken_i = -10**9
        prev_side: str | None = None
        for i in range(55, usable_end):
            s = sig_list[i]
            if not isinstance(s, dict):
                prev_side = None
                continue
            side = str(s.get("side") or "").upper()
            if side not in ("LONG", "SHORT"):
                prev_side = None
                continue
            # Only sample fresh signal transitions (no consecutive-bar duplicates)
            if prev_side == side:
                continue
            prev_side = side
            # Apply base strategy regime/volatility entry gates
            if float(adx_col[i]) < adx_floor or float(atr_rank_col[i]) < atr_rank_floor:
                continue
            # Enforce per-(symbol, strategy_id) signal cooldown
            if cd > 0 and (i - last_taken_i) < cd:
                continue
            a = float(atr[i])
            if a <= 0.0 or c[i] <= 0.0:
                continue
            sl_dist = float(sl_r) * a
            if float(min_atr_fee_ratio) > 0.0:
                rt_cost_pct = (2.0 * max(0.0, float(taker_fee_bps)) + max(0.0, float(slippage_bps))) / 10_000.0
                if rt_cost_pct > 0.0:
                    atr_fee_ratio = (sl_dist / float(c[i])) / rt_cost_pct
                    if atr_fee_ratio < float(min_atr_fee_ratio):
                        if skipped_low_atr_out is not None:
                            skipped_low_atr_out.append(1)
                        continue
            y, realized_r = _triple_barrier_label(
                i,
                side,
                float(c[i]),
                sl_dist,
                h,
                l,
                c,
                forward_bars=forward_bars,
                tp_r=tp_r,
                taker_fee_bps=taker_fee_bps,
                slippage_bps=slippage_bps,
                funding_drag=funding_drag,
                bar_ts=ts,
                funding_ts=f_ts_arr,
                funding_rates=f_rate_arr,
                maker_fee_bps=maker_fee_bps,
                entry_fee_mode=entry_fee_mode,
                strategy_name=strat_name,
            )
            side_flag = 1.0 if side == "LONG" else -1.0
            reg_code = 1.0 if float(adx_col[i]) >= 20.0 else -1.0
            if use_v21:
                base_row = np.concatenate([
                    X_base[i],
                    np.array([side_flag, reg_code, s_id], dtype=np.float64),
                ])
                row_feat = np.concatenate([base_row, ml_scorer.trade_align_veteran_row(vet_mat[i], side_flag)])
                if use_v25:
                    row_feat = np.concatenate([row_feat, drv_by_side[int(side_flag)][i]])
                if use_v26:
                    row_feat = np.concatenate([row_feat, breadth_by_side[int(side_flag)][i]])
            else:
                h_sin, h_cos = ml_scorer.utc_hour_cyclic(int(ts[i]))
                base_row = np.concatenate([
                    X_base[i],
                    np.array([side_flag, reg_code, h_sin, h_cos, s_id], dtype=np.float64),
                ])
                row_feat = np.concatenate([base_row, vet_mat[i]]) if vet_mat is not None else base_row
            xs.append(row_feat)
            ys.append(int(y))
            t_out.append(int(ts[i]))
            r_out.append(float(realized_r))
            sf_out.append(float(side_flag))
            if ts_close_out is not None:
                _, ex_j = _triple_barrier_exit_idx(i, side, float(c[i]), sl_dist, h, l, c, forward_bars=forward_bars, tp_r=tp_r)
                ts_close_out.append(int(ts[ex_j]) + int(bar_ms))
            last_taken_i = i
    return xs, ys, t_out, r_out, sf_out


def _find_largest_kline_csv(klines_dir: str, sym: str, tf: str) -> pd.DataFrame | None:
    if not os.path.isdir(klines_dir):
        return None
    matches = sorted(glob.glob(os.path.join(klines_dir, f"{sym.upper()}_{tf.lower()}*.csv")), key=os.path.getsize, reverse=True)
    if not matches:
        return None
    try:
        return pd.read_csv(matches[0])
    except Exception:
        return None


def _load_or_resample_klines(klines_dir: str, sym: str, tf: str) -> pd.DataFrame | None:
    """Loads cached `{SYM}_{TF}*.csv`, or causally resamples `15m -> 1h` when `1h` is absent."""
    df = _find_largest_kline_csv(klines_dir, sym, tf)
    if df is not None and not df.empty:
        return df
    if str(tf or "").lower().strip() == "1h":
        df_15 = _find_largest_kline_csv(klines_dir, sym, "15m")
        if df_15 is not None and not df_15.empty:
            res = ml_scorer.resample_ohlcv_causal(df_15, target_tf="1h", source_tf="15m")
            return res if not res.empty else None
    return None


def _load_klines_sources(
    klines_dir: str,
    symbols: list[str] | None,
    tf: str,
    df_map: dict[str, pd.DataFrame] | None,
    exclude_symbols: set[str] | None = None,
) -> list[tuple[str, pd.DataFrame]]:
    excl = {s.upper().strip() for s in (exclude_symbols or set()) if s}
    if df_map is not None:
        sym_list = {s.upper().strip() for s in symbols} if symbols else None
        out = []
        for sym, df in df_map.items():
            sym_u = str(sym).upper().strip()
            if sym_u in excl:
                continue
            if sym_list and sym_u not in sym_list:
                continue
            out.append((sym_u, df))
        return out

    sources: list[tuple[str, pd.DataFrame]] = []
    if not os.path.isdir(klines_dir):
        return sources
    sym_list = {s.upper().strip() for s in symbols} if symbols else None
    seen_syms: set[str] = set()
    tf_l = str(tf).lower().strip()
    matches = sorted(glob.glob(os.path.join(klines_dir, f"*_{tf_l}*.csv")), key=os.path.getsize, reverse=True)
    if not matches and tf_l == "1h":
        # Causally resample cached 15m klines into complete UTC 1h candles
        for p in sorted(glob.glob(os.path.join(klines_dir, "*_15m*.csv")), key=os.path.getsize, reverse=True):
            base = os.path.basename(p)
            sym_u = base.split("_", 1)[0].upper()
            if sym_u in seen_syms or sym_u in excl:
                continue
            if sym_list and sym_u not in sym_list:
                continue
            seen_syms.add(sym_u)
            try:
                df_1h = ml_scorer.resample_ohlcv_causal(pd.read_csv(p), target_tf="1h", source_tf="15m")
                if not df_1h.empty:
                    sources.append((sym_u, df_1h))
            except Exception:
                continue
        return sources

    for p in matches:
        base = os.path.basename(p)
        sym_u = base.split("_", 1)[0].upper()
        if sym_u in seen_syms or sym_u in excl:
            continue
        if sym_list and sym_u not in sym_list:
            continue
        seen_syms.add(sym_u)
        try:
            sources.append((sym_u, pd.read_csv(p)))
        except Exception:
            continue
    return sources


def _load_funding_csv(funding_dir: str, sym: str) -> pd.DataFrame | None:
    if not funding_dir or not os.path.isdir(funding_dir):
        return None
    path = os.path.join(funding_dir, f"{sym.upper()}_funding.csv")
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _load_derivatives_csv(derivatives_dir: str, sym: str) -> pd.DataFrame | None:
    if not derivatives_dir or not os.path.isdir(derivatives_dir):
        return None
    path = os.path.join(derivatives_dir, f"{sym.upper()}_metrics_365d.csv")
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def build_triple_barrier_dataset_full(
    klines_dir: str = ".cache/klines",
    symbols: list[str] | None = None,
    tf: str = "15m",
    forward_bars: int = 48,
    sl_r: float = 1.0,
    tp_r: float = 2.0,
    df_map: dict[str, pd.DataFrame] | None = None,
    feature_version: str = "v2.1",
    df_btc: pd.DataFrame | None = None,
    df_btc_4h: pd.DataFrame | None = None,
    exclude_symbols: list[str] | set[str] | None = None,
    btc_symbol: str = "BTC-USDT",
    cooldown_bars: int = 12,
    min_adx_4h: float = 18.0,
    min_atr_rank: float = 15.0,
    funding_dir: str = ".cache/funding",
    funding_map: dict[str, pd.DataFrame] | None = None,
    derivatives_dir: str = ".cache/derivatives",
    derivatives_map: dict[str, pd.DataFrame] | None = None,
    strategies_filter: list[str] | set[str] | None = None,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 4.0,
    funding_drag: bool = True,
    ts_close_out: list[int] | None = None,
    maker_fee_bps: float = 2.0,
    entry_fee_mode: str = "taker",
    min_atr_fee_ratio: float = 0.0,
    skipped_low_atr_out: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """
    Full dataset builder returning `(X, y, ts, feature_names, realized_r, side_flags)`.
    """
    fv = str(feature_version or "v2.1").lower().strip()
    use_v2_or_newer = fv != "v1"
    use_v26 = (fv == "v2.6")
    f_names = _feature_names_for_version(fv)
    excl = {s.upper().strip() for s in (exclude_symbols or []) if s}
    sources = _load_klines_sources(klines_dir, symbols, tf, df_map, exclude_symbols=excl)

    btc_u = str(btc_symbol or "BTC-USDT").upper().strip()
    btc_df_use = df_btc
    btc_4h_use = df_btc_4h
    if use_v2_or_newer:
        if btc_df_use is None:
            if df_map is not None:
                btc_df_use = next((v for k, v in df_map.items() if str(k).upper().strip() == btc_u), None)
            else:
                btc_df_use = _load_or_resample_klines(klines_dir, btc_u, tf)
        if btc_4h_use is None and df_map is None and tf.lower() != "4h":
            btc_4h_use = _find_largest_kline_csv(klines_dir, btc_u, "4h")

    # Pre-load cross-sectional basket maps for v2.6 (all available symbols including BTC/ETH)
    basket_klines: dict[str, pd.DataFrame] | None = None
    basket_funding: dict[str, pd.DataFrame] | None = None
    basket_4h: dict[str, pd.DataFrame] | None = None
    if use_v26:
        b_sources = _load_klines_sources(klines_dir, None, tf, df_map, exclude_symbols=None)
        basket_klines = {s: d for s, d in b_sources}
        basket_funding = {}
        basket_4h = {}
        for s_k in basket_klines:
            fdf = funding_map.get(s_k.upper()) if funding_map is not None else _load_funding_csv(funding_dir, s_k)
            if fdf is not None and not fdf.empty:
                basket_funding[s_k] = fdf
            if df_map is None and tf.lower() != "4h":
                d4 = _find_largest_kline_csv(klines_dir, s_k, "4h")
                if d4 is not None and not d4.empty:
                    basket_4h[s_k] = d4

    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_ts: list[int] = []
    all_r: list[float] = []
    all_sf: list[float] = []
    all_tc: list[int] = []

    for sym, df in sources:
        df_4h = None
        if df_map is None and tf.lower() != "4h" and os.path.isdir(klines_dir):
            df_4h = _find_largest_kline_csv(klines_dir, sym, "4h")
        if funding_map is not None:
            df_fund = funding_map.get(sym.upper())
        else:
            df_fund = _load_funding_csv(funding_dir, sym)
        df_metrics = None
        if fv in ("v2.5", "v2.6"):
            if derivatives_map is not None:
                df_metrics = derivatives_map.get(sym.upper())
            else:
                df_metrics = _load_derivatives_csv(derivatives_dir, sym)
        is_btc = (sym.upper() == btc_u)
        xs, ys, t_out, r_out, sf_out = _collect_symbol_samples(
            df,
            df_4h,
            tf,
            forward_bars=forward_bars,
            sl_r=sl_r,
            tp_r=tp_r,
            feature_version=fv,
            df_btc=(df if is_btc else btc_df_use),
            df_btc_4h=(df_4h if is_btc else btc_4h_use),
            is_btc=is_btc,
            cooldown_bars=cooldown_bars,
            min_adx_4h=min_adx_4h,
            min_atr_rank=min_atr_rank,
            df_funding=df_fund,
            df_metrics=df_metrics,
            strategies_filter=strategies_filter,
            taker_fee_bps=taker_fee_bps,
            slippage_bps=slippage_bps,
            funding_drag=funding_drag,
            ts_close_out=(all_tc if ts_close_out is not None else None),
            maker_fee_bps=maker_fee_bps,
            entry_fee_mode=entry_fee_mode,
            min_atr_fee_ratio=min_atr_fee_ratio,
            symbol=sym,
            basket_klines=basket_klines,
            basket_funding=basket_funding,
            basket_4h=basket_4h,
            btc_symbol=btc_u,
            skipped_low_atr_out=skipped_low_atr_out,
        )
        all_x.extend(xs)
        all_y.extend(ys)
        all_ts.extend(t_out)
        all_r.extend(r_out)
        all_sf.extend(sf_out)

    if not all_x:
        return (
            np.zeros((0, len(f_names)), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            f_names,
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )

    order = np.argsort(np.array(all_ts, dtype=np.int64), kind="mergesort")
    X = np.vstack(all_x)[order]
    y = np.array(all_y, dtype=np.int64)[order]
    ts = np.array(all_ts, dtype=np.int64)[order]
    r_arr = np.array(all_r, dtype=np.float64)[order]
    sf_arr = np.array(all_sf, dtype=np.float64)[order]
    if ts_close_out is not None:
        tc_sorted = np.array(all_tc, dtype=np.int64)[order]
        ts_close_out.extend(int(v) for v in tc_sorted)
    return X, y, ts, f_names, r_arr, sf_arr


def build_triple_barrier_dataset(
    klines_dir: str = ".cache/klines",
    symbols: list[str] | None = None,
    tf: str = "15m",
    forward_bars: int = 48,
    sl_r: float = 1.0,
    tp_r: float = 2.0,
    df_map: dict[str, pd.DataFrame] | None = None,
    feature_version: str = "v2.1",
    df_btc: pd.DataFrame | None = None,
    df_btc_4h: pd.DataFrame | None = None,
    exclude_symbols: list[str] | set[str] | None = None,
    btc_symbol: str = "BTC-USDT",
    cooldown_bars: int = 12,
    min_adx_4h: float = 18.0,
    min_atr_rank: float = 15.0,
    funding_dir: str = ".cache/funding",
    funding_map: dict[str, pd.DataFrame] | None = None,
    derivatives_dir: str = ".cache/derivatives",
    derivatives_map: dict[str, pd.DataFrame] | None = None,
    strategies_filter: list[str] | set[str] | None = None,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 4.0,
    funding_drag: bool = True,
    return_ts_close: bool = False,
    maker_fee_bps: float = 2.0,
    entry_fee_mode: str = "taker",
    min_atr_fee_ratio: float = 0.0,
) -> tuple[Any, ...]:
    """Backward-compatible 4-tuple wrapper around `build_triple_barrier_dataset_full` (5-tuple when `return_ts_close=True`)."""
    tc_buf: list[int] | None = [] if return_ts_close else None
    X, y, ts, f_names, _, _ = build_triple_barrier_dataset_full(
        klines_dir=klines_dir,
        symbols=symbols,
        tf=tf,
        forward_bars=forward_bars,
        sl_r=sl_r,
        tp_r=tp_r,
        df_map=df_map,
        feature_version=feature_version,
        df_btc=df_btc,
        df_btc_4h=df_btc_4h,
        exclude_symbols=exclude_symbols,
        btc_symbol=btc_symbol,
        cooldown_bars=cooldown_bars,
        min_adx_4h=min_adx_4h,
        min_atr_rank=min_atr_rank,
        funding_dir=funding_dir,
        funding_map=funding_map,
        derivatives_dir=derivatives_dir,
        derivatives_map=derivatives_map,
        strategies_filter=strategies_filter,
        taker_fee_bps=taker_fee_bps,
        slippage_bps=slippage_bps,
        funding_drag=funding_drag,
        ts_close_out=tc_buf,
        maker_fee_bps=maker_fee_bps,
        entry_fee_mode=entry_fee_mode,
        min_atr_fee_ratio=min_atr_fee_ratio,
    )
    if return_ts_close:
        return X, y, ts, f_names, np.array(tc_buf or [], dtype=np.int64)
    return X, y, ts, f_names


def split_oot_holdout(
    ts_train: np.ndarray,
    ts_holdout: np.ndarray,
    oot_split_ratio: float = 0.70,
    embargo_bars: int = 48,
    bar_ms: int = 900_000,
    ts_close_train: np.ndarray | None = None,
) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Computes a strict Out-of-Time + Out-of-Asset chronological split boundary over unique
    calendar timestamps across train and holdout datasets:
      - training mask: ts_train <= split_ts - embargo_bars * bar_span
        (and ts_close_train <= split_ts - embargo_bars * bar_span when supplied)
      - holdout mask:  ts_holdout >= split_ts
    Guarantees max(train_ts) <= min(holdout_ts) - embargo_seconds.
    """
    tr_ts = np.asarray(ts_train, dtype=np.int64)
    ho_ts = np.asarray(ts_holdout, dtype=np.int64)
    combined = np.concatenate([tr_ts, ho_ts]) if (len(tr_ts) and len(ho_ts)) else (tr_ts if len(tr_ts) else ho_ts)
    if len(combined) == 0:
        return 0, np.zeros(len(tr_ts), dtype=bool), np.zeros(len(ho_ts), dtype=bool)
    uniq_ts = np.unique(combined)
    ratio = min(0.95, max(0.05, float(oot_split_ratio)))
    if len(uniq_ts) < 2:
        split_ts = int(uniq_ts[0])
    else:
        cut_idx = min(len(uniq_ts) - 1, max(1, int(math.floor(len(uniq_ts) * ratio))))
        split_ts = int(uniq_ts[cut_idx])
    bar_span = _ts_unit_span(combined, bar_ms)
    embargo_span = max(0, int(embargo_bars)) * bar_span
    tr_mask = tr_ts <= (split_ts - embargo_span)
    if ts_close_train is not None and len(ts_close_train) == len(tr_ts):
        tr_close = np.asarray(ts_close_train, dtype=np.int64)
        tr_mask = tr_mask & (tr_close <= (split_ts - embargo_span))
    ho_mask = ho_ts >= split_ts
    return split_ts, tr_mask, ho_mask


def purged_walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    embargo_bars: int = 48,
    timestamps: np.ndarray | None = None,
    bar_ms: int = 900_000,
    ts_close: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Chronological walk-forward train/test folds with strict purging.
    - When `timestamps` is provided: groups folds by unique sorted calendar timestamps and
      purges ANY training sample whose timestamp (or `ts_close` when provided) falls within
      `embargo_bars * bar_seconds` of the test fold's [test_min_ts, test_max_ts] window across ALL symbols.
    - When `timestamps` is None: preserves backward-compatible row-index purging.
    """
    n = int(n_samples)
    k = max(2, int(n_splits))
    emb = max(0, int(embargo_bars))
    if n < k * 2:
        return []
    idx_all = np.arange(n, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.int64)
        if len(ts) != n:
            raise ValueError(f"timestamps length ({len(ts)}) != n_samples ({n})")
        tc = np.asarray(ts_close, dtype=np.int64) if (ts_close is not None and len(ts_close) == n) else None
        uniq_ts = np.unique(ts)
        if len(uniq_ts) < k * 2:
            return []
        bar_span = _ts_unit_span(ts, bar_ms)
        embargo_span = emb * bar_span
        fold_size = len(uniq_ts) // k
        for fi in range(1, k):
            t_start = int(uniq_ts[fi * fold_size])
            t_end = int(uniq_ts[-1]) if fi == k - 1 else int(uniq_ts[(fi + 1) * fold_size - 1])
            test_mask = (ts >= t_start) & (ts <= t_end)
            test_idx = idx_all[test_mask]
            if len(test_idx) == 0:
                continue
            test_min_ts = int(ts[test_mask].min())
            # Walk-forward strictly past + strict timestamp / interval embargo gap across ALL assets
            train_mask = ts < (test_min_ts - embargo_span)
            if tc is not None:
                train_mask = train_mask & (tc < (test_min_ts - embargo_span))
            train_idx = idx_all[train_mask]
            if len(train_idx) > 0:
                splits.append((train_idx, test_idx))
        return splits

    fold_size = n // k
    for fi in range(1, k):
        test_start = fi * fold_size
        test_end = n if fi == k - 1 else (fi + 1) * fold_size
        test_idx = idx_all[test_start:test_end]
        # Walk-forward: keep strictly past training data purged by row-index embargo
        train_mask = idx_all < (test_start - emb)
        train_idx = idx_all[train_mask]
        if len(train_idx) > 0 and len(test_idx) > 0:
            splits.append((train_idx, test_idx))
    return splits


def _fit_numpy_logreg(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 1.0, steps: int = 250, lr: float = 0.08) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mean = np.mean(X_tr, axis=0)
    std = np.std(X_tr, axis=0)
    Z = (X_tr - mean) / (std + 1e-8)
    n, d = Z.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    yf = y_tr.astype(np.float64)
    for _ in range(steps):
        p = _sigmoid_arr(Z @ w + b)
        err = p - yf
        grad_w = (Z.T @ err) / max(1, n) + (l2 / max(1, n)) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return mean, std, w, float(b)


def _fit_platt_calibration(logits: np.ndarray, y: np.ndarray, steps: int = 200, lr: float = 0.05) -> tuple[float, float]:
    if len(logits) < 10 or len(np.unique(y)) < 2:
        return 1.0, 0.0
    a = 1.0
    b = 0.0
    yf = y.astype(np.float64)
    for _ in range(steps):
        p = _sigmoid_arr(a * logits + b)
        err = p - yf
        ga = float(np.mean(err * logits))
        gb = float(np.mean(err))
        a -= lr * ga
        b -= lr * gb
    return round(float(a), 6), round(float(b), 6)


def _compute_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    pos = probs[y_true == 1]
    neg = probs[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorized Mann-Whitney U AUC
    diff = pos[:, None] - neg[None, :]
    auc = float(np.mean(diff > 0.0) + 0.5 * np.mean(diff == 0.0))
    return round(auc, 4)


def _eval_prob_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_samples: int | None = None,
    realized_r: np.ndarray | None = None,
    side_flags: np.ndarray | None = None,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    pr = np.asarray(probs, dtype=np.float64)
    n_ev = int(len(yt))
    auc = _compute_auc(yt, pr)
    brier = round(float(np.mean((pr - yt.astype(np.float64)) ** 2)), 6) if n_ev else 0.25
    p_base = float(np.mean(yt)) if n_ev else 0.5
    base_rate_brier = round(p_base * (1.0 - p_base), 6)
    bss = round(1.0 - (brier / base_rate_brier), 6) if base_rate_brier > 1e-12 else 0.0
    baseline_wr = round(p_base * 100.0, 2) if n_ev else 0.0
    order = np.argsort(pr) if n_ev else np.zeros(0, dtype=np.int64)
    k_top = max(1, n_ev // 10) if n_ev else 0
    k_bot20 = max(1, n_ev // 5) if n_ev else 0
    top_wr = round(float(np.mean(yt[order[-k_top:]])) * 100.0, 2) if n_ev else 0.0

    baseline_avg_r = 0.0
    top_dec_r = 0.0
    bot_dec_r = 0.0
    bot_20_r = 0.0
    if realized_r is not None and len(realized_r) == n_ev and n_ev > 0:
        rr = np.asarray(realized_r, dtype=np.float64)
        baseline_avg_r = round(float(np.mean(rr)), 4)
        top_dec_r = round(float(np.mean(rr[order[-k_top:]])), 4)
        bot_dec_r = round(float(np.mean(rr[order[:k_top]])), 4)
        bot_20_r = round(float(np.mean(rr[order[:k_bot20]])), 4)

    long_auc = 0.5
    short_auc = 0.5
    long_top10_r = 0.0
    short_top10_r = 0.0
    if side_flags is not None and len(side_flags) == n_ev and n_ev > 0:
        sf = np.asarray(side_flags, dtype=np.float64)
        rr_side = np.asarray(realized_r, dtype=np.float64) if (realized_r is not None and len(realized_r) == n_ev) else None
        for is_long in (True, False):
            mask = (sf >= 0.0) if is_long else (sf < 0.0)
            if np.any(mask):
                s_auc = _compute_auc(yt[mask], pr[mask])
                s_top_r = 0.0
                if rr_side is not None:
                    s_pr = pr[mask]
                    s_rr = rr_side[mask]
                    sk = max(1, len(s_rr) // 10)
                    s_top_r = round(float(np.mean(s_rr[np.argsort(s_pr)[-sk:]])), 4)
                if is_long:
                    long_auc = s_auc
                    long_top10_r = s_top_r
                else:
                    short_auc = s_auc
                    short_top10_r = s_top_r

    return {
        "roc_auc": auc,
        "brier_score": brier,
        "base_rate_brier": base_rate_brier,
        "brier_skill_score": bss,
        "top_decile_win_rate": top_wr,
        "baseline_win_rate": baseline_wr,
        "baseline_avg_r": baseline_avg_r,
        "top_decile_avg_r": top_dec_r,
        "bottom_decile_avg_r": bot_dec_r,
        "bottom_20pct_avg_r": bot_20_r,
        "long_roc_auc": long_auc,
        "short_roc_auc": short_auc,
        "long_avg_r_top10": long_top10_r,
        "short_avg_r_top10": short_top10_r,
        "n_samples": int(n_samples if n_samples is not None else n_ev),
    }


def evaluate_promotion_gate(
    oof_metrics: dict[str, Any] | None,
    unseen_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Phase 2 ACTIVE promotion gate evaluator.
    Emits `recommended_mode_ceiling = "ACTIVE"` ONLY when EVERY check passes.
    """
    oof = oof_metrics or {}
    oot = unseen_metrics or {}
    has_oot = bool(unseen_metrics) and int(oot.get("n_samples", 0) or 0) > 0

    checks = {
        "oof_auc_ge_055": float(oof.get("roc_auc", 0.0) or 0.0) >= 0.55,
        "unseen_oot_auc_ge_055": bool(has_oot and float(oot.get("roc_auc", 0.0) or 0.0) >= 0.55),
        "oof_brier_lt_base": float(oof.get("brier_score", 1.0) or 1.0) < float(oof.get("base_rate_brier", 0.0) or 0.0),
        "unseen_brier_lt_base": bool(
            has_oot and float(oot.get("brier_score", 1.0) or 1.0) < float(oot.get("base_rate_brier", 0.0) or 0.0)
        ),
        "oof_both_sides_gt_050": (
            float(oof.get("long_roc_auc", 0.0) or 0.0) > 0.50
            and float(oof.get("short_roc_auc", 0.0) or 0.0) > 0.50
        ),
        "unseen_both_sides_gt_050": bool(
            has_oot
            and float(oot.get("long_roc_auc", 0.0) or 0.0) > 0.50
            and float(oot.get("short_roc_auc", 0.0) or 0.0) > 0.50
        ),
        "oot_monotonic_r_deciles": bool(
            has_oot
            and float(oot.get("bottom_decile_avg_r", 0.0) or 0.0)
            < float(oot.get("baseline_avg_r", 0.0) or 0.0)
            < float(oot.get("top_decile_avg_r", 0.0) or 0.0)
        ),
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "recommended_mode_ceiling": "ACTIVE" if passed else "SHADOW",
    }


def _compute_oof_permutation_importance(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    fold_models: list[Any],
    use_lgb: bool,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Computes OOF permutation importance measured strictly by ROC-AUC drop on CV
    validation folds ONLY (never touches training rows or unseen-coin OOT holdout).
    """
    n = len(y)
    n_feat = X.shape[1]
    base_logits = np.full(n, np.nan, dtype=np.float64)
    for (_, te_idx), model in zip(splits, fold_models):
        if model is None:
            base_logits[te_idx] = 0.0
        elif use_lgb:
            base_logits[te_idx] = model.predict(X[te_idx], raw_score=True)
        else:
            mean, std, w, b = model
            X_te = np.nan_to_num(X[te_idx], nan=0.0, posinf=0.0, neginf=0.0)
            base_logits[te_idx] = ((X_te - mean) / (std + 1e-8)) @ w + b
    valid = ~np.isnan(base_logits)
    if not np.any(valid):
        return [{"feature": fn, "oof_auc_drop": 0.0} for fn in feature_names]
    base_auc = _compute_auc(y[valid], _sigmoid_arr(base_logits[valid]))

    rng = np.random.default_rng(seed)
    ranked: list[dict[str, Any]] = []
    for j, fn in enumerate(feature_names):
        perm_logits = np.full(n, np.nan, dtype=np.float64)
        for (_, te_idx), model in zip(splits, fold_models):
            if model is None:
                perm_logits[te_idx] = 0.0
                continue
            X_te = X[te_idx].copy()
            X_te[:, j] = rng.permutation(X_te[:, j])
            if use_lgb:
                perm_logits[te_idx] = model.predict(X_te, raw_score=True)
            else:
                mean, std, w, b = model
                X_te_clean = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
                perm_logits[te_idx] = ((X_te_clean - mean) / (std + 1e-8)) @ w + b
        perm_auc = _compute_auc(y[valid], _sigmoid_arr(perm_logits[valid]))
        ranked.append({"feature": str(fn), "oof_auc_drop": round(float(base_auc - perm_auc), 6)})

    ranked.sort(key=lambda r: r["oof_auc_drop"], reverse=True)
    return ranked


def _fit_cv_pass(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    sample_weights: np.ndarray,
    use_lgb: bool,
    lgb_mod: Any,
    lgbm_params: dict[str, Any],
    n_estimators: int,
    early_stopping_rounds: int,
) -> tuple[np.ndarray, list[Any], list[int]]:
    n = len(y)
    oof_logits = np.full(n, np.nan, dtype=np.float64)
    fold_models: list[Any] = []
    best_iters: list[int] = []

    for tr_idx, te_idx in splits:
        if len(np.unique(y[tr_idx])) < 2:
            oof_logits[te_idx] = 0.0
            fold_models.append(None)
            continue
        if use_lgb:
            eff_min_child = min(int(lgbm_params["min_child_samples"]), max(5, len(tr_idx) // 4))
            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "max_depth": int(lgbm_params["max_depth"]),
                "num_leaves": int(lgbm_params["num_leaves"]),
                "min_child_samples": eff_min_child,
                "learning_rate": float(lgbm_params["learning_rate"]),
                "colsample_bytree": float(lgbm_params["colsample_bytree"]),
                "subsample": float(lgbm_params["subsample"]),
                "subsample_freq": int(lgbm_params["subsample_freq"]),
                "reg_alpha": float(lgbm_params["reg_alpha"]),
                "reg_lambda": float(lgbm_params["reg_lambda"]),
                "seed": 42,
                "verbose": -1,
            }
            ds_tr = lgb_mod.Dataset(
                X[tr_idx],
                label=y[tr_idx],
                weight=sample_weights[tr_idx],
                feature_name=list(feature_names),
            )
            callbacks = []
            valid_sets = None
            valid_names = None
            if len(np.unique(y[te_idx])) >= 2 and early_stopping_rounds > 0:
                ds_va = lgb_mod.Dataset(X[te_idx], label=y[te_idx], reference=ds_tr)
                valid_sets = [ds_va]
                valid_names = ["val"]
                callbacks = [lgb_mod.early_stopping(int(early_stopping_rounds), verbose=False)]
            booster = lgb_mod.train(
                params,
                ds_tr,
                num_boost_round=max(1, int(n_estimators)),
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=callbacks if callbacks else None,
            )
            bi = int(getattr(booster, "best_iteration", 0) or 0)
            if bi > 0:
                best_iters.append(bi)
            oof_logits[te_idx] = booster.predict(
                X[te_idx],
                raw_score=True,
                num_iteration=(bi if bi > 0 else None),
            )
            fold_models.append(booster)
        else:
            X_tr_clean = np.nan_to_num(X[tr_idx], nan=0.0, posinf=0.0, neginf=0.0)
            X_te_clean = np.nan_to_num(X[te_idx], nan=0.0, posinf=0.0, neginf=0.0)
            mean, std, w, b = _fit_numpy_logreg(X_tr_clean, y[tr_idx])
            Z_te = (X_te_clean - mean) / (std + 1e-8)
            oof_logits[te_idx] = Z_te @ w + b
            fold_models.append((mean, std, w, b))

    return oof_logits, fold_models, best_iters


def train_and_calibrate(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    embargo_bars: int = 48,
    out_path: str = ".cache/models/meta_lgbm.json",
    n_splits: int = 5,
    X_holdout: np.ndarray | None = None,
    y_holdout: np.ndarray | None = None,
    holdout_symbols: list[str] | None = None,
    model_name: str = ml_scorer.DEFAULT_MODEL_NAME,
    model_version: str = ml_scorer.MIMIR_V21_VERSION,
    timestamps: np.ndarray | None = None,
    bar_ms: int = 900_000,
    oot_split_ts: int | None = None,
    realized_r: np.ndarray | None = None,
    side_flags: np.ndarray | None = None,
    realized_r_holdout: np.ndarray | None = None,
    side_flags_holdout: np.ndarray | None = None,
    weighting: str = "abs_r",
    lgbm_params: dict[str, Any] | None = None,
    prune_dead_features: bool = False,
    min_features: int = 8,
    cost_model: dict[str, Any] | None = None,
    ts_close: np.ndarray | None = None,
    barrier_config: dict[str, Any] | None = None,
    decision_policy: dict[str, Any] | None = None,
    skipped_low_atr_count: int = 0,
) -> dict[str, Any]:
    """
    Trains regularized LightGBM (preserving native `NaN` values; NumPy logistic fallback
    coerces `NaN -> 0.0` strictly inside its branch) across timestamp-purged walk-forward
    folds with expectancy sample weights (training folds ONLY), early stopping, optional
    OOF permutation dead-feature pruning (never touches OOT holdout), OOF Platt calibration,
    and Phase 2 `promotion_gate` evaluation.
    """
    X = _coerce_inf_to_nan(X)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if n < 20:
        raise ValueError(f"Insufficient training samples ({n} < 20)")

    r_arr = np.asarray(realized_r, dtype=np.float64) if (realized_r is not None and len(realized_r) == n) else None
    sf_arr = np.asarray(side_flags, dtype=np.float64) if (side_flags is not None and len(side_flags) == n) else None
    if sf_arr is None and "side_flag" in feature_names:
        sf_col = feature_names.index("side_flag")
        sf_arr = np.nan_to_num(X[:, sf_col], nan=1.0)

    ts_sorted: np.ndarray | None = None
    tc_sorted: np.ndarray | None = None
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=np.int64)
        if len(ts_arr) != n:
            raise ValueError(f"timestamps length ({len(ts_arr)}) != n_samples ({n})")
        order = np.argsort(ts_arr, kind="mergesort")
        X = X[order]
        y = y[order]
        ts_sorted = ts_arr[order]
        if ts_close is not None and len(ts_close) == n:
            tc_sorted = np.asarray(ts_close, dtype=np.int64)[order]
        if r_arr is not None:
            r_arr = r_arr[order]
        if sf_arr is not None:
            sf_arr = sf_arr[order]

    sample_weights = (
        compute_sample_weights(r_arr, weighting=weighting)
        if r_arr is not None
        else np.ones(n, dtype=np.float64)
    )

    try:
        import lightgbm as lgb  # type: ignore
        use_lgb = True
    except ImportError:
        lgb = None
        use_lgb = False

    cfg_lgb = dict(DEFAULT_LGBM_PARAMS)
    if lgbm_params:
        cfg_lgb.update({k: v for k, v in lgbm_params.items() if v is not None})
    n_est = int(cfg_lgb.get("n_estimators", 1500))
    es_rounds = int(cfg_lgb.get("early_stopping_rounds", 50))

    if ts_sorted is not None:
        splits = purged_walk_forward_splits(
            n, n_splits=n_splits, embargo_bars=embargo_bars, timestamps=ts_sorted, bar_ms=bar_ms, ts_close=tc_sorted
        )
        if not splits:
            uniq_ts = np.unique(ts_sorted)
            if len(uniq_ts) >= 2:
                cut_ts = int(uniq_ts[min(len(uniq_ts) - 1, max(1, int(len(uniq_ts) * 0.7)))])
                bar_span = _ts_unit_span(ts_sorted, bar_ms)
                emb_span = max(0, int(embargo_bars)) * bar_span
                idx_all = np.arange(n, dtype=np.int64)
                tr_i = idx_all[ts_sorted < (cut_ts - emb_span)]
                te_i = idx_all[ts_sorted >= cut_ts]
                if len(tr_i) > 0 and len(te_i) > 0:
                    splits = [(tr_i, te_i)]
    else:
        splits = purged_walk_forward_splits(n, n_splits=n_splits, embargo_bars=min(embargo_bars, max(1, n // 10)))
    if not splits:
        cut = max(10, int(n * 0.7))
        splits = [(np.arange(cut, dtype=np.int64), np.arange(cut, n, dtype=np.int64))]

    active_names = list(feature_names)
    X_work = X
    keep_idx = np.arange(len(active_names), dtype=np.int64)

    oof_logits, fold_models, best_iters = _fit_cv_pass(
        X_work, y, active_names, splits, sample_weights, use_lgb, lgb, cfg_lgb, n_est, es_rounds
    )

    feature_importance = _compute_oof_permutation_importance(
        X_work, y, active_names, splits, fold_models, use_lgb=use_lgb, seed=42
    )
    pruned_features: list[str] = []

    if prune_dead_features and len(active_names) > max(1, int(min_features)):
        floor_k = max(1, min(len(active_names), int(min_features)))
        pos_names = {row["feature"] for row in feature_importance if row["oof_auc_drop"] > 0.0}
        if len(pos_names) < floor_k:
            kept_set = {row["feature"] for row in feature_importance[:floor_k]}
        else:
            kept_set = pos_names
        new_keep = [i for i, fn in enumerate(active_names) if fn in kept_set]
        if 0 < len(new_keep) < len(active_names):
            pruned_features = [fn for fn in active_names if fn not in kept_set]
            keep_idx = np.array(new_keep, dtype=np.int64)
            active_names = [active_names[i] for i in new_keep]
            X_work = X[:, keep_idx]
            oof_logits, fold_models, best_iters = _fit_cv_pass(
                X_work, y, active_names, splits, sample_weights, use_lgb, lgb, cfg_lgb, n_est, es_rounds
            )

    valid_mask = ~np.isnan(oof_logits)
    oof_l = oof_logits[valid_mask]
    oof_y = y[valid_mask]
    oof_r = r_arr[valid_mask] if r_arr is not None else None
    oof_sf = sf_arr[valid_mask] if sf_arr is not None else None
    cal_a, cal_b = _fit_platt_calibration(oof_l, oof_y)
    oof_probs = _sigmoid_arr(cal_a * oof_l + cal_b)

    oof_metrics = _eval_prob_metrics(oof_y, oof_probs, n_samples=int(n), realized_r=oof_r, side_flags=oof_sf)
    oof_metrics["n_oof"] = int(len(oof_y))

    trained_ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    unseen_metrics: dict[str, Any] | None = None
    ho_syms_clean = [str(s).upper().strip() for s in (holdout_symbols or []) if str(s).strip()]

    final_num_boost_round = max(1, int(round(float(np.median(best_iters))))) if best_iters else min(150, n_est)
    feat_sha = mimir_sync.compute_feature_list_sha256(active_names)
    ood_profile = mimir_ood.fit_ood_profile(X_work, active_names)

    if use_lgb:
        eff_min_child_full = min(int(cfg_lgb["min_child_samples"]), max(5, n // 4))
        full_params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "max_depth": int(cfg_lgb["max_depth"]),
            "num_leaves": int(cfg_lgb["num_leaves"]),
            "min_child_samples": eff_min_child_full,
            "learning_rate": float(cfg_lgb["learning_rate"]),
            "colsample_bytree": float(cfg_lgb["colsample_bytree"]),
            "subsample": float(cfg_lgb["subsample"]),
            "subsample_freq": int(cfg_lgb["subsample_freq"]),
            "reg_alpha": float(cfg_lgb["reg_alpha"]),
            "reg_lambda": float(cfg_lgb["reg_lambda"]),
            "seed": 42,
            "verbose": -1,
        }
        ds_full = lgb.Dataset(X_work, label=y, weight=sample_weights, feature_name=list(active_names))
        final_booster = lgb.train(full_params, ds_full, num_boost_round=final_num_boost_round)
        if X_holdout is not None and y_holdout is not None and len(y_holdout) > 0:
            Xh_full = _coerce_inf_to_nan(X_holdout)
            Xh = Xh_full[:, keep_idx]
            yh = np.asarray(y_holdout, dtype=np.int64)
            ho_sf = side_flags_holdout
            if ho_sf is None and "side_flag" in feature_names:
                ho_sf = np.nan_to_num(Xh_full[:, feature_names.index("side_flag")], nan=1.0)
            ho_logits = final_booster.predict(Xh, raw_score=True)
            ho_probs = _sigmoid_arr(cal_a * ho_logits + cal_b)
            unseen_metrics = _eval_prob_metrics(
                yh,
                ho_probs,
                n_samples=int(len(yh)),
                realized_r=realized_r_holdout,
                side_flags=ho_sf,
            )
            unseen_metrics["holdout_symbols"] = ho_syms_clean
            if oot_split_ts is not None:
                unseen_metrics["oot_split_ts"] = int(oot_split_ts)

        promo_gate = evaluate_promotion_gate(oof_metrics, unseen_metrics)
        eff_policy = (
            dict(decision_policy)
            if isinstance(decision_policy, dict)
            else (dict(ml_scorer.DEFAULT_V26_DECISION_POLICY) if str(model_version) == ml_scorer.MIMIR_V26_VERSION else None)
        )
        artifact = {
            "model_name": str(model_name),
            "model_version": str(model_version),
            "model_type": "lightgbm_dump",
            "feature_names": list(active_names),
            "feature_list_sha256": feat_sha,
            "calibration": {"a": cal_a, "b": cal_b},
            "model_dump": final_booster.dump_model(),
            "final_num_boost_round": int(final_num_boost_round),
            "weighting": str(weighting),
            "cost_model": dict(cost_model or {}),
            "barrier_config": dict(barrier_config or {}),
            "ood_profile": ood_profile,
            "skipped_low_atr_count": int(skipped_low_atr_count),
            "pruned_features": pruned_features,
            "feature_importance": feature_importance,
            "oof_metrics": oof_metrics,
            "unseen_coin_metrics": unseen_metrics,
            "promotion_gate": promo_gate,
            "recommended_mode_ceiling": promo_gate["recommended_mode_ceiling"],
            "trained_ts": trained_ts,
        }
        if eff_policy is not None:
            artifact["decision_policy"] = eff_policy
    else:
        X_full_clean = np.nan_to_num(X_work, nan=0.0, posinf=0.0, neginf=0.0)
        mean, std, w, b = _fit_numpy_logreg(X_full_clean, y)
        if X_holdout is not None and y_holdout is not None and len(y_holdout) > 0:
            Xh_full = _coerce_inf_to_nan(X_holdout)
            Xh_clean = np.nan_to_num(Xh_full[:, keep_idx], nan=0.0, posinf=0.0, neginf=0.0)
            yh = np.asarray(y_holdout, dtype=np.int64)
            ho_sf = side_flags_holdout
            if ho_sf is None and "side_flag" in feature_names:
                ho_sf = np.nan_to_num(Xh_full[:, feature_names.index("side_flag")], nan=1.0)
            Zh = (Xh_clean - mean) / (std + 1e-8)
            ho_logits = Zh @ w + b
            ho_probs = _sigmoid_arr(cal_a * ho_logits + cal_b)
            unseen_metrics = _eval_prob_metrics(
                yh,
                ho_probs,
                n_samples=int(len(yh)),
                realized_r=realized_r_holdout,
                side_flags=ho_sf,
            )
            unseen_metrics["holdout_symbols"] = ho_syms_clean
            if oot_split_ts is not None:
                unseen_metrics["oot_split_ts"] = int(oot_split_ts)

        promo_gate = evaluate_promotion_gate(oof_metrics, unseen_metrics)
        eff_policy = (
            dict(decision_policy)
            if isinstance(decision_policy, dict)
            else (dict(ml_scorer.DEFAULT_V26_DECISION_POLICY) if str(model_version) == ml_scorer.MIMIR_V26_VERSION else None)
        )
        artifact = {
            "model_name": str(model_name),
            "model_version": str(model_version),
            "model_type": "numpy_logreg",
            "feature_names": list(active_names),
            "feature_list_sha256": feat_sha,
            "calibration": {"a": cal_a, "b": cal_b},
            "mean": [round(float(v), 8) for v in mean],
            "std": [round(float(v), 8) for v in std],
            "weights": [round(float(v), 8) for v in w],
            "bias": round(float(b), 8),
            "final_num_boost_round": 0,
            "weighting": str(weighting),
            "cost_model": dict(cost_model or {}),
            "barrier_config": dict(barrier_config or {}),
            "ood_profile": ood_profile,
            "skipped_low_atr_count": int(skipped_low_atr_count),
            "pruned_features": pruned_features,
            "feature_importance": feature_importance,
            "oof_metrics": oof_metrics,
            "unseen_coin_metrics": unseen_metrics,
            "promotion_gate": promo_gate,
            "recommended_mode_ceiling": promo_gate["recommended_mode_ceiling"],
            "trained_ts": trained_ts,
        }
        if eff_policy is not None:
            artifact["decision_policy"] = eff_policy

    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    state_io.atomic_write_json(out_path, artifact)
    return artifact


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mimir v2.1 / v2.5 — Off-VM Calibrated Multi-Asset Meta-Labeler Trainer")
    p.add_argument("--klines-dir", default=".cache/klines")
    p.add_argument("--funding-dir", default=".cache/funding")
    p.add_argument("--derivatives-dir", default=".cache/derivatives")
    p.add_argument("--feature-version", default="v2.1", choices=("v1", "v2", "v2.1", "v2.5", "v2.6"))
    p.add_argument("--symbols", default=None, help="Comma-separated symbols (optional)")
    p.add_argument("--strategies", default=None, help="Comma-separated strategy filter (e.g., v6.1,early_ifvg)")
    p.add_argument("--holdout-symbols", default=None, help="Comma-separated unseen symbols excluded from training & CV")
    p.add_argument("--oot-split-ratio", type=float, default=0.70, help="Chronological train share when --holdout-symbols is set")
    p.add_argument("--tf", default="15m")
    p.add_argument("--sl-r", type=float, default=1.0, help="Stop distance in ATR multiples")
    p.add_argument("--tp-r", type=float, default=2.0, help="Target distance in ATR multiples")
    p.add_argument("--forward-bars", type=int, default=48, help="Max hold horizon before time-barrier resolution")
    p.add_argument("--embargo-bars", type=int, default=48)
    p.add_argument("--cooldown-bars", type=int, default=12, help="Per-(symbol, strategy) signal cooldown bars")
    p.add_argument("--min-adx", type=float, default=18.0, help="Minimum 4h ADX gate for labeled setups")
    p.add_argument("--min-atr-rank", type=float, default=15.0, help="Minimum ATR rank percentile gate for labeled setups")
    p.add_argument("--min-atr-fee-ratio", type=float, default=0.0, help="Skip setups where (sl_r*atr/close)/rt_cost < ratio")
    p.add_argument("--taker-fee-bps", type=float, default=5.0, help="Taker fee per side in bps (default: 5.0)")
    p.add_argument("--maker-fee-bps", type=float, default=2.0, help="Maker fee per side in bps (default: 2.0)")
    p.add_argument("--entry-fee-mode", default="taker", choices=("taker", "maker", "strategy_default"))
    p.add_argument("--slippage-bps", type=float, default=4.0, help="Round-trip slippage in bps (default: 4.0)")
    p.add_argument("--funding-drag", action=argparse.BooleanOptionalAction, default=True, help="Deduct historical funding settlements")
    p.add_argument("--weighting", default="abs_r", choices=("none", "abs_r", "sqrt_r"))
    p.add_argument("--max-depth", type=int, default=3)
    p.add_argument("--num-leaves", type=int, default=7)
    p.add_argument("--min-child-samples", type=int, default=100)
    p.add_argument("--learning-rate", type=float, default=0.02)
    p.add_argument("--n-estimators", type=int, default=1500)
    p.add_argument("--early-stopping-rounds", type=int, default=50)
    p.add_argument("--colsample-bytree", type=float, default=0.6)
    p.add_argument("--subsample", type=float, default=0.7)
    p.add_argument("--reg-alpha", type=float, default=1.0)
    p.add_argument("--reg-lambda", type=float, default=10.0)
    p.add_argument("--prune-dead-features", action=argparse.BooleanOptionalAction, default=None, help="OOF permutation pruning (default True for v2.5/v2.6)")
    p.add_argument("--out", default=".cache/models/meta_lgbm.json")
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    strat_list = [s.strip().lower() for s in args.strategies.split(",") if s.strip()] if args.strategies else None
    ho_syms = [s.strip().upper() for s in args.holdout_symbols.split(",") if s.strip()] if args.holdout_symbols else []
    bar_ms = _tf_to_bar_ms(args.tf)
    fv = str(args.feature_version).lower().strip()
    model_ver = (
        ml_scorer.MIMIR_V26_VERSION if fv == "v2.6"
        else (ml_scorer.MIMIR_V25_VERSION if fv == "v2.5" else (ml_scorer.MIMIR_V2_VERSION if fv == "v2" else ml_scorer.MIMIR_V21_VERSION))
    )
    prune_flag = fv in ("v2.5", "v2.6") if args.prune_dead_features is None else bool(args.prune_dead_features)

    tc_tr_list: list[int] = []
    skip_tr_list: list[int] = []
    X_tr, y_tr, ts_tr, f_names, r_tr, sf_tr = build_triple_barrier_dataset_full(
        klines_dir=args.klines_dir,
        funding_dir=args.funding_dir,
        derivatives_dir=args.derivatives_dir,
        symbols=syms,
        tf=args.tf,
        forward_bars=args.forward_bars,
        sl_r=args.sl_r,
        tp_r=args.tp_r,
        exclude_symbols=ho_syms,
        feature_version=fv,
        cooldown_bars=args.cooldown_bars,
        min_adx_4h=args.min_adx,
        min_atr_rank=args.min_atr_rank,
        strategies_filter=strat_list,
        taker_fee_bps=args.taker_fee_bps,
        maker_fee_bps=args.maker_fee_bps,
        entry_fee_mode=args.entry_fee_mode,
        min_atr_fee_ratio=args.min_atr_fee_ratio,
        slippage_bps=args.slippage_bps,
        funding_drag=bool(args.funding_drag),
        ts_close_out=tc_tr_list,
        skipped_low_atr_out=skip_tr_list,
    )
    if len(y_tr) == 0:
        raise SystemExit("No strategy setup samples found in cached klines.")
    tc_tr = np.array(tc_tr_list, dtype=np.int64)
    X_ho, y_ho, r_ho, sf_ho, split_ts = None, None, None, None, None
    if ho_syms:
        X_ho_raw, y_ho_raw, ts_ho_raw, _, r_ho_raw, sf_ho_raw = build_triple_barrier_dataset_full(
            klines_dir=args.klines_dir,
            funding_dir=args.funding_dir,
            derivatives_dir=args.derivatives_dir,
            symbols=ho_syms,
            tf=args.tf,
            forward_bars=args.forward_bars,
            sl_r=args.sl_r,
            tp_r=args.tp_r,
            feature_version=fv,
            cooldown_bars=args.cooldown_bars,
            min_adx_4h=args.min_adx,
            min_atr_rank=args.min_atr_rank,
            strategies_filter=strat_list,
            taker_fee_bps=args.taker_fee_bps,
            maker_fee_bps=args.maker_fee_bps,
            entry_fee_mode=args.entry_fee_mode,
            min_atr_fee_ratio=args.min_atr_fee_ratio,
            slippage_bps=args.slippage_bps,
            funding_drag=bool(args.funding_drag),
        )
        split_ts, tr_mask, ho_mask = split_oot_holdout(
            ts_tr,
            ts_ho_raw,
            oot_split_ratio=args.oot_split_ratio,
            embargo_bars=args.embargo_bars,
            bar_ms=bar_ms,
            ts_close_train=tc_tr,
        )
        X_tr, y_tr, ts_tr, tc_tr, r_tr, sf_tr = X_tr[tr_mask], y_tr[tr_mask], ts_tr[tr_mask], tc_tr[tr_mask], r_tr[tr_mask], sf_tr[tr_mask]
        X_ho, y_ho, r_ho, sf_ho = X_ho_raw[ho_mask], y_ho_raw[ho_mask], r_ho_raw[ho_mask], sf_ho_raw[ho_mask]
        if len(y_tr) < 20:
            raise SystemExit(f"Insufficient out-of-time training samples ({len(y_tr)} < 20) after OOT split & embargo.")
    barrier_cfg = {
        "tf": str(args.tf).lower().strip(),
        "sl_r": float(args.sl_r),
        "tp_r": float(args.tp_r),
        "forward_bars": int(args.forward_bars),
        "min_atr_fee_ratio": float(args.min_atr_fee_ratio),
        "entry_fee_mode": str(args.entry_fee_mode),
        "roundtrip_fee_bps": float(2.0 * args.taker_fee_bps),
        "est_slippage_bps": float(args.slippage_bps),
    }
    art = train_and_calibrate(
        X_tr,
        y_tr,
        f_names,
        embargo_bars=args.embargo_bars,
        out_path=args.out,
        X_holdout=X_ho,
        y_holdout=y_ho,
        holdout_symbols=ho_syms or None,
        timestamps=ts_tr,
        ts_close=tc_tr,
        bar_ms=bar_ms,
        oot_split_ts=split_ts,
        model_version=model_ver,
        realized_r=r_tr,
        side_flags=sf_tr,
        realized_r_holdout=r_ho,
        side_flags_holdout=sf_ho,
        weighting=args.weighting,
        lgbm_params={
            "max_depth": args.max_depth,
            "num_leaves": args.num_leaves,
            "min_child_samples": args.min_child_samples,
            "learning_rate": args.learning_rate,
            "n_estimators": args.n_estimators,
            "early_stopping_rounds": args.early_stopping_rounds,
            "colsample_bytree": args.colsample_bytree,
            "subsample": args.subsample,
            "subsample_freq": 1,
            "reg_alpha": args.reg_alpha,
            "reg_lambda": args.reg_lambda,
        },
        prune_dead_features=prune_flag,
        cost_model={
            "taker_fee_bps_per_side": float(args.taker_fee_bps),
            "maker_fee_bps_per_side": float(args.maker_fee_bps),
            "entry_fee_mode": str(args.entry_fee_mode),
            "slippage_bps_round_trip": float(args.slippage_bps),
            "funding_drag": bool(args.funding_drag),
        },
        barrier_config=barrier_cfg,
        decision_policy=(dict(ml_scorer.DEFAULT_V26_DECISION_POLICY) if fv == "v2.6" else None),
        skipped_low_atr_count=len(skip_tr_list),
    )
    print(json.dumps({
        "model_name": art["model_name"],
        "model_version": art["model_version"],
        "model_type": art["model_type"],
        "n_features": len(art["feature_names"]),
        "feature_list_sha256": art["feature_list_sha256"],
        "pruned_features": art["pruned_features"],
        "final_num_boost_round": art["final_num_boost_round"],
        "skipped_low_atr_count": art["skipped_low_atr_count"],
        "barrier_config": art["barrier_config"],
        "decision_policy": art.get("decision_policy"),
        "strategies": strat_list or ["v6.1", "early_ifvg", "donchian_trend"],
        "train_ts_range": [int(ts_tr.min()), int(ts_tr.max())] if len(ts_tr) else None,
        "oof_metrics": art["oof_metrics"],
        "unseen_coin_metrics": art["unseen_coin_metrics"],
        "promotion_gate": art["promotion_gate"],
        "recommended_mode_ceiling": art["recommended_mode_ceiling"],
        "out": args.out,
    }, indent=2))

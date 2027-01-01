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
import ml_scorer
import state_io
import strategies
import strategy_registry

MAKER_FEE_RATE = 0.0002  # 0.02% VIP 0 maker (limit entry / TP)
TAKER_FEE_RATE = 0.0005  # 0.05% VIP 0 taker (SL / TIMEOUT)


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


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
) -> tuple[int, float]:
    """
    Returns (y: 1 if net-profitable TP_HIT before SL_HIT/TIMEOUT else 0, net_r).
    Conservative same-bar tie-breaker: ALWAYS SL_HIT.
    BingX VIP 0 fees: 0.02% maker entry/TP, 0.05% taker SL/TIMEOUT.
    """
    n = len(c)
    end_j = min(n, i + 1 + forward_bars)
    if i + 1 >= end_j or sl_dist <= 0.0 or entry_px <= 0.0:
        return 0, 0.0

    is_long = str(side).upper() == "LONG"
    sgn = 1.0 if is_long else -1.0
    sl = entry_px - sgn * sl_dist
    tp = entry_px + sgn * (tp_r * sl_dist)
    outcome = "TIMEOUT"
    exit_px = float(c[end_j - 1])

    for j in range(i + 1, end_j):
        sl_hit = (l[j] <= sl) if is_long else (h[j] >= sl)
        tp_hit = (h[j] >= tp) if is_long else (l[j] <= tp)
        if sl_hit and tp_hit:
            outcome = "SL_HIT"
            exit_px = sl
            break
        if sl_hit:
            outcome = "SL_HIT"
            exit_px = sl
            break
        if tp_hit:
            outcome = "TP_HIT"
            exit_px = tp
            break

    gross_r = (sgn * (exit_px - entry_px)) / sl_dist
    exit_fee_rate = MAKER_FEE_RATE if outcome == "TP_HIT" else TAKER_FEE_RATE
    fee_r = ((entry_px * MAKER_FEE_RATE) + (exit_px * exit_fee_rate)) / sl_dist
    net_r = gross_r - fee_r
    y = 1 if (outcome == "TP_HIT" and net_r > 0.0) else 0
    return y, float(net_r)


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
    return list(ml_scorer.ML_V21_FEATURE_NAMES)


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
    strategies_filter: list[str] | set[str] | None = None,
) -> tuple[list[np.ndarray], list[int], list[int]]:
    n = len(df)
    if n < 120:
        return [], [], []
    bar_ms = _tf_to_bar_ms(tf)
    ts = df["ts"].to_numpy(dtype=np.int64) if "ts" in df.columns else np.arange(n, dtype=np.int64) * bar_ms
    fz_arr = align_funding_zscore_causal(ts, df_funding, window=90)
    X_base, atr = analog_search.compute_feature_matrix(df, df_4h=df_4h, tf=tf, funding_z=fz_arr)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    fv = str(feature_version or "v2.1").lower().strip()
    use_v2_or_newer = fv != "v1"
    use_v21 = fv not in ("v1", "v2")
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
            y, _ = _triple_barrier_label(i, side, float(c[i]), sl_dist, h, l, c, forward_bars=forward_bars, tp_r=tp_r)
            side_flag = 1.0 if side == "LONG" else -1.0
            reg_code = 1.0 if float(adx_col[i]) >= 20.0 else -1.0
            if use_v21:
                base_row = np.concatenate([
                    X_base[i],
                    np.array([side_flag, reg_code, s_id], dtype=np.float64),
                ])
                row_feat = np.concatenate([base_row, ml_scorer.trade_align_veteran_row(vet_mat[i], side_flag)])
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
            last_taken_i = i
    return xs, ys, t_out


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
    for p in sorted(glob.glob(os.path.join(klines_dir, f"*_{tf.lower()}*.csv")), key=os.path.getsize, reverse=True):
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
    strategies_filter: list[str] | set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Samples ONLY fresh strategy signal transitions (filtered via `strategies_filter` if set)
    gated by entry regime filters and per-(symbol, strategy_id) cooldown, aligns causal
    rolling `funding_z`, builds the zero-lookahead feature vector (v2.1=27 trade-aligned
    features without UTC clock, v2=29, or v1=13), and sorts strictly by timestamp ascending.
    """
    fv = str(feature_version or "v2.1").lower().strip()
    use_v2_or_newer = fv != "v1"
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
                btc_df_use = _find_largest_kline_csv(klines_dir, btc_u, tf)
        if btc_4h_use is None and df_map is None and tf.lower() != "4h":
            btc_4h_use = _find_largest_kline_csv(klines_dir, btc_u, "4h")

    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_ts: list[int] = []

    for sym, df in sources:
        df_4h = None
        if df_map is None and tf.lower() != "4h" and os.path.isdir(klines_dir):
            df_4h = _find_largest_kline_csv(klines_dir, sym, "4h")
        df_fund = None
        if funding_map is not None:
            df_fund = funding_map.get(sym.upper())
        else:
            df_fund = _load_funding_csv(funding_dir, sym)
        is_btc = (sym.upper() == btc_u)
        xs, ys, t_out = _collect_symbol_samples(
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
            strategies_filter=strategies_filter,
        )
        all_x.extend(xs)
        all_y.extend(ys)
        all_ts.extend(t_out)

    if not all_x:
        return np.zeros((0, len(f_names)), dtype=np.float64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), f_names

    order = np.argsort(np.array(all_ts, dtype=np.int64), kind="mergesort")
    X = np.vstack(all_x)[order]
    y = np.array(all_y, dtype=np.int64)[order]
    ts = np.array(all_ts, dtype=np.int64)[order]
    return X, y, ts, f_names


def split_oot_holdout(
    ts_train: np.ndarray,
    ts_holdout: np.ndarray,
    oot_split_ratio: float = 0.70,
    embargo_bars: int = 48,
    bar_ms: int = 900_000,
) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Computes a strict Out-of-Time + Out-of-Asset chronological split boundary over unique
    calendar timestamps across train and holdout datasets:
      - training mask: ts_train <= split_ts - embargo_bars * bar_span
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
    ho_mask = ho_ts >= split_ts
    return split_ts, tr_mask, ho_mask


def purged_walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    embargo_bars: int = 48,
    timestamps: np.ndarray | None = None,
    bar_ms: int = 900_000,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Chronological walk-forward train/test folds with strict purging.
    - When `timestamps` is provided: groups folds by unique sorted calendar timestamps and
      purges ANY training sample whose timestamp falls within `embargo_bars * bar_seconds`
      of the test fold's [test_min_ts, test_max_ts] window across ALL symbols.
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
            # Walk-forward strictly past + strict timestamp embargo gap across ALL assets
            train_mask = ts < (test_min_ts - embargo_span)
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


def _eval_prob_metrics(y_true: np.ndarray, probs: np.ndarray, n_samples: int | None = None) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    pr = np.asarray(probs, dtype=np.float64)
    n_ev = int(len(yt))
    auc = _compute_auc(yt, pr)
    brier = round(float(np.mean((pr - yt.astype(np.float64)) ** 2)), 4) if n_ev else 0.25
    baseline_wr = round(float(np.mean(yt)) * 100.0, 2) if n_ev else 0.0
    k_top = max(1, n_ev // 10) if n_ev else 0
    top_wr = round(float(np.mean(yt[np.argsort(pr)[-k_top:]])) * 100.0, 2) if n_ev else 0.0
    return {
        "roc_auc": auc,
        "brier_score": brier,
        "top_decile_win_rate": top_wr,
        "baseline_win_rate": baseline_wr,
        "n_samples": int(n_samples if n_samples is not None else n_ev),
    }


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
) -> dict[str, Any]:
    """
    Trains shallow regularized LightGBM (or NumPy logistic fallback when lightgbm is unavailable)
    across timestamp-purged walk-forward folds, fits Platt calibration strictly on OOF logits,
    optionally evaluates unseen holdout symbols, and writes a self-contained JSON artifact
    runnable with ZERO lightgbm runtime dependency on the VM.
    """
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if n < 20:
        raise ValueError(f"Insufficient training samples ({n} < 20)")

    ts_sorted: np.ndarray | None = None
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=np.int64)
        if len(ts_arr) != n:
            raise ValueError(f"timestamps length ({len(ts_arr)}) != n_samples ({n})")
        order = np.argsort(ts_arr, kind="mergesort")
        X = X[order]
        y = y[order]
        ts_sorted = ts_arr[order]

    try:
        import lightgbm as lgb  # type: ignore
        use_lgb = True
    except ImportError:
        lgb = None
        use_lgb = False

    if ts_sorted is not None:
        splits = purged_walk_forward_splits(n, n_splits=n_splits, embargo_bars=embargo_bars, timestamps=ts_sorted, bar_ms=bar_ms)
        if not splits:
            # Single chronological timestamp split honoring embargo_bars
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

    oof_logits = np.full(n, np.nan, dtype=np.float64)
    for tr_idx, te_idx in splits:
        if len(np.unique(y[tr_idx])) < 2:
            oof_logits[te_idx] = 0.0
            continue
        if use_lgb:
            ds_tr = lgb.Dataset(X[tr_idx], label=y[tr_idx], feature_name=list(feature_names))
            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "max_depth": 4,
                "num_leaves": 15,
                "min_child_samples": min(30, max(5, len(tr_idx) // 4)),
                "reg_alpha": 1.0,
                "reg_lambda": 1.0,
                "learning_rate": 0.05,
                "verbose": -1,
            }
            booster = lgb.train(params, ds_tr, num_boost_round=60)
            oof_logits[te_idx] = booster.predict(X[te_idx], raw_score=True)
        else:
            mean, std, w, b = _fit_numpy_logreg(X[tr_idx], y[tr_idx])
            Z_te = (X[te_idx] - mean) / (std + 1e-8)
            oof_logits[te_idx] = Z_te @ w + b

    valid_mask = ~np.isnan(oof_logits)
    oof_l = oof_logits[valid_mask]
    oof_y = y[valid_mask]
    cal_a, cal_b = _fit_platt_calibration(oof_l, oof_y)
    oof_probs = _sigmoid_arr(cal_a * oof_l + cal_b)

    oof_metrics = _eval_prob_metrics(oof_y, oof_probs, n_samples=int(n))
    oof_metrics["n_oof"] = int(len(oof_y))

    trained_ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    unseen_metrics: dict[str, Any] | None = None
    ho_syms_clean = [str(s).upper().strip() for s in (holdout_symbols or []) if str(s).strip()]

    if use_lgb:
        ds_full = lgb.Dataset(X, label=y, feature_name=list(feature_names))
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "max_depth": 4,
            "num_leaves": 15,
            "min_child_samples": min(30, max(5, n // 4)),
            "reg_alpha": 1.0,
            "reg_lambda": 1.0,
            "learning_rate": 0.05,
            "verbose": -1,
        }
        final_booster = lgb.train(params, ds_full, num_boost_round=60)
        if X_holdout is not None and y_holdout is not None and len(y_holdout) > 0:
            Xh = np.nan_to_num(np.asarray(X_holdout, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            yh = np.asarray(y_holdout, dtype=np.int64)
            ho_logits = final_booster.predict(Xh, raw_score=True)
            ho_probs = _sigmoid_arr(cal_a * ho_logits + cal_b)
            unseen_metrics = _eval_prob_metrics(yh, ho_probs, n_samples=int(len(yh)))
            unseen_metrics["holdout_symbols"] = ho_syms_clean
            if oot_split_ts is not None:
                unseen_metrics["oot_split_ts"] = int(oot_split_ts)
        artifact = {
            "model_name": str(model_name),
            "model_version": str(model_version),
            "model_type": "lightgbm_dump",
            "feature_names": list(feature_names),
            "calibration": {"a": cal_a, "b": cal_b},
            "model_dump": final_booster.dump_model(),
            "oof_metrics": oof_metrics,
            "unseen_coin_metrics": unseen_metrics,
            "trained_ts": trained_ts,
        }
    else:
        mean, std, w, b = _fit_numpy_logreg(X, y)
        if X_holdout is not None and y_holdout is not None and len(y_holdout) > 0:
            Xh = np.nan_to_num(np.asarray(X_holdout, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            yh = np.asarray(y_holdout, dtype=np.int64)
            Zh = (Xh - mean) / (std + 1e-8)
            ho_logits = Zh @ w + b
            ho_probs = _sigmoid_arr(cal_a * ho_logits + cal_b)
            unseen_metrics = _eval_prob_metrics(yh, ho_probs, n_samples=int(len(yh)))
            unseen_metrics["holdout_symbols"] = ho_syms_clean
            if oot_split_ts is not None:
                unseen_metrics["oot_split_ts"] = int(oot_split_ts)
        artifact = {
            "model_name": str(model_name),
            "model_version": str(model_version),
            "model_type": "numpy_logreg",
            "feature_names": list(feature_names),
            "calibration": {"a": cal_a, "b": cal_b},
            "mean": [round(float(v), 8) for v in mean],
            "std": [round(float(v), 8) for v in std],
            "weights": [round(float(v), 8) for v in w],
            "bias": round(float(b), 8),
            "oof_metrics": oof_metrics,
            "unseen_coin_metrics": unseen_metrics,
            "trained_ts": trained_ts,
        }

    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    state_io.atomic_write_json(out_path, artifact)
    return artifact


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mimir v2.1 — Off-VM Calibrated Multi-Asset Meta-Labeler Trainer")
    p.add_argument("--klines-dir", default=".cache/klines")
    p.add_argument("--funding-dir", default=".cache/funding")
    p.add_argument("--symbols", default=None, help="Comma-separated symbols (optional)")
    p.add_argument("--strategies", default=None, help="Comma-separated strategy filter (e.g., v6.1,early_ifvg)")
    p.add_argument("--holdout-symbols", default=None, help="Comma-separated unseen symbols excluded from training & CV")
    p.add_argument("--oot-split-ratio", type=float, default=0.70, help="Chronological train share when --holdout-symbols is set")
    p.add_argument("--tf", default="15m")
    p.add_argument("--embargo-bars", type=int, default=48)
    p.add_argument("--cooldown-bars", type=int, default=12, help="Per-(symbol, strategy) signal cooldown bars")
    p.add_argument("--min-adx", type=float, default=18.0, help="Minimum 4h ADX gate for labeled setups")
    p.add_argument("--min-atr-rank", type=float, default=15.0, help="Minimum ATR rank percentile gate for labeled setups")
    p.add_argument("--out", default=".cache/models/meta_lgbm.json")
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    strat_list = [s.strip().lower() for s in args.strategies.split(",") if s.strip()] if args.strategies else None
    ho_syms = [s.strip().upper() for s in args.holdout_symbols.split(",") if s.strip()] if args.holdout_symbols else []
    bar_ms = _tf_to_bar_ms(args.tf)
    X_tr, y_tr, ts_tr, f_names = build_triple_barrier_dataset(
        klines_dir=args.klines_dir,
        funding_dir=args.funding_dir,
        symbols=syms,
        tf=args.tf,
        exclude_symbols=ho_syms,
        feature_version="v2.1",
        cooldown_bars=args.cooldown_bars,
        min_adx_4h=args.min_adx,
        min_atr_rank=args.min_atr_rank,
        strategies_filter=strat_list,
    )
    if len(y_tr) == 0:
        raise SystemExit("No strategy setup samples found in cached klines.")
    X_ho, y_ho, split_ts = None, None, None
    if ho_syms:
        X_ho_raw, y_ho_raw, ts_ho_raw, _ = build_triple_barrier_dataset(
            klines_dir=args.klines_dir,
            funding_dir=args.funding_dir,
            symbols=ho_syms,
            tf=args.tf,
            feature_version="v2.1",
            cooldown_bars=args.cooldown_bars,
            min_adx_4h=args.min_adx,
            min_atr_rank=args.min_atr_rank,
            strategies_filter=strat_list,
        )
        split_ts, tr_mask, ho_mask = split_oot_holdout(
            ts_tr,
            ts_ho_raw,
            oot_split_ratio=args.oot_split_ratio,
            embargo_bars=args.embargo_bars,
            bar_ms=bar_ms,
        )
        X_tr, y_tr, ts_tr = X_tr[tr_mask], y_tr[tr_mask], ts_tr[tr_mask]
        X_ho, y_ho = X_ho_raw[ho_mask], y_ho_raw[ho_mask]
        if len(y_tr) < 20:
            raise SystemExit(f"Insufficient out-of-time training samples ({len(y_tr)} < 20) after OOT split & embargo.")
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
        bar_ms=bar_ms,
        oot_split_ts=split_ts,
        model_version=ml_scorer.MIMIR_V21_VERSION,
    )
    print(json.dumps({
        "model_name": art["model_name"],
        "model_version": art["model_version"],
        "model_type": art["model_type"],
        "n_features": len(art["feature_names"]),
        "strategies": strat_list or ["v6.1", "early_ifvg", "donchian_trend"],
        "train_ts_range": [int(ts_tr.min()), int(ts_tr.max())] if len(ts_tr) else None,
        "oof_metrics": art["oof_metrics"],
        "unseen_coin_metrics": art["unseen_coin_metrics"],
        "out": args.out,
    }, indent=2))

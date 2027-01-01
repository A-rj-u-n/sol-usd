"""
Phase 4D — Lightweight VM ML Meta-Labeler Inference (Pure Python / NumPy, < 10ms CPU).

Zero runtime dependency on lightgbm or scikit-learn:
  - Traverses LightGBM booster.dump_model() trees directly in pure Python.
  - Also supports numpy_logreg fallback artifacts seamlessly.
  - Enforces strict feature_names column alignment & NaN/Inf-safe handling.
  - Strictly fail-open: missing/corrupt model NEVER raises or stalls live execution.
"""

from __future__ import annotations

import csv
import html
import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MODEL_NAME = "Mimir"
DEFAULT_LEGACY_VERSION = "1.0"
MIMIR_V2_VERSION = "2.0"
MIMIR_V21_VERSION = "2.1"
MIMIR_V25_VERSION = "2.5"

MAKER_FEE_RATE = 0.0002  # 0.02% VIP 0 maker
TAKER_FEE_RATE = 0.0005  # 0.05% VIP 0 taker

_TF_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

STRATEGY_ID_MAP = {
    "v6.1": 0,
    "early_ifvg": 1,
    "donchian_trend": 2,
    "squeeze_ignition": 3,
}

REGIME_CODE_MAP = {
    "TREND": 1,
    "CHOP": -1,
}

# v1 (13 base zero-lookahead features — preserved for backward compatibility)
ML_FEATURE_NAMES = (
    "adx_4h",
    "atr_rank",
    "vol_ratio",
    "ema_dist_atr",
    "rsi_14",
    "body_to_range",
    "funding_z",
    "oi_delta",
    "side_flag",
    "regime_4h_code",
    "utc_hour_sin",
    "utc_hour_cos",
    "strategy_id",
)

# v2 (+16 orthogonal, strictly scale-invariant "Veteran Context" features)
ML_V2_EXTRA_FEATURE_NAMES = (
    # BTC Market Leader Context (aligned strictly by timestamp <= bar timestamp)
    "btc_ret_1h",
    "btc_ret_4h",
    "btc_trend_4h",
    "rel_strength_4h",
    # Range & Liquidity Location
    "dist_24h_high_atr",
    "dist_24h_low_atr",
    "dist_7d_high_atr",
    "dist_7d_low_atr",
    "upper_wick_ratio",
    "lower_wick_ratio",
    # Exhaustion & Vol Regime
    "ret_4bar_atr",
    "ret_16bar_atr",
    "ret_48bar_atr",
    "atr_14_to_100_ratio",
    # Execution Friction
    "fee_to_risk_pct",
    "sl_atr_mult",
)

ML_V2_FEATURE_NAMES = ML_FEATURE_NAMES + ML_V2_EXTRA_FEATURE_NAMES

# v2.1 (27 features: trade-aligned directional features, NO utc_hour_sin / utc_hour_cos)
ML_V21_BASE_FEATURE_NAMES = (
    "adx_4h",
    "atr_rank",
    "vol_ratio",
    "ema_dist_atr",
    "rsi_14",
    "body_to_range",
    "funding_z",
    "oi_delta",
    "side_flag",
    "regime_4h_code",
    "strategy_id",
)

ML_V21_EXTRA_FEATURE_NAMES = (
    # BTC Market Leader Context (trade-aligned with side_flag)
    "btc_aligned_ret_1h",
    "btc_aligned_ret_4h",
    "btc_aligned_trend_4h",
    "rel_strength_aligned_4h",
    # Range & Liquidity Location (target vs support wall relative to trade side)
    "dist_target_wall_24h_atr",
    "dist_support_wall_24h_atr",
    "dist_target_wall_7d_atr",
    "dist_support_wall_7d_atr",
    "adverse_wick_ratio",
    "favorable_wick_ratio",
    # Exhaustion & Vol Regime (momentum aligned to trade side)
    "aligned_ret_4bar_atr",
    "aligned_ret_16bar_atr",
    "aligned_ret_48bar_atr",
    "atr_14_to_100_ratio",
    # Execution Friction
    "fee_to_risk_pct",
    "sl_atr_mult",
)

ML_V21_FEATURE_NAMES = ML_V21_BASE_FEATURE_NAMES + ML_V21_EXTRA_FEATURE_NAMES

# v2.5 (+11 scale-invariant, strictly causal Binance USDS-M derivatives features = 38 total)
ML_V25_DERIVATIVES_FEATURE_NAMES = (
    "oi_pct_1h",
    "oi_pct_4h",
    "oi_pct_24h",
    "oi_z_24h",
    "oi_price_divergence",
    "ls_global_z",
    "ls_top_pos_z",
    "smart_vs_retail_ls",
    "taker_imbalance_1h",
    "funding_persistence_24h",
    "squeeze_coil_score",
)

ML_V25_FEATURE_NAMES = ML_V21_FEATURE_NAMES + ML_V25_DERIVATIVES_FEATURE_NAMES

_MODEL_CACHE: dict[str, dict[str, Any]] = {}


def _bars_per_window(tf: str) -> tuple[int, int, int, int]:
    """Returns (bars_1h, bars_4h, bars_24h, bars_7d) for a given timeframe."""
    bar_ms = _TF_MS.get(str(tf or "15m").lower().strip(), 900_000)
    b1h = max(1, int(round(3_600_000 / bar_ms)))
    b4h = max(1, int(round(14_400_000 / bar_ms)))
    b24h = max(1, int(round(86_400_000 / bar_ms)))
    b7d = max(1, int(round(7 * 86_400_000 / bar_ms)))
    return b1h, b4h, b24h, b7d


def _pct_return_lag(c: np.ndarray, lag: int) -> np.ndarray:
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    k = max(1, int(lag))
    if n <= k:
        return out
    prev = c[:-k]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[k:] = np.where(prev > 0.0, (c[k:] / prev) - 1.0, np.nan)
    return out


def _align_series_causal(
    alt_ts: np.ndarray,
    ref_ts: np.ndarray,
    ref_vals: np.ndarray,
    alt_bar_ms: int,
    ref_bar_ms: int,
) -> np.ndarray:
    """Aligns ref_vals onto alt_ts using strictly closed bars: ref_close_ts <= alt_close_ts."""
    out = np.full(len(alt_ts), np.nan, dtype=np.float64)
    if len(ref_ts) == 0 or len(ref_vals) == 0:
        return out
    ref_close = ref_ts + ref_bar_ms
    alt_close = alt_ts + alt_bar_ms
    idx = np.searchsorted(ref_close, alt_close, side="right") - 1
    valid = idx >= 0
    out[valid] = ref_vals[idx[valid]]
    return out


def compute_veteran_context_matrix(
    df: pd.DataFrame,
    df_btc: pd.DataFrame | None = None,
    df_btc_4h: pd.DataFrame | None = None,
    tf: str = "15m",
    atr: np.ndarray | None = None,
    sl_atr_mult: float | np.ndarray = 1.0,
    entry_mode: str = "maker",
    is_btc: bool = False,
) -> np.ndarray:
    """
    Computes the 16 orthogonal, strictly scale-invariant & zero-lookahead Mimir v2
    context features (shape [N, 16]). All columns are ratios, returns, or ATR multiples
    — never raw price or raw volume. Missing BTC context degrades safely to NaN.
    """
    n = len(df)
    if n == 0:
        return np.zeros((0, len(ML_V2_EXTRA_FEATURE_NAMES)), dtype=np.float64)

    tf_l = str(tf or "15m").lower().strip()
    alt_bar_ms = _TF_MS.get(tf_l, 900_000)
    b1h, b4h, b24h, b7d = _bars_per_window(tf_l)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    alt_ts = df["ts"].to_numpy(dtype=np.int64) if "ts" in df.columns else np.arange(n, dtype=np.int64) * alt_bar_ms

    if atr is None or len(atr) != n:
        prev_c = np.empty(n, dtype=np.float64)
        prev_c[0] = c[0]
        prev_c[1:] = c[:-1]
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        atr_arr = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)
    else:
        atr_arr = np.asarray(atr, dtype=np.float64)

    safe_atr = np.where((atr_arr > 0.0) & np.isfinite(atr_arr), atr_arr, np.nan)
    alt_ret_4h = _pct_return_lag(c, b4h)

    # --- 1) BTC Market Leader Context (strictly ts_close <= alt_ts_close) ---
    btc_src = df if (is_btc and df_btc is None) else df_btc
    btc_ret_1h = np.full(n, np.nan, dtype=np.float64)
    btc_ret_4h = np.full(n, np.nan, dtype=np.float64)
    btc_trend_4h = np.full(n, np.nan, dtype=np.float64)

    if btc_src is not None and not btc_src.empty and "close" in btc_src.columns:
        bc = btc_src["close"].to_numpy(dtype=np.float64)
        bts = btc_src["ts"].to_numpy(dtype=np.int64) if "ts" in btc_src.columns else np.arange(len(bc), dtype=np.int64) * alt_bar_ms
        # Detect BTC timeframe from bar spacing if possible, else assume tf_l
        btc_bar_ms = alt_bar_ms
        if len(bts) >= 2:
            diffs = np.diff(bts)
            pos_diffs = diffs[diffs > 0]
            if len(pos_diffs) > 0:
                btc_bar_ms = int(np.median(pos_diffs))
        bb1h = max(1, int(round(3_600_000 / btc_bar_ms)))
        bb4h = max(1, int(round(14_400_000 / btc_bar_ms)))
        raw_b1 = _pct_return_lag(bc, bb1h)
        raw_b4 = _pct_return_lag(bc, bb4h)
        btc_ret_1h = _align_series_causal(alt_ts, bts, raw_b1, alt_bar_ms, btc_bar_ms)
        btc_ret_4h = _align_series_causal(alt_ts, bts, raw_b4, alt_bar_ms, btc_bar_ms)
        if df_btc_4h is None or df_btc_4h.empty:
            b_ema21 = pd.Series(bc).ewm(span=max(2, 21 * bb4h if btc_bar_ms < 14_400_000 else 21), adjust=False).mean().to_numpy(dtype=np.float64)
            b_ema50 = pd.Series(bc).ewm(span=max(3, 50 * bb4h if btc_bar_ms < 14_400_000 else 50), adjust=False).mean().to_numpy(dtype=np.float64)
            b_tr = np.where(b_ema21 >= b_ema50, 1.0, -1.0)
            btc_trend_4h = _align_series_causal(alt_ts, bts, b_tr, alt_bar_ms, btc_bar_ms)

    if df_btc_4h is not None and not df_btc_4h.empty and "close" in df_btc_4h.columns:
        b4c = df_btc_4h["close"].to_numpy(dtype=np.float64)
        b4ts = df_btc_4h["ts"].to_numpy(dtype=np.int64) if "ts" in df_btc_4h.columns else np.arange(len(b4c), dtype=np.int64) * _TF_MS["4h"]
        b4_ema21 = pd.Series(b4c).ewm(span=21, adjust=False).mean().to_numpy(dtype=np.float64)
        b4_ema50 = pd.Series(b4c).ewm(span=50, adjust=False).mean().to_numpy(dtype=np.float64)
        b4_tr = np.where(b4_ema21 >= b4_ema50, 1.0, -1.0)
        btc_trend_4h = _align_series_causal(alt_ts, b4ts, b4_tr, alt_bar_ms, _TF_MS["4h"])
        if np.all(np.isnan(btc_ret_4h)) and len(b4c) > 1:
            btc_ret_4h = _align_series_causal(alt_ts, b4ts, _pct_return_lag(b4c, 1), alt_bar_ms, _TF_MS["4h"])

    with np.errstate(invalid="ignore"):
        rel_strength_4h = alt_ret_4h - btc_ret_4h

    # --- 2) Range & Liquidity Location ---
    roll_24h_hi = pd.Series(h).rolling(b24h, min_periods=1).max().to_numpy(dtype=np.float64)
    roll_24h_lo = pd.Series(l).rolling(b24h, min_periods=1).min().to_numpy(dtype=np.float64)
    roll_7d_hi = pd.Series(h).rolling(b7d, min_periods=1).max().to_numpy(dtype=np.float64)
    roll_7d_lo = pd.Series(l).rolling(b7d, min_periods=1).min().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist_24h_high_atr = (roll_24h_hi - c) / safe_atr
        dist_24h_low_atr = (c - roll_24h_lo) / safe_atr
        dist_7d_high_atr = (roll_7d_hi - c) / safe_atr
        dist_7d_low_atr = (c - roll_7d_lo) / safe_atr

    rng = h - l
    body_hi = np.maximum(o, c)
    body_lo = np.minimum(o, c)
    with np.errstate(divide="ignore", invalid="ignore"):
        upper_wick_ratio = np.where(rng > 0.0, (h - body_hi) / rng, 0.0)
        lower_wick_ratio = np.where(rng > 0.0, (body_lo - l) / rng, 0.0)

    # --- 3) Exhaustion & Vol Regime ---
    def _ret_k_atr(k: int) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        if n > k:
            with np.errstate(divide="ignore", invalid="ignore"):
                out[k:] = (c[k:] - c[:-k]) / safe_atr[k:]
        return out

    ret_4bar_atr = _ret_k_atr(4)
    ret_16bar_atr = _ret_k_atr(16)
    ret_48bar_atr = _ret_k_atr(48)

    atr_ma100 = pd.Series(atr_arr).rolling(100, min_periods=1).mean().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        atr_14_to_100_ratio = np.where(atr_ma100 > 0.0, atr_arr / atr_ma100, 1.0)

    # --- 4) Execution Friction (BingX VIP 0 round-trip fee / SL distance) ---
    em = str(entry_mode or "maker").lower().strip()
    rt_fee_rate = (MAKER_FEE_RATE + MAKER_FEE_RATE) if ("maker" in em) else (TAKER_FEE_RATE + MAKER_FEE_RATE)
    if np.ndim(sl_atr_mult) == 0:
        sl_mult_arr = np.full(n, max(0.05, float(sl_atr_mult)), dtype=np.float64)
    else:
        sl_mult_arr = np.maximum(0.05, np.asarray(sl_atr_mult, dtype=np.float64))
    sl_dist = sl_mult_arr * safe_atr
    with np.errstate(divide="ignore", invalid="ignore"):
        sl_pct = np.where(c > 0.0, sl_dist / c, np.nan)
        fee_to_risk_pct = np.where(sl_pct > 0.0, (rt_fee_rate / sl_pct) * 100.0, np.nan)

    mat = np.column_stack([
        btc_ret_1h,
        btc_ret_4h,
        btc_trend_4h,
        rel_strength_4h,
        dist_24h_high_atr,
        dist_24h_low_atr,
        dist_7d_high_atr,
        dist_7d_low_atr,
        upper_wick_ratio,
        lower_wick_ratio,
        ret_4bar_atr,
        ret_16bar_atr,
        ret_48bar_atr,
        atr_14_to_100_ratio,
        fee_to_risk_pct,
        sl_mult_arr,
    ])
    return mat


def compute_veteran_context_bar_features(
    df: pd.DataFrame,
    df_btc: pd.DataFrame | None = None,
    df_btc_4h: pd.DataFrame | None = None,
    tf: str = "15m",
    atr: np.ndarray | None = None,
    sl_atr_mult: float = 1.0,
    entry_mode: str = "maker",
    is_btc: bool = False,
    idx: int = -1,
) -> dict[str, float]:
    """Returns the 16 Mimir v2 veteran context features for bar `idx` (default latest closed)."""
    if df is None or df.empty:
        return {k: float("nan") for k in ML_V2_EXTRA_FEATURE_NAMES}
    mat = compute_veteran_context_matrix(
        df,
        df_btc=df_btc,
        df_btc_4h=df_btc_4h,
        tf=tf,
        atr=atr,
        sl_atr_mult=sl_atr_mult,
        entry_mode=entry_mode,
        is_btc=is_btc,
    )
    row = mat[idx]
    return {k: float(row[j]) for j, k in enumerate(ML_V2_EXTRA_FEATURE_NAMES)}


def trade_align_veteran_features(raw_vet: dict[str, Any], side_flag: float) -> dict[str, float]:
    """
    Converts raw directional v2 context features into trade-aligned v2.1 features
    relative to side_flag (+1.0 for LONG, -1.0 for SHORT).
    """
    s = 1.0 if float(side_flag) >= 0.0 else -1.0
    is_long = s > 0.0

    def _g(k: str) -> float:
        try:
            return float(raw_vet.get(k, float("nan")))
        except (TypeError, ValueError):
            return float("nan")

    def _mul(k: str) -> float:
        v = _g(k)
        return (v * s) if math.isfinite(v) else float("nan")

    return {
        "btc_aligned_ret_1h": _mul("btc_ret_1h"),
        "btc_aligned_ret_4h": _mul("btc_ret_4h"),
        "btc_aligned_trend_4h": _mul("btc_trend_4h"),
        "rel_strength_aligned_4h": _mul("rel_strength_4h"),
        "dist_target_wall_24h_atr": _g("dist_24h_high_atr" if is_long else "dist_24h_low_atr"),
        "dist_support_wall_24h_atr": _g("dist_24h_low_atr" if is_long else "dist_24h_high_atr"),
        "dist_target_wall_7d_atr": _g("dist_7d_high_atr" if is_long else "dist_7d_low_atr"),
        "dist_support_wall_7d_atr": _g("dist_7d_low_atr" if is_long else "dist_7d_high_atr"),
        "adverse_wick_ratio": _g("upper_wick_ratio" if is_long else "lower_wick_ratio"),
        "favorable_wick_ratio": _g("lower_wick_ratio" if is_long else "upper_wick_ratio"),
        "aligned_ret_4bar_atr": _mul("ret_4bar_atr"),
        "aligned_ret_16bar_atr": _mul("ret_16bar_atr"),
        "aligned_ret_48bar_atr": _mul("ret_48bar_atr"),
        "atr_14_to_100_ratio": _g("atr_14_to_100_ratio"),
        "fee_to_risk_pct": _g("fee_to_risk_pct"),
        "sl_atr_mult": _g("sl_atr_mult"),
    }


def trade_align_veteran_row(vet_row: np.ndarray, side_flag: float) -> np.ndarray:
    """Vector/row counterpart of trade_align_veteran_features using ML_V2_EXTRA_FEATURE_NAMES order."""
    s = 1.0 if float(side_flag) >= 0.0 else -1.0
    is_long = s > 0.0
    # Indices match compute_veteran_context_matrix column stack:
    # 0:btc_ret_1h, 1:btc_ret_4h, 2:btc_trend_4h, 3:rel_strength_4h,
    # 4:dist_24h_hi, 5:dist_24h_lo, 6:dist_7d_hi, 7:dist_7d_lo,
    # 8:upper_wick, 9:lower_wick, 10:ret_4, 11:ret_16, 12:ret_48,
    # 13:atr_14_100, 14:fee_to_risk_pct, 15:sl_atr_mult
    return np.array([
        vet_row[0] * s,
        vet_row[1] * s,
        vet_row[2] * s,
        vet_row[3] * s,
        vet_row[4] if is_long else vet_row[5],
        vet_row[5] if is_long else vet_row[4],
        vet_row[6] if is_long else vet_row[7],
        vet_row[7] if is_long else vet_row[6],
        vet_row[8] if is_long else vet_row[9],
        vet_row[9] if is_long else vet_row[8],
        vet_row[10] * s,
        vet_row[11] * s,
        vet_row[12] * s,
        vet_row[13],
        vet_row[14],
        vet_row[15],
    ], dtype=np.float64)


def _safe_log_pos(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = np.log(arr[valid])
    return out


def _rolling_zscore_arr(arr: np.ndarray, window: int, min_periods: int = 24) -> np.ndarray:
    s = pd.Series(arr, dtype="float64")
    win = max(2, int(window))
    mp = max(2, min(win, int(min_periods)))
    mean = s.rolling(win, min_periods=mp).mean().to_numpy(dtype=np.float64)
    std = s.rolling(win, min_periods=mp).std(ddof=0).to_numpy(dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    valid = np.isfinite(arr) & np.isfinite(mean) & np.isfinite(std) & (std > 1e-12)
    out[valid] = (arr[valid] - mean[valid]) / std[valid]
    return out


def align_funding_persistence_causal(
    eval_ts: np.ndarray,
    df_funding: pd.DataFrame | None,
    window_periods: int = 3,
) -> np.ndarray:
    """
    Strictly causal trailing 24h mean of funding rate (3 x 8h settlements by default)
    aligned with `funding_ts <= eval_ts`. Missing/early rows stay `np.nan`.
    """
    n = len(eval_ts)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or df_funding is None or df_funding.empty:
        return out
    ts_col = "ts" if "ts" in df_funding.columns else ("fundingTime" if "fundingTime" in df_funding.columns else None)
    fr_col = "funding_rate" if "funding_rate" in df_funding.columns else ("fundingRate" if "fundingRate" in df_funding.columns else None)
    if ts_col is None or fr_col is None:
        return out

    fdf = df_funding[[ts_col, fr_col]].copy()
    fdf[ts_col] = pd.to_numeric(fdf[ts_col], errors="coerce")
    fdf[fr_col] = pd.to_numeric(fdf[fr_col], errors="coerce")
    fdf = fdf.dropna().drop_duplicates(subset=[ts_col], keep="last").sort_values(ts_col).reset_index(drop=True)
    if fdf.empty:
        return out

    f_ts = fdf[ts_col].to_numpy(dtype=np.int64)
    f_roll = fdf[fr_col].rolling(max(1, int(window_periods)), min_periods=1).mean().to_numpy(dtype=np.float64)
    idx = np.searchsorted(f_ts, np.asarray(eval_ts, dtype=np.int64), side="right") - 1
    valid = idx >= 0
    out[valid] = f_roll[idx[valid]]
    return out


def _align_metrics_asof_causal(eval_ts: np.ndarray, df_metrics: pd.DataFrame | None) -> pd.DataFrame:
    """
    Aligns derivatives metrics strictly backward via `pd.merge_asof(direction="backward")`
    so NO metric row with `metric_ts > eval_ts` can ever leak into a bar.
    """
    cols = (
        "sum_open_interest",
        "count_long_short_ratio",
        "sum_toptrader_long_short_ratio",
        "sum_taker_long_short_vol_ratio",
    )
    n = len(eval_ts)
    empty = pd.DataFrame({c: np.full(n, np.nan, dtype=np.float64) for c in cols})
    if n == 0 or df_metrics is None or df_metrics.empty or "ts" not in df_metrics.columns:
        return empty

    right = df_metrics.copy()
    right["ts"] = pd.to_numeric(right["ts"], errors="coerce")
    right = right.dropna(subset=["ts"]).drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)
    if right.empty:
        return empty
    right["ts"] = right["ts"].astype(np.int64)
    for c in cols:
        if c in right.columns:
            right[c] = pd.to_numeric(right[c], errors="coerce").astype(np.float64)
        else:
            right[c] = np.nan

    left = pd.DataFrame({
        "_orig_pos": np.arange(n, dtype=np.int64),
        "eval_ts": np.asarray(eval_ts, dtype=np.int64),
    }).sort_values("eval_ts").reset_index(drop=True)

    merged = pd.merge_asof(
        left,
        right[["ts"] + list(cols)],
        left_on="eval_ts",
        right_on="ts",
        direction="backward",
    )
    merged = merged.sort_values("_orig_pos").reset_index(drop=True)
    return merged[list(cols)]


def compute_derivatives_feature_matrix(
    df: pd.DataFrame,
    df_metrics: pd.DataFrame | None = None,
    side_flags: np.ndarray | float = 1.0,
    atr: np.ndarray | None = None,
    atr_rank: np.ndarray | None = None,
    funding_z: np.ndarray | None = None,
    df_funding: pd.DataFrame | None = None,
    tf: str = "15m",
) -> np.ndarray:
    """
    Computes the 11 scale-invariant, strictly causal Mimir v2.5 derivatives features
    (shape [N, 11]) using `eval_ts = df["ts"] + bar_ms - 1` and backward `merge_asof`
    (`metric_ts <= eval_ts`). Missing/early rows stay `np.nan`.
    """
    n = len(df)
    n_cols = len(ML_V25_DERIVATIVES_FEATURE_NAMES)
    if n == 0:
        return np.zeros((0, n_cols), dtype=np.float64)

    tf_l = str(tf or "15m").lower().strip()
    bar_ms = _TF_MS.get(tf_l, 900_000)
    b1h, b4h, b24h, _ = _bars_per_window(tf_l)
    b7d = max(2, int(round(7 * 86_400_000 / bar_ms)))

    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    bar_ts = df["ts"].to_numpy(dtype=np.int64) if "ts" in df.columns else np.arange(n, dtype=np.int64) * bar_ms
    eval_ts = bar_ts + int(bar_ms) - 1

    if np.ndim(side_flags) == 0:
        sf_arr = np.full(n, 1.0 if float(side_flags) >= 0.0 else -1.0, dtype=np.float64)
    else:
        raw_sf = np.asarray(side_flags, dtype=np.float64)
        sf_arr = np.where(raw_sf >= 0.0, 1.0, -1.0)

    if atr is None or len(atr) != n:
        prev_c = np.empty(n, dtype=np.float64)
        prev_c[0] = c[0]
        prev_c[1:] = c[:-1]
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        atr_arr = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)
    else:
        atr_arr = np.asarray(atr, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        atr_pct = np.where((c > 0.0) & np.isfinite(atr_arr), atr_arr / c, np.nan)

    if atr_rank is None or len(atr_rank) != n:
        ar_s = pd.Series(atr_pct, dtype="float64")
        atr_rank_arr = ar_s.rolling(min(100, max(10, n)), min_periods=10).rank(pct=True).to_numpy(dtype=np.float64) * 100.0
    else:
        atr_rank_arr = np.asarray(atr_rank, dtype=np.float64)

    if funding_z is None or len(funding_z) != n:
        fz_arr = np.zeros(n, dtype=np.float64)
    else:
        fz_arr = np.nan_to_num(np.asarray(funding_z, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    aligned = _align_metrics_asof_causal(eval_ts, df_metrics)
    oi = aligned["sum_open_interest"].to_numpy(dtype=np.float64)
    ls_glob = aligned["count_long_short_ratio"].to_numpy(dtype=np.float64)
    ls_top = aligned["sum_toptrader_long_short_ratio"].to_numpy(dtype=np.float64)
    taker_ls = aligned["sum_taker_long_short_vol_ratio"].to_numpy(dtype=np.float64)

    oi_pct_1h = _pct_return_lag(oi, b1h)
    oi_pct_4h = _pct_return_lag(oi, b4h)
    oi_pct_24h = _pct_return_lag(oi, b24h)
    oi_z_24h = _rolling_zscore_arr(oi_pct_1h, window=b7d, min_periods=max(12, b24h // 4))

    ret_4h = _pct_return_lag(c, b4h)
    with np.errstate(divide="ignore", invalid="ignore"):
        oi_price_div = np.where(
            np.isfinite(oi_pct_4h) & np.isfinite(ret_4h) & np.isfinite(atr_pct),
            oi_pct_4h * np.tanh((ret_4h * sf_arr) / (2.0 * atr_pct + 1e-8)),
            np.nan,
        )

    log_ls_glob = _safe_log_pos(ls_glob)
    log_ls_top = _safe_log_pos(ls_top)
    ls_global_z = _rolling_zscore_arr(log_ls_glob, window=b7d, min_periods=max(12, b24h // 4))
    ls_top_pos_z = _rolling_zscore_arr(log_ls_top, window=b7d, min_periods=max(12, b24h // 4))

    with np.errstate(invalid="ignore"):
        smart_vs_retail = np.where(
            np.isfinite(log_ls_top) & np.isfinite(log_ls_glob),
            log_ls_top - log_ls_glob,
            np.nan,
        )

    log_taker = _safe_log_pos(taker_ls)
    taker_roll = pd.Series(log_taker, dtype="float64").rolling(b1h, min_periods=1).mean().to_numpy(dtype=np.float64)
    taker_imbalance_1h = np.where(np.isfinite(taker_roll), taker_roll * sf_arr, np.nan)

    funding_persistence_24h = align_funding_persistence_causal(eval_ts, df_funding, window_periods=3)

    ls_z_safe = np.nan_to_num(ls_global_z, nan=0.0, posinf=0.0, neginf=0.0)
    atr_rank_clipped = np.clip(np.nan_to_num(atr_rank_arr, nan=50.0, posinf=100.0, neginf=0.0), 0.0, 100.0)
    with np.errstate(invalid="ignore"):
        squeeze_coil = np.where(
            np.isfinite(oi_z_24h),
            np.maximum(0.0, oi_z_24h)
            * (1.0 - atr_rank_clipped / 100.0)
            * np.clip(-sf_arr * (0.5 * ls_z_safe + 0.5 * fz_arr), -3.0, 3.0),
            np.nan,
        )

    return np.column_stack([
        oi_pct_1h,
        oi_pct_4h,
        oi_pct_24h,
        oi_z_24h,
        oi_price_div,
        ls_global_z,
        ls_top_pos_z,
        smart_vs_retail,
        taker_imbalance_1h,
        funding_persistence_24h,
        squeeze_coil,
    ])


def compute_derivatives_bar_features(
    df: pd.DataFrame,
    df_metrics: pd.DataFrame | None,
    side_flag: float,
    atr: np.ndarray | None = None,
    atr_rank: np.ndarray | None = None,
    funding_z: np.ndarray | float | None = None,
    df_funding: pd.DataFrame | None = None,
    tf: str = "15m",
    idx: int = -1,
) -> dict[str, float]:
    """Returns the 11 Mimir v2.5 derivatives features for closed bar `idx` (default latest)."""
    if df is None or df.empty:
        return {k: float("nan") for k in ML_V25_DERIVATIVES_FEATURE_NAMES}
    n = len(df)
    fz_arr = None
    if funding_z is not None:
        if np.ndim(funding_z) == 0:
            fz_arr = np.full(n, float(funding_z), dtype=np.float64)
        else:
            fz_arr = np.asarray(funding_z, dtype=np.float64)
    mat = compute_derivatives_feature_matrix(
        df,
        df_metrics=df_metrics,
        side_flags=float(side_flag),
        atr=atr,
        atr_rank=atr_rank,
        funding_z=fz_arr,
        df_funding=df_funding,
        tf=tf,
    )
    row = mat[idx]
    return {k: float(row[j]) for j, k in enumerate(ML_V25_DERIVATIVES_FEATURE_NAMES)}


def get_ml_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("ml_brain") or {}
    mode = str(raw.get("mode", "SHADOW")).upper().strip()
    if mode not in ("SHADOW", "ACTIVE"):
        mode = "SHADOW"
    return {
        "enabled": bool(raw.get("enabled", True)),
        "mode": mode,
        "model_path": str(raw.get("model_path") or ".cache/models/meta_lgbm.json"),
        "veto_threshold": float(raw.get("veto_threshold", 0.45) if raw.get("veto_threshold") is not None else 0.45),
        "full_risk_threshold": float(raw.get("full_risk_threshold", 0.60) if raw.get("full_risk_threshold") is not None else 0.60),
        "min_train_samples": int(raw.get("min_train_samples", 100) or 100),
        "embargo_bars": int(raw.get("embargo_bars", 48) or 48),
        "artifacts_root": str(raw.get("artifacts_root") or ""),
        "regime_brief_path": str(raw.get("regime_brief_path") or ""),
    }


def strategy_to_id(name: str) -> float:
    key = str(name or "v6.1").strip().lower()
    return float(STRATEGY_ID_MAP.get(key, 3))


def regime_to_code(regime: str) -> float:
    key = str(regime or "").strip().upper()
    return float(REGIME_CODE_MAP.get(key, 0))


def utc_hour_cyclic(ts_ms_or_sec: float | int | None = None) -> tuple[float, float]:
    if ts_ms_or_sec is None:
        dt = datetime.now(timezone.utc)
    else:
        v = float(ts_ms_or_sec)
        sec = (v / 1000.0) if v > 1e11 else v
        dt = datetime.fromtimestamp(sec, tz=timezone.utc)
    frac_hour = dt.hour + dt.minute / 60.0
    ang = 2.0 * math.pi * (frac_hour / 24.0)
    return round(math.sin(ang), 6), round(math.cos(ang), 6)


def _sigmoid(x: float) -> float:
    xc = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def _load_artifact(model_path: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if not model_path:
        return None
    if model_path in cache:
        return cache[model_path]
    if not os.path.exists(model_path):
        return None
    try:
        with open(model_path, "r", encoding="utf-8") as f:
            art = json.load(f)
        if not isinstance(art, dict) or not art.get("feature_names"):
            return None
        cache[model_path] = art
        return art
    except Exception:
        return None


def _align_features(features_dict: dict[str, Any], feature_names: list[str], preserve_nan: bool = False) -> np.ndarray:
    """
    Strict feature_names alignment.
    - When `preserve_nan=True` (LightGBM native `NaN` routing), missing/non-finite
      values stay `np.nan` so `_eval_lgbm_tree` follows each split's `default_left`.
    - When `preserve_nan=False` (`numpy_logreg` fallback), non-finite values coerce to `0.0`.
    """
    fallback = np.nan if preserve_nan else 0.0
    vec = np.full(len(feature_names), fallback, dtype=np.float64)
    for i, name in enumerate(feature_names):
        raw = features_dict.get(name, fallback) if isinstance(features_dict, dict) else fallback
        if raw is None:
            vec[i] = fallback
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            v = fallback
        if not math.isfinite(v):
            v = fallback
        vec[i] = v
    return vec


def _eval_lgbm_tree(node: dict[str, Any], x: np.ndarray) -> float:
    cur = node
    while "leaf_value" not in cur:
        f_idx = int(cur.get("split_feature", 0))
        thr = float(cur.get("threshold", 0.0))
        val = float(x[f_idx]) if 0 <= f_idx < len(x) else float("nan")
        missing_type = str(cur.get("missing_type", "NaN"))
        dec = str(cur.get("decision_type", "<="))
        if math.isnan(val):
            if missing_type == "None":
                # LightGBM treats NaN as 0.0 when no missing values were seen on this split
                go_left = (0.0 <= thr) if dec == "<=" else (0.0 < thr)
            else:
                go_left = bool(cur.get("default_left", True))
        elif missing_type == "Zero" and val == 0.0:
            go_left = bool(cur.get("default_left", True))
        else:
            go_left = (val <= thr) if dec == "<=" else (val < thr)
        cur = cur.get("left_child") if go_left else cur.get("right_child")
        if not isinstance(cur, dict):
            return 0.0
    return float(cur.get("leaf_value", 0.0))


def _predict_raw_logit(art: dict[str, Any], x: np.ndarray) -> float:
    mtype = str(art.get("model_type") or "").lower()
    if mtype == "lightgbm_dump":
        dump = art.get("model_dump") or {}
        trees = dump.get("tree_info") or []
        return sum(_eval_lgbm_tree(t["tree_structure"], x) for t in trees if isinstance(t, dict) and isinstance(t.get("tree_structure"), dict))
    # Pure-NumPy standardized logistic regression artifact
    mean = np.asarray(art.get("mean") or np.zeros_like(x), dtype=np.float64)
    std = np.asarray(art.get("std") or np.ones_like(x), dtype=np.float64)
    weights = np.asarray(art.get("weights") or np.zeros_like(x), dtype=np.float64)
    bias = float(art.get("bias", 0.0) or 0.0)
    z = (x - mean) / (std + 1e-8)
    return float(np.dot(z, weights) + bias)


def clear_model_cache() -> None:
    """Clears cached parsed model artifacts (used after promotion or rollback)."""
    _MODEL_CACHE.clear()


def infer_artifact_prob(model_path: str, expected_feature_names: list[str] | tuple[str, ...] | None = None) -> float:
    """
    Pure-Python smoke inference wrapper matching `dummy_infer_fn(model_path, expected_feature_names)`.
    Uses a neutral 0.0 feature vector and raises on corrupt artifacts or non-finite output.
    """
    with open(model_path, "r", encoding="utf-8") as f:
        art = json.load(f)
    if not isinstance(art, dict) or not art.get("feature_names"):
        raise ValueError("Artifact missing feature_names")
    f_names = [str(x) for x in art["feature_names"]]
    if expected_feature_names is not None and f_names != [str(x) for x in expected_feature_names]:
        raise ValueError("Artifact feature_names do not match expected_feature_names")
    neutral = {name: 0.0 for name in f_names}
    is_lgbm = str(art.get("model_type") or "").lower() == "lightgbm_dump"
    x = _align_features(neutral, f_names, preserve_nan=is_lgbm)
    raw_logit = _predict_raw_logit(art, x)
    if not math.isfinite(raw_logit):
        raise ValueError(f"Non-finite raw logit: {raw_logit!r}")
    cal = art.get("calibration") or {}
    cal_a = float(cal.get("a", 1.0))
    cal_b = float(cal.get("b", 0.0))
    if not (math.isfinite(cal_a) and math.isfinite(cal_b)):
        raise ValueError("Non-finite calibration parameters")
    z = cal_a * raw_logit + cal_b
    if not math.isfinite(z):
        raise ValueError(f"Non-finite calibrated logit: {z!r}")
    prob = _sigmoid(z)
    if not (math.isfinite(prob) and 0.0 <= prob <= 1.0):
        raise ValueError(f"Invalid probability output: {prob!r}")
    return float(prob)


def _maybe_resolve_manifest_and_mode(mcfg: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    art_root = mcfg.get("artifacts_root") or ""
    if not art_root:
        return None, mcfg["mode"]
    try:
        import mimir_sync

        manifest = mimir_sync.load_active_manifest(art_root)
        eff_mode = mimir_sync.resolve_effective_mode(mcfg["mode"], manifest) if manifest is not None else mcfg["mode"]
        return manifest, eff_mode
    except Exception:
        return None, "SHADOW"


def _maybe_rollback_active_bundle(mcfg: dict[str, Any], cache: dict[str, dict[str, Any]]) -> None:
    art_root = mcfg.get("artifacts_root") or ""
    if not art_root:
        return
    try:
        import mimir_sync

        rb = mimir_sync.rollback_to_previous(art_root)
        if rb.get("rolled_back"):
            cache.clear()
            print(f"[MIMIR ROLLBACK] Restored previous bundle {rb.get('bundle_id')} after inference failure.")
    except Exception:
        pass


def score_setup(
    features_dict: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    model_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Scores a candidate trade setup using the cached model artifact + Platt calibration.
    Strictly fail-open: returns UNAVAILABLE (risk_mult=1.0) on missing/corrupt model or error.
    """
    mcfg = get_ml_cfg(cfg)
    manifest, eff_mode = _maybe_resolve_manifest_and_mode(mcfg)
    unavailable = {
        "ml_prob": None,
        "ml_tier": "UNAVAILABLE",
        "risk_mult": 1.0,
        "mode": eff_mode,
        "model_name": DEFAULT_MODEL_NAME,
        "model_version": DEFAULT_LEGACY_VERSION,
    }
    if not mcfg["enabled"]:
        return unavailable

    cache = model_cache if model_cache is not None else _MODEL_CACHE
    try:
        art = _load_artifact(mcfg["model_path"], cache)
        if art is None:
            return unavailable

        m_name = str(art.get("model_name") or DEFAULT_MODEL_NAME)
        m_ver = str(art.get("model_version") or DEFAULT_LEGACY_VERSION)
        f_names = list(art["feature_names"])
        is_lgbm = str(art.get("model_type") or "").lower() == "lightgbm_dump"
        x = _align_features(features_dict, f_names, preserve_nan=is_lgbm)
        raw_logit = _predict_raw_logit(art, x)
        cal = art.get("calibration") or {}
        cal_a = float(cal.get("a", 1.0))
        cal_b = float(cal.get("b", 0.0))
        if not (math.isfinite(raw_logit) and math.isfinite(cal_a) and math.isfinite(cal_b)):
            raise ValueError("Non-finite logit or calibration parameter")
        z = cal_a * raw_logit + cal_b
        if not math.isfinite(z):
            raise ValueError("Non-finite calibrated logit")
        prob = _sigmoid(z)
        if not (math.isfinite(prob) and 0.0 <= prob <= 1.0):
            raise ValueError(f"Invalid probability output: {prob!r}")

        if prob < mcfg["veto_threshold"]:
            tier = "VETO"
            active_mult = 0.0
        elif prob < mcfg["full_risk_threshold"]:
            tier = "HALF_RISK"
            active_mult = 0.5
        else:
            tier = "FULL_RISK"
            active_mult = 1.0

        risk_mult = 1.0 if eff_mode == "SHADOW" else active_mult
        return {
            "ml_prob": round(prob, 4),
            "ml_tier": tier,
            "risk_mult": risk_mult,
            "mode": eff_mode,
            "model_name": m_name,
            "model_version": m_ver,
        }
    except Exception:
        if manifest is not None:
            _maybe_rollback_active_bundle(mcfg, cache)
        return unavailable


def format_ml_badge(res: dict[str, Any] | None) -> str:
    if not isinstance(res, dict) or res.get("ml_prob") is None or res.get("ml_tier") == "UNAVAILABLE":
        return ""
    pct = int(round(float(res["ml_prob"]) * 100.0))
    m_name = str(res.get("model_name") or DEFAULT_MODEL_NAME)
    m_ver = str(res.get("model_version") or DEFAULT_LEGACY_VERSION)
    return f"🧠 {m_name} v{m_ver}: {pct}% ({res['ml_tier']} | {res.get('mode', 'SHADOW')})"


def get_model_status(cfg: dict[str, Any] | None = None, model_cache: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    mcfg = get_ml_cfg(cfg)
    cache = model_cache if model_cache is not None else _MODEL_CACHE
    art = _load_artifact(mcfg["model_path"], cache)
    if art is None:
        return {
            "loaded": False,
            "model_name": DEFAULT_MODEL_NAME,
            "model_version": DEFAULT_LEGACY_VERSION,
            "mode": mcfg["mode"],
            "model_path": mcfg["model_path"],
            "veto_threshold": mcfg["veto_threshold"],
            "full_risk_threshold": mcfg["full_risk_threshold"],
            "oof_metrics": {},
            "unseen_coin_metrics": None,
        }
    return {
        "loaded": True,
        "model_name": str(art.get("model_name") or DEFAULT_MODEL_NAME),
        "model_version": str(art.get("model_version") or DEFAULT_LEGACY_VERSION),
        "model_type": art.get("model_type"),
        "mode": mcfg["mode"],
        "model_path": mcfg["model_path"],
        "veto_threshold": mcfg["veto_threshold"],
        "full_risk_threshold": mcfg["full_risk_threshold"],
        "oof_metrics": art.get("oof_metrics") or {},
        "unseen_coin_metrics": art.get("unseen_coin_metrics"),
        "trained_ts": art.get("trained_ts"),
    }


def _parse_ts_sec(val: Any) -> float | None:
    if val in (None, ""):
        return None
    try:
        v = float(val)
        return (v / 1000.0) if v > 1e11 else v
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(str(val).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def summarize_ml_audit(
    trades_csv: str = "trades.csv",
    shadow_csv: str = "shadow_signals.csv",
    days: int = 30,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Groups resolved trades/ghosts by ML tier (FULL_RISK, HALF_RISK, VETO) with N, WR, Avg R."""
    now = float(now_ts if now_ts is not None else time.time())
    cutoff = now - max(1, int(days)) * 86_400.0
    tiers = ("FULL_RISK", "HALF_RISK", "VETO")
    acc = {t: {"n": 0, "wins": 0, "r_sum": 0.0} for t in tiers}

    for p in (trades_csv, shadow_csv):
        if not p or not os.path.exists(p):
            continue
        try:
            with open(p, "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    tier = str(r.get("ml_tier") or "").upper().strip()
                    if tier not in acc:
                        continue
                    st = str(r.get("status") or r.get("outcome") or "").upper().strip()
                    if st in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED", ""):
                        continue
                    ts_s = _parse_ts_sec(r.get("closed_ts") or r.get("exit_time_utc") or r.get("timestamp_utc"))
                    if ts_s is not None and ts_s < cutoff:
                        continue
                    raw_r = r.get("net_r") if r.get("net_r") not in (None, "") else r.get("r_multiple")
                    try:
                        rv = float(raw_r)
                    except (TypeError, ValueError):
                        continue
                    acc[tier]["n"] += 1
                    acc[tier]["r_sum"] += rv
                    if rv > 0.0:
                        acc[tier]["wins"] += 1
        except Exception:
            continue

    out_tiers = {}
    total = 0
    for t in tiers:
        n = acc[t]["n"]
        total += n
        out_tiers[t] = {
            "n": n,
            "wins": acc[t]["wins"],
            "win_rate": round((acc[t]["wins"] / n * 100.0), 1) if n > 0 else 0.0,
            "avg_r": round((acc[t]["r_sum"] / n), 2) if n > 0 else 0.0,
        }
    return {"days": int(days), "total": total, "tiers": out_tiers}


def format_ml_audit_html(summary: dict[str, Any]) -> str:
    days = int(summary.get("days", 30))
    total = int(summary.get("total", 0))
    lines = [f"\n\n🧠 <b>Mimir Meta-Labeler (Last {days}d)</b>"]
    if total == 0:
        lines.append("• <i>No ML-scored resolved trades or ghosts recorded yet.</i>")
        return "\n".join(lines)
    for t in ("FULL_RISK", "HALF_RISK", "VETO"):
        b = (summary.get("tiers") or {}).get(t) or {"n": 0, "win_rate": 0.0, "avg_r": 0.0}
        lines.append(
            f"• <code>{html.escape(t)}</code>: N=<b>{b['n']}</b> | "
            f"WR <b>{b['win_rate']:.1f}%</b> | Avg <b>{b['avg_r']:+.2f}R</b>"
        )
    return "\n".join(lines)

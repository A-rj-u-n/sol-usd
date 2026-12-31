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


def _collect_symbol_samples(
    df: pd.DataFrame,
    df_4h: pd.DataFrame | None,
    tf: str,
    forward_bars: int,
    sl_r: float,
    tp_r: float,
) -> tuple[list[np.ndarray], list[int], list[int]]:
    n = len(df)
    if n < 120:
        return [], [], []
    X_base, atr = analog_search.compute_feature_matrix(df, df_4h=df_4h, tf=tf)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ts = df["ts"].to_numpy(dtype=np.int64) if "ts" in df.columns else np.arange(n, dtype=np.int64) * 900_000

    # Derive causal regime_4h_code from adx_4h column (+1 TREND if >= 20, -1 CHOP if < 20)
    adx_col = X_base[:, 0]
    bias = np.where(c >= pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy(dtype=np.float64), 1, -1).astype(np.int64)

    sig_sets = [
        ("v6.1", _extract_v61_signals(df, atr, start_i=55)),
        ("early_ifvg", strategies.generate_early_ifvg_signals(df, {}, atr15=atr, start_i=55)),
        ("donchian_trend", strategy_registry.generate_donchian_trend_signals(df, params={"adx_min": 18.0, "min_atr_fee_ratio": 1.0}, htf_bias=bias)),
    ]

    xs: list[np.ndarray] = []
    ys: list[int] = []
    t_out: list[int] = []
    usable_end = n - max(1, int(forward_bars))

    for strat_name, sig_list in sig_sets:
        if not sig_list:
            continue
        s_id = ml_scorer.strategy_to_id(strat_name)
        for i in range(55, usable_end):
            s = sig_list[i]
            if not isinstance(s, dict):
                continue
            side = str(s.get("side") or "").upper()
            if side not in ("LONG", "SHORT"):
                continue
            a = float(atr[i])
            if a <= 0.0 or c[i] <= 0.0:
                continue
            sl_dist = float(sl_r) * a
            y, _ = _triple_barrier_label(i, side, float(c[i]), sl_dist, h, l, c, forward_bars=forward_bars, tp_r=tp_r)
            reg_code = 1.0 if float(adx_col[i]) >= 20.0 else -1.0
            h_sin, h_cos = ml_scorer.utc_hour_cyclic(int(ts[i]))
            row_feat = np.concatenate([
                X_base[i],
                np.array([1.0 if side == "LONG" else -1.0, reg_code, h_sin, h_cos, s_id], dtype=np.float64),
            ])
            xs.append(row_feat)
            ys.append(int(y))
            t_out.append(int(ts[i]))
    return xs, ys, t_out


def build_triple_barrier_dataset(
    klines_dir: str = ".cache/klines",
    symbols: list[str] | None = None,
    tf: str = "15m",
    forward_bars: int = 48,
    sl_r: float = 1.0,
    tp_r: float = 2.0,
    df_map: dict[str, pd.DataFrame] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Samples ONLY bars where an actual strategy signal fires (v6.1, early_ifvg, donchian_trend),
    builds the 13-feature vector (zero lookahead), and labels Triple-Barrier outcomes.
    """
    f_names = list(ml_scorer.ML_FEATURE_NAMES)
    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_ts: list[int] = []

    if df_map is not None:
        sources = list(df_map.items())
    else:
        sources = []
        if os.path.isdir(klines_dir):
            sym_list = [s.upper().strip() for s in symbols] if symbols else None
            seen_syms: set[str] = set()
            for p in sorted(glob.glob(os.path.join(klines_dir, f"*_{tf.lower()}*.csv")), key=os.path.getsize, reverse=True):
                base = os.path.basename(p)
                sym = base.split("_", 1)[0].upper()
                if sym in seen_syms:
                    continue
                if sym_list and sym not in sym_list:
                    continue
                seen_syms.add(sym)
                try:
                    sources.append((sym, pd.read_csv(p)))
                except Exception:
                    continue

    for sym, df in sources:
        df_4h = None
        if df_map is None and tf.lower() != "4h" and os.path.isdir(klines_dir):
            m4 = sorted(glob.glob(os.path.join(klines_dir, f"{sym}_4h*.csv")), key=os.path.getsize, reverse=True)
            if m4:
                try:
                    df_4h = pd.read_csv(m4[0])
                except Exception:
                    df_4h = None
        xs, ys, t_out = _collect_symbol_samples(df, df_4h, tf, forward_bars=forward_bars, sl_r=sl_r, tp_r=tp_r)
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


def purged_walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    embargo_bars: int = 48,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Chronological train/test folds where ALL training indices within `embargo_bars`
    of the test fold boundary are strictly purged (zero leakage).
    """
    n = int(n_samples)
    k = max(2, int(n_splits))
    emb = max(0, int(embargo_bars))
    if n < k * 2:
        return []
    fold_size = n // k
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    idx_all = np.arange(n, dtype=np.int64)
    for fi in range(1, k):
        test_start = fi * fold_size
        test_end = n if fi == k - 1 else (fi + 1) * fold_size
        test_idx = idx_all[test_start:test_end]
        # Purge all training indices strictly inside [test_start - emb, test_end + emb)
        train_mask = (idx_all < (test_start - emb)) | (idx_all >= (test_end + emb))
        # Walk-forward: keep strictly past training data only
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


def train_and_calibrate(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    embargo_bars: int = 48,
    out_path: str = ".cache/models/meta_lgbm.json",
    n_splits: int = 5,
) -> dict[str, Any]:
    """
    Trains shallow regularized LightGBM (or NumPy logistic fallback when lightgbm is unavailable)
    across purged walk-forward folds, fits Platt calibration strictly on OOF logits, and writes
    a self-contained JSON artifact runnable with ZERO lightgbm runtime dependency on the VM.
    """
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if n < 20:
        raise ValueError(f"Insufficient training samples ({n} < 20)")

    try:
        import lightgbm as lgb  # type: ignore
        use_lgb = True
    except ImportError:
        lgb = None
        use_lgb = False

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

    auc = _compute_auc(oof_y, oof_probs)
    brier = round(float(np.mean((oof_probs - oof_y.astype(np.float64)) ** 2)), 4) if len(oof_y) else 0.25
    baseline_wr = round(float(np.mean(oof_y)) * 100.0, 2) if len(oof_y) else 0.0
    k_top = max(1, len(oof_probs) // 10)
    top_idx = np.argsort(oof_probs)[-k_top:]
    top_wr = round(float(np.mean(oof_y[top_idx])) * 100.0, 2) if len(oof_y) else 0.0

    oof_metrics = {
        "roc_auc": auc,
        "brier_score": brier,
        "top_decile_win_rate": top_wr,
        "baseline_win_rate": baseline_wr,
        "n_samples": int(n),
        "n_oof": int(len(oof_y)),
    }

    trained_ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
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
        artifact = {
            "model_type": "lightgbm_dump",
            "feature_names": list(feature_names),
            "calibration": {"a": cal_a, "b": cal_b},
            "model_dump": final_booster.dump_model(),
            "oof_metrics": oof_metrics,
            "trained_ts": trained_ts,
        }
    else:
        mean, std, w, b = _fit_numpy_logreg(X, y)
        artifact = {
            "model_type": "numpy_logreg",
            "feature_names": list(feature_names),
            "calibration": {"a": cal_a, "b": cal_b},
            "mean": [round(float(v), 8) for v in mean],
            "std": [round(float(v), 8) for v in std],
            "weights": [round(float(v), 8) for v in w],
            "bias": round(float(b), 8),
            "oof_metrics": oof_metrics,
            "trained_ts": trained_ts,
        }

    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    state_io.atomic_write_json(out_path, artifact)
    return artifact


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Off-VM Calibrated LightGBM Meta-Labeler Trainer")
    p.add_argument("--klines-dir", default=".cache/klines")
    p.add_argument("--symbols", default=None, help="Comma-separated symbols (optional)")
    p.add_argument("--tf", default="15m")
    p.add_argument("--embargo-bars", type=int, default=48)
    p.add_argument("--out", default=".cache/models/meta_lgbm.json")
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    X, y, _, f_names = build_triple_barrier_dataset(klines_dir=args.klines_dir, symbols=syms, tf=args.tf)
    if len(y) == 0:
        raise SystemExit("No strategy setup samples found in cached klines.")
    art = train_and_calibrate(X, y, f_names, embargo_bars=args.embargo_bars, out_path=args.out)
    print(json.dumps({"model_type": art["model_type"], "oof_metrics": art["oof_metrics"], "out": args.out}, indent=2))

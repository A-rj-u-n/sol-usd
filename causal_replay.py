"""
Mimir Phase 2B — Pinned Causal Replay Stress-Test Engine (CLI + Importable).

Strictly causal (`<= t`), pessimistic multi-asset replay comparing:
  - Unfiltered Baseline (all candidate signals at 1.0x)
  - Mimir-Filtered / Sized (FULL_RISK=1.0, HALF_RISK=0.5, VETO=0.0)

Realistic BingX VIP 0 execution model:
  - Next-bar entry strictly at bar `t+1` OPEN (never bar `t` close).
  - Default taker fee: 5.0 bps per side (2.0 bps maker reserved for Phase 3).
  - Volatility-scaled slippage: min(50.0, 2.0 + 0.05 * bar_range_bps) per side.
  - Exact empirical funding settlements: `ts_open_ms < funding_ts <= ts_close_ms`
    read directly from `.cache/funding/{SYMBOL}_funding.csv` (works for 8h, 4h, 1h).
  - Conservative intrabar SL+TP collision resolves to `SL_INTRABAR_TIE`.
  - Chronological concurrency cap (`--max-concurrent`, default 3) + per-symbol lock.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd

import analog_search
import mimir_ood
import mimir_router
import ml_scorer
import ml_trainer
import state_io
import strategies
import strategy_registry

DEFAULT_TAKER_FEE_BPS = 5.0
DEFAULT_MAKER_FEE_BPS = 2.0
DEFAULT_BASE_SLIP_BPS = 2.0
MAX_SLIP_BPS_PER_SIDE = 50.0
RANGE_SLIP_COEFF = 0.05

PINNED_STRESS_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("chop_liquidity_drought_2026_04", "2026-04-01T00:00:00Z", "2026-04-30T23:59:59Z"),
    ("short_squeeze_2026_08", "2026-08-17T00:00:00Z", "2026-08-22T23:59:59Z"),
    ("ood_black_swan_2026_10", "2026-10-28T00:00:00Z", "2026-11-04T23:59:59Z"),
    ("long_crash_sticky_oi_2026_12", "2026-12-02T00:00:00Z", "2026-12-09T23:59:59Z"),
)

DEFAULT_VETO_THRESHOLD = 0.45
DEFAULT_FULL_RISK_THRESHOLD = 0.60


def _iso_to_ms(iso_str: str) -> int:
    dt = datetime.fromisoformat(str(iso_str).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _ms_to_iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_vol_scaled_slippage_bps(
    open_px: float,
    high_px: float,
    low_px: float,
    base_slip_bps: float = DEFAULT_BASE_SLIP_BPS,
    range_coeff: float = RANGE_SLIP_COEFF,
    cap_bps: float = MAX_SLIP_BPS_PER_SIDE,
) -> float:
    """Volatility-scaled per-side slippage in bps, capped at `cap_bps`."""
    safe_o = max(float(open_px), 1e-12)
    bar_range_bps = max(0.0, (float(high_px) - float(low_px)) / safe_o * 10_000.0)
    return float(min(float(cap_bps), max(0.0, float(base_slip_bps)) + float(range_coeff) * bar_range_bps))


def compute_empirical_funding_r(
    ts_open_ms: int,
    ts_close_ms: int,
    side_flag: int,
    entry_px: float,
    sl_dist: float,
    funding_ts: np.ndarray | None,
    funding_rates: np.ndarray | None,
) -> float:
    """
    Applies EVERY empirical funding settlement strictly in `ts_open_ms < funding_ts <= ts_close_ms`.
    Positive return value = funding COST in R-units (LONG pays positive funding, SHORT receives it).
    """
    if (
        funding_ts is None
        or funding_rates is None
        or len(funding_ts) == 0
        or len(funding_rates) == 0
        or sl_dist <= 0.0
        or entry_px <= 0.0
        or ts_close_ms <= ts_open_ms
    ):
        return 0.0
    lo = int(np.searchsorted(funding_ts, int(ts_open_ms), side="right"))
    hi = int(np.searchsorted(funding_ts, int(ts_close_ms), side="right"))
    if hi <= lo:
        return 0.0
    rates = funding_rates[lo:hi]
    valid = np.isfinite(rates)
    if not np.any(valid):
        return 0.0
    sgn = 1.0 if int(side_flag) >= 0 else -1.0
    funding_pct = float(sgn * np.sum(rates[valid]))
    risk_pct = float(sl_dist) / float(entry_px)
    return funding_pct / max(risk_pct, 1e-12)


def simulate_trade(
    sig_bar_idx: int,
    side: str,
    sl_dist: float,
    tp_r: float,
    ts_arr: np.ndarray,
    o_arr: np.ndarray,
    h_arr: np.ndarray,
    l_arr: np.ndarray,
    c_arr: np.ndarray,
    bar_ms: int = 900_000,
    forward_bars: int = 48,
    funding_ts: np.ndarray | None = None,
    funding_rates: np.ndarray | None = None,
    taker_fee_bps: float = DEFAULT_TAKER_FEE_BPS,
    base_slip_bps: float = DEFAULT_BASE_SLIP_BPS,
) -> dict[str, Any] | None:
    """
    Pessimistically simulates a single trade signaled at bar `sig_bar_idx` close:
      - Enters strictly at bar `sig_bar_idx + 1` OPEN (never bar `sig_bar_idx` close).
      - Applies adverse volatility-scaled slippage on entry and exit.
      - Checks SL & TP intrabar; resolves simultaneous hits as `SL_INTRABAR_TIE`.
      - Deducts BingX taker fee per side + exact empirical funding in `(ts_open_ms, ts_close_ms]`.
    """
    n = len(c_arr)
    entry_i = int(sig_bar_idx) + 1
    if entry_i >= n or sl_dist <= 0.0:
        return None

    is_long = str(side).upper() == "LONG"
    sgn = 1.0 if is_long else -1.0
    side_flag = 1 if is_long else -1

    entry_raw = float(o_arr[entry_i])
    if not (math.isfinite(entry_raw) and entry_raw > 0.0):
        return None
    ts_open_ms = int(ts_arr[entry_i])

    entry_slip_bps = compute_vol_scaled_slippage_bps(
        entry_raw, float(h_arr[entry_i]), float(l_arr[entry_i]), base_slip_bps=base_slip_bps
    )
    entry_fill = entry_raw * (1.0 + sgn * (entry_slip_bps / 10_000.0))

    sl_px = entry_raw - sgn * float(sl_dist)
    tp_px = entry_raw + sgn * (float(tp_r) * float(sl_dist))

    end_j = min(n - 1, entry_i + max(1, int(forward_bars)) - 1)
    exit_j = end_j
    exit_raw = float(c_arr[end_j])
    exit_reason = "TIME_STOP"
    mae_r = 0.0
    mfe_r = 0.0

    for j in range(entry_i, end_j + 1):
        hj = float(h_arr[j])
        lj = float(l_arr[j])
        if is_long:
            bar_fav = (hj - entry_raw) / sl_dist
            bar_adv = (entry_raw - lj) / sl_dist
            sl_hit = lj <= sl_px
            tp_hit = hj >= tp_px
        else:
            bar_fav = (entry_raw - lj) / sl_dist
            bar_adv = (hj - entry_raw) / sl_dist
            sl_hit = hj >= sl_px
            tp_hit = lj <= tp_px

        if bar_fav > mfe_r:
            mfe_r = bar_fav
        if bar_adv > mae_r:
            mae_r = bar_adv

        if sl_hit and tp_hit:
            exit_raw = sl_px
            exit_j = j
            exit_reason = "SL_INTRABAR_TIE"
            break
        if sl_hit:
            exit_raw = sl_px
            exit_j = j
            exit_reason = "SL_HIT"
            break
        if tp_hit:
            exit_raw = tp_px
            exit_j = j
            exit_reason = "TP_HIT"
            break

    ts_close_ms = int(ts_arr[exit_j]) + int(bar_ms)
    exit_slip_bps = compute_vol_scaled_slippage_bps(
        float(o_arr[exit_j]), float(h_arr[exit_j]), float(l_arr[exit_j]), base_slip_bps=base_slip_bps
    )
    exit_fill = exit_raw * (1.0 - sgn * (exit_slip_bps / 10_000.0))

    risk_pct = float(sl_dist) / entry_raw
    gross_r_raw = (sgn * (exit_raw - entry_raw)) / float(sl_dist)
    gross_r_slipped = (sgn * (exit_fill - entry_fill)) / float(sl_dist)

    # Cap stop-out MAE at executed SL fill + adverse slippage (ignore post-stop unexecuted candle wicks)
    if exit_reason in ("SL_HIT", "SL_INTRABAR_TIE"):
        realized_sl_mae_r = max(0.0, (sgn * (entry_fill - exit_fill)) / float(sl_dist))
        mae_r = min(mae_r, realized_sl_mae_r)

    fee_pct_rt = (2.0 * max(0.0, float(taker_fee_bps))) / 10_000.0
    fee_r = fee_pct_rt / max(risk_pct, 1e-12)
    slip_r = gross_r_raw - gross_r_slipped

    funding_r = compute_empirical_funding_r(
        ts_open_ms=ts_open_ms,
        ts_close_ms=ts_close_ms,
        side_flag=side_flag,
        entry_px=entry_raw,
        sl_dist=float(sl_dist),
        funding_ts=funding_ts,
        funding_rates=funding_rates,
    )
    net_r = gross_r_slipped - fee_r - funding_r

    return {
        "sig_ts_ms": int(ts_arr[sig_bar_idx]),
        "ts_open_ms": ts_open_ms,
        "ts_close_ms": ts_close_ms,
        "side_flag": side_flag,
        "entry_raw": round(entry_raw, 8),
        "entry_fill": round(entry_fill, 8),
        "exit_raw": round(exit_raw, 8),
        "exit_fill": round(exit_fill, 8),
        "exit_reason": exit_reason,
        "mfe_r": round(max(0.0, float(mfe_r)), 4),
        "mae_r": round(max(0.0, float(mae_r)), 4),
        "gross_r_raw": round(float(gross_r_raw), 4),
        "slip_r": round(float(slip_r), 4),
        "fee_r": round(float(fee_r), 4),
        "funding_r": round(float(funding_r), 4),
        "net_r": round(float(net_r), 4),
        "entry_slip_bps": round(float(entry_slip_bps), 2),
        "exit_slip_bps": round(float(exit_slip_bps), 2),
    }


def _score_model_artifact(art: dict[str, Any], features_dict: dict[str, Any]) -> float:
    f_names = list(art["feature_names"])
    is_lgbm = str(art.get("model_type") or "").lower() == "lightgbm_dump"
    x = ml_scorer._align_features(features_dict, f_names, preserve_nan=is_lgbm)
    raw_logit = ml_scorer._predict_raw_logit(art, x)
    cal = art.get("calibration") or {}
    cal_a = float(cal.get("a", 1.0))
    cal_b = float(cal.get("b", 0.0))
    z = cal_a * raw_logit + cal_b
    if not math.isfinite(z):
        raise ValueError(f"Non-finite replay logit: {z!r}")
    return float(ml_scorer._sigmoid(z))


def _tier_and_mult(
    prob: float,
    veto_thr: float = DEFAULT_VETO_THRESHOLD,
    full_thr: float = DEFAULT_FULL_RISK_THRESHOLD,
    art: dict[str, Any] | None = None,
    risk_pct: float = 0.01,
) -> tuple[str, float, float | None]:
    policy = (art or {}).get("decision_policy") if isinstance(art, dict) else None
    if isinstance(policy, dict) and str(policy.get("mode") or "").lower() == "expected_r":
        bcfg = (art or {}).get("barrier_config") or {}
        ccfg = (art or {}).get("cost_model") or {}
        sl_r = float(bcfg.get("sl_r", 1.0) or 1.0)
        tp_r = float(bcfg.get("tp_r", 2.0) or 2.0)
        rr_ratio = tp_r / max(sl_r, 1e-6)
        rt_fee_bps = float(bcfg.get("roundtrip_fee_bps", 2.0 * float(ccfg.get("taker_fee_bps_per_side", 5.0))))
        est_slip_bps = float(bcfg.get("est_slippage_bps", ccfg.get("slippage_bps_round_trip", 4.0)))
        ev_r = ml_scorer.compute_expected_net_r(
            prob=prob,
            rr_ratio=rr_ratio,
            risk_pct=risk_pct,
            roundtrip_fee_bps=rt_fee_bps,
            est_slippage_bps=est_slip_bps,
        )
        half_min = float(policy.get("half_risk_min_ev", 0.0))
        full_min = float(policy.get("full_risk_min_ev", 0.15))
        if ev_r <= half_min:
            return "VETO", 0.0, ev_r
        if ev_r < full_min:
            return "HALF_RISK", 0.5, ev_r
        return "FULL_RISK", 1.0, ev_r

    if prob < veto_thr:
        return "VETO", 0.0, None
    if prob < full_thr:
        return "HALF_RISK", 0.5, None
    return "FULL_RISK", 1.0, None


def run_portfolio_simulation(
    candidates: list[dict[str, Any]],
    max_concurrent: int = 3,
    use_mimir: bool = False,
) -> list[dict[str, Any]]:
    """
    Chronological event simulation enforcing:
      - global max concurrent open positions (`max_concurrent`)
      - strict per-symbol single-position lock
    When `use_mimir=True`, applies `size_mult` (`1.0`/`0.5`/`0.0`) and skips `VETO` (`0.0`).
    """
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda tr: (int(tr["ts_open_ms"]), str(tr["symbol"]), str(tr["strategy_id"])))
    active: list[tuple[int, str]] = []  # (ts_close_ms, symbol)
    taken: list[dict[str, Any]] = []
    cap = max(1, int(max_concurrent))

    for tr in ordered:
        t_open = int(tr["ts_open_ms"])
        # Release positions closed at or before new entry
        active = [(t_c, s) for (t_c, s) in active if t_c > t_open]
        mult = float(tr.get("size_mult", 1.0)) if use_mimir else 1.0
        if use_mimir and mult <= 0.0:
            continue
        sym = str(tr["symbol"])
        if any(s == sym for (_, s) in active):
            continue
        if len(active) >= cap:
            continue
        active.append((int(tr["ts_close_ms"]), sym))
        rec = dict(tr)
        rec["applied_mult"] = mult
        rec["scaled_net_r"] = float(tr["net_r"]) * mult
        rec["scaled_fee_r"] = float(tr["fee_r"]) * mult
        rec["scaled_funding_r"] = float(tr["funding_r"]) * mult
        taken.append(rec)
    return taken


def compute_scorecard(
    trades: list[dict[str, Any]],
    total_candidates: int | None = None,
    vetoed_count: int = 0,
) -> dict[str, Any]:
    n = len(trades)
    veto_rate = (float(vetoed_count) / float(total_candidates) * 100.0) if (total_candidates and total_candidates > 0) else 0.0
    if n == 0:
        return {
            "n_trades": 0,
            "veto_rate_pct": round(veto_rate, 2),
            "win_rate": 0.0,
            "net_r_total": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "calmar_proxy": 0.0,
            "p95_mae_r": 0.0,
            "total_fee_r": 0.0,
            "total_funding_r": 0.0,
            "long_net_r": 0.0,
            "short_net_r": 0.0,
        }

    net_rs = np.array([float(t.get("scaled_net_r", t["net_r"])) for t in trades], dtype=np.float64)
    fee_rs = np.array([float(t.get("scaled_fee_r", t["fee_r"])) for t in trades], dtype=np.float64)
    fund_rs = np.array([float(t.get("scaled_funding_r", t["funding_r"])) for t in trades], dtype=np.float64)
    maes = np.array([float(t["mae_r"]) * float(t.get("applied_mult", 1.0)) for t in trades], dtype=np.float64)
    sides = np.array([int(t["side_flag"]) for t in trades], dtype=np.int64)

    wins = net_rs[net_rs > 0.0]
    losses = net_rs[net_rs < 0.0]
    gross_win = float(np.sum(wins))
    gross_loss = float(abs(np.sum(losses)))
    pf = (gross_win / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_win > 0.0 else 0.0)

    eq = np.cumsum(net_rs)
    peaks = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = peaks - eq
    max_dd = float(np.max(dd)) if len(dd) else 0.0
    net_total = float(np.sum(net_rs))
    calmar = net_total / max(0.5, max_dd)

    return {
        "n_trades": int(n),
        "veto_rate_pct": round(veto_rate, 2),
        "win_rate": round(float(np.mean(net_rs > 0.0)) * 100.0, 2),
        "net_r_total": round(net_total, 4),
        "expectancy_r": round(float(np.mean(net_rs)), 4),
        "profit_factor": round(float(pf), 4),
        "max_drawdown_r": round(max_dd, 4),
        "calmar_proxy": round(float(calmar), 4),
        "p95_mae_r": round(float(np.percentile(maes, 95)), 4),
        "total_fee_r": round(float(np.sum(fee_rs)), 4),
        "total_funding_r": round(float(np.sum(fund_rs)), 4),
        "long_net_r": round(float(np.sum(net_rs[sides > 0])), 4),
        "short_net_r": round(float(np.sum(net_rs[sides < 0])), 4),
    }


def compute_ghost_regret_audit(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tier in ("FULL_RISK", "HALF_RISK", "ABSTAIN", "VETO"):
        grp = [float(t["net_r"]) for t in candidates if t.get("decision") == tier]
        out[tier] = {
            "count": len(grp),
            "avg_net_r": round(float(np.mean(grp)), 4) if grp else 0.0,
            "total_net_r": round(float(np.sum(grp)), 4) if grp else 0.0,
        }
    f_n, h_n, v_n = out["FULL_RISK"]["count"], out["HALF_RISK"]["count"], out["VETO"]["count"]
    out["veto_below_full_risk"] = bool(
        v_n > 0 and f_n > 0 and out["VETO"]["avg_net_r"] < out["FULL_RISK"]["avg_net_r"]
    )
    out["monotonic_ok"] = bool(
        v_n > 0
        and h_n > 0
        and f_n > 0
        and out["VETO"]["avg_net_r"] < out["HALF_RISK"]["avg_net_r"] < out["FULL_RISK"]["avg_net_r"]
    )
    return out


def discover_extreme_windows(
    df_btc_15m: pd.DataFrame | None,
    df_btc_funding: pd.DataFrame | None = None,
    window_days: int = 7,
) -> list[dict[str, Any]]:
    """Auto-discovers top 7d rolling extreme windows from BTC-USDT klines & funding."""
    if df_btc_15m is None or df_btc_15m.empty or "ts" not in df_btc_15m.columns:
        return []
    df = df_btc_15m.sort_values("ts").reset_index(drop=True)
    ts = df["ts"].to_numpy(dtype=np.int64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    win_bars = max(96, int(window_days) * 96)
    if len(df) < win_bars:
        return []

    prev_c = np.empty(len(c), dtype=np.float64)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.where(prev_c > 0.0, (c / prev_c) - 1.0, 0.0)
        atr_pct = np.where(c > 0.0, (h - l) / c, 0.0)

    # Step by 1 day (96 bars) for fast, stable window selection
    step = 96
    best_vol = (-1.0, 0, win_bars - 1)
    best_chop = (1e9, 0, win_bars - 1)
    for start in range(0, len(df) - win_bars + 1, step):
        end = start + win_bars - 1
        rv = float(np.std(rets[start : end + 1]))
        ret_span = float((c[end] / max(c[start], 1e-12)) - 1.0)
        crash_score = rv * (1.0 + max(0.0, -ret_span) * 5.0)
        if crash_score > best_vol[0]:
            best_vol = (crash_score, start, end)
        med_atr = float(np.median(atr_pct[start : end + 1]))
        if med_atr < best_chop[0]:
            best_chop = (med_atr, start, end)

    windows: list[dict[str, Any]] = [
        {
            "name": "auto_max_vol_crash",
            "start_ms": int(ts[best_vol[1]]),
            "end_ms": int(ts[best_vol[2]]),
            "start_utc": _ms_to_iso(int(ts[best_vol[1]])),
            "end_utc": _ms_to_iso(int(ts[best_vol[2]])),
        },
        {
            "name": "auto_lowest_atr_chop",
            "start_ms": int(ts[best_chop[1]]),
            "end_ms": int(ts[best_chop[2]]),
            "start_utc": _ms_to_iso(int(ts[best_chop[1]])),
            "end_utc": _ms_to_iso(int(ts[best_chop[2]])),
        },
    ]

    f_ts, f_rates = ml_trainer._extract_funding_arrays(df_btc_funding)
    if f_ts is not None and f_rates is not None and len(f_ts) >= 2:
        win_ms = int(window_days) * 86_400_000
        best_fund = (-1.0, int(f_ts[0]), int(f_ts[0]) + win_ms)
        t_min, t_max = int(ts[0]), int(ts[-1])
        cur = t_min
        while cur + win_ms <= t_max:
            lo = int(np.searchsorted(f_ts, cur, side="left"))
            hi = int(np.searchsorted(f_ts, cur + win_ms, side="right"))
            if hi > lo:
                score = float(np.sum(np.abs(f_rates[lo:hi])))
                if score > best_fund[0]:
                    best_fund = (score, cur, cur + win_ms)
            cur += 86_400_000
        windows.append({
            "name": "auto_extreme_funding_squeeze",
            "start_ms": int(best_fund[1]),
            "end_ms": int(best_fund[2]),
            "start_utc": _ms_to_iso(int(best_fund[1])),
            "end_utc": _ms_to_iso(int(best_fund[2])),
        })
    return windows


def evaluate_replay_gate(
    oot_baseline: dict[str, Any],
    oot_filtered: dict[str, Any],
    oot_ghost_audit: dict[str, Any],
    pinned_slice_results: dict[str, dict[str, Any]],
    min_oot_trades: int = 30,
    max_veto_rate_pct: float = 90.0,
    min_full_risk_count: int = 10,
) -> dict[str, Any]:
    """
    Hard Phase 2B replay gate checks (including `sufficient_oot_activity` anti-loophole).
    Returns `{"replay_gate_passed": bool, "checks": {...}, "recommended_mode_ceiling": "ACTIVE" | "SHADOW"}`.
    """
    evaluated_pinned = [
        v for v in pinned_slice_results.values() if isinstance(v, dict) and v.get("status") == "evaluated"
    ]
    survived = sum(
        1
        for v in evaluated_pinned
        if (
            float((v.get("filtered") or {}).get("net_r_total", -1e9)) >= float((v.get("baseline") or {}).get("net_r_total", 0.0))
            and float((v.get("filtered") or {}).get("max_drawdown_r", 1e9)) <= float((v.get("baseline") or {}).get("max_drawdown_r", 0.0))
        )
    )
    req_survival = min(3, len(evaluated_pinned)) if evaluated_pinned else 3

    full_cnt = int((oot_ghost_audit.get("FULL_RISK") or {}).get("count", 0))
    filt_n = int(oot_filtered.get("n_trades", 0))
    veto_pct = float(oot_filtered.get("veto_rate_pct", 100.0))
    sufficient_activity = bool(
        filt_n >= int(min_oot_trades)
        and veto_pct <= float(max_veto_rate_pct)
        and full_cnt >= int(min_full_risk_count)
    )

    checks = {
        "sufficient_oot_activity": sufficient_activity,
        "filtered_net_r_gt_baseline_and_positive": (
            float(oot_filtered.get("net_r_total", 0.0)) > float(oot_baseline.get("net_r_total", 0.0))
            and float(oot_filtered.get("net_r_total", 0.0)) > 0.0
        ),
        "drawdown_and_mae_contained": (
            float(oot_filtered.get("max_drawdown_r", 1e9)) <= float(oot_baseline.get("max_drawdown_r", 0.0))
            and float(oot_filtered.get("p95_mae_r", 1e9)) <= float(oot_baseline.get("p95_mae_r", 0.0))
        ),
        "veto_below_full_risk": bool(oot_ghost_audit.get("veto_below_full_risk", False)),
        "stress_survival_3_of_4": bool(len(evaluated_pinned) >= 3 and survived >= req_survival),
    }
    passed = all(checks.values())
    return {
        "replay_gate_passed": passed,
        "pinned_survived": int(survived),
        "pinned_evaluated": int(len(evaluated_pinned)),
        "checks": checks,
        "recommended_mode_ceiling": "ACTIVE" if passed else "SHADOW",
    }


def _collect_cohort_candidates(
    cohort_name: str,
    model_art: dict[str, Any],
    allowed_strats: list[str],
    symbols: list[str] | None,
    klines_dir: str,
    funding_dir: str,
    derivatives_dir: str,
    tf: str = "15m",
    sl_r: float = 1.0,
    tp_r: float = 2.0,
    forward_bars: int = 48,
    cooldown_bars: int = 12,
    min_adx_4h: float = 18.0,
    min_atr_rank: float = 15.0,
    taker_fee_bps: float = DEFAULT_TAKER_FEE_BPS,
    base_slip_bps: float = DEFAULT_BASE_SLIP_BPS,
    veto_thr: float = DEFAULT_VETO_THRESHOLD,
    full_thr: float = DEFAULT_FULL_RISK_THRESHOLD,
    btc_symbol: str = "BTC-USDT",
) -> list[dict[str, Any]]:
    bcfg = model_art.get("barrier_config") or {}
    eff_tf = str(bcfg.get("tf") or tf).lower().strip()
    eff_sl_r = float(bcfg.get("sl_r", sl_r) or sl_r)
    eff_tp_r = float(bcfg.get("tp_r", tp_r) or tp_r)
    eff_fwd = int(bcfg.get("forward_bars", forward_bars) or forward_bars)
    eff_min_afr = float(bcfg.get("min_atr_fee_ratio", 0.0) or 0.0)

    bar_ms = ml_trainer._tf_to_bar_ms(eff_tf)
    sources = ml_trainer._load_klines_sources(klines_dir, symbols, eff_tf, df_map=None)
    btc_u = str(btc_symbol or "BTC-USDT").upper().strip()
    df_btc = ml_trainer._load_or_resample_klines(klines_dir, btc_u, eff_tf)
    df_btc_4h = ml_trainer._find_largest_kline_csv(klines_dir, btc_u, "4h") if eff_tf != "4h" else None

    needs_breadth = (
        str(model_art.get("model_version") or "") == ml_scorer.MIMIR_V26_VERSION
        or any(fn in ml_scorer.ML_V26_BREADTH_FEATURE_NAMES for fn in (model_art.get("feature_names") or []))
    )
    basket_klines: dict[str, pd.DataFrame] | None = None
    basket_funding: dict[str, pd.DataFrame] | None = None
    basket_4h: dict[str, pd.DataFrame] | None = None
    if needs_breadth:
        b_sources = ml_trainer._load_klines_sources(klines_dir, None, eff_tf, df_map=None, exclude_symbols=None)
        basket_klines = {s: d for s, d in b_sources}
        basket_funding = {}
        basket_4h = {}
        for sk in basket_klines:
            fdf = ml_trainer._load_funding_csv(funding_dir, sk)
            if fdf is not None and not fdf.empty:
                basket_funding[sk] = fdf
            if eff_tf != "4h":
                d4 = ml_trainer._find_largest_kline_csv(klines_dir, sk, "4h")
                if d4 is not None and not d4.empty:
                    basket_4h[sk] = d4

    all_cands: list[dict[str, Any]] = []
    allowed_set = {s.lower().strip() for s in allowed_strats}

    for sym, df in sources:
        if len(df) < 120:
            continue
        df_4h = ml_trainer._find_largest_kline_csv(klines_dir, sym, "4h") if eff_tf != "4h" else None
        df_fund = ml_trainer._load_funding_csv(funding_dir, sym)
        df_metrics = ml_trainer._load_derivatives_csv(derivatives_dir, sym)
        is_btc = sym.upper() == btc_u

        ts = df["ts"].to_numpy(dtype=np.int64)
        o = df["open"].to_numpy(dtype=np.float64)
        h = df["high"].to_numpy(dtype=np.float64)
        l = df["low"].to_numpy(dtype=np.float64)
        c = df["close"].to_numpy(dtype=np.float64)

        fz_arr = ml_trainer.align_funding_zscore_causal(ts, df_fund, window=90)
        f_ts_arr, f_rate_arr = ml_trainer._extract_funding_arrays(df_fund)
        X_base, atr = analog_search.compute_feature_matrix(df, df_4h=df_4h, tf=eff_tf, funding_z=fz_arr)
        adx_col = X_base[:, 0]
        atr_rank_col = X_base[:, 1]

        vet_by_entry = {
            em: ml_scorer.compute_veteran_context_matrix(
                df,
                df_btc=(df if is_btc else df_btc),
                df_btc_4h=(df_4h if is_btc else df_btc_4h),
                tf=eff_tf,
                atr=atr,
                sl_atr_mult=eff_sl_r,
                entry_mode=em,
                is_btc=is_btc,
            )
            for em in ("maker", "taker")
        }
        drv_by_side = {
            sf_i: ml_scorer.compute_derivatives_feature_matrix(
                df,
                df_metrics=df_metrics,
                side_flags=float(sf_i),
                atr=atr,
                atr_rank=atr_rank_col,
                funding_z=fz_arr,
                df_funding=df_fund,
                tf=eff_tf,
            )
            for sf_i in (1, -1)
        }
        breadth_by_side: dict[int, np.ndarray] = {}
        if needs_breadth:
            eval_ts_arr = ts + int(bar_ms) - 1
            for sf_i in (1, -1):
                breadth_by_side[sf_i] = ml_scorer.compute_basket_breadth_matrix(
                    eval_ts=eval_ts_arr,
                    symbol=sym,
                    kline_map=basket_klines,
                    funding_map=basket_funding,
                    df_4h_map=basket_4h,
                    btc_symbol=btc_u,
                    tf=eff_tf,
                    side_flags=float(sf_i),
                )

        bias = np.where(c >= pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy(dtype=np.float64), 1, -1).astype(np.int64)
        specs = [
            ("v6.1", lambda: ml_trainer._extract_v61_signals(df, atr, start_i=55), "taker"),
            ("early_ifvg", lambda: strategies.generate_early_ifvg_signals(df, {}, atr15=atr, start_i=55), "maker"),
            ("donchian_trend", lambda: strategy_registry.generate_donchian_trend_signals(df, params={"adx_min": 18.0, "min_atr_fee_ratio": 1.0}, htf_bias=bias), "taker"),
        ]
        base_fnames = list(ml_scorer.ML_V26_FEATURE_NAMES if needs_breadth else ml_scorer.ML_V25_FEATURE_NAMES)

        for strat_name, builder, em in specs:
            if strat_name.lower() not in allowed_set:
                continue
            sig_list = builder()
            if not sig_list:
                continue
            s_id = ml_scorer.strategy_to_id(strat_name)
            vet_mat = vet_by_entry[em]
            last_taken_i = -10**9
            prev_side: str | None = None
            usable_end = len(df) - max(2, eff_fwd)

            for i in range(55, usable_end):
                s = sig_list[i]
                if not isinstance(s, dict):
                    prev_side = None
                    continue
                side = str(s.get("side") or "").upper()
                if side not in ("LONG", "SHORT"):
                    prev_side = None
                    continue
                if prev_side == side:
                    continue
                prev_side = side
                if float(adx_col[i]) < min_adx_4h or float(atr_rank_col[i]) < min_atr_rank:
                    continue
                if cooldown_bars > 0 and (i - last_taken_i) < cooldown_bars:
                    continue
                a = float(atr[i])
                if a <= 0.0 or c[i] <= 0.0:
                    continue
                sl_dist = eff_sl_r * a
                if eff_min_afr > 0.0:
                    rt_cost_pct = (2.0 * max(0.0, float(taker_fee_bps)) + 2.0 * max(0.0, float(base_slip_bps))) / 10_000.0
                    if rt_cost_pct > 0.0 and ((sl_dist / float(c[i])) / rt_cost_pct) < eff_min_afr:
                        continue
                tr = simulate_trade(
                    sig_bar_idx=i,
                    side=side,
                    sl_dist=sl_dist,
                    tp_r=eff_tp_r / max(eff_sl_r, 1e-6),
                    ts_arr=ts,
                    o_arr=o,
                    h_arr=h,
                    l_arr=l,
                    c_arr=c,
                    bar_ms=bar_ms,
                    forward_bars=eff_fwd,
                    funding_ts=f_ts_arr,
                    funding_rates=f_rate_arr,
                    taker_fee_bps=taker_fee_bps,
                    base_slip_bps=base_slip_bps,
                )
                if tr is None:
                    continue
                side_flag = 1.0 if side == "LONG" else -1.0
                reg_code = 1.0 if float(adx_col[i]) >= 20.0 else -1.0
                parts = [
                    X_base[i],
                    np.array([side_flag, reg_code, s_id], dtype=np.float64),
                    ml_scorer.trade_align_veteran_row(vet_mat[i], side_flag),
                    drv_by_side[int(side_flag)][i],
                ]
                if needs_breadth:
                    parts.append(breadth_by_side[int(side_flag)][i])
                row_vec = np.concatenate(parts)
                f_dict = {fn: float(row_vec[j]) for j, fn in enumerate(base_fnames)}
                prob = _score_model_artifact(model_art, f_dict)
                ood_res = mimir_ood.evaluate_ood(f_dict, list(model_art["feature_names"]), model_art.get("ood_profile"))
                risk_pct = sl_dist / float(tr["entry_raw"])
                dec, s_mult, ev_r = _tier_and_mult(
                    prob, veto_thr=veto_thr, full_thr=full_thr, art=model_art, risk_pct=risk_pct
                )
                tr["symbol"] = sym
                tr["cohort"] = cohort_name
                tr["specialist_id"] = cohort_name
                tr["strategy_id"] = strat_name
                tr["mimir_prob"] = round(prob, 4)
                tr["expected_net_r"] = round(ev_r, 4) if ev_r is not None else None
                tr["ood_status"] = ood_res["ood_status"]
                tr["ood_score"] = ood_res["ood_score"]
                tr["ood_caution"] = ood_res["ood_caution"]
                tr["ood_abstain"] = ood_res["ood_abstain"]
                tr["atr_14_to_100_ratio"] = f_dict.get("atr_14_to_100_ratio")
                tr["basket_funding_dispersion"] = f_dict.get("basket_funding_dispersion")
                tr["decision"] = dec
                tr["size_mult"] = s_mult
                all_cands.append(tr)
                last_taken_i = i
    return all_cands


def _summarize_window(
    candidates: list[dict[str, Any]],
    start_ms: int,
    end_ms: int,
    max_concurrent: int,
    router_mode: str = "legacy_fifo",
    max_same_side: int = 2,
    half_risk_min_ev: float = mimir_router.DEFAULT_HALF_RISK_MIN_EV,
    full_risk_min_ev: float = mimir_router.DEFAULT_FULL_RISK_MIN_EV,
    full_risk_only: bool = False,
    enable_ood: bool = False,
    enable_edge_decay: bool = False,
    enable_macro_breaker: bool = False,
) -> dict[str, Any]:
    win_cands = [t for t in candidates if start_ms <= int(t["ts_open_ms"]) <= end_ms]
    base_tr = run_portfolio_simulation(win_cands, max_concurrent=max_concurrent, use_mimir=False)
    transitions: list[dict[str, Any]] = []
    if str(router_mode).lower() == "ev_priority":
        filt_tr, eval_cands, transitions = mimir_router.route_candidates(
            win_cands,
            max_concurrent=max_concurrent,
            max_same_side=max_same_side,
            half_risk_min_ev=half_risk_min_ev,
            full_risk_min_ev=full_risk_min_ev,
            full_risk_only=full_risk_only,
            enable_ood=enable_ood,
            enable_edge_decay=enable_edge_decay,
            enable_macro_breaker=enable_macro_breaker,
        )
    else:
        filt_tr = run_portfolio_simulation(win_cands, max_concurrent=max_concurrent, use_mimir=True)
        eval_cands = win_cands

    vetoed_n = sum(1 for t in eval_cands if t.get("decision") in ("VETO", "ABSTAIN"))
    ood_abstain_n = sum(1 for t in eval_cands if t.get("ood_abstain") and t.get("decision") == "ABSTAIN")
    macro_abstain_n = sum(1 for t in eval_cands if t.get("macro_shock_phase") == "SHOCK_ACTIVE" and t.get("decision") == "ABSTAIN")
    return {
        "status": "evaluated",
        "start_utc": _ms_to_iso(start_ms),
        "end_utc": _ms_to_iso(end_ms),
        "n_candidates": len(eval_cands),
        "ood_abstain_count": int(ood_abstain_n),
        "macro_abstain_count": int(macro_abstain_n),
        "edge_decay_transitions": transitions,
        "baseline": compute_scorecard(base_tr, total_candidates=len(eval_cands), vetoed_count=0),
        "filtered": compute_scorecard(filt_tr, total_candidates=len(eval_cands), vetoed_count=vetoed_n),
        "ghost_regret": compute_ghost_regret_audit(eval_cands),
    }


def _load_model_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict) or not obj.get("feature_names"):
        raise ValueError(f"Invalid model artifact: {path}")
    return obj


def run_causal_replay(
    cohort_models: dict[str, tuple[str, list[str]]],
    klines_dir: str = ".cache/klines",
    funding_dir: str = ".cache/funding",
    derivatives_dir: str = ".cache/derivatives",
    symbols: list[str] | None = None,
    tf: str = "15m",
    max_concurrent: int = 3,
    taker_fee_bps: float = DEFAULT_TAKER_FEE_BPS,
    base_slip_bps: float = DEFAULT_BASE_SLIP_BPS,
    veto_threshold: float = DEFAULT_VETO_THRESHOLD,
    full_risk_threshold: float = DEFAULT_FULL_RISK_THRESHOLD,
    bundle_id: str = "mimir_v25_replay",
    reports_dir: str = ".cache/reports",
    oot_start_ms: int | None = None,
    router_mode: str = "legacy_fifo",
    max_same_side: int = 2,
    half_risk_min_ev: float = mimir_router.DEFAULT_HALF_RISK_MIN_EV,
    full_risk_min_ev: float = mimir_router.DEFAULT_FULL_RISK_MIN_EV,
    full_risk_only: bool = False,
    enable_ood: bool = False,
    enable_edge_decay: bool = False,
    enable_macro_breaker: bool = False,
) -> dict[str, Any]:
    """Runs full causal replay across cohorts, unseen OOT, pinned 2026 slices, and auto extremes."""
    cohort_cands: dict[str, list[dict[str, Any]]] = {}
    holdout_union: set[str] = set()
    oot_ts_candidates: list[int] = []

    for cohort_name, (m_path, strats) in cohort_models.items():
        art = _load_model_json(m_path)
        ucm = art.get("unseen_coin_metrics") or {}
        if isinstance(ucm.get("holdout_symbols"), list):
            holdout_union.update(str(s).upper().strip() for s in ucm["holdout_symbols"] if str(s).strip())
        if ucm.get("oot_split_ts"):
            oot_ts_candidates.append(int(ucm["oot_split_ts"]))
        cohort_cands[cohort_name] = _collect_cohort_candidates(
            cohort_name=cohort_name,
            model_art=art,
            allowed_strats=strats,
            symbols=symbols,
            klines_dir=klines_dir,
            funding_dir=funding_dir,
            derivatives_dir=derivatives_dir,
            tf=tf,
            taker_fee_bps=taker_fee_bps,
            base_slip_bps=base_slip_bps,
            veto_thr=veto_threshold,
            full_thr=full_risk_threshold,
        )

    combined = [t for lst in cohort_cands.values() for t in lst]
    if not combined:
        raise ValueError("No candidate trades found for causal replay.")

    data_min_ms = min(int(t["ts_open_ms"]) for t in combined)
    data_max_ms = max(int(t["ts_close_ms"]) for t in combined)

    if oot_start_ms is not None:
        eff_oot_ms = int(oot_start_ms)
    elif oot_ts_candidates:
        eff_oot_ms = max(oot_ts_candidates)
    else:
        eff_oot_ms = int(data_min_ms + 0.70 * (data_max_ms - data_min_ms))

    oot_cands = [
        t for t in combined
        if int(t["ts_open_ms"]) >= eff_oot_ms and (not holdout_union or str(t["symbol"]).upper() in holdout_union)
    ]
    if not oot_cands:
        oot_cands = [t for t in combined if int(t["ts_open_ms"]) >= eff_oot_ms]

    win_kw = {
        "router_mode": router_mode,
        "max_same_side": max_same_side,
        "half_risk_min_ev": half_risk_min_ev,
        "full_risk_min_ev": full_risk_min_ev,
        "full_risk_only": full_risk_only,
        "enable_ood": enable_ood,
        "enable_edge_decay": enable_edge_decay,
        "enable_macro_breaker": enable_macro_breaker,
    }

    # Per-cohort + combined full & unseen OOT scorecards
    per_cohort_summary: dict[str, Any] = {}
    for c_name, c_list in cohort_cands.items():
        c_oot = [t for t in c_list if int(t["ts_open_ms"]) >= eff_oot_ms and (not holdout_union or str(t["symbol"]).upper() in holdout_union)]
        per_cohort_summary[c_name] = {
            "full": _summarize_window(c_list, data_min_ms, data_max_ms, max_concurrent=max_concurrent, **win_kw),
            "unseen_oot": _summarize_window(c_oot, eff_oot_ms, data_max_ms, max_concurrent=max_concurrent, **win_kw),
        }

    comb_full = _summarize_window(combined, data_min_ms, data_max_ms, max_concurrent=max_concurrent, **win_kw)
    comb_oot = _summarize_window(oot_cands, eff_oot_ms, data_max_ms, max_concurrent=max_concurrent, **win_kw)

    # Pinned 2026 stress slices
    pinned_results: dict[str, dict[str, Any]] = {}
    for name, s_iso, e_iso in PINNED_STRESS_WINDOWS:
        s_ms = _iso_to_ms(s_iso)
        e_ms = _iso_to_ms(e_iso)
        if e_ms < data_min_ms or s_ms > data_max_ms:
            pinned_results[name] = {
                "status": "skipped_out_of_range",
                "start_utc": s_iso,
                "end_utc": e_iso,
            }
        else:
            pinned_results[name] = _summarize_window(combined, s_ms, e_ms, max_concurrent=max_concurrent, **win_kw)

    # Auto-discovered 7-day rolling extreme windows
    df_btc_15m = ml_trainer._find_largest_kline_csv(klines_dir, "BTC-USDT", tf)
    df_btc_fund = ml_trainer._load_funding_csv(funding_dir, "BTC-USDT")
    auto_results: dict[str, dict[str, Any]] = {}
    for w in discover_extreme_windows(df_btc_15m, df_btc_fund, window_days=7):
        auto_results[w["name"]] = _summarize_window(combined, int(w["start_ms"]), int(w["end_ms"]), max_concurrent=max_concurrent, **win_kw)

    min_oot_trades = 30 if len(cohort_models) > 1 else 15
    gate = evaluate_replay_gate(
        oot_baseline=comb_oot["baseline"],
        oot_filtered=comb_oot["filtered"],
        oot_ghost_audit=comb_oot["ghost_regret"],
        pinned_slice_results=pinned_results,
        min_oot_trades=min_oot_trades,
    )
    gate["router_mode"] = str(router_mode)
    gate["active_specialists"] = sorted(cohort_models.keys())

    report = {
        "bundle_id": str(bundle_id),
        "router_mode": str(router_mode),
        "active_specialists": sorted(cohort_models.keys()),
        "generated_ts_utc": _ms_to_iso(int(datetime.now(timezone.utc).timestamp() * 1000)),
        "data_range_utc": [_ms_to_iso(data_min_ms), _ms_to_iso(data_max_ms)],
        "oot_start_utc": _ms_to_iso(eff_oot_ms),
        "holdout_symbols": sorted(holdout_union),
        "cost_model": {
            "taker_fee_bps_per_side": float(taker_fee_bps),
            "maker_fee_bps_reserved": DEFAULT_MAKER_FEE_BPS,
            "base_slip_bps_per_side": float(base_slip_bps),
            "range_slip_coeff": RANGE_SLIP_COEFF,
            "max_slip_bps_per_side": MAX_SLIP_BPS_PER_SIDE,
            "max_concurrent": int(max_concurrent),
        },
        "cohorts": per_cohort_summary,
        "combined_full": comb_full,
        "combined_unseen_oot": comb_oot,
        "pinned_stress_slices": pinned_results,
        "auto_extreme_windows": auto_results,
        "replay_gate": gate,
        "replay_gate_passed": gate["replay_gate_passed"],
        "recommended_mode_ceiling": gate["recommended_mode_ceiling"],
    }

    os.makedirs(reports_dir, exist_ok=True)
    out_path = os.path.join(reports_dir, f"causal_replay_{bundle_id}.json")
    state_io.atomic_write_json(out_path, report)
    report["report_path"] = out_path
    return report


def _fmt_row(label: str, base: dict[str, Any], filt: dict[str, Any]) -> str:
    return (
        f"{label:<32} | "
        f"Base N={base['n_trades']:>4} Net={base['net_r_total']:>+7.2f}R DD={base['max_drawdown_r']:>5.2f}R | "
        f"Filt N={filt['n_trades']:>4} Veto={filt['veto_rate_pct']:>5.1f}% Net={filt['net_r_total']:>+7.2f}R "
        f"DD={filt['max_drawdown_r']:>5.2f}R MAE95={filt['p95_mae_r']:>4.2f}R"
    )


def print_replay_summary(report: dict[str, Any]) -> None:
    print(f"\n=== Mimir Phase 2B Causal Replay [{report['bundle_id']}] ===")
    print(f"Range: {report['data_range_utc'][0]} -> {report['data_range_utc'][1]} | OOT >= {report['oot_start_utc']} | Holdout: {report['holdout_symbols']}")
    print(_fmt_row("COMBINED FULL", report["combined_full"]["baseline"], report["combined_full"]["filtered"]))
    print(_fmt_row("COMBINED UNSEEN OOT", report["combined_unseen_oot"]["baseline"], report["combined_unseen_oot"]["filtered"]))
    for c_name, blk in report["cohorts"].items():
        print(_fmt_row(f"COHORT {c_name} (OOT)", blk["unseen_oot"]["baseline"], blk["unseen_oot"]["filtered"]))
    print("\n--- Pinned 2026 Stress Slices ---")
    for name, s in report["pinned_stress_slices"].items():
        if s.get("status") != "evaluated":
            print(f"{name:<32} | SKIPPED ({s.get('status')})")
        else:
            print(_fmt_row(name, s["baseline"], s["filtered"]))
    print("\n--- Auto-Discovered 7d Extremes ---")
    for name, s in report["auto_extreme_windows"].items():
        print(_fmt_row(name, s["baseline"], s["filtered"]))
    gr = report["combined_unseen_oot"]["ghost_regret"]
    print(
        f"\nGhost Regret (OOT): FULL={gr['FULL_RISK']['avg_net_r']:+.3f}R (n={gr['FULL_RISK']['count']}) | "
        f"HALF={gr['HALF_RISK']['avg_net_r']:+.3f}R (n={gr['HALF_RISK']['count']}) | "
        f"ABSTAIN={gr['ABSTAIN']['avg_net_r']:+.3f}R (n={gr['ABSTAIN']['count']}) | "
        f"VETO={gr['VETO']['avg_net_r']:+.3f}R (n={gr['VETO']['count']}) | monotonic={gr['monotonic_ok']}"
    )
    print(
        f"Router: {report.get('router_mode', 'legacy_fifo')} | Active specialists: {report.get('active_specialists', [])} | "
        f"OOD abstains={report['combined_unseen_oot'].get('ood_abstain_count', 0)} | "
        f"Macro abstains={report['combined_unseen_oot'].get('macro_abstain_count', 0)} | "
        f"Health transitions={len(report['combined_unseen_oot'].get('edge_decay_transitions', []))}"
    )
    gate = report["replay_gate"]
    print(f"REPLAY GATE: passed={gate['replay_gate_passed']} | ceiling={gate['recommended_mode_ceiling']} | checks={gate['checks']}")
    print(f"Saved report: {report.get('report_path')}")


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mimir Phase 2B / Phase 3 — Pinned Causal Replay & EV-Priority MoE Engine")
    p.add_argument("--donchian-model", default=None, help="Optional 15m donchian_trend specialist model JSON")
    p.add_argument("--pullback-model", default=None, help="Optional 15m v6.1,early_ifvg specialist model JSON")
    p.add_argument("--donchian-1h-model", default=None, help="Optional 1h donchian_trend specialist model JSON")
    p.add_argument("--klines-dir", default=".cache/klines")
    p.add_argument("--funding-dir", default=".cache/funding")
    p.add_argument("--derivatives-dir", default=".cache/derivatives")
    p.add_argument("--symbols", default=None, help="Optional comma-separated symbols")
    p.add_argument("--tf", default="15m")
    p.add_argument("--max-concurrent", type=int, default=3)
    p.add_argument("--max-same-side", type=int, default=2)
    p.add_argument("--router-mode", default="legacy_fifo", choices=("legacy_fifo", "ev_priority"))
    p.add_argument("--half-risk-min-ev", type=float, default=mimir_router.DEFAULT_HALF_RISK_MIN_EV)
    p.add_argument("--full-risk-min-ev", type=float, default=mimir_router.DEFAULT_FULL_RISK_MIN_EV)
    p.add_argument("--full-risk-only", action="store_true", help="Set half_risk_min_ev = full_risk_min_ev")
    p.add_argument("--enable-ood", action="store_true")
    p.add_argument("--enable-edge-decay", action="store_true")
    p.add_argument("--enable-macro-breaker", action="store_true")
    p.add_argument("--taker-fee-bps", type=float, default=DEFAULT_TAKER_FEE_BPS)
    p.add_argument("--base-slip-bps", type=float, default=DEFAULT_BASE_SLIP_BPS)
    p.add_argument("--veto-threshold", type=float, default=DEFAULT_VETO_THRESHOLD)
    p.add_argument("--full-risk-threshold", type=float, default=DEFAULT_FULL_RISK_THRESHOLD)
    p.add_argument("--bundle-id", default="mimir_v30_phase3")
    p.add_argument("--reports-dir", default=".cache/reports")
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    models: dict[str, tuple[str, list[str]]] = {}
    if args.donchian_model:
        if not os.path.isfile(args.donchian_model):
            raise SystemExit(f"Model not found: {args.donchian_model}")
        models["donchian_15m"] = (args.donchian_model, ["donchian_trend"])
    if args.pullback_model:
        if not os.path.isfile(args.pullback_model):
            raise SystemExit(f"Model not found: {args.pullback_model}")
        models["pullback_15m"] = (args.pullback_model, ["v6.1", "early_ifvg"])
    if args.donchian_1h_model:
        if not os.path.isfile(args.donchian_1h_model):
            raise SystemExit(f"Model not found: {args.donchian_1h_model}")
        models["donchian_1h"] = (args.donchian_1h_model, ["donchian_trend"])
    if not models:
        raise SystemExit("At least one specialist model flag (--donchian-model, --pullback-model, --donchian-1h-model) is required.")

    rep = run_causal_replay(
        cohort_models=models,
        klines_dir=args.klines_dir,
        funding_dir=args.funding_dir,
        derivatives_dir=args.derivatives_dir,
        symbols=syms,
        tf=args.tf,
        max_concurrent=args.max_concurrent,
        taker_fee_bps=args.taker_fee_bps,
        base_slip_bps=args.base_slip_bps,
        veto_threshold=args.veto_threshold,
        full_risk_threshold=args.full_risk_threshold,
        bundle_id=args.bundle_id,
        reports_dir=args.reports_dir,
        router_mode=args.router_mode,
        max_same_side=args.max_same_side,
        half_risk_min_ev=args.half_risk_min_ev,
        full_risk_min_ev=args.full_risk_min_ev,
        full_risk_only=bool(args.full_risk_only),
        enable_ood=bool(args.enable_ood),
        enable_edge_decay=bool(args.enable_edge_decay),
        enable_macro_breaker=bool(args.enable_macro_breaker),
    )
    print_replay_summary(rep)

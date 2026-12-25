"""
Pluggable strategy registry and Early Catcher signal generators for research/backtesting.

Supported strategies:
  - "v6.1": Existing MTF strategy (handled natively in backtester.py)
  - "early_ifvg": Playbook A — Liquidity Sweep + Inversion Fair Value Gap (2-6 bar sprint)
  - "squeeze_ignition": Playbook B — Compression Squeeze Ignition (2-6 bar sprint)
  - "two_brain": Regime capital router ("v6.1" in 4h TREND, Early Catcher in 4h CHOP)
"""

import numpy as np
import pandas as pd
import indicators

STRATEGY_REGISTRY = ("v6.1", "early_ifvg", "squeeze_ignition", "two_brain")


def resolve_strategy_name(config: dict) -> str:
    strat = config.get("strategy", {})
    ec = config.get("early_catcher", {})
    name = str(strat.get("name") or ec.get("strategy") or "v6.1").strip().lower()
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Supported: {STRATEGY_REGISTRY}")
    return name


def get_early_cfg(config: dict) -> dict:
    """Merges strategy-level and early_catcher-level parameters with clean defaults."""
    ec = dict(config.get("early_catcher", {}) or {})
    strat = config.get("strategy", {}) or {}
    risk = config.get("risk", {}) or {}

    defaults = {
        "early_brain": "early_ifvg",
        # Playbook A: Liquidity Sweep + IFVG
        "sweep_lookback": 16,
        "min_fvg_atr": 0.25,
        "invert_window": 3,
        "min_body_ratio": 0.45,
        "sl_buffer_atr": 0.15,
        "ifvg_rr_fixed": 1.6,
        # Playbook B: Squeeze Ignition
        "squeeze_min_bars": 6,
        "squeeze_atr_hi": 25.0,
        "vol_mult": 1.8,
        "sqz_min_body_ratio": 0.50,
        "sl_mode": "mid",  # "mid" | "edge"
        "sqz_sl_buffer_atr": 0.10,
        "sqz_rr_fixed": 1.8,
        # Shared sprint & microstructure controls
        "time_stop_bars": 6,
        "entry_mode": "taker",  # "taker" | "maker_retest"
        "retest_ttl_bars": 2,
        "maker_fill_penetration_pct": 0.0,
        "max_fee_to_r_pct": 0.10,
        # Orthogonal filters
        "speed_filter_on": False,
        "speed_atr_mult": 2.5,
        "rs_btc_mode": "off",  # "off" | "confirm"
        "rs_lookback": 8,
        "regime_filter": "all",  # "all" | "chop_only" | "trend_only"
    }
    out = dict(defaults)
    for k in defaults:
        if k in strat:
            out[k] = strat[k]
        if k in ec:
            out[k] = ec[k]
    if "rr_fixed" in ec:
        out["ifvg_rr_fixed"] = ec["rr_fixed"]
        out["sqz_rr_fixed"] = ec["rr_fixed"]
    elif "ec_rr_fixed" in risk:
        out["ifvg_rr_fixed"] = risk["ec_rr_fixed"]
        out["sqz_rr_fixed"] = risk["ec_rr_fixed"]
    return out


def align_btc_15m_rs(
    ts_15m: np.ndarray,
    alt_close: np.ndarray,
    df_btc_15m: pd.DataFrame | None,
    rs_lookback: int = 8,
    symbol: str = "",
    btc_symbol: str = "BTC-USDT",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zero-lookahead ALT/BTC relative-strength alignment on 15m close timestamps.
    Automatically bypassed when symbol == btc_symbol or df_btc_15m is absent.
    Returns (rs_long_ok, rs_short_ok) boolean arrays aligned to ts_15m.
    """
    n = len(ts_15m)
    all_true = np.ones(n, dtype=bool)
    if symbol and symbol.upper() == btc_symbol.upper():
        return all_true, all_true
    if df_btc_15m is None or df_btc_15m.empty:
        return all_true, all_true

    btc_ts = df_btc_15m["ts"].to_numpy(dtype=np.int64)
    btc_c = df_btc_15m["close"].to_numpy(dtype=np.float64)
    idx = np.searchsorted(btc_ts, ts_15m, side="right") - 1
    safe_idx = np.clip(idx, 0, max(len(btc_ts) - 1, 0))
    valid = (idx >= 0) & (btc_c[safe_idx] > 0.0)

    ratio = np.where(valid, alt_close / np.where(btc_c[safe_idx] > 0.0, btc_c[safe_idx], 1.0), np.nan)
    ema_ratio = pd.Series(ratio).ewm(span=max(2, int(rs_lookback)), adjust=False).mean().to_numpy()

    long_ok = np.where(np.isnan(ratio) | np.isnan(ema_ratio), True, ratio > ema_ratio)
    short_ok = np.where(np.isnan(ratio) | np.isnan(ema_ratio), True, ratio < ema_ratio)
    return long_ok, short_ok


def check_speed_filter(
    side: str,
    i: int,
    c: np.ndarray,
    atr_val: float,
    speed_atr_mult: float,
) -> bool:
    """
    Returns True if trade is ALLOWED, False if blocked by a violent 2-bar cascade
    (> speed_atr_mult * ATR) against the trade direction.
    """
    if i < 3 or atr_val <= 0.0 or np.isnan(atr_val):
        return True
    thresh = speed_atr_mult * atr_val
    if side == "LONG":
        drop_2b = max(float(c[i - 2] - c[i]), float(c[i - 3] - c[i - 1]))
        return drop_2b <= thresh
    pump_2b = max(float(c[i] - c[i - 2]), float(c[i - 1] - c[i - 3]))
    return pump_2b <= thresh


def generate_early_ifvg_signals(
    df_15m: pd.DataFrame,
    config: dict,
    atr15: np.ndarray | None = None,
    start_i: int = 210,
) -> list[dict | None]:
    """
    Playbook A: Liquidity Sweep + 15m FVG + Decisive Inversion (IFVG).
    Strictly causal (uses only bars <= i). Returns a list[dict | None] indexed by bar i.
    """
    n = len(df_15m)
    out: list[dict | None] = [None] * n
    ec = get_early_cfg(config)
    risk = config.get("risk", {})

    sweep_lb = max(4, int(ec["sweep_lookback"]))
    min_fvg_atr = float(ec["min_fvg_atr"])
    invert_win = max(1, int(ec["invert_window"]))
    min_body_ratio = float(ec["min_body_ratio"])
    sl_buf_atr = float(ec["sl_buffer_atr"])
    rr_fixed = float(ec["ifvg_rr_fixed"])
    time_stop = int(ec["time_stop_bars"])
    entry_mode = str(ec["entry_mode"]).lower()
    retest_ttl = max(1, int(ec["retest_ttl_bars"]))
    max_fee_to_r = float(ec["max_fee_to_r_pct"])
    allow_long = bool(risk.get("allow_long", True))
    allow_short = bool(risk.get("allow_short", True))

    o = df_15m["open"].to_numpy(dtype=np.float64)
    h = df_15m["high"].to_numpy(dtype=np.float64)
    l = df_15m["low"].to_numpy(dtype=np.float64)
    c = df_15m["close"].to_numpy(dtype=np.float64)
    if atr15 is None:
        atr15 = indicators.atr(df_15m, 14).to_numpy(dtype=np.float64)

    # Track recent liquidity sweeps and pending FVGs formed around those sweeps
    last_bull_sweep_i = -1000
    last_bear_sweep_i = -1000
    pending_fvgs: list[dict] = []  # each: {dir, fvg_i, lo, hi, sweep_extreme}

    loop_start = max(sweep_lb + 2, 20)
    for i in range(loop_start, n):
        a = float(atr15[i]) if not np.isnan(atr15[i]) else 0.0
        if a <= 0.0:
            continue

        # 1. Detect rolling liquidity sweep on bar i
        prev_lo = float(np.min(l[i - sweep_lb : i]))
        prev_hi = float(np.max(h[i - sweep_lb : i]))
        if l[i] < prev_lo:
            last_bull_sweep_i = i
        if h[i] > prev_hi:
            last_bear_sweep_i = i

        # 2. Detect 3-candle FVG completed at bar i (bars i-2, i-1, i) formed during/around sweep
        # Bearish FVG during bullish sweep low -> candidate to invert BULLISH for LONG
        if l[i - 2] > h[i] and (l[i - 2] - h[i]) >= min_fvg_atr * a:
            if (i - last_bull_sweep_i) <= 3:
                sw_start = max(0, last_bull_sweep_i)
                sw_ext = float(np.min(l[sw_start : i + 1]))
                pending_fvgs.append({
                    "target_side": "LONG",
                    "fvg_i": i,
                    "lo": float(h[i]),
                    "hi": float(l[i - 2]),
                    "sweep_extreme": sw_ext,
                })

        # Bullish FVG during bearish sweep high -> candidate to invert BEARISH for SHORT
        if h[i - 2] < l[i] and (l[i] - h[i - 2]) >= min_fvg_atr * a:
            if (i - last_bear_sweep_i) <= 3:
                sw_start = max(0, last_bear_sweep_i)
                sw_ext = float(np.max(h[sw_start : i + 1]))
                pending_fvgs.append({
                    "target_side": "SHORT",
                    "fvg_i": i,
                    "lo": float(h[i - 2]),
                    "hi": float(l[i]),
                    "sweep_extreme": sw_ext,
                })

        # 3. Check decisive inversion (IFVG) on bar i (strictly i > fvg_i and within invert_win)
        rng = float(h[i] - l[i])
        body = abs(float(c[i] - o[i]))
        body_ratio = (body / rng) if rng > 0.0 else 0.0

        still_pending = []
        chosen = None
        for fvg in pending_fvgs:
            age = i - fvg["fvg_i"]
            if age <= 0:
                still_pending.append(fvg)
                continue
            if age > invert_win:
                continue  # expired

            # Update sweep extreme safely up to bar i
            if fvg["target_side"] == "LONG":
                fvg["sweep_extreme"] = min(fvg["sweep_extreme"], float(l[i]))
                if (
                    chosen is None
                    and allow_long
                    and c[i] > fvg["hi"]
                    and c[i] > o[i]
                    and body_ratio >= min_body_ratio
                ):
                    sl_px = fvg["sweep_extreme"] - sl_buf_atr * a
                    if sl_px < c[i] and sl_px < fvg["hi"]:
                        chosen = {
                            "brain": "early_ifvg",
                            "side": "LONG",
                            "trig": "IFVG",
                            "sl": sl_px,
                            "rr_fixed": rr_fixed,
                            "time_stop_bars": time_stop,
                            "entry_mode": entry_mode,
                            "limit_px": fvg["hi"],
                            "retest_ttl_bars": retest_ttl,
                            "max_fee_to_r_pct": max_fee_to_r,
                            "is_rev": False,
                        }
                        continue  # consumed
            else:
                fvg["sweep_extreme"] = max(fvg["sweep_extreme"], float(h[i]))
                if (
                    chosen is None
                    and allow_short
                    and c[i] < fvg["lo"]
                    and c[i] < o[i]
                    and body_ratio >= min_body_ratio
                ):
                    sl_px = fvg["sweep_extreme"] + sl_buf_atr * a
                    if sl_px > c[i] and sl_px > fvg["lo"]:
                        chosen = {
                            "brain": "early_ifvg",
                            "side": "SHORT",
                            "trig": "IFVG",
                            "sl": sl_px,
                            "rr_fixed": rr_fixed,
                            "time_stop_bars": time_stop,
                            "entry_mode": entry_mode,
                            "limit_px": fvg["lo"],
                            "retest_ttl_bars": retest_ttl,
                            "max_fee_to_r_pct": max_fee_to_r,
                            "is_rev": False,
                        }
                        continue  # consumed

            still_pending.append(fvg)

        pending_fvgs = still_pending
        if i >= start_i and chosen is not None:
            out[i] = chosen

    return out


def generate_squeeze_ignition_signals(
    df_15m: pd.DataFrame,
    config: dict,
    atr15: np.ndarray | None = None,
    sqz_on: np.ndarray | None = None,
    vol_ma: np.ndarray | None = None,
    start_i: int = 210,
) -> list[dict | None]:
    """
    Playbook B: Compression Squeeze Ignition.
    Requires >= squeeze_min_bars consecutive compressed bars ending at i-1,
    followed by a volume-confirmed breakout close outside the compression box at bar i.
    """
    n = len(df_15m)
    out: list[dict | None] = [None] * n
    ec = get_early_cfg(config)
    risk = config.get("risk", {})
    lb100 = int(config.get("strategy", {}).get("lb100", 100))

    min_bars = max(2, int(ec["squeeze_min_bars"]))
    atr_hi = float(ec["squeeze_atr_hi"])
    vol_mult = float(ec["vol_mult"])
    min_body = float(ec["sqz_min_body_ratio"])
    sl_mode = str(ec["sl_mode"]).lower()
    sl_buf_atr = float(ec["sqz_sl_buffer_atr"])
    rr_fixed = float(ec["sqz_rr_fixed"])
    time_stop = int(ec["time_stop_bars"])
    entry_mode = str(ec["entry_mode"]).lower()
    retest_ttl = max(1, int(ec["retest_ttl_bars"]))
    max_fee_to_r = float(ec["max_fee_to_r_pct"])
    allow_long = bool(risk.get("allow_long", True))
    allow_short = bool(risk.get("allow_short", True))

    o = df_15m["open"].to_numpy(dtype=np.float64)
    h = df_15m["high"].to_numpy(dtype=np.float64)
    l = df_15m["low"].to_numpy(dtype=np.float64)
    c = df_15m["close"].to_numpy(dtype=np.float64)
    v = df_15m["volume"].to_numpy(dtype=np.float64)

    if atr15 is None:
        atr15 = indicators.atr(df_15m, 14).to_numpy(dtype=np.float64)
    if vol_ma is None:
        vol_ma = df_15m["volume"].rolling(20).mean().to_numpy(dtype=np.float64)
    if sqz_on is None:
        bb_basis = df_15m["close"].rolling(20).mean().to_numpy(dtype=np.float64)
        bb_dev = (2.0 * df_15m["close"].rolling(20).std(ddof=0)).to_numpy(dtype=np.float64)
        bb_up, bb_lo = bb_basis + bb_dev, bb_basis - bb_dev
        kc_mid = indicators.ema(df_15m["close"], 20).to_numpy(dtype=np.float64)
        kc_atr = indicators.atr(df_15m, 20).to_numpy(dtype=np.float64)
        sqz_on = (bb_lo > kc_mid - 1.5 * kc_atr) & (bb_up < kc_mid + 1.5 * kc_atr)

    # Precompute causal ATR percentile rank and consecutive compression run
    atr_rank = np.full(n, np.nan, dtype=np.float64)
    for idx in range(lb100 - 1, n):
        win = atr15[idx - lb100 + 1 : idx + 1]
        if not np.isnan(win).any():
            atr_rank[idx] = float(np.sum(win[:-1] <= win[-1]) / max(lb100 - 1, 1) * 100.0)

    compressed = (np.where(np.isnan(atr_rank), False, atr_rank <= atr_hi)) | np.where(np.isnan(sqz_on), False, sqz_on)
    comp_run = np.zeros(n, dtype=int)
    for idx in range(n):
        comp_run[idx] = (comp_run[idx - 1] + 1) if (idx > 0 and compressed[idx]) else (1 if compressed[idx] else 0)

    loop_start = max(start_i, min_bars + 2)
    for i in range(loop_start, n):
        run_prev = int(comp_run[i - 1])
        if run_prev < min_bars:
            continue

        a = float(atr15[i]) if not np.isnan(atr15[i]) else 0.0
        v_ma = float(vol_ma[i]) if (not np.isnan(vol_ma[i]) and vol_ma[i] > 0) else 0.0
        if a <= 0.0 or v_ma <= 0.0:
            continue
        if (v[i] / v_ma) < vol_mult:
            continue

        rng = float(h[i] - l[i])
        body_ratio = (abs(float(c[i] - o[i])) / rng) if rng > 0.0 else 0.0
        if body_ratio < min_body:
            continue

        win_len = min(run_prev, 32)
        box_hi = float(np.max(h[i - win_len : i]))
        box_lo = float(np.min(l[i - win_len : i]))
        box_mid = (box_hi + box_lo) / 2.0

        if allow_long and c[i] > box_hi and c[i] > o[i]:
            sl_base = box_mid if sl_mode == "mid" else box_lo
            sl_px = sl_base - sl_buf_atr * a
            if sl_px < c[i] and sl_px < box_hi:
                out[i] = {
                    "brain": "squeeze_ignition",
                    "side": "LONG",
                    "trig": "SQZ_IG",
                    "sl": sl_px,
                    "rr_fixed": rr_fixed,
                    "time_stop_bars": time_stop,
                    "entry_mode": entry_mode,
                    "limit_px": box_hi,
                    "retest_ttl_bars": retest_ttl,
                    "max_fee_to_r_pct": max_fee_to_r,
                    "is_rev": False,
                }
        elif allow_short and c[i] < box_lo and c[i] < o[i]:
            sl_base = box_mid if sl_mode == "mid" else box_hi
            sl_px = sl_base + sl_buf_atr * a
            if sl_px > c[i] and sl_px > box_lo:
                out[i] = {
                    "brain": "squeeze_ignition",
                    "side": "SHORT",
                    "trig": "SQZ_IG",
                    "sl": sl_px,
                    "rr_fixed": rr_fixed,
                    "time_stop_bars": time_stop,
                    "entry_mode": entry_mode,
                    "limit_px": box_lo,
                    "retest_ttl_bars": retest_ttl,
                    "max_fee_to_r_pct": max_fee_to_r,
                    "is_rev": False,
                }

    return out

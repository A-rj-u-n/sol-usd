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

STRATEGY_REGISTRY = ("v6.1", "early_ifvg", "squeeze_ignition", "two_brain", "donchian_trend")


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


def evaluate_early_bar(
    symbol: str,
    df_15m: pd.DataFrame,
    cur_regime: str,
    pair_cfg: dict,
    equity: float,
    pair_state: dict | None = None,
    df_btc_15m: pd.DataFrame | None = None,
) -> dict:
    """
    Single-bar runtime evaluator for Early Catcher strategies ('early_ifvg',
    'squeeze_ignition', or the CHOP branch of 'two_brain').
    Strictly causal (evaluates newly closed bar len(df_15m) - 1) and enforces the same
    speed, ALT/BTC RS, regime filter, fee-to-risk gate, and sizing math as backtester.py.
    """
    strat_cfg = pair_cfg.get("strategy", {}) or {}
    risk_cfg = pair_cfg.get("risk", {}) or {}
    shock_cfg = pair_cfg.get("shock_and_ai", {}) or {}
    ec_cfg = get_early_cfg(pair_cfg)
    lb100 = int(strat_cfg.get("lb100", 100))

    n = len(df_15m)
    if n < 30:
        return {"signal": None, "reason": "Insufficient 15m bars", "context": {}}

    atr15_s = indicators.atr(df_15m, 14)
    atr15 = atr15_s.to_numpy(dtype=np.float64)
    rsi15_s = indicators.rsi(df_15m["close"], 14)
    chop15_s = indicators.choppiness(df_15m, 14)
    _, _, adx15_s = indicators.dmi_adx(df_15m, 14)
    vol_ma_s = df_15m["volume"].rolling(20).mean()

    i = n - 1
    c_arr = df_15m["close"].to_numpy(dtype=np.float64)
    c_val = float(c_arr[i])
    h_val = float(df_15m["high"].iloc[i])
    l_val = float(df_15m["low"].iloc[i])
    v_val = float(df_15m["volume"].iloc[i])
    v_ma_val = float(vol_ma_s.iloc[i]) if not np.isnan(vol_ma_s.iloc[i]) else 1.0
    a_val = float(atr15[i]) if not np.isnan(atr15[i]) else 0.0
    atr_rank = indicators.percentrank(atr15_s, lb100)
    chop_val = float(chop15_s.iloc[i]) if not np.isnan(chop15_s.iloc[i]) else 50.0
    adx_val = float(adx15_s.iloc[i]) if not np.isnan(adx15_s.iloc[i]) else 20.0
    rsi_val = float(rsi15_s.iloc[i]) if not np.isnan(rsi15_s.iloc[i]) else 50.0

    range_atr = (h_val - l_val) / max(a_val, 1e-6)
    vol_mult = v_val / max(v_ma_val, 1e-6)
    shock_detected = bool(
        shock_cfg.get("enabled", True)
        and (
            range_atr >= float(shock_cfg.get("shock_atr_mult", 3.0))
            or vol_mult >= float(shock_cfg.get("shock_vol_mult", 3.0))
        )
    )
    context = {
        "price": c_val,
        "atr": a_val,
        "atr_rank": atr_rank,
        "adx15": adx_val,
        "rsi15": rsi_val,
        "chop": chop_val,
        "range_atr": round(range_atr, 2),
        "vol_mult": round(vol_mult, 2),
        "shock_detected": shock_detected,
        "regime_state": cur_regime,
        "trend15": 0,
        "dir1": 0,
        "dir2": 0,
    }

    strat_name = resolve_strategy_name(pair_cfg)
    brain = ec_cfg["early_brain"] if strat_name == "two_brain" else strat_name
    reg_filter = str(ec_cfg.get("regime_filter", "all")).lower()
    if reg_filter == "chop_only" and cur_regime != "CHOP":
        return {"signal": None, "reason": f"{brain}: skipped by chop_only ({cur_regime})", "context": context}
    if reg_filter == "trend_only" and cur_regime != "TREND":
        return {"signal": None, "reason": f"{brain}: skipped by trend_only ({cur_regime})", "context": context}

    start_i = max(20, n - 2)
    if brain == "early_ifvg":
        sigs = generate_early_ifvg_signals(df_15m, pair_cfg, atr15=atr15, start_i=start_i)
    elif brain == "squeeze_ignition":
        sigs = generate_squeeze_ignition_signals(df_15m, pair_cfg, atr15=atr15, start_i=start_i)
    else:
        return {"signal": None, "reason": f"Unsupported early brain: {brain}", "context": context}

    ec_sig = sigs[i]
    if ec_sig is None:
        return {"signal": None, "reason": f"No {brain} signal ({cur_regime})", "context": context}

    if ec_cfg["speed_filter_on"] and not check_speed_filter(
        ec_sig["side"], i, c_arr, a_val, float(ec_cfg["speed_atr_mult"])
    ):
        return {"signal": None, "reason": f"{ec_sig['side']} blocked by speed filter", "context": context}

    if str(ec_cfg.get("rs_btc_mode", "off")).lower() == "confirm":
        ts_arr = df_15m["ts"].to_numpy(dtype=np.int64)
        rs_l, rs_s = align_btc_15m_rs(
            ts_arr,
            c_arr,
            df_btc_15m,
            rs_lookback=int(ec_cfg.get("rs_lookback", 8)),
            symbol=symbol,
            btc_symbol=pair_cfg.get("btc_symbol", "BTC-USDT"),
        )
        if (ec_sig["side"] == "LONG" and not rs_l[i]) or (ec_sig["side"] == "SHORT" and not rs_s[i]):
            return {"signal": None, "reason": f"{ec_sig['side']} blocked by ALT/BTC RS", "context": context}

    e_mode = str(ec_sig["entry_mode"]).lower()
    ref_entry = float(ec_sig["limit_px"]) if e_mode == "maker_retest" else c_val
    sl_px = float(ec_sig["sl"])
    dist = abs(ref_entry - sl_px)
    if dist <= 0.0 or ref_entry <= 0.0:
        return {"signal": None, "reason": f"{ec_sig['side']} invalid SL distance", "context": context}

    taker_fee_pct = float(risk_cfg.get("fee_pct_side", 0.05))
    maker_fee_pct = float(risk_cfg.get("maker_fee_pct", 0.02))
    maker_tp = bool(risk_cfg.get("maker_tp", False))
    e_fee_p = maker_fee_pct if e_mode == "maker_retest" else taker_fee_pct
    x_fee_p = maker_fee_pct if maker_tp else taker_fee_pct
    sl_pct = dist / ref_entry * 100.0
    fee_to_r = (e_fee_p + x_fee_p) / max(sl_pct, 1e-9)
    max_f2r = float(ec_sig.get("max_fee_to_r_pct", 0.10))
    if max_f2r > 0 and fee_to_r > max_f2r + 1e-9:
        return {
            "signal": None,
            "reason": f"{ec_sig['side']} FeeGate ({fee_to_r:.3f} > {max_f2r:.2f})",
            "context": context,
        }

    tilt_mult = 1.0
    if pair_state is not None and risk_cfg.get("anti_tilt", True):
        if pair_state.get("consecutive_losses", 0) >= risk_cfg.get("anti_tilt_losses", 2):
            tilt_mult = float(risk_cfg.get("anti_tilt_mult", 0.5))

    leverage = float(risk_cfg.get("leverage", 10))
    sizing_mode = risk_cfg.get("sizing_mode", "percent")
    risk_pct = float(risk_cfg.get("risk_pct", 3.0))
    margin_pct = float(risk_cfg.get("margin_pct", 60.0))
    if sizing_mode == "percent":
        eff_risk_usd = max(float(equity), 1.0) * (risk_pct / 100.0)
        eff_margin_usd = max(float(equity), 1.0) * (margin_pct / 100.0)
    else:
        eff_risk_usd = float(risk_cfg.get("risk_usd", 3.0))
        eff_margin_usd = min(float(risk_cfg.get("margin_usd", 30.0)), max(float(equity), 1.0))

    qty = min(eff_risk_usd / dist, eff_margin_usd * leverage / ref_entry) * tilt_mult
    risk_usd = qty * dist
    rr_fixed = float(ec_sig["rr_fixed"])
    sgn = 1 if ec_sig["side"] == "LONG" else -1
    tp_px = ref_entry + sgn * dist * rr_fixed
    tp_pct = abs(tp_px - ref_entry) / ref_entry * 100.0

    sig = {
        "side": ec_sig["side"],
        "score": 8,
        "triggers": ec_sig["trig"],
        "brain": brain,
        "entry": ref_entry,
        "sl": sl_px,
        "tp1": tp_px,
        "tp2": tp_px,
        "sl_pct": sl_pct,
        "tp_pct": tp_pct,
        "qty": qty,
        "risk_usd": risk_usd,
        "reward_usd": risk_usd * rr_fixed,
        "cost_pct": fee_to_r * 100.0,
        "exit_mode": "Fixed R:R",
        "atr": a_val,
        "tilt_mult": tilt_mult,
        "regime_risk_mult": 1.0,
        "sizing_mode": sizing_mode,
        "entry_mode": e_mode,
        "limit_px": float(ec_sig["limit_px"]),
        "retest_ttl_bars": int(ec_sig["retest_ttl_bars"]),
        "time_stop_bars": int(ec_sig["time_stop_bars"]),
        "maker_fill_penetration_pct": float(ec_cfg.get("maker_fill_penetration_pct", 0.0)),
    }
    return {"signal": sig, "reason": "SIGNAL", "context": context}

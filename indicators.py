import numpy as np
import pandas as pd


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rma(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1 / length, adjust=False).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = rma(gain, length) / rma(loss, length).replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    return rma(true_range(df), length)


def choppiness(df: pd.DataFrame, length: int = 14) -> pd.Series:
    tr_sum = true_range(df).rolling(length).sum()
    hi = df["high"].rolling(length).max()
    lo = df["low"].rolling(length).min()
    rng = (hi - lo).replace(0, np.nan)
    return 100.0 * np.log10(tr_sum / rng) / np.log10(length)


def dmi_adx(df: pd.DataFrame, length: int = 14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr_rma = atr(df, length)
    di_p = 100 * rma(pd.Series(plus_dm, index=df.index), length) / tr_rma
    di_m = 100 * rma(pd.Series(minus_dm, index=df.index), length) / tr_rma
    dx = 100 * (di_p - di_m).abs() / (di_p + di_m).replace(0, np.nan)
    return di_p, di_m, rma(dx, length)


def supertrend_dir(df: pd.DataFrame, factor: float = 3.0, length: int = 10) -> pd.Series:
    hl2 = (df["high"] + df["low"]) / 2
    atr_val = atr(df, length)
    upper = hl2 + factor * atr_val
    lower = hl2 - factor * atr_val

    direction = np.ones(len(df), dtype=int)
    final_upper = upper.to_numpy(copy=True)
    final_lower = lower.to_numpy(copy=True)
    close = df["close"].to_numpy()

    for i in range(1, len(df)):
        final_lower[i] = (
            lower.iloc[i]
            if (lower.iloc[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1])
            else final_lower[i - 1]
        )
        final_upper[i] = (
            upper.iloc[i]
            if (upper.iloc[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1])
            else final_upper[i - 1]
        )
        if direction[i - 1] == 1 and close[i] > final_upper[i - 1]:
            direction[i] = -1
        elif direction[i - 1] == -1 and close[i] < final_lower[i - 1]:
            direction[i] = 1
        else:
            direction[i] = direction[i - 1]
    return pd.Series(direction, index=df.index)


def linreg_last(series: pd.Series, length: int) -> float:
    y = series.iloc[-length:].to_numpy()
    slope, intercept = np.polyfit(np.arange(length), y, 1)
    return float(slope * (length - 1) + intercept)


def linreg_slope(series: pd.Series, length: int = 100) -> float:
    y = series.iloc[-length:].to_numpy()
    slope, _ = np.polyfit(np.arange(length), y, 1)
    return float(slope)


def percentrank(series: pd.Series, length: int = 100) -> float:
    window = series.iloc[-length:].to_numpy()
    return float(np.sum(window[:-1] <= window[-1]) / (length - 1) * 100)


def pivot_levels(df: pd.DataFrame, left: int = 5, right: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Matches Pine Script ta.pivothigh/low(5, 5) tie-breaking (<= left, < right)."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    last_ph, last_pl = np.full(n, np.nan), np.full(n, np.nan)
    cur_ph = cur_pl = np.nan
    for i in range(left + right, n):
        p = i - right
        if np.all(h[p] >= h[p - left : p]) and np.all(h[p] > h[p + 1 : p + right + 1]):
            cur_ph = h[p]
        if np.all(l[p] <= l[p - left : p]) and np.all(l[p] < l[p + 1 : p + right + 1]):
            cur_pl = l[p]
        last_ph[i], last_pl[i] = cur_ph, cur_pl
    return last_ph, last_pl


def compute_htf_series(df: pd.DataFrame, fast_len: int = 20, slow_len: int = 50) -> pd.DataFrame:
    e1, e2 = ema(df["close"], fast_len), ema(df["close"], slow_len)
    c = df["close"]
    r = rsi(c, 14)
    _, _, ax = dmi_adx(df, 14)
    direction = np.where((c > e1) & (e1 > e2), 1, np.where((c < e1) & (e1 < e2), -1, 0))
    return pd.DataFrame({
        "ts": df["ts"].to_numpy(), "dir": direction, "rsi": r.to_numpy(), "adx": ax.to_numpy(),
        "above_fast": (c > e1).to_numpy(), "below_fast": (c < e1).to_numpy(),
    })


def compute_htf_context(df: pd.DataFrame, fast_len: int = 20, slow_len: int = 50) -> dict:
    s = compute_htf_series(df, fast_len, slow_len).iloc[-1]
    return {
        "dir": int(s["dir"]), "rsi": float(s["rsi"]), "adx": float(s["adx"]),
        "above_fast": bool(s["above_fast"]), "below_fast": bool(s["below_fast"]),
    }


def mtf_allows(side: str, mtf_mode: str, ctx1: dict, ctx2: dict) -> bool:
    d1, d2 = ctx1["dir"], ctx2["dir"]
    if mtf_mode == "Off":
        return True
    if side == "LONG":
        if mtf_mode == "Strict":
            return d1 == 1 and d2 == 1
        if mtf_mode == "Moderate":
            return d2 == 1 and d1 >= 0
        if mtf_mode == "TF1 only":
            return d1 == 1
        if mtf_mode == "Dynamic":
            return d1 == 1 and (d2 == 1 or ctx2.get("above_fast", False) or ctx2.get("rsi", 50) > 45)
    else:
        if mtf_mode == "Strict":
            return d1 == -1 and d2 == -1
        if mtf_mode == "Moderate":
            return d2 == -1 and d1 <= 0
        if mtf_mode == "TF1 only":
            return d1 == -1
        if mtf_mode == "Dynamic":
            return d1 == -1 and (d2 == -1 or ctx2.get("below_fast", False) or ctx2.get("rsi", 50) < 55)
    return False


def _anchored_vwaps(df: pd.DataFrame, lb50: int) -> tuple[float, float]:
    hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
    vol, lows, highs = df["volume"].to_numpy(), df["low"].to_numpy(), df["high"].to_numpy()
    roll_lo = df["low"].rolling(lb50, min_periods=1).min().to_numpy()
    roll_hi = df["high"].rolling(lb50, min_periods=1).max().to_numpy()
    pv_l = v_l = pv_s = v_s = 0.0
    for i in range(len(df)):
        if lows[i] <= roll_lo[i]:
            pv_l, v_l = hlc3.iloc[i] * vol[i], vol[i]
        else:
            pv_l += hlc3.iloc[i] * vol[i]
            v_l += vol[i]
        if highs[i] >= roll_hi[i]:
            pv_s, v_s = hlc3.iloc[i] * vol[i], vol[i]
        else:
            pv_s += hlc3.iloc[i] * vol[i]
            v_s += vol[i]
    return (pv_l / v_l if v_l > 0 else np.nan), (pv_s / v_s if v_s > 0 else np.nan)
def evaluate_bar(
    df_15m: pd.DataFrame,
    ctx1: dict,
    ctx2: dict,
    btc_dir: int,
    config: dict,
    equity: float,
    state: dict | None = None,
) -> dict:
    strat = config.get("strategy", {})
    risk = config.get("risk", {})
    shock_cfg = config.get("shock_and_ai", {})
    reg_cfg = config.get("regime", {})

    enabled = set(strat.get("enabled_triggers", ["PB", "BO", "ST", "MC", "RB", "SW"]))
    min_score = strat.get("min_score", 6)
    mtf_mode = strat.get("mtf_mode", "Strict")
    btc_mode = strat.get("btc_mode", "Off")
    mem_bars = strat.get("mem_bars", 2)
    max_chase_atr = strat.get("max_chase_atr", 1.0)
    htf_rsi_max = strat.get("htf_rsi_max", 75.0)
    ema_f_len, ema_m_len, ema_s_len = strat.get("ema_fast", 21), strat.get("ema_mid", 50), strat.get("ema_slow", 200)
    rsi_max_l, rsi_min_s = strat.get("rsi_max_l", 70.0), strat.get("rsi_min_s", 30.0)
    adx_min = strat.get("adx_min", 20.0)
    bo_vol_mult = strat.get("bo_vol_mult", 1.3)
    sqz_min_bars = strat.get("sqz_min_bars", 6)
    rev_lookback = strat.get("rev_lookback", 20)
    lb50, lb100 = strat.get("lb50", 50), strat.get("lb100", 100)
    room_atr = strat.get("room_atr", 1.5)
    atr_rank_lo, atr_rank_hi = strat.get("atr_rank_lo", 5.0), strat.get("atr_rank_hi", 95.0)
    chop_max = strat.get("chop_max", 0.0)
    stop_mode = strat.get("stop_mode", "Swing")
    sl_mult, swing_len = strat.get("sl_mult", 1.5), strat.get("swing_len", 10)
    min_stop_atr, max_stop_atr = strat.get("min_stop_atr", 1.0), strat.get("max_stop_atr", 3.0)

    leverage = risk.get("leverage", 10)
    exit_mode = risk.get("exit_mode", "Fixed R:R")
    fixed_mode = exit_mode == "Fixed R:R"
    rr_fixed = risk.get("rr_fixed", 2.0)
    tp1_r, tp2_r, tp1_pct = risk.get("tp1_r", 1.0), risk.get("tp2_r", 2.5), risk.get("tp1_pct", 60)
    sizing_mode = risk.get("sizing_mode", "fixed")
    risk_pct = float(risk.get("risk_pct", 3.0))
    margin_pct = float(risk.get("margin_pct", 60.0))
    risk_usd_target, margin_usd = risk.get("risk_usd", 3.0), risk.get("margin_usd", 30.0)
    rev_size_mult = risk.get("rev_size_mult", 0.5)
    max_stop_pct, liq_safety = risk.get("max_stop_pct", 2.0), risk.get("liq_safety", 0.5)
    allow_long, allow_short = risk.get("allow_long", True), risk.get("allow_short", True)
    fee_pct_side, fee_usd_side = risk.get("fee_pct_side", 0.05), risk.get("fee_usd_side", 0.0)
    slip_ticks, mintick = risk.get("slip_ticks", 3), risk.get("mintick", 0.001)
    use_cost_filter, max_cost_pct = risk.get("use_cost_filter", True), risk.get("max_cost_pct", 40.0)

    # Apply 4h regime multiplier & chop_overrides (parity with backtester.py)
    chop_mode = reg_cfg.get("chop_mode", "off")
    cur_regime = (state or {}).get("regime_state", "TREND")
    is_chop = (chop_mode != "off") and (cur_regime == "CHOP")
    regime_risk_mult = 1.0
    if is_chop and chop_mode in ("half_size", "profile"):
        default_cm = float(reg_cfg.get("chop_risk_mult", 0.75))
        regime_risk_mult = float((state or {}).get("regime_risk_mult", default_cm))
    if is_chop and chop_mode == "profile":
        ov = reg_cfg.get("chop_overrides", {}) or {}
        if "enabled_triggers" in ov:
            enabled = set(ov["enabled_triggers"])
        if "rr_fixed" in ov:
            rr_fixed = float(ov["rr_fixed"])
        if "atr_rank_hi" in ov:
            atr_rank_hi = float(ov["atr_rank_hi"])

    tilt_mult = 1.0
    if state is not None and risk.get("anti_tilt", True):
        if state.get("consecutive_losses", 0) >= risk.get("anti_tilt_losses", 2):
            tilt_mult = float(risk.get("anti_tilt_mult", 0.5))

    dir1, rsi1, adx1 = ctx1["dir"], ctx1["rsi"], ctx1["adx"]
    dir2, rsi2, adx2 = ctx2["dir"], ctx2["rsi"], ctx2["adx"]

    emaF, emaM, emaS = ema(df_15m["close"], ema_f_len), ema(df_15m["close"], ema_m_len), ema(df_15m["close"], ema_s_len)
    rsi15, atr15, chop15 = rsi(df_15m["close"], 14), atr(df_15m, 14), choppiness(df_15m, 14)
    diP, diM, adx15 = dmi_adx(df_15m, 14)
    volMA = df_15m["volume"].rolling(20).mean()
    macdL = ema(df_15m["close"], 12) - ema(df_15m["close"], 26)
    macdSg = ema(macdL, 9)
    stDir = supertrend_dir(df_15m, 3.0, 10)
    bbBasis = df_15m["close"].rolling(20).mean()
    bbDev = 2.0 * df_15m["close"].rolling(20).std(ddof=0)
    bbUp, bbLo = bbBasis + bbDev, bbBasis - bbDev

    c, o = float(df_15m["close"].iloc[-1]), float(df_15m["open"].iloc[-1])
    c_p = float(df_15m["close"].iloc[-2])
    h, l = float(df_15m["high"].iloc[-1]), float(df_15m["low"].iloc[-1])
    v = float(df_15m["volume"].iloc[-1])
    v_ma = float(volMA.iloc[-1]) if not np.isnan(volMA.iloc[-1]) else 1.0
    a = float(atr15.iloc[-1])
    chop_val = float(chop15.iloc[-1])
    atr_rank = percentrank(atr15, lb100)
    chop_ok = chop_max <= 0 or chop_val <= chop_max
    regime_ok = (atr_rank_lo <= atr_rank <= atr_rank_hi) and chop_ok
    sw_ok = atr_rank >= atr_rank_lo

    range_atr = (h - l) / max(a, 1e-6)
    vol_mult = v / max(v_ma, 1e-6)
    shock_detected = bool(
        shock_cfg.get("enabled", True)
        and (range_atr >= float(shock_cfg.get("shock_atr_mult", 3.0)) or vol_mult >= float(shock_cfg.get("shock_vol_mult", 3.0)))
    )

    hi50p, lo50p = df_15m["high"].iloc[-(lb50 + 1):-1].max(), df_15m["low"].iloc[-(lb50 + 1):-1].min()
    hi20p, lo20p = float(df_15m["high"].iloc[-21:-1].max()), float(df_15m["low"].iloc[-21:-1].min())
    mid50 = (df_15m["high"].iloc[-lb50:].max() + df_15m["low"].iloc[-lb50:].min()) / 2
    hi100p, lo100p = df_15m["high"].iloc[-(lb100 + 1):-1].max(), df_15m["low"].iloc[-(lb100 + 1):-1].min()
    slope = linreg_slope(df_15m["close"], lb100)

    roomL = (c > hi100p) or ((hi100p - c) >= room_atr * a)
    roomS = (c < lo100p) or ((c - lo100p) >= room_atr * a)
    volSup = v > v_ma
    trend15 = 1 if (emaF.iloc[-1] > emaM.iloc[-1] and c > emaS.iloc[-1]) else (-1 if (emaF.iloc[-1] < emaM.iloc[-1] and c < emaS.iloc[-1]) else 0)

    scoreL = int(sum([
        trend15 == 1, dir1 == 1, dir2 == 1, 48 < rsi15.iloc[-1] < rsi_max_l,
        adx15.iloc[-1] > adx_min and diP.iloc[-1] > diM.iloc[-1], volSup, slope > 0, roomL, c > mid50,
    ]))
    scoreS = int(sum([
        trend15 == -1, dir1 == -1, dir2 == -1, rsi_min_s < rsi15.iloc[-1] < 52,
        adx15.iloc[-1] > adx_min and diM.iloc[-1] > diP.iloc[-1], volSup, slope < 0, roomS, c < mid50,
    ]))

    last_ph, last_pl = pivot_levels(df_15m, 5, 5)
    ph_now, ph_prev = float(last_ph[-1]), float(last_ph[-2])
    pl_now, pl_prev = float(last_pl[-1]), float(last_pl[-2])

    context = {
        "price": c, "open": o, "high": h, "low": l, "atr": a, "chop": chop_val,
        "trend15": trend15, "dir1": dir1, "dir2": dir2,
        "rsi15": float(rsi15.iloc[-1]), "rsi1": rsi1, "rsi2": rsi2,
        "adx15": float(adx15.iloc[-1]), "adx1": adx1, "adx2": adx2,
        "scoreL": scoreL, "scoreS": scoreS, "atr_rank": atr_rank,
        "regime_ok": regime_ok,
        "regime": "Vol/chop blocks" if not regime_ok else ("Trending" if adx15.iloc[-1] > adx_min else "Ranging / weak"),
        "btc_dir": btc_dir,
        "ema21": float(emaF.iloc[-1]), "ema50": float(emaM.iloc[-1]), "ema200": float(emaS.iloc[-1]),
        "last_ph": None if np.isnan(ph_now) else ph_now,
        "last_pl": None if np.isnan(pl_now) else pl_now,
        "vol_mult": round(vol_mult, 2), "range_atr": round(range_atr, 2),
        "shock_detected": shock_detected, "anti_tilt_active": tilt_mult < 1.0,
    }

    # 9 Triggers (PB, BO, ST, MC, RV, SQ, AV, RB, SW)
    t1L = (c_p <= emaF.iloc[-2] and c > emaF.iloc[-1]) and emaF.iloc[-1] > emaM.iloc[-1] > emaS.iloc[-1] and c > o
    t1S = (c_p >= emaF.iloc[-2] and c < emaF.iloc[-1]) and emaF.iloc[-1] < emaM.iloc[-1] < emaS.iloc[-1] and c < o
    t2L = c > hi50p and v > v_ma * bo_vol_mult and (c - o) > a * 0.4
    t2S = c < lo50p and v > v_ma * bo_vol_mult and (o - c) > a * 0.4
    t3L = (stDir.iloc[-1] - stDir.iloc[-2]) < 0
    t3S = (stDir.iloc[-1] - stDir.iloc[-2]) > 0
    t4L = (macdL.iloc[-2] <= macdSg.iloc[-2] and macdL.iloc[-1] > macdSg.iloc[-1]) and macdL.iloc[-1] < 0 and c > emaS.iloc[-1]
    t4S = (macdL.iloc[-2] >= macdSg.iloc[-2] and macdL.iloc[-1] < macdSg.iloc[-1]) and macdL.iloc[-1] > 0 and c < emaS.iloc[-1]
    t5L = (c_p <= bbLo.iloc[-2] and c > bbLo.iloc[-1]) and rsi15.iloc[-1] < 40 and c > o
    t5S = (c_p >= bbUp.iloc[-2] and c < bbUp.iloc[-1]) and rsi15.iloc[-1] > 60 and c < o

    kcMid, kcAtr = ema(df_15m["close"], 20), atr(df_15m, 20)
    sqzOn = (bbLo > kcMid - 1.5 * kcAtr) & (bbUp < kcMid + 1.5 * kcAtr)
    sqz_run_prev = 0
    for val in reversed(sqzOn.iloc[:-1].to_numpy()):
        if val:
            sqz_run_prev += 1
        else:
            break
    sqz_fire = (not bool(sqzOn.iloc[-1])) and (sqz_run_prev >= sqz_min_bars)
    mid_donch = (df_15m["high"].rolling(20).max() + df_15m["low"].rolling(20).min()) / 2.0
    sqz_src = df_15m["close"] - (mid_donch + bbBasis) / 2.0
    sqz_mom, sqz_mom_p = linreg_last(sqz_src, 20), linreg_last(sqz_src.iloc[:-1], 20)
    t6L = sqz_fire and sqz_mom > 0 and sqz_mom > sqz_mom_p and c > bbBasis.iloc[-1]
    t6S = sqz_fire and sqz_mom < 0 and sqz_mom < sqz_mom_p and c < bbBasis.iloc[-1]

    avwapL, avwapS = _anchored_vwaps(df_15m, lb50)
    t7L = not np.isnan(avwapL) and l <= avwapL and c > avwapL and c > o and emaF.iloc[-1] > emaM.iloc[-1]
    t7S = not np.isnan(avwapS) and h >= avwapS and c < avwapS and c < o and emaF.iloc[-1] < emaM.iloc[-1]

    roll_lo50, roll_hi50 = df_15m["low"].rolling(lb50).min(), df_15m["high"].rolling(lb50).max()
    low_recent = bool((df_15m["low"].iloc[-rev_lookback:] <= roll_lo50.iloc[-rev_lookback:]).any())
    high_recent = bool((df_15m["high"].iloc[-rev_lookback:] >= roll_hi50.iloc[-rev_lookback:]).any())
    t8L = low_recent and not np.isnan(ph_now) and not np.isnan(ph_prev) and (c_p <= ph_prev and c > ph_now) and c > emaF.iloc[-1] and v > v_ma and (c - df_15m["low"].iloc[-30:].min()) <= 6 * a
    t8S = high_recent and not np.isnan(pl_now) and not np.isnan(pl_prev) and (c_p >= pl_prev and c < pl_now) and c < emaF.iloc[-1] and v > v_ma and (df_15m["high"].iloc[-30:].max() - c) <= 6 * a

    t9L = (l < lo20p) and (c > lo20p) and ((min(o, c) - l) >= 1.5 * a) and (vol_mult >= 2.5)
    t9S = (h > hi20p) and (c < hi20p) and ((h - max(o, c)) >= 1.5 * a) and (vol_mult >= 2.5)

    trend_trigs_L = [n for n, cond in [("PB", t1L), ("BO", t2L), ("ST", t3L), ("MC", t4L), ("SQ", t6L), ("AV", t7L)] if cond and n in enabled]
    trend_trigs_S = [n for n, cond in [("PB", t1S), ("BO", t2S), ("ST", t3S), ("MC", t4S), ("SQ", t6S), ("AV", t7S)] if cond and n in enabled]

    bar_ts = int(df_15m["ts"].iloc[-1])
    mem = state.setdefault("trigger_mem", {"LONG": None, "SHORT": None}) if state is not None else {"LONG": None, "SHORT": None}
    if trend_trigs_L:
        mem["LONG"] = {"ts": bar_ts, "trigs": " ".join(trend_trigs_L), "price": c}
    if trend_trigs_S:
        mem["SHORT"] = {"ts": bar_ts, "trigs": " ".join(trend_trigs_S), "price": c}

    def _resolve_mem(side_key: str) -> str | None:
        m = mem.get(side_key)
        if not m:
            return None
        bars_ago = (bar_ts - int(m["ts"])) // 900_000
        if bars_ago == 0:
            return m["trigs"]
        if mem_bars <= 0 or bars_ago < 0 or bars_ago > mem_bars:
            return None
        moved = (c - float(m["price"])) if side_key == "LONG" else (float(m["price"]) - c)
        return f"{m['trigs']} (late)" if moved <= max_chase_atr * a else None

    mtfOkL, mtfOkS = mtf_allows("LONG", mtf_mode, ctx1, ctx2), mtf_allows("SHORT", mtf_mode, ctx1, ctx2)
    btcOkL = btc_mode == "Off" or (btc_dir == 1 if btc_mode == "BTC trend agrees" else btc_dir >= 0)
    btcOkS = btc_mode == "Off" or (btc_dir == -1 if btc_mode == "BTC trend agrees" else btc_dir <= 0)
    htfOkL, htfOkS = rsi1 < htf_rsi_max, rsi1 > (100 - htf_rsi_max)
    range_regime = adx15.iloc[-1] < adx_min and adx1 < 25

    act_L, act_S = _resolve_mem("LONG"), _resolve_mem("SHORT")

    trendLong = regime_ok and allow_long and (act_L is not None) and scoreL >= min_score and mtfOkL and htfOkL and btcOkL
    trendShort = regime_ok and allow_short and (act_S is not None) and scoreS >= min_score and mtfOkS and htfOkS and btcOkS
    rangeLong = regime_ok and allow_long and ("RV" in enabled) and t5L and range_regime and htfOkL and btcOkL
    rangeShort = regime_ok and allow_short and ("RV" in enabled) and t5S and range_regime and htfOkS and btcOkS
    revLong = regime_ok and allow_long and ("RB" in enabled) and t8L and htfOkL and btcOkL
    revShort = regime_ok and allow_short and ("RB" in enabled) and t8S and htfOkS and btcOkS
    sweepLong = sw_ok and allow_long and ("SW" in enabled) and t9L
    sweepShort = sw_ok and allow_short and ("SW" in enabled) and t9S

    side, is_rev, is_sw = None, False, False
    if trendLong or rangeLong or revLong or sweepLong:
        side, sc = "LONG", scoreL
        if trendLong:
            trigs = act_L
        elif rangeLong:
            trigs = "RV"
        elif revLong:
            trigs, is_rev = "RB", True
        else:
            trigs, is_rev, is_sw = "SW", True, True
        dist = max(c - l + 0.1 * a, min_stop_atr * a) if is_sw else (
            a * sl_mult if stop_mode == "ATR" else min(max(c - float(df_15m["low"].iloc[-swing_len:].min()) + 0.2 * a, min_stop_atr * a), max_stop_atr * a)
        )
        sl = c - dist
        m1, m2 = (rr_fixed, rr_fixed) if fixed_mode else (tp1_r, tp2_r)
        tp1, tp2 = c + dist * m1, c + dist * m2
    elif trendShort or rangeShort or revShort or sweepShort:
        side, sc = "SHORT", scoreS
        if trendShort:
            trigs = act_S
        elif rangeShort:
            trigs = "RV"
        elif revShort:
            trigs, is_rev = "RB", True
        else:
            trigs, is_rev, is_sw = "SW", True, True
        dist = max(h - c + 0.1 * a, min_stop_atr * a) if is_sw else (
            a * sl_mult if stop_mode == "ATR" else min(max(float(df_15m["high"].iloc[-swing_len:].max()) - c + 0.2 * a, min_stop_atr * a), max_stop_atr * a)
        )
        sl = c + dist
        m1, m2 = (rr_fixed, rr_fixed) if fixed_mode else (tp1_r, tp2_r)
        tp1, tp2 = c - dist * m1, c - dist * m2

    if not side:
        if not regime_ok:
            return {"signal": None, "context": context, "reason": f"Skipped: ATR rank {atr_rank:.1f} / chop {chop_val:.1f}"}
        return {"signal": None, "context": context, "reason": f"No signal | 15m/1h/4h: {trend15}/{dir1}/{dir2} | L:{scoreL}/9 S:{scoreS}/9"}

    stop_limit_pct = min(max_stop_pct * (1.25 if is_sw else 1.0), liq_safety * 100 / leverage)
    sl_pct = dist / c * 100
    if sl_pct > stop_limit_pct:
        return {"signal": None, "context": context, "reason": f"{side} skipped: SL {sl_pct:.2f}% > max {stop_limit_pct:.2f}%"}

    if sizing_mode == "percent":
        eff_risk_usd = max(float(equity), 1.0) * (risk_pct / 100.0)
        eff_margin_usd = max(float(equity), 1.0) * (margin_pct / 100.0)
    else:
        eff_risk_usd = float(risk_usd_target)
        eff_margin_usd = min(float(margin_usd), max(float(equity), 1.0))

    qty = min(eff_risk_usd / dist, eff_margin_usd * leverage / c) * (rev_size_mult if is_rev else 1.0) * tilt_mult * regime_risk_mult
    cost = 2 * (qty * c * fee_pct_side / 100 + fee_usd_side + slip_ticks * mintick * qty)
    risk_usd = qty * dist
    cost_pct = (cost / risk_usd) * 100 if risk_usd > 0 else 999.0
    if use_cost_filter and cost_pct > max_cost_pct:
        return {"signal": None, "context": context, "reason": f"{side} skipped: Cost {cost_pct:.1f}% > {max_cost_pct}%"}

    mem[side] = None
    reward_mult = rr_fixed if fixed_mode else (tp1_pct / 100.0 * tp1_r + (100 - tp1_pct) / 100.0 * tp2_r)
    tp_pct = abs((tp2 if fixed_mode else tp1) - c) / c * 100
    return {
        "signal": {
            "side": side, "score": sc, "triggers": trigs, "entry": c, "sl": sl, "tp1": tp1, "tp2": tp2,
            "sl_pct": sl_pct, "tp_pct": tp_pct, "qty": qty, "risk_usd": risk_usd,
            "reward_usd": risk_usd * reward_mult, "cost_pct": cost_pct,
            "exit_mode": exit_mode, "atr": a, "tilt_mult": tilt_mult,
            "regime_risk_mult": regime_risk_mult, "sizing_mode": sizing_mode,
        },
        "context": context,
        "reason": "SIGNAL",
    }
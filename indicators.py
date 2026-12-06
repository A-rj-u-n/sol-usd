import numpy as np
import pandas as pd


# ═══════════════════════════ INDICATORS (TradingView-Matched) ═══════════════════════════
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


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return rma(tr, length)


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

    direction = np.ones(len(df), dtype=int)  # 1 = bearish, -1 = bullish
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


def linreg_slope(series: pd.Series, length: int = 100) -> float:
    y = series.iloc[-length:].to_numpy()
    slope, _ = np.polyfit(np.arange(length), y, 1)
    return float(slope)


def percentrank(series: pd.Series, length: int = 100) -> float:
    window = series.iloc[-length:].to_numpy()
    return float(np.sum(window[:-1] <= window[-1]) / (length - 1) * 100)


def compute_htf_context(df: pd.DataFrame) -> tuple[int, float]:
    e1 = ema(df["close"], 20).iloc[-1]
    e2 = ema(df["close"], 50).iloc[-1]
    c = df["close"].iloc[-1]
    r = rsi(df["close"], 14).iloc[-1]
    direction = 1 if (c > e1 and e1 > e2) else (-1 if (c < e1 and e1 < e2) else 0)
    return direction, float(r)


# ═══════════════════════════ SIGNAL EVALUATION ═══════════════════════════
def evaluate_bar(
    df_15m: pd.DataFrame,
    dir1: int,
    rsi1: float,
    dir2: int,
    config: dict,
) -> dict:
    """
    Evaluates the latest closed 15m bar.
    Returns a dict with 'signal' (dict or None) and 'reason' (status log string).
    """
    strat = config.get("strategy", {})
    risk = config.get("risk", {})

    min_score = strat.get("min_score", 6)
    enabled_triggers = set(strat.get("enabled_triggers", ["PB", "BO", "ST", "MC"]))
    atr_rank_lo = strat.get("atr_rank_lo", 15.0)
    atr_rank_hi = strat.get("atr_rank_hi", 95.0)
    room_atr = strat.get("room_atr", 1.5)
    adx_min = strat.get("adx_min", 18.0)
    bo_vol_mult = strat.get("bo_vol_mult", 1.5)
    htf_rsi_max = strat.get("htf_rsi_max", 70.0)
    swing_len = strat.get("swing_len", 10)
    min_stop_atr = strat.get("min_stop_atr", 0.8)
    max_stop_atr = strat.get("max_stop_atr", 2.5)

    leverage = risk.get("leverage", 10)
    rr_fixed = risk.get("rr_fixed", 3.0)
    risk_usd_target = risk.get("risk_usd", 2.0)
    margin_usd = risk.get("margin_usd", 10.0)
    max_stop_pct = risk.get("max_stop_pct", 3.5)
    liq_safety = risk.get("liq_safety", 0.6)
    fee_pct_side = risk.get("fee_pct_side", 0.05)
    slip_ticks = risk.get("slip_ticks", 2)
    mintick = risk.get("mintick", 0.001)
    use_cost_filter = risk.get("use_cost_filter", True)
    max_cost_pct = risk.get("max_cost_pct", 25.0)

    emaF = ema(df_15m["close"], 21)
    emaM = ema(df_15m["close"], 50)
    emaS = ema(df_15m["close"], 200)
    rsi15 = rsi(df_15m["close"], 14)
    atr15 = atr(df_15m, 14)
    diP, diM, adx15 = dmi_adx(df_15m, 14)
    volMA = df_15m["volume"].rolling(20).mean()
    macdL = ema(df_15m["close"], 12) - ema(df_15m["close"], 26)
    macdSg = ema(macdL, 9)
    stDir = supertrend_dir(df_15m, 3.0, 10)

    c, o = float(df_15m["close"].iloc[-1]), float(df_15m["open"].iloc[-1])
    c_p = float(df_15m["close"].iloc[-2])
    v = float(df_15m["volume"].iloc[-1])
    a = float(atr15.iloc[-1])

    # Volatility regime gate
    atr_rank = percentrank(atr15, 100)
    if not (atr_rank_lo <= atr_rank <= atr_rank_hi):
        return {
            "signal": None,
            "reason": f"Skipped: ATR rank {atr_rank:.1f} outside [{atr_rank_lo}, {atr_rank_hi}]",
        }

    # Lookbacks
    hi50p = df_15m["high"].iloc[-51:-1].max()
    lo50p = df_15m["low"].iloc[-51:-1].min()
    mid50 = (df_15m["high"].iloc[-50:].max() + df_15m["low"].iloc[-50:].min()) / 2
    hi100p = df_15m["high"].iloc[-101:-1].max()
    lo100p = df_15m["low"].iloc[-101:-1].min()
    slope = linreg_slope(df_15m["close"], 100)

    roomL = (c > hi100p) or ((hi100p - c) >= room_atr * a)
    roomS = (c < lo100p) or ((c - lo100p) >= room_atr * a)
    volSup = v > volMA.iloc[-1]
    trend15 = (
        1
        if (emaF.iloc[-1] > emaM.iloc[-1] and c > emaS.iloc[-1])
        else (-1 if (emaF.iloc[-1] < emaM.iloc[-1] and c < emaS.iloc[-1]) else 0)
    )

    # Confluence Scores (max 9)
    scoreL = sum(
        [
            trend15 == 1,
            dir1 == 1,
            dir2 == 1,
            48 < rsi15.iloc[-1] < 70,
            adx15.iloc[-1] > adx_min and diP.iloc[-1] > diM.iloc[-1],
            volSup,
            slope > 0,
            roomL,
            c > mid50,
        ]
    )
    scoreS = sum(
        [
            trend15 == -1,
            dir1 == -1,
            dir2 == -1,
            30 < rsi15.iloc[-1] < 52,
            adx15.iloc[-1] > adx_min and diM.iloc[-1] > diP.iloc[-1],
            volSup,
            slope < 0,
            roomS,
            c < mid50,
        ]
    )

    # 4 Active Triggers (PB, BO, ST, MC)
    t1L = (
        (c_p <= emaF.iloc[-2] and c > emaF.iloc[-1])
        and emaF.iloc[-1] > emaM.iloc[-1] > emaS.iloc[-1]
        and c > o
    )
    t1S = (
        (c_p >= emaF.iloc[-2] and c < emaF.iloc[-1])
        and emaF.iloc[-1] < emaM.iloc[-1] < emaS.iloc[-1]
        and c < o
    )
    t2L = c > hi50p and v > volMA.iloc[-1] * bo_vol_mult and (c - o) > a * 0.4
    t2S = c < lo50p and v > volMA.iloc[-1] * bo_vol_mult and (o - c) > a * 0.4
    t3L = (stDir.iloc[-1] - stDir.iloc[-2]) < 0
    t3S = (stDir.iloc[-1] - stDir.iloc[-2]) > 0
    t4L = (
        (macdL.iloc[-2] <= macdSg.iloc[-2] and macdL.iloc[-1] > macdSg.iloc[-1])
        and macdL.iloc[-1] < 0
        and c > emaS.iloc[-1]
    )
    t4S = (
        (macdL.iloc[-2] >= macdSg.iloc[-2] and macdL.iloc[-1] < macdSg.iloc[-1])
        and macdL.iloc[-1] > 0
        and c < emaS.iloc[-1]
    )

    mtfOkL = dir1 == 1 and dir2 == 1
    mtfOkS = dir1 == -1 and dir2 == -1
    htfOkL = rsi1 < htf_rsi_max
    htfOkS = rsi1 > (100 - htf_rsi_max)

    long_trigs = [
        name for name, cond in [("PB", t1L), ("BO", t2L), ("ST", t3L), ("MC", t4L)]
        if cond and name in enabled_triggers
    ]
    short_trigs = [
        name for name, cond in [("PB", t1S), ("BO", t2S), ("ST", t3S), ("MC", t4S)]
        if cond and name in enabled_triggers
    ]

    side = None
    if long_trigs and scoreL >= min_score and mtfOkL and htfOkL:
        side, sc, trigs = "LONG", scoreL, " ".join(long_trigs)
        swing_lo = float(df_15m["low"].iloc[-swing_len:].min())
        dist = min(max(c - swing_lo + 0.2 * a, min_stop_atr * a), max_stop_atr * a)
        sl, tp = c - dist, c + dist * rr_fixed
    elif short_trigs and scoreS >= min_score and mtfOkS and htfOkS:
        side, sc, trigs = "SHORT", scoreS, " ".join(short_trigs)
        swing_hi = float(df_15m["high"].iloc[-swing_len:].max())
        dist = min(max(swing_hi - c + 0.2 * a, min_stop_atr * a), max_stop_atr * a)
        sl, tp = c + dist, c - dist * rr_fixed

    if not side:
        return {
            "signal": None,
            "reason": f"No signal | 15m/1h/4h: {trend15}/{dir1}/{dir2} | L:{scoreL}/9 S:{scoreS}/9",
        }

    # Stop & Cost Filters
    stop_limit_pct = min(max_stop_pct, liq_safety * 100 / leverage)
    sl_pct = dist / c * 100
    if sl_pct > stop_limit_pct:
        return {
            "signal": None,
            "reason": f"{side} skipped: SL {sl_pct:.2f}% > max {stop_limit_pct:.2f}%",
        }

    qty = min(risk_usd_target / dist, margin_usd * leverage / c)
    cost = 2 * (qty * c * fee_pct_side / 100 + slip_ticks * mintick * qty)
    risk_usd = qty * dist
    cost_pct = (cost / risk_usd) * 100
    if use_cost_filter and cost_pct > max_cost_pct:
        return {
            "signal": None,
            "reason": f"{side} skipped: Cost {cost_pct:.1f}% > {max_cost_pct}%",
        }

    tp_pct = abs(tp - c) / c * 100
    return {
        "signal": {
            "side": side,
            "score": int(sc),
            "triggers": trigs,
            "entry": c,
            "sl": sl,
            "tp": tp,
            "sl_pct": sl_pct,
            "tp_pct": tp_pct,
            "qty": qty,
            "risk_usd": risk_usd,
            "cost_pct": cost_pct,
        },
        "reason": "SIGNAL",
    }
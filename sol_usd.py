import os
import sys
import json
import time
import math
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# ═══════════════════════════ CONFIGURATION ═══════════════════════════
# Replace these with your values (or set them as environment variables)
TELEGRAM_TOKEN   = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

SYMBOL          = "SOL-USDT"
MARGIN_USD      = 10.0
LEVERAGE        = 10.0
RISK_USD        = 5.0
RR_FIXED        = 3.0       # 1:3 Risk-to-Reward
MAX_STOP_PCT    = 2.0       # Max stop distance (%)
LIQ_SAFETY      = 0.5       # Stop must be within half distance to liquidation

MIN_SCORE       = 6         # Confluence threshold (max 9)
HTF_RSI_MAX     = 75        # Block longs if 1h RSI >= 75 (shorts <= 25)
ATR_RANK_LO     = 20        # Min ATR percentile
ATR_RANK_HI     = 95        # Max ATR percentile

# Discipline rules (saved to bot_state.json)
MAX_TRADES_DAY  = 5         # Max alerts per UTC day
COOLDOWN_BARS   = 5         # 5 x 15m = 75 minutes after an alert
STATE_FILE      = "bot_state.json"

# Cost filter (matches your chart: off by default, still shown in alert text)
USE_COST_FILTER = False
FEE_PCT_SIDE    = 0.05      # BingX taker fee (%)
SLIP_TICKS      = 3
MINTICK         = 0.001     # SOL-USDT tick size on BingX
MAX_COST_PCT    = 15.0

SWING_LEN       = 10
MIN_STOP_ATR    = 1.0
MAX_STOP_ATR    = 3.0
BO_VOL_MULT     = 1.3
ROOM_ATR        = 1.5
ADX_MIN         = 20

# ═══════════════════════════ STATE MANAGEMENT ═══════════════════════════
def load_state() -> dict:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            st = json.load(f)
        if st.get("day") != today:
            st["day"] = today
            st["alerts_today"] = 0
        return st
    return {"day": today, "alerts_today": 0, "last_alert_ts": 0}

def save_state(st: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f, indent=2)

# ═══════════════════════════ BINGX DATA ═══════════════════════════
def fetch_klines(symbol: str, interval: str, limit: int = 350) -> pd.DataFrame:
    url = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    raw = []
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=15)
            r.raise_for_status()
            raw = r.json().get("data", [])
            if raw:
                break
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    if not raw:
        raise ValueError(f"Empty klines returned for {symbol} {interval}")

    if isinstance(raw[0], dict):
        df = pd.DataFrame(raw).rename(columns={"time": "ts"})
    else:
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume", "close_time"])

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["ts"] = df["ts"].astype(np.int64)
    df = df.sort_values("ts").reset_index(drop=True)

    # Drop the currently forming candle so signals only evaluate on CLOSED bars
    return df.iloc[:-1].reset_index(drop=True)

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
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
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
    final_upper = upper.to_numpy(copy = True)
    final_lower = lower.to_numpy(copy = True)
    close = df["close"].to_numpy()

    for i in range(1, len(df)):
        final_lower[i] = lower.iloc[i] if (lower.iloc[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]) else final_lower[i - 1]
        final_upper[i] = upper.iloc[i] if (upper.iloc[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]) else final_upper[i - 1]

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

# ═══════════════════════════ STRATEGY ENGINE ═══════════════════════════
def get_htf_context(interval: str):
    df = fetch_klines(SYMBOL, interval, limit=250)
    e1 = ema(df["close"], 20).iloc[-1]
    e2 = ema(df["close"], 50).iloc[-1]
    c  = df["close"].iloc[-1]
    r  = rsi(df["close"], 14).iloc[-1]
    direction = 1 if (c > e1 and e1 > e2) else (-1 if (c < e1 and e1 < e2) else 0)
    return direction, float(r)

def send_telegram(message: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}, timeout=10)
    r.raise_for_status()

def evaluate_signal():
    now_str = datetime.now(timezone.utc).strftime("%H:%M")
    state = load_state()

    # Daily trade limit check
    if state["alerts_today"] >= MAX_TRADES_DAY:
        print(f"[{now_str}] Locked: reached {MAX_TRADES_DAY} alerts today.")
        return

    # Fetch 15m, 1h, 4h (1.1s spacing to respect BingX 1 req/s rate limit)
    df = fetch_klines(SYMBOL, "15m", limit=1000)
    bar_ts = int(df["ts"].iloc[-1])

    # Cooldown check (5 bars x 15m = 4,500,000 ms)
    bars_since = (bar_ts - state["last_alert_ts"]) // (15 * 60 * 1000)
    if state["last_alert_ts"] > 0 and bars_since < COOLDOWN_BARS:
        print(f"[{now_str}] Cooldown active ({bars_since}/{COOLDOWN_BARS} bars since last alert).")
        return

    time.sleep(1.1)
    dir1, rsi1 = get_htf_context("1h")
    time.sleep(1.1)
    dir2, _    = get_htf_context("4h")

    # 15m Indicators
    emaF = ema(df["close"], 21)
    emaM = ema(df["close"], 50)
    emaS = ema(df["close"], 200)
    rsi15 = rsi(df["close"], 14)
    atr15 = atr(df, 14)
    diP, diM, adx15 = dmi_adx(df, 14)
    volMA = df["volume"].rolling(20).mean()
    macdL = ema(df["close"], 12) - ema(df["close"], 26)
    macdSg = ema(macdL, 9)
    stDir = supertrend_dir(df, 3.0, 10)

    c, o = df["close"].iloc[-1], df["open"].iloc[-1]
    c_p  = df["close"].iloc[-2]
    v    = df["volume"].iloc[-1]
    a    = atr15.iloc[-1]

    # Volatility regime gate
    atr_rank = percentrank(atr15, 100)
    if not (ATR_RANK_LO <= atr_rank <= ATR_RANK_HI):
        print(f"[{now_str}] Skipped: ATR rank {atr_rank:.1f} outside [{ATR_RANK_LO}, {ATR_RANK_HI}]")
        return

    # Lookbacks
    hi50p  = df["high"].iloc[-51:-1].max()
    lo50p  = df["low"].iloc[-51:-1].min()
    mid50  = (df["high"].iloc[-50:].max() + df["low"].iloc[-50:].min()) / 2
    hi100p = df["high"].iloc[-101:-1].max()
    lo100p = df["low"].iloc[-101:-1].min()
    slope  = linreg_slope(df["close"], 100)

    roomL  = (c > hi100p) or ((hi100p - c) >= ROOM_ATR * a)
    roomS  = (c < lo100p) or ((c - lo100p) >= ROOM_ATR * a)
    volSup = v > volMA.iloc[-1]
    trend15 = 1 if (emaF.iloc[-1] > emaM.iloc[-1] and c > emaS.iloc[-1]) else (-1 if (emaF.iloc[-1] < emaM.iloc[-1] and c < emaS.iloc[-1]) else 0)

    # Confluence Scores (max 9)
    scoreL = sum([
        trend15 == 1, dir1 == 1, dir2 == 1,
        48 < rsi15.iloc[-1] < 70,
        adx15.iloc[-1] > ADX_MIN and diP.iloc[-1] > diM.iloc[-1],
        volSup, slope > 0, roomL, c > mid50
    ])
    scoreS = sum([
        trend15 == -1, dir1 == -1, dir2 == -1,
        30 < rsi15.iloc[-1] < 52,
        adx15.iloc[-1] > ADX_MIN and diM.iloc[-1] > diP.iloc[-1],
        volSup, slope < 0, roomS, c < mid50
    ])

    # 4 Active Triggers (PB, BO, ST, MC)
    t1L = (c_p <= emaF.iloc[-2] and c > emaF.iloc[-1]) and emaF.iloc[-1] > emaM.iloc[-1] > emaS.iloc[-1] and c > o
    t1S = (c_p >= emaF.iloc[-2] and c < emaF.iloc[-1]) and emaF.iloc[-1] < emaM.iloc[-1] < emaS.iloc[-1] and c < o
    t2L = c > hi50p and v > volMA.iloc[-1] * BO_VOL_MULT and (c - o) > a * 0.4
    t2S = c < lo50p and v > volMA.iloc[-1] * BO_VOL_MULT and (o - c) > a * 0.4
    t3L = (stDir.iloc[-1] - stDir.iloc[-2]) < 0
    t3S = (stDir.iloc[-1] - stDir.iloc[-2]) > 0
    t4L = (macdL.iloc[-2] <= macdSg.iloc[-2] and macdL.iloc[-1] > macdSg.iloc[-1]) and macdL.iloc[-1] < 0 and c > emaS.iloc[-1]
    t4S = (macdL.iloc[-2] >= macdSg.iloc[-2] and macdL.iloc[-1] < macdSg.iloc[-1]) and macdL.iloc[-1] > 0 and c < emaS.iloc[-1]

    mtfOkL = (dir1 == 1 and dir2 == 1)
    mtfOkS = (dir1 == -1 and dir2 == -1)
    htfOkL = rsi1 < HTF_RSI_MAX
    htfOkS = rsi1 > (100 - HTF_RSI_MAX)

    long_trigs  = [name for name, cond in [("PB", t1L), ("BO", t2L), ("ST", t3L), ("MC", t4L)] if cond]
    short_trigs = [name for name, cond in [("PB", t1S), ("BO", t2S), ("ST", t3S), ("MC", t4S)] if cond]

    side = None
    if long_trigs and scoreL >= MIN_SCORE and mtfOkL and htfOkL:
        side, sc, trigs = "BUY", scoreL, " ".join(long_trigs)
        swing_lo = df["low"].iloc[-SWING_LEN:].min()
        dist = min(max(c - swing_lo + 0.2 * a, MIN_STOP_ATR * a), MAX_STOP_ATR * a)
        sl, tp = c - dist, c + dist * RR_FIXED
    elif short_trigs and scoreS >= MIN_SCORE and mtfOkS and htfOkS:
        side, sc, trigs = "SELL", scoreS, " ".join(short_trigs)
        swing_hi = df["high"].iloc[-SWING_LEN:].max()
        dist = min(max(swing_hi - c + 0.2 * a, MIN_STOP_ATR * a), MAX_STOP_ATR * a)
        sl, tp = c + dist, c - dist * RR_FIXED

    if not side:
        print(f"[{now_str}] No signal | 15m/1h/4h: {trend15}/{dir1}/{dir2} | L:{scoreL}/9 S:{scoreS}/9 | Today: {state['alerts_today']}/{MAX_TRADES_DAY}")
        return

    # Stop & Cost Filters
    stop_limit_pct = min(MAX_STOP_PCT, LIQ_SAFETY * 100 / LEVERAGE)
    sl_pct = dist / c * 100
    if sl_pct > stop_limit_pct:
        print(f"[{now_str}] {side} skipped: SL {sl_pct:.2f}% > max {stop_limit_pct:.2f}%")
        return

    qty = min(RISK_USD / dist, MARGIN_USD * LEVERAGE / c)
    cost = 2 * (qty * c * FEE_PCT_SIDE / 100 + SLIP_TICKS * MINTICK * qty)
    risk_usd = qty * dist
    cost_pct = (cost / risk_usd) * 100
    if USE_COST_FILTER and cost_pct > MAX_COST_PCT:
        print(f"[{now_str}] {side} skipped: Cost {cost_pct:.1f}% > {MAX_COST_PCT}%")
        return

    # Update state & send alert
    state["alerts_today"] += 1
    state["last_alert_ts"] = bar_ts
    save_state(state)

    tp_pct = abs(tp - c) / c * 100
    emoji = "🟢" if side == "LONG" else "🔴"
    bar = "█" * int(sc) + "░" * (9 - int(sc))
    msg = (
        f"{emoji} <b>{side} {SYMBOL}</b>\n"
        f"<code>{trigs}</code> • Score: <b>{sc}/9</b> <code>{bar}</code>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> <code>{c:.3f}</code>\n"
        f"🛑 <b>SL:</b> <code>{sl:.3f}</code> (-{sl_pct:.2f}%)\n"
        f"🎯 <b>TP:</b> <code>{tp:.3f}</code> (+{tp_pct:.2f}%)\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📦 <b>Qty:</b> <code>{qty:.3f}</code> SOL\n"
        f"💵 <b>Notional:</b> ${qty*c:.2f} | <b>Margin:</b> ${qty*c/LEVERAGE:.2f}\n"
        f"⚖️ <b>Risk:</b> ${risk_usd:.2f} → <b>Reward:</b> ${risk_usd*RR_FIXED:.2f}\n"
        f"🧾 <b>Fees:</b> ~{cost_pct:.0f}% of risk • Alert <b>{state['alerts_today']}/{MAX_TRADES_DAY}</b>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"<i>⏱ 1 trade at a time • 24h time stop</i>"
    )
    print(msg)
    send_telegram(msg)

# ═══════════════════════════ MAIN ═══════════════════════════
if __name__ == "__main__":
    if "--once" in sys.argv:
        evaluate_signal()
    else:
        print(f"Started SOL MTF Confluence Engine v4 scanner on {SYMBOL} (15m)...")
        while True:
            now = time.time()
            next_run = (math.floor(now / 900) + 1) * 900 + 3
            time.sleep(max(1, next_run - now))
            try:
                evaluate_signal()
            except Exception as e:
                print(f"Error: {e}")

import csv
import os
from datetime import datetime, timezone
import pandas as pd

TRADES_FILE = "trades.csv"
COLUMNS = [
    "signal_id",
    "timestamp_utc",
    "symbol",
    "side",
    "trigger",
    "score",
    "entry",
    "sl",
    "tp",
    "sl_pct",
    "tp_pct",
    "qty",
    "status",
    "exit_price",
    "exit_time_utc",
    "r_multiple",
]


def _ensure_file() -> None:
    if not os.path.exists(TRADES_FILE):
        with open(TRADES_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)


def log_signal(
    symbol: str,
    side: str,
    trigger: str,
    score: int,
    entry: float,
    sl: float,
    tp: float,
    sl_pct: float,
    tp_pct: float,
    qty: float,
    bar_ts_ms: int,
) -> str:
    """Appends a new OPEN signal to trades.csv and returns its signal_id."""
    _ensure_file()
    dt = datetime.fromtimestamp(bar_ts_ms / 1000, tz=timezone.utc)
    ts_iso = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    signal_id = f"{symbol}_{bar_ts_ms}"

    row = {
        "signal_id": signal_id,
        "timestamp_utc": ts_iso,
        "symbol": symbol,
        "side": side,
        "trigger": trigger,
        "score": int(score),
        "entry": round(entry, 4),
        "sl": round(sl, 4),
        "tp": round(tp, 4),
        "sl_pct": round(sl_pct, 2),
        "tp_pct": round(tp_pct, 2),
        "qty": round(qty, 4),
        "status": "OPEN",
        "exit_price": "",
        "exit_time_utc": "",
        "r_multiple": "",
    }

    with open(TRADES_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writerow(row)

    return signal_id


def grade_open_trades(
    symbol: str,
    df_15m: pd.DataFrame,
    time_stop_hours: int = 24,
) -> list[dict]:
    """
    Checks OPEN trades for `symbol` against closed 15m candles in `df_15m`.
    Updates trades.csv in place and returns a list of newly closed trades.
    """
    if not os.path.exists(TRADES_FILE) or df_15m.empty:
        return []

    with open(TRADES_FILE, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return []

    closed_now = []
    modified = False
    time_stop_ms = time_stop_hours * 3600 * 1000

    for row in rows:
        if row["status"] != "OPEN" or row["symbol"] != symbol:
            continue

        entry_dt = datetime.strptime(row["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        entry_ts_ms = int(entry_dt.timestamp() * 1000)

        entry = float(row["entry"])
        sl = float(row["sl"])
        tp = float(row["tp"])
        side = row["side"]
        risk = abs(entry - sl)
        if risk == 0:
            continue

        # Only inspect closed candles strictly after the signal bar
        future_bars = df_15m[df_15m["ts"] > entry_ts_ms]
        for _, bar in future_bars.iterrows():
            bar_ts = int(bar["ts"])
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])

            outcome = None
            exit_price = None

            if side == "LONG":
                if low <= sl:
                    outcome, exit_price = "SL_HIT", sl
                elif high >= tp:
                    outcome, exit_price = "TP_HIT", tp
            else:  # SHORT
                if high >= sl:
                    outcome, exit_price = "SL_HIT", sl
                elif low <= tp:
                    outcome, exit_price = "TP_HIT", tp

            if outcome is None and (bar_ts - entry_ts_ms) >= time_stop_ms:
                outcome, exit_price = "TIME_STOP", close

            if outcome is not None:
                if side == "LONG":
                    r_mult = (exit_price - entry) / risk
                else:
                    r_mult = (entry - exit_price) / risk

                exit_iso = datetime.fromtimestamp(bar_ts / 1000, tz=timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                row["status"] = outcome
                row["exit_price"] = f"{exit_price:.4f}"
                row["exit_time_utc"] = exit_iso
                row["r_multiple"] = f"{r_mult:.2f}"
                modified = True
                closed_now.append(dict(row))
                break

    if modified:
        with open(TRADES_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    return closed_now
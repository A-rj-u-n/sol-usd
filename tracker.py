import csv
import os
from datetime import datetime, timezone
import pandas as pd

import indicators

TRADES_FILE = "trades.csv"
COLUMNS = [
    "signal_id", "timestamp_utc", "symbol", "side", "trigger", "score",
    "entry", "sl", "tp1", "tp2", "sl_pct", "tp_pct", "qty", "risk_usd",
    "exit_mode", "tp1_hit", "be_done", "status", "exit_price", "exit_time_utc",
    "pnl_usd", "r_multiple",
]


def _ensure_file() -> None:
    if not os.path.exists(TRADES_FILE):
        with open(TRADES_FILE, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNS)


def _read_rows() -> list[dict]:
    if not os.path.exists(TRADES_FILE):
        return []
    with open(TRADES_FILE, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_rows(rows: list[dict]) -> None:
    with open(TRADES_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in COLUMNS})


def get_open_trade(symbol: str) -> dict | None:
    for r in reversed(_read_rows()):
        if r.get("symbol") == symbol and r.get("status") == "OPEN":
            return r
    return None


def log_signal(sig: dict, symbol: str, bar_ts_ms: int) -> str:
    _ensure_file()
    dt = datetime.fromtimestamp(bar_ts_ms / 1000, tz=timezone.utc)
    signal_id = f"{symbol}_{bar_ts_ms}"
    row = {
        "signal_id": signal_id,
        "timestamp_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": symbol,
        "side": sig["side"],
        "trigger": sig["triggers"],
        "score": int(sig["score"]),
        "entry": f"{sig['entry']:.4f}",
        "sl": f"{sig['sl']:.4f}",
        "tp1": f"{sig['tp1']:.4f}",
        "tp2": f"{sig['tp2']:.4f}",
        "sl_pct": f"{sig['sl_pct']:.2f}",
        "tp_pct": f"{sig['tp_pct']:.2f}",
        "qty": f"{sig['qty']:.4f}",
        "risk_usd": f"{sig['risk_usd']:.2f}",
        "exit_mode": sig["exit_mode"],
        "tp1_hit": "0",
        "be_done": "0",
        "status": "OPEN",
        "exit_price": "",
        "exit_time_utc": "",
        "pnl_usd": "",
        "r_multiple": "",
    }
    rows = _read_rows()
    rows.append(row)
    _write_rows(rows)
    return signal_id


def grade_open_trades(symbol: str, df_15m: pd.DataFrame, risk_cfg: dict) -> tuple[list[dict], list[dict]]:
    """Returns (closed_now, events) where events are TP1 or Fixed-BE notifications."""
    rows = _read_rows()
    if not rows or df_15m.empty:
        return [], []

    max_bars = risk_cfg.get("max_bars", 96)
    be_at_r = risk_cfg.get("be_at_r", 0.0)
    tp1_pct = risk_cfg.get("tp1_pct", 60) / 100.0
    be_buf = risk_cfg.get("be_buf", 0.1) / 100.0
    trail_mult = risk_cfg.get("trail_mult", 2.0)
    fee_pct = risk_cfg.get("fee_pct_side", 0.05) / 100.0
    fee_usd = risk_cfg.get("fee_usd_side", 0.0)
    slip_px = risk_cfg.get("slip_ticks", 3) * risk_cfg.get("mintick", 0.001)

    atr_series = indicators.atr(df_15m, 14)
    closed_now, events = [], []
    modified = False

    for row in rows:
        if row.get("status") != "OPEN" or row.get("symbol") != symbol:
            continue

        entry_dt = datetime.strptime(row["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        entry_ts_ms = int(entry_dt.timestamp() * 1000)
        entry = float(row["entry"])
        sl = float(row["sl"])
        tp1 = float(row.get("tp1") or row.get("tp", entry))
        tp2 = float(row.get("tp2") or row.get("tp", entry))
        qty = float(row["qty"])
        side = row["side"]
        fixed_mode = row.get("exit_mode", "Fixed R:R") == "Fixed R:R"
        tp1_done = row.get("tp1_hit", "0") == "1"
        be_done = row.get("be_done", "0") == "1"
        risk_usd = float(row.get("risk_usd") or 0.0)
        risk_dist = (risk_usd / qty) if (qty > 0 and risk_usd > 0) else abs(entry - sl)
        if risk_dist == 0:
            continue

        future_idx = df_15m.index[df_15m["ts"] > entry_ts_ms]
        for bars_elapsed, idx in enumerate(future_idx, start=1):
            bar = df_15m.loc[idx]
            bar_ts = int(bar["ts"])
            high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
            a = float(atr_series.loc[idx])
            outcome, exit_price = None, None

            if fixed_mode:
                if side == "LONG":
                    if low <= sl:
                        outcome, exit_price = ("BE_HIT" if be_done else "SL_HIT"), sl
                    elif high >= tp2:
                        outcome, exit_price = "TP_HIT", tp2
                    elif be_at_r > 0 and not be_done and high >= entry + risk_dist * be_at_r:
                        be_done = True
                        sl = max(sl, entry * (1 + be_buf))
                        row["be_done"], row["sl"] = "1", f"{sl:.4f}"
                        modified = True
                        events.append({"type": "BE", "symbol": symbol, "side": side, "be_at_r": be_at_r, "sl": sl})
                else:
                    if high >= sl:
                        outcome, exit_price = ("BE_HIT" if be_done else "SL_HIT"), sl
                    elif low <= tp2:
                        outcome, exit_price = "TP_HIT", tp2
                    elif be_at_r > 0 and not be_done and low <= entry - risk_dist * be_at_r:
                        be_done = True
                        sl = min(sl, entry * (1 - be_buf))
                        row["be_done"], row["sl"] = "1", f"{sl:.4f}"
                        modified = True
                        events.append({"type": "BE", "symbol": symbol, "side": side, "be_at_r": be_at_r, "sl": sl})
            else:
                if side == "LONG":
                    if low <= sl:
                        outcome, exit_price = ("BE_TRAIL" if tp1_done else "SL_HIT"), sl
                    elif not tp1_done and high >= tp1:
                        tp1_done = True
                        sl = max(sl, entry * (1 + be_buf))
                        row["tp1_hit"], row["sl"] = "1", f"{sl:.4f}"
                        modified = True
                        events.append({"type": "TP1", "symbol": symbol, "side": side, "price": tp1, "sl": sl})
                    if outcome is None and high >= tp2:
                        outcome, exit_price = "TP2_HIT", tp2
                    elif outcome is None and tp1_done and trail_mult > 0:
                        sl = max(sl, entry * (1 + be_buf), close - a * trail_mult)
                        row["sl"] = f"{sl:.4f}"
                        modified = True
                else:
                    if high >= sl:
                        outcome, exit_price = ("BE_TRAIL" if tp1_done else "SL_HIT"), sl
                    elif not tp1_done and low <= tp1:
                        tp1_done = True
                        sl = min(sl, entry * (1 - be_buf))
                        row["tp1_hit"], row["sl"] = "1", f"{sl:.4f}"
                        modified = True
                        events.append({"type": "TP1", "symbol": symbol, "side": side, "price": tp1, "sl": sl})
                    if outcome is None and low <= tp2:
                        outcome, exit_price = "TP2_HIT", tp2
                    elif outcome is None and tp1_done and trail_mult > 0:
                        sl = min(sl, entry * (1 - be_buf), close + a * trail_mult)
                        row["sl"] = f"{sl:.4f}"
                        modified = True

            if outcome is None and max_bars > 0 and bars_elapsed >= max_bars:
                outcome, exit_price = "TIME_STOP", close

            if outcome is not None:
                sgn = 1 if side == "LONG" else -1
                if not fixed_mode and tp1_done:
                    gross = sgn * ((tp1 - entry) * qty * tp1_pct + (exit_price - entry) * qty * (1 - tp1_pct))
                else:
                    gross = sgn * (exit_price - entry) * qty
                fees = 2 * (qty * entry * fee_pct + fee_usd + slip_px * qty)
                net_pnl = gross - fees
                r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0

                row["status"] = outcome
                row["exit_price"] = f"{exit_price:.4f}"
                row["exit_time_utc"] = datetime.fromtimestamp(bar_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                row["pnl_usd"] = f"{net_pnl:.2f}"
                row["r_multiple"] = f"{r_mult:.2f}"
                modified = True
                closed_now.append(dict(row))
                break

    if modified:
        _write_rows(rows)
    return closed_now, events


def compute_stats(initial_capital: float = 50.0) -> tuple[dict, dict]:
    rows = [r for r in _read_rows() if r.get("status") != "OPEN"]
    overall = {
        "n": 0, "wins": 0, "losses": 0, "be": 0, "gw": 0.0, "gl": 0.0,
        "max_streak": 0, "tp": 0, "sl": 0, "other": 0, "total_r": 0.0, "net": 0.0,
    }
    by_trig = {k: {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0} for k in ["PB", "BO", "ST", "MC", "RV", "SQ", "AV", "RB"]}
    cur_streak = 0

    for r in rows:
        pnl = float(r.get("pnl_usd") or 0.0)
        rm = float(r.get("r_multiple") or 0.0)
        st = r.get("status", "")
        overall["n"] += 1
        overall["total_r"] += rm
        if pnl > 0:
            overall["wins"] += 1
            overall["gw"] += pnl
            cur_streak = 0
        elif pnl < 0:
            overall["losses"] += 1
            overall["gl"] += -pnl
            cur_streak += 1
            overall["max_streak"] = max(overall["max_streak"], cur_streak)
        else:
            overall["be"] += 1

        if "TP" in st:
            overall["tp"] += 1
        elif "SL" in st:
            overall["sl"] += 1
        else:
            overall["other"] += 1

        first_trig = (r.get("trigger") or "RV").split()[0]
        if first_trig in by_trig:
            t = by_trig[first_trig]
            t["n"] += 1
            if pnl > 0:
                t["wins"] += 1
                t["gw"] += pnl
            elif pnl < 0:
                t["gl"] += -pnl

    overall["net"] = overall["gw"] - overall["gl"]
    overall["net_pct"] = overall["net"] / initial_capital * 100 if initial_capital > 0 else 0.0
    overall["wr"] = overall["wins"] / overall["n"] * 100 if overall["n"] > 0 else 0.0
    overall["pf"] = overall["gw"] / overall["gl"] if overall["gl"] > 0 else (99.0 if overall["gw"] > 0 else 0.0)
    overall["exp_r"] = overall["total_r"] / overall["n"] if overall["n"] > 0 else 0.0
    return overall, by_trig
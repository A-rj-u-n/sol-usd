import csv
import os
import time
from datetime import datetime, timezone
import pandas as pd

import bingx_api
import execution
import indicators

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE = os.path.join(BASE_DIR, "trades.csv")
SHADOW_FILE = os.path.join(BASE_DIR, "shadow_signals.csv")

COLUMNS = [
    "signal_id", "timestamp_utc", "symbol", "side", "trigger", "score",
    "entry", "init_sl", "sl", "tp1", "tp2", "sl_pct", "tp_pct", "qty", "risk_usd",
    "exit_mode", "tp1_hit", "be_done", "last_graded_ts", "status",
    "exit_price", "exit_time_utc", "pnl_usd", "r_multiple",
    "bars_held", "mfe_r", "mae_r", "post_bars_tracked", "post_tp_max_r",
    "wick_out_to_tp", "sl_overshoot_atr", "autopsy_tag", "atr_at_entry",
    "exec_mode", "order_id",
]


def _ensure_file(path: str = TRADES_FILE) -> None:
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNS)


def _read_rows(path: str = TRADES_FILE) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in COLUMNS:
            if r.get(k) is None:
                r[k] = ""
        if not r.get("init_sl") and r.get("sl"):
            r["init_sl"] = r["sl"]
    return rows


def _write_rows(rows: list[dict], path: str = TRADES_FILE) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in COLUMNS})


def _parse_ts_ms(ts_str: str) -> int:
    if not ts_str:
        return 0
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return int(datetime.strptime(ts_str, fmt).replace(tzinfo=timezone.utc).timestamp() * 1000)
        except Exception:
            continue
    return 0


def get_open_trades(symbol: str | None = None) -> list[dict]:
    return [
        r for r in _read_rows(TRADES_FILE)
        if r.get("status") == "OPEN" and (symbol is None or r.get("symbol") == symbol)
    ]


def get_open_trade(symbol: str) -> dict | None:
    opens = get_open_trades(symbol)
    return opens[-1] if opens else None


def _build_signal_row(
    sig: dict,
    symbol: str,
    bar_ts_ms: int,
    exec_mode: str = "paper",
    order_id: str = "",
) -> dict:
    dt = datetime.fromtimestamp(bar_ts_ms / 1000, tz=timezone.utc)
    signal_id = f"{symbol}_{bar_ts_ms}_{sig.get('triggers', 'SIG').replace(' ', '_')}"
    return {
        "signal_id": signal_id,
        "timestamp_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": symbol,
        "side": sig["side"],
        "trigger": sig["triggers"],
        "score": int(sig.get("score", 0)),
        "entry": f"{sig['entry']:.4f}",
        "init_sl": f"{sig['sl']:.4f}",
        "sl": f"{sig['sl']:.4f}",
        "tp1": f"{sig.get('tp1', sig['tp2']):.4f}",
        "tp2": f"{sig['tp2']:.4f}",
        "sl_pct": f"{sig.get('sl_pct', 0.0):.2f}",
        "tp_pct": f"{sig.get('tp_pct', 0.0):.2f}",
        "qty": f"{sig['qty']:.4f}",
        "risk_usd": f"{sig['risk_usd']:.2f}",
        "exit_mode": sig.get("exit_mode", "Fixed R:R"),
        "tp1_hit": "0",
        "be_done": "0",
        "last_graded_ts": str(bar_ts_ms),
        "status": "OPEN",
        "exit_price": "", "exit_time_utc": "", "pnl_usd": "", "r_multiple": "",
        "bars_held": "0", "mfe_r": "0.00", "mae_r": "0.00",
        "post_bars_tracked": "0", "post_tp_max_r": "0.00",
        "wick_out_to_tp": "False", "sl_overshoot_atr": "0.00",
        "autopsy_tag": "", "atr_at_entry": f"{sig.get('atr', 0.5):.4f}",
        "exec_mode": exec_mode,
        "order_id": str(order_id or ""),
    }


def log_signal(
    sig: dict,
    symbol: str,
    bar_ts_ms: int,
    exec_mode: str = "paper",
    order_id: str = "",
) -> str:
    _ensure_file(TRADES_FILE)
    row = _build_signal_row(sig, symbol, bar_ts_ms, exec_mode=exec_mode, order_id=order_id)
    rows = _read_rows(TRADES_FILE)
    if any(r.get("signal_id") == row["signal_id"] for r in rows):
        return row["signal_id"]
    rows.append(row)
    _write_rows(rows, TRADES_FILE)
    return row["signal_id"]


def log_shadow_signal(sig: dict, symbol: str, bar_ts_ms: int) -> str:
    _ensure_file(SHADOW_FILE)
    row = _build_signal_row(sig, symbol, bar_ts_ms, exec_mode="shadow", order_id="")
    rows = _read_rows(SHADOW_FILE)
    if any(r.get("signal_id") == row["signal_id"] for r in rows):
        return row["signal_id"]
    rows.append(row)
    _write_rows(rows, SHADOW_FILE)
    return row["signal_id"]


def open_trade_with_execution(sig: dict, symbol: str, bar_ts_ms: int, config: dict) -> dict:
    """
    Executes on BingX (VST or Live) when execution.enabled is True, fetches the actual fill,
    and logs to trades.csv with exec_mode + order_id. Falls back to paper when disabled.
    """
    exec_cfg = config.get("execution", {})
    if not exec_cfg.get("enabled", False):
        sig_id = log_signal(sig, symbol, bar_ts_ms, exec_mode="paper", order_id="")
        return {"ok": True, "mode": "paper", "order_id": "", "signal_id": sig_id, "sig": sig, "msg": "Paper logged"}

    mode = exec_cfg.get("mode", "vst").lower()
    test_only = bool(exec_cfg.get("test_only", False))

    # Prevent same-side Hedge Mode merging while an exchange trade on that side is already open
    open_ex = [
        t for t in get_open_trades(symbol)
        if t.get("exec_mode") in ("vst", "live") and t.get("side", "").upper() == sig["side"].upper()
    ]
    if open_ex:
        return {
            "ok": False,
            "mode": mode,
            "code": -10,
            "msg": f"Same-side {sig['side']} already open on BingX ({open_ex[0]['signal_id']})",
        }

    res = execution.place_bracket_order(symbol, sig, config, test_only=test_only)
    if not res.get("ok"):
        return {
            "ok": False,
            "mode": mode,
            "code": res.get("code"),
            "msg": res.get("msg", "BingX order rejected"),
        }

    raw_data = res.get("data") or {}
    order_data = raw_data.get("order", raw_data) if isinstance(raw_data, dict) else {}
    order_id = str(order_data.get("orderId") or order_data.get("orderID") or "")
    sub = res.get("submitted", {})

    filled_qty = float(sub.get("qty") or sig["qty"])
    fill_px = float(order_data.get("avgPrice") or 0)

    if not test_only and order_id and fill_px <= 0:
        time.sleep(0.4)
        q_res = execution.get_order(symbol, order_id, exec_cfg)
        if q_res.get("ok"):
            q_raw = q_res.get("data") or {}
            od = q_raw.get("order", q_raw) if isinstance(q_raw, dict) else {}
            if float(od.get("avgPrice") or 0) > 0:
                fill_px = float(od["avgPrice"])
            if float(od.get("executedQty") or 0) > 0:
                filled_qty = float(od["executedQty"])

    actual_sig = dict(sig)
    actual_sig["qty"] = filled_qty
    if fill_px > 0:
        actual_sig["entry"] = fill_px
    if sub.get("sl"):
        actual_sig["sl"] = float(sub["sl"])
    if sub.get("tp"):
        actual_sig["tp2"] = float(sub["tp"])
        if actual_sig.get("exit_mode") == "Fixed R:R":
            actual_sig["tp1"] = float(sub["tp"])
    actual_sig["risk_usd"] = round(filled_qty * abs(actual_sig["entry"] - actual_sig["sl"]), 2)

    # Dry-run /order/test does not open a real exchange position, so grade it as paper
    logged_mode = "paper" if test_only else mode
    sig_id = log_signal(actual_sig, symbol, bar_ts_ms, exec_mode=logged_mode, order_id=order_id)
    return {
        "ok": True,
        "mode": f"{mode}_test" if test_only else mode,
        "order_id": order_id,
        "signal_id": sig_id,
        "sig": actual_sig,
        "msg": "Executed",
    }


def _classify_autopsy(row: dict) -> str:
    st = row.get("status", "")
    mfe = float(row.get("mfe_r") or 0.0)
    post_r = float(row.get("post_tp_max_r") or 0.0)
    wick_tp = row.get("wick_out_to_tp") == "True"
    if "TP" in st:
        return "LEFT_MONEY" if post_r >= 1.0 else "CLEAN_TP"
    if "SL" in st:
        if wick_tp:
            return "WICK_OUT_STOP_HUNT"
        if mfe >= 1.2:
            return "NEAR_MISS_TP"
        return "WRONG_DIRECTION"
    if "BE" in st:
        return "BREAKEVEN_EXIT"
    return "TIME_OR_MANUAL"


def reconcile_exchange_trades(symbol: str, config: dict) -> list[dict]:
    """
    Syncs OPEN vst/live rows in trades.csv with BingX positions.
    When an exchange position closes (SL, TP, or manual app close), pulls exact fill & PnL
    from positionHistory / allOrders, cancels leftover orders, and closes the CSV row.
    """
    exec_cfg = config.get("execution", {})
    risk_cfg = config.get("risk", {})
    rows = _read_rows(TRADES_FILE)
    ex_open = [
        r for r in rows
        if r.get("symbol") == symbol and r.get("status") == "OPEN" and r.get("exec_mode") in ("vst", "live")
    ]
    if not ex_open:
        return []

    pos_res = execution.get_open_positions(symbol, exec_cfg)
    if not pos_res.get("ok"):
        return []

    active_sides: dict[str, dict] = {}
    for p in (pos_res.get("data") or []):
        if isinstance(p, dict) and p.get("symbol") == symbol:
            amt = abs(float(p.get("positionAmt") or 0))
            if amt > 0:
                active_sides[str(p.get("positionSide", "")).upper()] = p

    need_close = [r for r in ex_open if r.get("side", "").upper() not in active_sides]
    if not need_close:
        return []

    hist_res = execution.get_position_history(symbol, limit=15, exec_cfg=exec_cfg)
    hist_list = hist_res.get("data") if (hist_res.get("ok") and isinstance(hist_res.get("data"), list)) else []

    ord_res = execution.get_all_orders(symbol, limit=25, exec_cfg=exec_cfg)
    ord_raw = ord_res.get("data") if ord_res.get("ok") else {}
    ord_list = ord_raw.get("orders", []) if isinstance(ord_raw, dict) else (ord_raw if isinstance(ord_raw, list) else [])

    fee_pct = risk_cfg.get("fee_pct_side", 0.05) / 100.0
    fee_usd = risk_cfg.get("fee_usd_side", 0.0)
    closed_now: list[dict] = []
    modified = False
    now_ms = int(time.time() * 1000)

    for row in need_close:
        entry_ts_ms = _parse_ts_ms(row["timestamp_utc"])
        if (now_ms - entry_ts_ms) < 5000:
            continue

        side_u = row["side"].upper()
        close_order_side = "SELL" if side_u == "LONG" else "BUY"
        entry = float(row["entry"])
        qty = float(row["qty"])
        risk_usd = float(row.get("risk_usd") or 0.0)
        is_long = side_u == "LONG"

        # Clean up any leftover SL/TP orders on this Hedge Mode side
        execution.cancel_side_orders(symbol, side_u, exec_cfg)

        # 1. Classify exit reason from filled closing order in allOrders
        exit_status = "MANUAL_EXCHANGE"
        order_exit_px = 0.0
        exit_ts_ms = now_ms
        for o in sorted(ord_list, key=lambda x: int(x.get("updateTime") or x.get("time") or 0), reverse=True):
            if not isinstance(o, dict):
                continue
            if (
                str(o.get("positionSide", "")).upper() == side_u
                and str(o.get("side", "")).upper() == close_order_side
                and str(o.get("status", "")).upper() == "FILLED"
                and int(o.get("updateTime") or o.get("time") or 0) >= (entry_ts_ms - 5000)
            ):
                otype = str(o.get("type", "")).upper()
                if "STOP" in otype and "TAKE_PROFIT" not in otype:
                    exit_status = "SL_HIT"
                elif "TAKE_PROFIT" in otype:
                    exit_status = "TP_HIT"
                order_exit_px = float(o.get("avgPrice") or o.get("price") or 0)
                exit_ts_ms = int(o.get("updateTime") or o.get("time") or now_ms)
                break

        # 2. Pull exact close price & net realized PnL from positionHistory
        hist_exit_px = 0.0
        hist_pnl = None
        for h in hist_list:
            if not isinstance(h, dict):
                continue
            h_close_ms = int(h.get("closeTime") or h.get("updateTime") or 0)
            if str(h.get("positionSide", "")).upper() == side_u and h_close_ms >= (entry_ts_ms - 5000):
                hist_exit_px = float(h.get("avgClosePrice") or h.get("closePrice") or 0)
                raw_pnl = h.get("realisedProfit") if h.get("realisedProfit") is not None else h.get("positionProfit")
                if raw_pnl is not None:
                    hist_pnl = float(raw_pnl)
                if h_close_ms > 0:
                    exit_ts_ms = h_close_ms
                break

        exit_price = hist_exit_px or order_exit_px
        if exit_price <= 0:
            tk_px = bingx_api.fetch_live_ticker(symbol).get("price")
            exit_price = float(tk_px) if tk_px else (float(row["sl"]) if exit_status == "SL_HIT" else float(row["tp2"]))

        if hist_pnl is not None:
            net_pnl = hist_pnl
        else:
            sgn = 1 if is_long else -1
            gross = sgn * (exit_price - entry) * qty
            fees = 2 * (qty * entry * fee_pct + fee_usd)
            net_pnl = gross - fees

        r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0

        row["status"] = exit_status
        row["exit_price"] = f"{exit_price:.4f}"
        row["exit_time_utc"] = datetime.fromtimestamp(exit_ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        row["pnl_usd"] = f"{net_pnl:.2f}"
        row["r_multiple"] = f"{r_mult:.2f}"
        row["autopsy_tag"] = _classify_autopsy(row)
        closed_now.append(dict(row))
        modified = True

    if modified:
        _write_rows(rows, TRADES_FILE)
    return closed_now


def _grade_file(path: str, symbol: str, df_15m: pd.DataFrame, risk_cfg: dict) -> tuple[list[dict], list[dict]]:
    rows = _read_rows(path)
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
        if row.get("symbol") != symbol:
            continue

        entry = float(row["entry"])
        init_sl = float(row.get("init_sl") or row["sl"])
        sl = float(row["sl"])
        tp1 = float(row.get("tp1") or row.get("tp2", entry))
        tp2 = float(row.get("tp2") or entry)
        qty = float(row["qty"])
        side = row["side"]
        is_long = side == "LONG"
        risk_usd = float(row.get("risk_usd") or 0.0)
        risk_dist = abs(entry - init_sl)
        is_exchange = row.get("exec_mode") in ("vst", "live")
        if risk_dist <= 0:
            continue

        if row.get("status") == "OPEN":
            entry_ts_ms = _parse_ts_ms(row["timestamp_utc"])
            last_graded = int(row.get("last_graded_ts") or entry_ts_ms)
            fixed_mode = row.get("exit_mode", "Fixed R:R") == "Fixed R:R"
            tp1_done = row.get("tp1_hit", "0") == "1"
            be_done = row.get("be_done", "0") == "1"
            mfe_r = float(row.get("mfe_r") or 0.0)
            mae_r = float(row.get("mae_r") or 0.0)
            bars_held = int(row.get("bars_held") or 0)

            new_idx = df_15m.index[df_15m["ts"] > last_graded]
            for idx in new_idx:
                bar = df_15m.loc[idx]
                bar_ts = int(bar["ts"])
                high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
                a = float(atr_series.loc[idx])
                bars_held += 1

                fav = (high - entry) / risk_dist if is_long else (entry - low) / risk_dist
                adv = (entry - low) / risk_dist if is_long else (high - entry) / risk_dist
                mfe_r, mae_r = max(mfe_r, fav), max(mae_r, adv)
                row["bars_held"] = str(bars_held)
                row["mfe_r"], row["mae_r"] = f"{mfe_r:.2f}", f"{mae_r:.2f}"
                row["last_graded_ts"] = str(bar_ts)
                modified = True

                # Exchange trades (vst/live) are closed by BingX reconciliation; only check time-stop here
                if is_exchange:
                    if max_bars > 0 and bars_held >= max_bars:
                        events.append({
                            "type": "TIME_STOP_REQ",
                            "signal_id": row["signal_id"],
                            "symbol": symbol,
                            "side": side,
                            "qty": qty,
                        })
                    continue

                outcome, exit_price = None, None
                if fixed_mode:
                    if is_long:
                        if low <= sl:
                            outcome, exit_price = ("BE_HIT" if be_done else "SL_HIT"), sl
                        elif high >= tp2:
                            outcome, exit_price = "TP_HIT", tp2
                        elif be_at_r > 0 and not be_done and high >= entry + risk_dist * be_at_r:
                            be_done = True
                            sl = max(sl, entry * (1 + be_buf))
                            row["be_done"], row["sl"] = "1", f"{sl:.4f}"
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
                            events.append({"type": "BE", "symbol": symbol, "side": side, "be_at_r": be_at_r, "sl": sl})
                else:
                    if is_long:
                        if low <= sl:
                            outcome, exit_price = ("BE_TRAIL" if tp1_done else "SL_HIT"), sl
                        elif not tp1_done and high >= tp1:
                            tp1_done = True
                            sl = max(sl, entry * (1 + be_buf))
                            row["tp1_hit"], row["sl"] = "1", f"{sl:.4f}"
                            events.append({"type": "TP1", "symbol": symbol, "side": side, "price": tp1, "sl": sl})
                        if outcome is None and high >= tp2:
                            outcome, exit_price = "TP2_HIT", tp2
                        elif outcome is None and tp1_done and trail_mult > 0:
                            sl = max(sl, entry * (1 + be_buf), close - a * trail_mult)
                            row["sl"] = f"{sl:.4f}"
                    else:
                        if high >= sl:
                            outcome, exit_price = ("BE_TRAIL" if tp1_done else "SL_HIT"), sl
                        elif not tp1_done and low <= tp1:
                            tp1_done = True
                            sl = min(sl, entry * (1 - be_buf))
                            row["tp1_hit"], row["sl"] = "1", f"{sl:.4f}"
                            events.append({"type": "TP1", "symbol": symbol, "side": side, "price": tp1, "sl": sl})
                        if outcome is None and low <= tp2:
                            outcome, exit_price = "TP2_HIT", tp2
                        elif outcome is None and tp1_done and trail_mult > 0:
                            sl = min(sl, entry * (1 - be_buf), close + a * trail_mult)
                            row["sl"] = f"{sl:.4f}"

                if outcome is None and max_bars > 0 and bars_held >= max_bars:
                    outcome, exit_price = "TIME_STOP", close

                if outcome is not None:
                    sgn = 1 if is_long else -1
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
                    row["autopsy_tag"] = _classify_autopsy(row)
                    closed_now.append(dict(row))
                    break

        # 16-bar (4-hour) post-exit autopsy tracking (applies to both paper and exchange trades)
        if row.get("status") != "OPEN" and row.get("exit_time_utc"):
            tracked = int(row.get("post_bars_tracked") or 0)
            if tracked < 16:
                exit_ts_ms = _parse_ts_ms(row["exit_time_utc"])
                window_end = exit_ts_ms + 16 * 900_000
                if int(df_15m["ts"].iloc[0]) > window_end:
                    row["post_bars_tracked"] = "16"
                    modified = True
                    continue
                post_idx = df_15m.index[(df_15m["ts"] > exit_ts_ms) & (df_15m["ts"] <= window_end)]

                if len(post_idx) > tracked:
                    atr_e = max(float(row.get("atr_at_entry") or 0.5), 1e-6)
                    post_tp_max = float(row.get("post_tp_max_r") or 0.0)
                    wick_tp = row.get("wick_out_to_tp") == "True"
                    overshoot_max = float(row.get("sl_overshoot_atr") or 0.0)

                    for idx in post_idx:
                        b = df_15m.loc[idx]
                        hi, lo = float(b["high"]), float(b["low"])
                        if "TP" in row["status"]:
                            extra_r = ((hi - tp2) / risk_dist) if is_long else ((tp2 - lo) / risk_dist)
                            post_tp_max = max(post_tp_max, extra_r)
                        elif "SL" in row["status"]:
                            if (is_long and hi >= tp2) or (not is_long and lo <= tp2):
                                wick_tp = True
                            ov = ((init_sl - lo) / atr_e) if is_long else ((hi - init_sl) / atr_e)
                            overshoot_max = max(overshoot_max, ov)

                    row["post_bars_tracked"] = str(len(post_idx))
                    row["post_tp_max_r"] = f"{post_tp_max:.2f}"
                    row["wick_out_to_tp"] = "True" if wick_tp else "False"
                    row["sl_overshoot_atr"] = f"{overshoot_max:.2f}"
                    row["autopsy_tag"] = _classify_autopsy(row)
                    modified = True

    if modified:
        _write_rows(rows, path)
    return closed_now, events


def grade_open_trades(symbol: str, df_15m: pd.DataFrame, risk_cfg: dict) -> tuple[list[dict], list[dict]]:
    _grade_file(SHADOW_FILE, symbol, df_15m, risk_cfg)
    return _grade_file(TRADES_FILE, symbol, df_15m, risk_cfg)


def force_close_all_open(symbol: str, live_price: float, risk_cfg: dict | None = None) -> tuple[int, float]:
    """Closes all OPEN paper trades at live_price with fees deducted (never touches vst/live positions)."""
    risk_cfg = risk_cfg or {}
    fee_pct = risk_cfg.get("fee_pct_side", 0.05) / 100.0
    fee_usd = risk_cfg.get("fee_usd_side", 0.0)
    slip_px = risk_cfg.get("slip_ticks", 3) * risk_cfg.get("mintick", 0.001)

    rows = _read_rows(TRADES_FILE)
    count, total_pnl = 0, 0.0
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for row in rows:
        if row.get("symbol") == symbol and row.get("status") == "OPEN" and row.get("exec_mode") in ("", "paper"):
            entry, qty = float(row["entry"]), float(row["qty"])
            risk_usd = float(row.get("risk_usd") or 0.0)
            sgn = 1 if row["side"] == "LONG" else -1
            gross = sgn * (live_price - entry) * qty
            fees = 2 * (qty * entry * fee_pct + fee_usd + slip_px * qty)
            net_pnl = gross - fees
            r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0
            row["status"] = "MANUAL_CLOSE"
            row["exit_price"] = f"{live_price:.4f}"
            row["exit_time_utc"] = now_str
            row["pnl_usd"] = f"{net_pnl:.2f}"
            row["r_multiple"] = f"{r_mult:.2f}"
            row["autopsy_tag"] = "TIME_OR_MANUAL"
            count += 1
            total_pnl += net_pnl
    if count:
        _write_rows(rows, TRADES_FILE)
    return count, round(total_pnl, 2)


def mark_exchange_trades_panicked(symbol: str, live_price: float, risk_cfg: dict | None = None) -> tuple[int, float]:
    """Marks OPEN vst/live trades as PANIC_CLOSE in trades.csv after panic_close_all() runs."""
    risk_cfg = risk_cfg or {}
    fee_pct = risk_cfg.get("fee_pct_side", 0.05) / 100.0
    fee_usd = risk_cfg.get("fee_usd_side", 0.0)
    rows = _read_rows(TRADES_FILE)
    count, total_pnl = 0, 0.0
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for row in rows:
        if row.get("symbol") == symbol and row.get("status") == "OPEN" and row.get("exec_mode") in ("vst", "live"):
            entry, qty = float(row["entry"]), float(row["qty"])
            risk_usd = float(row.get("risk_usd") or 0.0)
            sgn = 1 if row["side"] == "LONG" else -1
            gross = sgn * (live_price - entry) * qty
            fees = 2 * (qty * entry * fee_pct + fee_usd)
            net_pnl = gross - fees
            r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0
            row["status"] = "PANIC_CLOSE"
            row["exit_price"] = f"{live_price:.4f}"
            row["exit_time_utc"] = now_str
            row["pnl_usd"] = f"{net_pnl:.2f}"
            row["r_multiple"] = f"{r_mult:.2f}"
            row["autopsy_tag"] = "TIME_OR_MANUAL"
            count += 1
            total_pnl += net_pnl
    if count:
        _write_rows(rows, TRADES_FILE)
    return count, round(total_pnl, 2)


def compute_stats(initial_capital: float = 50.0) -> tuple[dict, dict]:
    rows = [r for r in _read_rows(TRADES_FILE) if r.get("status") != "OPEN"]
    overall = {
        "n": 0, "wins": 0, "losses": 0, "be": 0, "gw": 0.0, "gl": 0.0,
        "max_streak": 0, "tp": 0, "sl": 0, "other": 0, "total_r": 0.0, "net": 0.0,
    }
    trig_keys = ["PB", "BO", "ST", "MC", "RV", "SQ", "AV", "RB", "SW", "NC_LONG", "NC_SHORT", "SW_LONG", "SW_SHORT"]
    by_trig = {k: {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0} for k in trig_keys}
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

        first_trig = (r.get("trigger") or "UNK").split()[0]
        t = by_trig.setdefault(first_trig, {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0})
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


def compute_autopsy_report() -> str:
    closed = [r for r in _read_rows(TRADES_FILE) if r.get("status") != "OPEN"]
    shadows = [r for r in _read_rows(SHADOW_FILE) if r.get("status") != "OPEN"]
    if not closed and not shadows:
        return "🔬 <b>Autopsy:</b> No closed trades or shadow signals yet."

    lines = ["🔬 <b>Trade Autopsy Report</b>"]
    if closed:
        tags, by_trig = {}, {}
        for r in closed:
            tag = r.get("autopsy_tag") or "PENDING"
            tags[tag] = tags.get(tag, 0) + 1
            tr = (r.get("trigger") or "UNK").split()[0]
            by_trig.setdefault(tr, {"r": [], "mfe": [], "bars": []})
            by_trig[tr]["r"].append(float(r.get("r_multiple") or 0.0))
            by_trig[tr]["mfe"].append(float(r.get("mfe_r") or 0.0))
            by_trig[tr]["bars"].append(int(r.get("bars_held") or 0))

        lines.append("<b>Diagnosis Breakdown:</b>")
        for k, v in sorted(tags.items(), key=lambda x: -x[1]):
            lines.append(f"• {k}: <b>{v}</b>")

        lines.append("\n<b>Trigger Efficiency (Avg R | MFE | Bars):</b>")
        for tr, d in by_trig.items():
            avg_r = sum(d["r"]) / len(d["r"])
            avg_mfe = sum(d["mfe"]) / len(d["mfe"])
            avg_b = sum(d["bars"]) / len(d["bars"])
            lines.append(f"• <b>{tr}</b> ({len(d['r'])}): {avg_r:+.2f}R | MFE {avg_mfe:.2f}R | {avg_b:.1f} bars")

    if shadows:
        window_beats, window_matches = 0, []
        for tr in closed:
            t_start = _parse_ts_ms(tr.get("timestamp_utc", ""))
            t_end = _parse_ts_ms(tr.get("exit_time_utc", "")) or (t_start + 900_000)
            tr_r = float(tr.get("r_multiple") or 0.0)
            peers = [
                s for s in shadows
                if (t_start - 900_000) <= _parse_ts_ms(s.get("timestamp_utc", "")) <= t_end
            ]
            if peers:
                best_p = max(peers, key=lambda x: float(x.get("r_multiple") or 0.0))
                worst_p = min(peers, key=lambda x: float(x.get("r_multiple") or 0.0))
                bp_r = float(best_p.get("r_multiple") or 0.0)
                wp_r = float(worst_p.get("r_multiple") or 0.0)
                if bp_r > tr_r:
                    window_beats += 1
                window_matches.append(
                    f"• Taken {tr['trigger']} ({tr_r:+.2f}R) vs. Best {best_p['trigger']} ({bp_r:+.2f}R) / Worst {worst_p['trigger']} ({wp_r:+.2f}R)"
                )

        best_sh = max(shadows, key=lambda x: float(x.get("r_multiple") or 0.0))
        worst_sh = min(shadows, key=lambda x: float(x.get("r_multiple") or 0.0))
        lines.append(
            f"\n👻 <b>Shadow Signals ({len(shadows)} closed):</b>\n"
            f"• Overall Best: <b>{best_sh['trigger']}</b> ({float(best_sh.get('r_multiple') or 0.0):+.2f}R)\n"
            f"• Overall Worst: <b>{worst_sh['trigger']}</b> ({float(worst_sh.get('r_multiple') or 0.0):+.2f}R)"
        )
        if window_matches:
            lines.append(f"\n⚖️ <b>Same-Window Taken vs. Shadow</b> (outperformed {window_beats}/{len(window_matches)}x):")
            lines.extend(window_matches[-3:])

    return "\n".join(lines)


def compute_session_heatmap() -> str:
    closed = [r for r in _read_rows(TRADES_FILE) if r.get("status") != "OPEN"]
    if not closed:
        return "🕒 <b>Session Heatmap:</b> No closed trades yet."
    sessions = {"Asia (00-08 UTC)": [], "London (08-16 UTC)": [], "NY (16-24 UTC)": []}
    for r in closed:
        try:
            ts = r["timestamp_utc"]
            hr = int(ts.split("T")[1].split(":")[0]) if "T" in ts else int(ts.split(" ")[1].split(":")[0])
            key = "Asia (00-08 UTC)" if hr < 8 else ("London (08-16 UTC)" if hr < 16 else "NY (16-24 UTC)")
            sessions[key].append(float(r.get("r_multiple") or 0.0))
        except Exception:
            continue
    lines = ["🕒 <b>Session Win-Rate Heatmap</b>"]
    for name, rs in sessions.items():
        if not rs:
            lines.append(f"• {name}: 0 trades")
            continue
        wr = sum(1 for x in rs if x > 0) / len(rs) * 100
        lines.append(f"• <b>{name}</b>: {len(rs)} trades | {wr:.0f}% WR | {sum(rs):+.2f}R")
    return "\n".join(lines)
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import bingx_api
import indicators
import telegram_bot
import tracker

CONFIG_FILE = "config.json"
STATE_FILE = "bot_state.json"


def load_json(path: str, default: dict) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return dict(default)


def save_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_state() -> dict:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    st = load_json(
        STATE_FILE,
        {"day": today, "alerts_today": 0, "last_alert_ts": 0, "paused": False, "last_update_id": 0},
    )
    if st.get("day") != today:
        st["day"] = today
        st["alerts_today"] = 0
    return st


def run_once() -> None:
    now_str = datetime.now(timezone.utc).strftime("%H:%M")
    config = load_json(CONFIG_FILE, {})
    state = load_state()
    notify_on_close = config.get("notifications", {}).get("notify_on_close", True)

    # 1. Process any Telegram /commands
    cfg_changed, state_changed = telegram_bot.process_commands(config, state)
    if cfg_changed:
        save_json(CONFIG_FILE, config)
    if state_changed:
        save_json(STATE_FILE, state)

    if state.get("paused", False):
        print(f"[{now_str}] Scanner is paused via Telegram.")
        return

    api_cfg = config.get("api", {})
    risk_cfg = config.get("risk", {})
    tf_cfg = config.get("timeframes", {"entry": "15m", "htf_1": "1h", "htf_2": "4h"})
    limits = config.get("kline_limits", {"15m": 1000, "1h": 250, "4h": 250})
    spacing = api_cfg.get("request_spacing_sec", 1.1)

    max_trades_day = risk_cfg.get("max_trades_day", 5)
    cooldown_bars = risk_cfg.get("cooldown_bars", 5)
    time_stop_hours = risk_cfg.get("time_stop_hours", 24)
    leverage = risk_cfg.get("leverage", 10)
    rr_fixed = risk_cfg.get("rr_fixed", 3.0)

    for symbol in config.get("symbols", ["SOL-USDT"]):
        # 2. Fetch 15m klines & grade any OPEN trades in trades.csv first
        df_15m = bingx_api.fetch_klines(symbol, tf_cfg["entry"], limits.get("15m", 1000), api_cfg)
        closed = tracker.grade_open_trades(symbol, df_15m, time_stop_hours=time_stop_hours)
        for tr in closed:
            print(f"[{now_str}] Graded {tr['signal_id']}: {tr['status']} ({tr['r_multiple']}R)")
            if notify_on_close:
                icon = "✅" if tr["status"] == "TP_HIT" else ("🛑" if tr["status"] == "SL_HIT" else "⏱")
                telegram_bot.send_telegram(
                    f"{icon} <b>TRADE CLOSED — {tr['symbol']}</b>\n"
                    f"Side: <b>{tr['side']}</b> ({tr['trigger']}) • Result: <b>{tr['status']}</b>\n"
                    f"Entry: <code>{tr['entry']}</code> → Exit: <code>{tr['exit_price']}</code>\n"
                    f"R-Multiple: <b>{tr['r_multiple']}R</b>"
                )
        # 3. Daily limit & cooldown checks
        if state["alerts_today"] >= max_trades_day:
            print(f"[{now_str}] Locked: reached {max_trades_day} alerts today.")
            continue

        bar_ts = int(df_15m["ts"].iloc[-1])
        bars_since = (bar_ts - state.get("last_alert_ts", 0)) // (15 * 60 * 1000)
        if state.get("last_alert_ts", 0) > 0 and bars_since < cooldown_bars:
            print(f"[{now_str}] {symbol} cooldown active ({bars_since}/{cooldown_bars} bars).")
            continue

        # 4. Fetch HTF context
        time.sleep(spacing)
        df_1h = bingx_api.fetch_klines(symbol, tf_cfg["htf_1"], limits.get("1h", 250), api_cfg)
        dir1, rsi1 = indicators.compute_htf_context(df_1h)

        time.sleep(spacing)
        df_4h = bingx_api.fetch_klines(symbol, tf_cfg["htf_2"], limits.get("4h", 250), api_cfg)
        dir2, _ = indicators.compute_htf_context(df_4h)

        # 5. Evaluate signal
        res = indicators.evaluate_bar(df_15m, dir1, rsi1, dir2, config)
        sig = res["signal"]
        if not sig:
            print(f"[{now_str}] {symbol} | {res['reason']} | Today: {state['alerts_today']}/{max_trades_day}")
            continue

        # 6. Log to trades.csv, update state, and alert Telegram
        state["alerts_today"] += 1
        state["last_alert_ts"] = bar_ts
        save_json(STATE_FILE, state)

        tracker.log_signal(
            symbol=symbol,
            side=sig["side"],
            trigger=sig["triggers"],
            score=sig["score"],
            entry=sig["entry"],
            sl=sig["sl"],
            tp=sig["tp"],
            sl_pct=sig["sl_pct"],
            tp_pct=sig["tp_pct"],
            qty=sig["qty"],
            bar_ts_ms=bar_ts,
        )

        msg = telegram_bot.format_signal_alert(
            symbol=symbol,
            side=sig["side"],
            entry=sig["entry"],
            sl=sig["sl"],
            tp=sig["tp"],
            sl_pct=sig["sl_pct"],
            tp_pct=sig["tp_pct"],
            qty=sig["qty"],
            leverage=leverage,
            risk_usd=sig["risk_usd"],
            rr_fixed=rr_fixed,
            cost_pct=sig["cost_pct"],
            score=sig["score"],
            triggers=sig["triggers"],
            alerts_today=state["alerts_today"],
            max_trades_day=max_trades_day,
        )
        print(msg)
        telegram_bot.send_telegram(msg)


if __name__ == "__main__":
    if "--once" in sys.argv:
        run_once()
    else:
        print("Started modular MTF Scanner...")
        next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
        while True:
            try:
                # Poll Telegram commands every 3 seconds
                config = load_json(CONFIG_FILE, {})
                state = load_state()
                cfg_changed, state_changed = telegram_bot.process_commands(config, state)
                if cfg_changed:
                    save_json(CONFIG_FILE, config)
                if state_changed:
                    save_json(STATE_FILE, state)

                # Run full market scan on the 15-minute candle close
                if time.time() >= next_scan:
                    run_once()
                    next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
            except Exception as e:
                print(f"[ERROR] {e}")
            time.sleep(3)
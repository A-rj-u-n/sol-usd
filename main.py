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

#CONFIG_FILE = "config.json"
#STATE_FILE = "bot_state.json"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
STATE_FILE = os.path.join(BASE_DIR, "bot_state.json")


def load_json(path: str, default: dict) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return dict(default)


def save_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_state(initial_capital: float = 50.0) -> dict:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    defaults = {
        "day": today,
        "alerts_today": 0,
        "losses_today": 0,
        "equity": initial_capital,
        "day_start_equity": initial_capital,
        "last_exit_ts": 0,
        "last_was_loss": False,
        "paused": False,
        "last_update_id": 0,
        "last_context": {},
    }
    st = load_json(STATE_FILE, defaults)
    for k, v in defaults.items():
        st.setdefault(k, v if not isinstance(v, dict) else dict(v))

    if st.get("day") != today:
        st["day"] = today
        st["alerts_today"] = 0
        st["losses_today"] = 0
        st["day_start_equity"] = st.get("equity", initial_capital)
    return st


def in_session(session_str: str) -> bool:
    try:
        start_s, end_s = session_str.split("-")
        now_hhmm = int(datetime.now(timezone.utc).strftime("%H%M"))
        return int(start_s) <= now_hhmm <= int(end_s)
    except Exception:
        return True


def run_once() -> None:
    now_str = datetime.now(timezone.utc).strftime("%H:%M")
    config = load_json(CONFIG_FILE, {})
    risk_cfg = config.get("risk", {})
    strat_cfg = config.get("strategy", {})
    notif_cfg = config.get("notifications", {})
    api_cfg = config.get("api", {})

    state = load_state(risk_cfg.get("initial_capital", 50.0))

    cfg_changed, state_changed = telegram_bot.process_commands(config, state)
    if cfg_changed:
        save_json(CONFIG_FILE, config)
    if state_changed:
        save_json(STATE_FILE, state)

    if state.get("paused", False):
        print(f"[{now_str}] Scanner is paused via Telegram.")
        return

    tf_cfg = config.get("timeframes", {"entry": "15m", "htf_1": "1h", "htf_2": "4h"})
    limits = config.get("kline_limits", {"15m": 1000, "1h": 250, "4h": 250})
    spacing = api_cfg.get("request_spacing_sec", 1.1)

    # Fetch BTC context once if BTC filter is active
    btc_dir = 0
    if strat_cfg.get("btc_mode", "Off") != "Off":
        df_btc = bingx_api.fetch_klines(config.get("btc_symbol", "BTC-USDT"), tf_cfg["htf_1"], limits.get("1h", 250), api_cfg)
        btc_dir, _, _ = indicators.compute_htf_context(df_btc, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))
        time.sleep(spacing)

    for symbol in config.get("symbols", ["SOL-USDT"]):
        df_15m = bingx_api.fetch_klines(symbol, tf_cfg["entry"], limits.get("15m", 1000), api_cfg)
        bar_ts = int(df_15m["ts"].iloc[-1])

        # 1. Grade any OPEN trade (Fixed or Scaled)
        closed, tp1_events = tracker.grade_open_trades(symbol, df_15m, risk_cfg)
        for ev in tp1_events:
            if notif_cfg.get("notify_on_close", True):
                telegram_bot.send_telegram(
                    f"🎯 <b>TP1 HIT — {ev['symbol']}</b>\n"
                    f"Side: <b>{ev['side']}</b> @ <code>{ev['price']:.3f}</code>\n"
                    f"Move SL to <code>{ev['be_lvl']:.3f}</code> (breakeven)"
                )

        for tr in closed:
            pnl = float(tr["pnl_usd"])
            state["equity"] = round(state.get("equity", 50.0) + pnl, 2)
            state["last_exit_ts"] = bar_ts
            state["last_was_loss"] = pnl < 0
            if pnl < 0:
                state["losses_today"] = state.get("losses_today", 0) + 1
            save_json(STATE_FILE, state)
            print(f"[{now_str}] Closed {tr['signal_id']}: {tr['status']} (${pnl:.2f} / {tr['r_multiple']}R)")
            if notif_cfg.get("notify_on_close", True):
                icon = "✅" if pnl > 0 else ("🛑" if pnl < 0 else "⏱")
                telegram_bot.send_telegram(
                    f"{icon} <b>TRADE CLOSED — {tr['symbol']}</b>\n"
                    f"Side: <b>{tr['side']}</b> ({tr['trigger']}) • <b>{tr['status']}</b>\n"
                    f"Entry: <code>{tr['entry']}</code> → Exit: <code>{tr['exit_price']}</code>\n"
                    f"Net: <b>${pnl:.2f}</b> (<b>{tr['r_multiple']}R</b>)"
                )

        # 2. Fetch HTF context & evaluate bar (always update live context for /status)
        time.sleep(spacing)
        df_1h = bingx_api.fetch_klines(symbol, tf_cfg["htf_1"], limits.get("1h", 250), api_cfg)
        dir1, rsi1, adx1 = indicators.compute_htf_context(df_1h, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))

        time.sleep(spacing)
        df_4h = bingx_api.fetch_klines(symbol, tf_cfg["htf_2"], limits.get("4h", 250), api_cfg)
        dir2, rsi2, adx2 = indicators.compute_htf_context(df_4h, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))

        res = indicators.evaluate_bar(df_15m, dir1, rsi1, adx1, dir2, rsi2, adx2, btc_dir, config, state["equity"])
        state["last_context"] = res["context"]
        save_json(STATE_FILE, state)

        # 3. Discipline & position gates
        if tracker.get_open_trade(symbol) is not None:
            print(f"[{now_str}] {symbol} | Position already OPEN (1 trade at a time).")
            continue

        if not in_session(strat_cfg.get("trade_session", "0000-2359")):
            print(f"[{now_str}] {symbol} | Outside UTC trading session.")
            continue

        day_pnl_pct = (state["equity"] / max(state.get("day_start_equity", 50.0), 1.0) - 1) * 100
        if (
            state["alerts_today"] >= risk_cfg.get("max_trades_day", 3)
            or state["losses_today"] >= risk_cfg.get("max_losses_day", 2)
            or day_pnl_pct <= -risk_cfg.get("max_daily_loss_pct", 2.0)
        ):
            print(f"[{now_str}] {symbol} | Daily lock active (trades/losses/drawdown).")
            continue

        cd_req = risk_cfg.get("cd_loss", 12) if state.get("last_was_loss") else risk_cfg.get("cd_win", 2)
        bars_since = (bar_ts - state.get("last_exit_ts", 0)) // (15 * 60 * 1000)
        if state.get("last_exit_ts", 0) > 0 and bars_since < cd_req:
            print(f"[{now_str}] {symbol} | Cooldown active ({bars_since}/{cd_req} bars).")
            continue

        sig = res["signal"]
        if not sig:
            print(f"[{now_str}] {symbol} | {res['reason']}")
            continue

        # 4. Log & alert
        state["alerts_today"] += 1
        save_json(STATE_FILE, state)
        tracker.log_signal(sig, symbol, bar_ts)

        msg = telegram_bot.format_signal_alert(
            symbol=symbol,
            sig=sig,
            leverage=risk_cfg.get("leverage", 10),
            alerts_today=state["alerts_today"],
            max_trades_day=risk_cfg.get("max_trades_day", 3),
            alert_fmt=notif_cfg.get("alert_fmt", "Text"),
        )
        print(msg)
        telegram_bot.send_telegram(msg, reply_markup=telegram_bot.signal_keyboard(sig))


if __name__ == "__main__":
    if "--once" in sys.argv:
        run_once()
    else:
        print("Started SOL-MTF v4 Scanner...")
        telegram_bot.register_commands()
        next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
        while True:
            try:
                config = load_json(CONFIG_FILE, {})
                state = load_state(config.get("risk", {}).get("initial_capital", 50.0))
                cfg_changed, state_changed = telegram_bot.process_commands(config, state)
                if cfg_changed:
                    save_json(CONFIG_FILE, config)
                if state_changed:
                    save_json(STATE_FILE, state)

                if time.time() >= next_scan:
                    run_once()
                    next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
            except Exception as e:
                print(f"[ERROR] {e}")
            time.sleep(3)
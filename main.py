import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import bingx_api
import charting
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


def load_state(initial_capital: float = 50.0, notify_heartbeat: bool = True) -> dict:
    now = datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    week = now.strftime("%Y-W%W")
    st = load_json(
        STATE_FILE,
        {
            "day": today, "week": week, "alerts_today": 0, "losses_today": 0,
            "equity": initial_capital, "day_start_equity": initial_capital,
            "week_start_equity": initial_capital, "last_exit_ts": 0,
            "last_exit_side": None, "last_was_loss": False, "paused": False,
            "last_update_id": 0, "last_context": {},
            "trigger_mem": {"LONG": None, "SHORT": None},
        },
    )
    if st.get("day") != today:
        if notify_heartbeat and st.get("day"):
            eq = st.get("equity", initial_capital)
            day_start = st.get("day_start_equity", initial_capital)
            day_pnl = eq - day_start
            day_pct = (day_pnl / max(day_start, 1.0)) * 100
            telegram_bot.send_telegram(
                f"🌅 <b>Daily Heartbeat ({st['day']} UTC)</b>\n"
                f"• Trades: <b>{st.get('alerts_today', 0)}</b> | Losses: <b>{st.get('losses_today', 0)}</b>\n"
                f"• Day P&L: <b>${day_pnl:+.2f}</b> ({day_pct:+.2f}%)\n"
                f"• Equity: <b>${eq:.2f}</b> • Status: {'⏸ PAUSED' if st.get('paused') else '✅ ACTIVE'}"
            )
        st["day"] = today
        st["alerts_today"] = 0
        st["losses_today"] = 0
        st["day_start_equity"] = st.get("equity", initial_capital)
        save_json(STATE_FILE, st)
    if st.get("week") != week:
        st["week"] = week
        st["week_start_equity"] = st.get("equity", initial_capital)
        save_json(STATE_FILE, st)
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

    state = load_state(
        risk_cfg.get("initial_capital", 50.0),
        notif_cfg.get("daily_heartbeat", True),
    )

    cfg_changed, state_changed = telegram_bot.process_commands(config, state)
    if cfg_changed:
        save_json(CONFIG_FILE, config)
    if state_changed:
        save_json(STATE_FILE, state)

    if state.get("paused", False):
        print(f"[{now_str}] Scanner is paused via Telegram.")
        return

    tf_cfg = config.get("timeframes", {"entry": "15m", "htf_1": "1h", "htf_2": "4h"})
    limits = config.get("kline_limits", {"15m": 1000, "1h": 300, "4h": 300})
    spacing = api_cfg.get("request_spacing_sec", 1.1)

    btc_dir = 0
    if strat_cfg.get("btc_mode", "Off") != "Off":
        df_btc = bingx_api.fetch_klines(config.get("btc_symbol", "BTC-USDT"), tf_cfg["htf_1"], limits.get("1h", 300), api_cfg)
        btc_dir = indicators.compute_htf_context(df_btc, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))["dir"]
        time.sleep(spacing)

    for symbol in config.get("symbols", ["SOL-USDT"]):
        df_15m = bingx_api.fetch_klines(symbol, tf_cfg["entry"], limits.get("15m", 1000), api_cfg)
        bar_ts = int(df_15m["ts"].iloc[-1])

        # 1. Grade OPEN trades (Fixed, Scaled, and Fixed-mode BE)
        closed, events = tracker.grade_open_trades(symbol, df_15m, risk_cfg)
        for ev in events:
            if notif_cfg.get("notify_on_close", True):
                if ev["type"] == "TP1":
                    telegram_bot.send_telegram(f"🎯 <b>TP1 HIT — {ev['symbol']}</b>\nMove SL to <code>{ev['sl']:.3f}</code> (breakeven)")
                elif ev["type"] == "BE":
                    telegram_bot.send_telegram(f"🛡️ <b>BREAKEVEN — {ev['symbol']}</b>\nReached {ev['be_at_r']}R → move SL to <code>{ev['sl']:.3f}</code>")

        for tr in closed:
            pnl = float(tr["pnl_usd"])
            state["equity"] = round(state.get("equity", 50.0) + pnl, 2)
            state["last_exit_ts"] = bar_ts
            state["last_exit_side"] = tr["side"]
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

        # 2. Fetch HTF context & evaluate bar
        time.sleep(spacing)
        df_1h = bingx_api.fetch_klines(symbol, tf_cfg["htf_1"], limits.get("1h", 300), api_cfg)
        ctx1 = indicators.compute_htf_context(df_1h, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))

        time.sleep(spacing)
        df_4h = bingx_api.fetch_klines(symbol, tf_cfg["htf_2"], limits.get("4h", 300), api_cfg)
        ctx2 = indicators.compute_htf_context(df_4h, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))

        res = indicators.evaluate_bar(df_15m, ctx1, ctx2, btc_dir, config, state["equity"], state)
        state["last_context"] = res["context"]
        save_json(STATE_FILE, state)

        # 3. Discipline & position gates
        if tracker.get_open_trade(symbol) is not None:
            print(f"[{now_str}] {symbol} | Position already OPEN.")
            continue
        if not in_session(strat_cfg.get("trade_session", "0000-2359")):
            print(f"[{now_str}] {symbol} | Outside UTC trading session.")
            continue

        day_pnl_pct = (state["equity"] / max(state.get("day_start_equity", 50.0), 1.0) - 1) * 100
        wk_pnl_pct = (state["equity"] / max(state.get("week_start_equity", 50.0), 1.0) - 1) * 100
        max_wk = risk_cfg.get("max_weekly_loss_pct", 0.0)
        if (
            state["alerts_today"] >= risk_cfg.get("max_trades_day", 5)
            or state["losses_today"] >= risk_cfg.get("max_losses_day", 3)
            or day_pnl_pct <= -risk_cfg.get("max_daily_loss_pct", 7.0)
            or (max_wk > 0 and wk_pnl_pct <= -max_wk)
        ):
            print(f"[{now_str}] {symbol} | Daily/weekly lock active.")
            continue

        sig = res["signal"]
        if not sig:
            print(f"[{now_str}] {symbol} | {res['reason']}")
            continue

        # 4. Directional cooldown check
        cd_loss_same = risk_cfg.get("cd_loss", 5)
        cd_loss_opp = risk_cfg.get("cd_loss_opp", 2)
        cd_win = risk_cfg.get("cd_win", 2)
        cd_req = (
            (cd_loss_same if sig["side"] == state.get("last_exit_side") else cd_loss_opp)
            if state.get("last_was_loss")
            else cd_win
        )
        bars_since = (bar_ts - state.get("last_exit_ts", 0)) // (15 * 60 * 1000)
        if state.get("last_exit_ts", 0) > 0 and bars_since < cd_req:
            print(f"[{now_str}] {symbol} | Cooldown active ({bars_since}/{cd_req} bars).")
            continue

        # 5. Log, alert & optional live chart
        state["alerts_today"] += 1
        save_json(STATE_FILE, state)
        tracker.log_signal(sig, symbol, bar_ts)

        msg = telegram_bot.format_signal_alert(
            symbol=symbol, sig=sig, leverage=risk_cfg.get("leverage", 10),
            alerts_today=state["alerts_today"], max_trades_day=risk_cfg.get("max_trades_day", 5),
            alert_fmt=notif_cfg.get("alert_fmt", "Text"),
        )
        print(msg)
        telegram_bot.send_telegram(msg, reply_markup=telegram_bot.signal_keyboard(sig))
        if notif_cfg.get("send_chart_on_sig", True):
            telegram_bot.send_photo(charting.render_chart_png(df_15m, symbol, config, tracker.get_open_trade(symbol)))


if __name__ == "__main__":
    if "--once" in sys.argv:
        run_once()
    else:
        print("Started SOL-MTF v5.2 Scanner...")
        telegram_bot.register_commands()
        next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
        while True:
            try:
                config = load_json(CONFIG_FILE, {})
                state = load_state(
                    config.get("risk", {}).get("initial_capital", 50.0),
                    config.get("notifications", {}).get("daily_heartbeat", True),
                )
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
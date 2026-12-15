import json
import math
import os
import sys
import time
import uuid
import html
from datetime import datetime, timezone

import ai_analyst
ai_analyst.load_dotenv()  # Ensure .env is populated before telegram_bot reads env vars

import bingx_api
import charting
import execution
import indicators
import market_specs
import regime
import telegram_bot
import tracker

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


def load_state(initial_capital: float = 50.0, notify_heartbeat: bool = True) -> dict:
    now = datetime.now(timezone.utc)
    today, week = now.strftime("%Y-%m-%d"), now.strftime("%Y-W%W")
    st = load_json(
        STATE_FILE,
        {
            "day": today, "week": week, "alerts_today": 0, "losses_today": 0,
            "consecutive_losses": 0, "equity": initial_capital,
            "day_start_equity": initial_capital, "week_start_equity": initial_capital,
            "last_exit_ts": 0, "last_exit_side": None, "last_was_loss": False,
            "paused": False, "last_update_id": 0, "last_context": {},
            "trigger_mem": {"LONG": None, "SHORT": None},
            "shock_pause_until_ts": 0, "shock_allow_sw": False, "last_shock_bar_ts": 0,
            "macro_warned_event": None, "tracked_msg_ids": [],
            "pending_ai_signals": {}, "proximity_alerted": [],
            "regime_state": "TREND", "regime_risk_mult": 1.0,
        },
    )
    for k, dv in [
        ("consecutive_losses", 0), ("shock_pause_until_ts", 0), ("shock_allow_sw", False),
        ("last_shock_bar_ts", 0), ("tracked_msg_ids", []), ("pending_ai_signals", {}),
        ("proximity_alerted", []), ("regime_state", "TREND"), ("regime_risk_mult", 1.0),
    ]:
        st.setdefault(k, dv)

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
                f"• Equity: <b>${eq:.2f}</b> • Status: {'⏸ PAUSED' if st.get('paused') else '✅ ACTIVE'}",
                state=st,
            )
        st["day"], st["alerts_today"], st["losses_today"] = today, 0, 0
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


def _handle_closed_trades(
    closed: list[dict],
    config: dict,
    state: dict,
    exit_bar_ts: int,
    df_15m=None,
) -> None:
    if not closed:
        return
    notif_cfg = config.get("notifications", {})
    for tr in closed:
        pnl = float(tr["pnl_usd"])
        state["equity"] = round(state.get("equity", 50.0) + pnl, 2)
        state["last_exit_ts"] = exit_bar_ts
        state["last_exit_side"] = tr["side"]
        state["last_was_loss"] = pnl < 0
        if pnl < 0:
            state["losses_today"] = state.get("losses_today", 0) + 1
            state["consecutive_losses"] = state.get("consecutive_losses", 0) + 1
        elif pnl > 0:
            state["consecutive_losses"] = 0
        save_json(STATE_FILE, state)

        mode_tag = f" [{tr['exec_mode'].upper()}]" if tr.get("exec_mode") in ("vst", "live") else ""
        sv = tr.get("setup_verdict") or tr.get("autopsy_tag") or "PENDING_4H"
        ev = tr.get("exit_verdict") or "PENDING_4H"
        print(f"[CLOSED] {tr['signal_id']}{mode_tag}: {tr['status']} (${pnl:.2f} / {tr['r_multiple']}R) [{sv} / {ev}]")

        if notif_cfg.get("notify_on_close", True):
            icon = "✅" if pnl > 0 else ("🛑" if pnl < 0 else "⏱")
            trig_esc = html.escape(str(tr["trigger"]))
            telegram_bot.send_telegram(
                f"{icon} <b>TRADE CLOSED{mode_tag} — {tr['symbol']}</b>\n"
                f"Side: <b>{tr['side']}</b> (<code>{trig_esc}</code>) • <b>{tr['status']}</b>\n"
                f"Entry: <code>{tr['entry']}</code> → Exit: <code>{tr['exit_price']}</code> ({tr.get('bars_held', '?')} bars)\n"
                f"Net: <b>${pnl:+.2f}</b> (<b>{tr['r_multiple']}R</b>) | MFE: {tr.get('mfe_r', '0')}R / MAE: {tr.get('mae_r', '0')}R\n"
                f"Eff: <b>{tr.get('exit_eff_pct', '0')}%</b> | Giveback: <b>{tr.get('giveback_r', '0')}R</b>\n"
                f"Setup: <code>{sv}</code> | Exit: <code>{ev}</code> <i>(4h tracking active)</i>",
                state=state,
            )
            try:
                if df_15m is None:
                    df_15m = bingx_api.fetch_klines(tr["symbol"], "15m", 250, config.get("api", {}))
                png = charting.render_chart_png(df_15m, tr["symbol"], config, closed_trade=tr)
                telegram_bot.send_photo(
                    png,
                    caption=f"📸 <b>Post-Mortem Exit Chart — {tr['side']} {trig_esc}</b>",
                    state=state,
                )
            except Exception as e:
                print(f"[EXIT CHART ERR] {e}")


def check_live_proximity(config: dict, state: dict) -> bool:
    """Checks live perp price against OPEN trades' SL/TP and fires a one-time proximity alert."""
    prox_pct = float(config.get("notifications", {}).get("proximity_alert_pct", 0.2))
    if prox_pct <= 0:
        return False

    open_trades = tracker.get_open_trades()
    if not open_trades:
        if state.get("proximity_alerted"):
            state["proximity_alerted"] = []
            return True
        return False

    alerted = set(state.get("proximity_alerted", []))
    open_ids = {t["signal_id"] for t in open_trades}
    alerted = {k for k in alerted if k.rsplit(":", 1)[0] in open_ids}
    changed = False

    by_sym: dict[str, list[dict]] = {}
    for t in open_trades:
        by_sym.setdefault(t["symbol"], []).append(t)

    for sym, trades in by_sym.items():
        live_px = bingx_api.fetch_live_ticker(sym).get("price")
        if not live_px:
            continue
        for t in trades:
            sl, tp = float(t["sl"]), float(t["tp2"])
            dist_sl_pct = abs(live_px - sl) / live_px * 100.0
            dist_tp_pct = abs(live_px - tp) / live_px * 100.0
            trig_esc = html.escape(str(t["trigger"]))

            sl_key = f"{t['signal_id']}:SL"
            tp_key = f"{t['signal_id']}:TP"
            if dist_sl_pct <= prox_pct and sl_key not in alerted:
                alerted.add(sl_key)
                changed = True
                telegram_bot.send_telegram(
                    f"⚠️ <b>SL PROXIMITY — {sym}</b>\n"
                    f"<b>{t['side']}</b> (<code>{trig_esc}</code>) is <b>{dist_sl_pct:.2f}%</b> from SL!\n"
                    f"Live: <code>{live_px:.3f}</code> | SL: <code>{sl:.3f}</code>",
                    state=state,
                )
            if dist_tp_pct <= prox_pct and tp_key not in alerted:
                alerted.add(tp_key)
                changed = True
                telegram_bot.send_telegram(
                    f"🎯 <b>TP PROXIMITY — {sym}</b>\n"
                    f"<b>{t['side']}</b> (<code>{trig_esc}</code>) is <b>{dist_tp_pct:.2f}%</b> from TP!\n"
                    f"Live: <code>{live_px:.3f}</code> | TP: <code>{tp:.3f}</code>",
                    state=state,
                )

    if changed or len(alerted) != len(state.get("proximity_alerted", [])):
        state["proximity_alerted"] = sorted(alerted)
        return True
    return False


def _build_ai_event_signal(symbol: str, trig: str, ctx: dict, risk_cfg: dict, equity: float) -> dict | None:
    c, h, l, a = ctx["price"], ctx["high"], ctx["low"], max(ctx["atr"], 1e-4)
    side = "LONG" if trig.endswith("_LONG") else "SHORT"
    is_fade = trig.startswith("SW_")
    mid = (h + l) / 2.0

    if side == "LONG":
        sl = (l - 0.1 * a) if is_fade else min(mid, c - 0.8 * a)
        dist = max(c - sl, 0.5 * a)
        sl = c - dist
        rr = 1.5 if not is_fade else risk_cfg.get("rr_fixed", 2.0)
        tp = c + dist * rr
    else:
        sl = (h + 0.1 * a) if is_fade else max(mid, c + 0.8 * a)
        dist = max(sl - c, 0.5 * a)
        sl = c + dist
        rr = 1.5 if not is_fade else risk_cfg.get("rr_fixed", 2.0)
        tp = c - dist * rr

    leverage = risk_cfg.get("leverage", 10)
    sl_pct = dist / c * 100
    max_sl = min(risk_cfg.get("max_stop_pct", 2.0) * 1.25, risk_cfg.get("liq_safety", 0.5) * 100 / leverage)
    if sl_pct > max_sl:
        return None

    margin_avail = min(risk_cfg.get("margin_usd", 30.0), max(equity, 1.0))
    qty = min(risk_cfg.get("risk_usd", 3.0) / dist, margin_avail * leverage / c) * risk_cfg.get("rev_size_mult", 0.5)
    risk_usd = qty * dist
    return {
        "side": side, "score": 7, "triggers": trig, "entry": c, "sl": sl, "tp1": tp, "tp2": tp,
        "sl_pct": sl_pct, "tp_pct": abs(tp - c) / c * 100, "qty": qty,
        "risk_usd": risk_usd, "reward_usd": risk_usd * rr,
        "cost_pct": 10.0, "exit_mode": "Fixed R:R", "atr": a,
    }


def _can_stack_trade(
    sig: dict,
    open_trades: list[dict],
    live_px: float,
    risk_cfg: dict,
    exec_enabled: bool = False,
) -> tuple[bool, str]:
    max_open = int(risk_cfg.get("max_open_trades", 2))
    if not open_trades:
        return True, "OK"
    if len(open_trades) >= max_open:
        return False, f"Max open trades ({max_open}) reached"

    first_trig = sig["triggers"].split()[0]
    same_side = [t for t in open_trades if t["side"] == sig["side"]]
    opp_side = [t for t in open_trades if t["side"] != sig["side"]]

    if same_side:
        if exec_enabled:
            return False, f"Hedge Mode: {sig['side']} already open on BingX"
        if not risk_cfg.get("allow_pyramid", True):
            return False, "Same-side pyramiding disabled"
        t0 = same_side[0]
        entry0, qty0 = float(t0["entry"]), float(t0["qty"])
        risk0 = max(float(t0.get("risk_usd") or 1.0), 0.01)
        sgn = 1 if t0["side"] == "LONG" else -1
        cur_r = sgn * (live_px - entry0) * qty0 / risk0
        diff_family = first_trig != (t0.get("trigger") or "").split()[0]
        if cur_r >= float(risk_cfg.get("pyramid_min_r", 0.8)) or diff_family:
            return True, "PYRAMID_OK"
        return False, f"Pyramid blocked (Trade #1 at {cur_r:+.2f}R, same family)"

    if opp_side:
        if risk_cfg.get("allow_opp_rb", True) and first_trig in ("RB", "SW"):
            return True, "OPP_REV_OK"
        return False, "Opposite trend trade blocked while open"

    return True, "OK"


def run_once() -> None:
    now_str = datetime.now(timezone.utc).strftime("%H:%M")
    config = load_json(CONFIG_FILE, {})
    risk_cfg = config.get("risk", {})
    strat_cfg = config.get("strategy", {})
    shock_cfg = config.get("shock_and_ai", {})
    notif_cfg = config.get("notifications", {})
    exec_cfg = config.get("execution", {})
    api_cfg = config.get("api", {})

    state = load_state(risk_cfg.get("initial_capital", 50.0), notif_cfg.get("daily_heartbeat", True))

    cfg_changed, state_changed = telegram_bot.process_commands(config, state)
    if cfg_changed:
        save_json(CONFIG_FILE, config)
    if state_changed:
        save_json(STATE_FILE, state)

    if state.get("paused", False):
        print(f"[{now_str}] Scanner is paused via Telegram.")
        return

    # Layer 1: Pre-Event Macro Shield (Auto USD High-Impact + Manual)
    macro = ai_analyst.check_macro_defense(config)
    if macro["warning"] and state.get("macro_warned_event") != macro["event"]:
        state["macro_warned_event"] = macro["event"]
        opens = tracker.get_open_trades()
        open_note = f"\n⚠️ You have <b>{len(opens)} open trade(s)</b> — consider moving SL to BE or closing early." if opens else ""
        ev_lbl = html.escape(str(macro["event"]))
        telegram_bot.send_telegram(
            f"🛡️ <b>Pre-Event Macro Warning:</b> <code>{ev_lbl}</code> in ~{macro['mins_to_event']} mins.\n"
            f"Defense Mode auto-locks entries {shock_cfg.get('macro_defense_min_before', 15)}m before release.{open_note}",
            state=state,
        )
        save_json(STATE_FILE, state)

    tf_cfg = config.get("timeframes", {"entry": "15m", "htf_1": "1h", "htf_2": "4h"})
    limits = config.get("kline_limits", {"15m": 1000, "1h": 300, "4h": 300})
    spacing = api_cfg.get("request_spacing_sec", 1.1)

    btc_dir = 0
    if strat_cfg.get("btc_mode", "Off") != "Off":
        df_btc = bingx_api.fetch_klines(config.get("btc_symbol", "BTC-USDT"), tf_cfg["htf_1"], limits.get("1h", 300), api_cfg)
        btc_dir = indicators.compute_htf_context(df_btc, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))["dir"]
        time.sleep(spacing)

    if risk_cfg.get("use_live_commission_rate", True):
        live_comm = market_specs.get_live_commission_rates(exec_cfg.get("mode", "live"))
        risk_cfg["fee_pct_side"] = float(live_comm["taker_pct"])
        risk_cfg["maker_fee_pct"] = float(live_comm["maker_pct"])

    if exec_cfg.get("enabled", False) and risk_cfg.get("sizing_mode") == "percent":
        bal_res = execution.get_balance_summary(exec_cfg)
        if bal_res.get("ok"):
            live_eq = float((bal_res.get("data") or {}).get("equity") or 0.0)
            if live_eq > 0:
                state["equity"] = round(live_eq, 2)

    for symbol in config.get("symbols", ["SOL-USDT"]):
        df_15m = bingx_api.fetch_klines(symbol, tf_cfg["entry"], limits.get("15m", 1000), api_cfg)
        bar_ts = int(df_15m["ts"].iloc[-1])

        # 1a. Reconcile BingX VST/live positions first so exchange SL/TP hits sync immediately
        ex_closed = tracker.reconcile_exchange_trades(symbol, config)
        _handle_closed_trades(ex_closed, config, state, bar_ts, df_15m=df_15m)

        # 1b. Grade OPEN paper trades, MFE/MAE on exchange trades, shadow signals & 4h post-exit autopsy
        closed, events = tracker.grade_open_trades(symbol, df_15m, risk_cfg)
        for ev in events:
            if ev["type"] == "TIME_STOP_REQ":
                c_res = execution.close_position_side(ev["symbol"], ev["side"], ev["qty"], exec_cfg)
                if c_res.get("ok"):
                    time.sleep(0.5)
                    ts_closed = tracker.reconcile_exchange_trades(
                        ev["symbol"], config, status_override={ev["signal_id"]: "TIME_STOP"}
                    )
                    _handle_closed_trades(ts_closed, config, state, bar_ts, df_15m=df_15m)
            elif notif_cfg.get("notify_on_close", True):
                if ev["type"] == "TP1":
                    telegram_bot.send_telegram(f"🎯 <b>TP1 HIT — {ev['symbol']}</b>\nMove SL to <code>{ev['sl']:.3f}</code> (breakeven)", state=state)
                elif ev["type"] == "BE":
                    telegram_bot.send_telegram(f"🛡️ <b>BREAKEVEN — {ev['symbol']}</b>\nReached {ev['be_at_r']}R → move SL to <code>{ev['sl']:.3f}</code>", state=state)

        _handle_closed_trades(closed, config, state, bar_ts, df_15m=df_15m)

        # 2. Fetch HTF context & evaluate closed bar
        time.sleep(spacing)
        df_1h = bingx_api.fetch_klines(symbol, tf_cfg["htf_1"], limits.get("1h", 300), api_cfg)
        ctx1 = indicators.compute_htf_context(df_1h, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))

        time.sleep(spacing)
        df_4h = bingx_api.fetch_klines(symbol, tf_cfg["htf_2"], limits.get("4h", 300), api_cfg)
        ctx2 = indicators.compute_htf_context(df_4h, strat_cfg.get("htf_fast", 20), strat_cfg.get("htf_slow", 50))

        reg_cfg = config.get("regime", {})
        chop_mode = reg_cfg.get("chop_mode", "off")
        prev_regime = state.get("regime_state", "TREND")
        reg_series = regime.compute_4h_regime_series(df_4h, reg_cfg)
        cur_regime = str(reg_series["state"][-1]) if len(reg_series["state"]) else "TREND"
        cur_adx4 = float(reg_series["adx"][-1]) if len(reg_series["adx"]) else 0.0
        cur_er4 = float(reg_series["er"][-1]) if len(reg_series["er"]) else 0.0

        state["regime_state"] = cur_regime
        state["regime_risk_mult"] = (
            float(reg_cfg.get("chop_risk_mult", 0.75))
            if (chop_mode in ("half_size", "profile") and cur_regime == "CHOP")
            else 1.0
        )

        if chop_mode != "off" and cur_regime != prev_regime:
            telegram_bot.send_telegram(
                f"🧭 <b>4H REGIME SHIFT — {symbol}</b>\n"
                f"State: <b>{prev_regime} → {cur_regime}</b> (Mode: <code>{chop_mode}</code>)\n"
                f"4h ADX: <b>{cur_adx4:.1f}</b> | 4h ER: <b>{cur_er4:.2f}</b> | Size Mult: <b>{state['regime_risk_mult']:.2f}x</b>",
                state=state,
            )

        if chop_mode == "pause" and cur_regime == "CHOP":
            print(f"[{now_str}] {symbol} | 4h Regime CHOP pause active (ADX4={cur_adx4:.1f}, ER4={cur_er4:.2f}).")
            save_json(STATE_FILE, state)
            continue

        res = indicators.evaluate_bar(df_15m, ctx1, ctx2, btc_dir, config, state["equity"], state)
        ctx = res["context"]
        ctx["regime_state"] = cur_regime
        ctx["adx4"] = round(cur_adx4, 1)
        ctx["er4"] = round(cur_er4, 2)
        state["last_context"] = ctx
        save_json(STATE_FILE, state)

        # Layer 2 & 3: Volatility Shock Tripwire + Gemini AI Analyst (deduped per bar_ts)
        ai_fired_bar = False
        if ctx.get("shock_detected") and shock_cfg.get("enabled", True) and state.get("last_shock_bar_ts") != bar_ts:
            state["last_shock_bar_ts"] = bar_ts
            pause_bars = int(shock_cfg.get("shock_pause_bars", 2))
            state["shock_pause_until_ts"] = bar_ts + pause_bars * 900_000

            tk = bingx_api.fetch_live_ticker(symbol)
            ai_res = ai_analyst.analyze_market_with_gemini(symbol, ctx, tk.get("funding_rate"), config, is_shock=True)
            trig = ai_res.get("trigger", "STAND_DOWN")
            state["shock_allow_sw"] = (ai_res.get("classification") == "LIQUIDATION_SWEEP")
            hl_txt = "\n".join(f"• {html.escape(str(h))}" for h in ai_res.get("headlines", [])[:3]) or "• None"
            ai_summary = html.escape(str(ai_res.get("summary", "")))

            brief = (
                f"🚨 <b>VOLATILITY SHOCK — {symbol}</b>\n"
                f"Range: <b>{ctx['range_atr']}x ATR</b> | Vol: <b>{ctx['vol_mult']}x MA</b> (Trend paused {pause_bars} bars)\n"
                f"🧠 <b>AI Verdict:</b> <code>{ai_res.get('classification')}</code> → <b>{trig}</b> ({ai_res.get('confidence', 0)}%)\n"
                f"📝 {ai_summary}\n\n<b>Headlines:</b>\n{hl_txt}"
            )
            ai_sig = _build_ai_event_signal(symbol, trig, ctx, risk_cfg, state["equity"]) if trig in ("NC_LONG", "NC_SHORT", "SW_LONG", "SW_SHORT") else None

            if ai_sig:
                ai_fired_bar = True
                if shock_cfg.get("ai_auto_paper", False):
                    ex_out = tracker.open_trade_with_execution(ai_sig, symbol, bar_ts, config, ctx=ctx)
                    if ex_out.get("ok"):
                        ai_sig = ex_out["sig"]
                        state["alerts_today"] += 1
                        ex_note = (
                            f"\n\n✅ <b>Auto Executed ({ex_out['mode'].upper()})!</b> Order <code>{ex_out['order_id']}</code>"
                            if ex_out["mode"] != "paper"
                            else "\n\n✅ <b>Auto Paper-Trade Logged!</b>"
                        )
                        telegram_bot.send_telegram(brief + ex_note, reply_markup=telegram_bot.signal_keyboard(ai_sig), state=state)
                    else:
                        telegram_bot.send_telegram(brief + f"\n\n⚠️ <b>Execution Rejected:</b> <code>{html.escape(str(ex_out.get('msg')))}</code>", state=state)
                else:
                    pid = uuid.uuid4().hex[:6]
                    state.setdefault("pending_ai_signals", {})[pid] = {
                        "symbol": symbol, "bar_ts": bar_ts, "sig": ai_sig, "ctx": ctx, "ts": time.time(),
                    }
                    sig_brief = (
                        f"{brief}\n\n⚡ <b>Proposed Event Trade:</b> {ai_sig['side']} <code>{trig}</code>\n"
                        f"Entry: <code>{ai_sig['entry']:.3f}</code> | SL: <code>{ai_sig['sl']:.3f}</code> | TP: <code>{ai_sig['tp2']:.3f}</code>"
                    )
                    telegram_bot.send_telegram(sig_brief, reply_markup=telegram_bot.ai_signal_keyboard(pid, ai_sig), state=state)
            else:
                telegram_bot.send_telegram(brief, state=state)
            save_json(STATE_FILE, state)

        # 3. Regular strategy signal + concurrent stacking & shadow logging
        sig = res["signal"]
        if not sig:
            print(f"[{now_str}] {symbol} | {res['reason']}")
            continue

        first_trig = sig["triggers"].split()[0]
        if ai_fired_bar and first_trig == "SW":
            continue

        if macro["active"]:
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            print(f"[{now_str}] {symbol} | Macro Shield active — logged as shadow.")
            continue

        if bar_ts < state.get("shock_pause_until_ts", 0):
            if not (first_trig == "SW" and state.get("shock_allow_sw", False)):
                tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
                print(f"[{now_str}] {symbol} | Shock pause active — logged as shadow.")
                continue

        if not in_session(strat_cfg.get("trade_session", "0000-2359")):
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            print(f"[{now_str}] {symbol} | Outside UTC session — logged as shadow.")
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
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            print(f"[{now_str}] {symbol} | Daily/weekly lock active — logged as shadow.")
            continue

        open_trades = tracker.get_open_trades(symbol)
        can_open, stack_reason = _can_stack_trade(
            sig, open_trades, ctx["price"], risk_cfg, exec_enabled=bool(exec_cfg.get("enabled", False))
        )
        if not can_open:
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            print(f"[{now_str}] {symbol} | {stack_reason} — logged as shadow.")
            continue

        # 4. Directional cooldown check
        cd_loss_same, cd_loss_opp, cd_win = risk_cfg.get("cd_loss", 5), risk_cfg.get("cd_loss_opp", 2), risk_cfg.get("cd_win", 2)
        cd_req = (cd_loss_same if sig["side"] == state.get("last_exit_side") else cd_loss_opp) if state.get("last_was_loss") else cd_win
        bars_since = (bar_ts - state.get("last_exit_ts", 0)) // 900_000
        if state.get("last_exit_ts", 0) > 0 and bars_since < cd_req:
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            print(f"[{now_str}] {symbol} | Cooldown active ({bars_since}/{cd_req} bars) — logged as shadow.")
            continue

        # 5. Execute on BingX (if enabled) + log, alert & chart
        ex_out = tracker.open_trade_with_execution(sig, symbol, bar_ts, config, ctx=ctx)
        if not ex_out.get("ok"):
            err_txt = html.escape(str(ex_out.get("msg", "Unknown error")))
            print(f"[{now_str}] {symbol} | BingX execution rejected: {err_txt}")
            telegram_bot.send_telegram(
                f"⚠️ <b>BINGX ORDER REJECTED — {symbol}</b>\n"
                f"Setup: <b>{sig['side']}</b> <code>{html.escape(str(sig['triggers']))}</code>\n"
                f"Reason: <code>{err_txt}</code>",
                state=state,
            )
            continue

        sig = ex_out["sig"]
        state["alerts_today"] += 1

        msg = telegram_bot.format_signal_alert(
            symbol=symbol, sig=sig, leverage=risk_cfg.get("leverage", 10),
            alerts_today=state["alerts_today"], max_trades_day=risk_cfg.get("max_trades_day", 5),
            alert_fmt=notif_cfg.get("alert_fmt", "Text"),
        )
        if stack_reason in ("PYRAMID_OK", "OPP_REV_OK"):
            msg = f"⚡ <b>STACKED ENTRY ({stack_reason})</b>\n" + msg
        if ex_out["mode"] != "paper":
            badge = "🧪 VST DEMO" if "vst" in ex_out["mode"] else "💸 LIVE USDT"
            msg += f"\n🔗 <b>{badge} Filled</b> • Order <code>{ex_out['order_id']}</code>"

        print(msg)
        telegram_bot.send_telegram(msg, reply_markup=telegram_bot.signal_keyboard(sig), state=state)
        if notif_cfg.get("send_chart_on_sig", True):
            telegram_bot.send_photo(charting.render_chart_png(df_15m, symbol, config, tracker.get_open_trades(symbol)), state=state)
        save_json(STATE_FILE, state)


if __name__ == "__main__":
    if "--once" in sys.argv:
        run_once()
    else:
        print("Started SOL-MTF v5.3 Scanner + Execution...")
        telegram_bot.register_commands()
        next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
        next_prox = time.time() + 30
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

                if time.time() >= next_prox:
                    now_bar_ts = (math.floor(time.time() / 900)) * 900_000
                    for sym in config.get("symbols", ["SOL-USDT"]):
                        ex_closed = tracker.reconcile_exchange_trades(sym, config)
                        _handle_closed_trades(ex_closed, config, state, now_bar_ts)

                    if not state.get("paused", False) and check_live_proximity(config, state):
                        save_json(STATE_FILE, state)
                    next_prox = time.time() + 30

                if time.time() >= next_scan:
                    run_once()
                    next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
            except Exception as e:
                print(f"[ERROR] {e}")
            time.sleep(3)
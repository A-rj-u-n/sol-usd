import copy
import json
import os
import time
import requests
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import backtester
import bingx_api
import charting
import tracker

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = str(os.getenv("TELEGRAM_CHAT_ID", ""))

ALL_TRIGGERS = ["PB", "BO", "ST", "MC", "RV", "SQ", "AV", "RB"]


def _parse_bool(v: str) -> bool:
    if v.lower() in ("true", "1", "on", "yes"):
        return True
    if v.lower() in ("false", "0", "off", "no"):
        return False
    raise ValueError("bool")


SETTINGS_SCHEMA = {
    "margin_usd":          ("risk", float, lambda x: 1 <= x <= 10000, "Margin per trade ($)"),
    "risk_usd":            ("risk", float, lambda x: 0.5 <= x <= 5000, "Max loss per trade ($)"),
    "leverage":            ("risk", int,   lambda x: 1 <= x <= 50, "Leverage (1-50x)"),
    "exit_mode":           ("risk", str,   lambda x: x in ("Fixed R:R", "Scaled"), "Fixed R:R | Scaled"),
    "rr_fixed":            ("risk", float, lambda x: 0.5 <= x <= 10.0, "Fixed R:R target"),
    "be_at_r":             ("risk", float, lambda x: 0.0 <= x <= 5.0, "Fixed-mode BE at R (0=off)"),
    "rev_size_mult":       ("risk", float, lambda x: 0.1 <= x <= 1.0, "RB size multiplier (0.1-1.0)"),
    "max_stop_pct":        ("risk", float, lambda x: 0.2 <= x <= 10.0, "Max SL % of price"),
    "allow_long":          ("risk", _parse_bool, lambda x: True, "true | false"),
    "allow_short":         ("risk", _parse_bool, lambda x: True, "true | false"),
    "max_trades_day":      ("risk", int,   lambda x: 1 <= x <= 20, "Max trades/day"),
    "max_losses_day":      ("risk", int,   lambda x: 1 <= x <= 10, "Max losses/day"),
    "max_daily_loss_pct":  ("risk", float, lambda x: 0.2 <= x <= 50.0, "Max daily loss %"),
    "max_weekly_loss_pct": ("risk", float, lambda x: 0.0 <= x <= 50.0, "Max weekly loss % (0=off)"),
    "cd_win":              ("risk", int,   lambda x: 0 <= x <= 50, "Cooldown after win (bars)"),
    "cd_loss":             ("risk", int,   lambda x: 0 <= x <= 50, "Cooldown same side after loss"),
    "cd_loss_opp":         ("risk", int,   lambda x: 0 <= x <= 50, "Cooldown opposite side after loss"),
    "max_bars":            ("risk", int,   lambda x: 0 <= x <= 500, "Time stop bars (0=off)"),
    "use_cost_filter":     ("risk", _parse_bool, lambda x: True, "true | false"),
    "max_cost_pct":        ("risk", float, lambda x: 1.0 <= x <= 100.0, "Max fee % of risk"),
    "fee_pct_side":        ("risk", float, lambda x: 0.0 <= x <= 1.0, "Fee % per side"),
    "fee_usd_side":        ("risk", float, lambda x: 0.0 <= x <= 50.0, "Fixed fee $ per side"),
    "min_score":           ("strategy", int,   lambda x: 1 <= x <= 9, "Min score (1-9)"),
    "mtf_mode":            ("strategy", str,   lambda x: x in ("Strict", "Moderate", "TF1 only", "Dynamic", "Off"), "Strict|Moderate|TF1 only|Dynamic|Off"),
    "btc_mode":            ("strategy", str,   lambda x: x in ("Off", "BTC trend agrees", "BTC not against"), "Off|BTC trend agrees|BTC not against"),
    "mem_bars":            ("strategy", int,   lambda x: 0 <= x <= 6, "Trigger memory bars (0-6)"),
    "max_chase_atr":       ("strategy", float, lambda x: 0.1 <= x <= 5.0, "Trigger memory max chase (x ATR)"),
    "atr_rank_lo":         ("strategy", float, lambda x: 0 <= x <= 100, "Min ATR percentile"),
    "atr_rank_hi":         ("strategy", float, lambda x: 0 <= x <= 100, "Max ATR percentile"),
    "chop_max":            ("strategy", float, lambda x: 0 <= x <= 100, "Max choppiness (0=off, 61.8)"),
    "adx_min":             ("strategy", float, lambda x: 5 <= x <= 60, "ADX minimum"),
    "htf_rsi_max":         ("strategy", float, lambda x: 55 <= x <= 95, "1h RSI ceiling"),
    "bo_vol_mult":         ("strategy", float, lambda x: 1.0 <= x <= 5.0, "Breakout vol mult"),
    "room_atr":            ("strategy", float, lambda x: 0.0 <= x <= 5.0, "Min room x ATR"),
    "stop_mode":           ("strategy", str,   lambda x: x in ("Swing", "ATR"), "Swing | ATR"),
    "sl_mult":             ("strategy", float, lambda x: 0.5 <= x <= 5.0, "ATR SL mult"),
    "trade_session":       ("strategy", str,   lambda x: len(x) == 9 and "-" in x, "UTC window e.g. 0000-2359"),
    "notify_on_close":     ("notifications", _parse_bool, lambda x: True, "true | false"),
    "send_chart_on_sig":   ("notifications", _parse_bool, lambda x: True, "true | false"),
    "daily_heartbeat":     ("notifications", _parse_bool, lambda x: True, "true | false (00:00 UTC summary)"),
    "alert_fmt":           ("notifications", str, lambda x: x in ("Text", "JSON"), "Text | JSON"),
}

BOT_COMMANDS = [
    {"command": "status", "description": "Live MTF context, position & quick controls"},
    {"command": "config", "description": "Interactive settings & tap-to-toggle 8 strategies"},
    {"command": "chart", "description": "Live 15m candlestick chart with EMAs & SL/TP"},
    {"command": "perf", "description": "Live P&L, win rate, PF & R-multiples"},
    {"command": "strategies", "description": "Per-strategy performance breakdown"},
    {"command": "blocked", "description": "Why setups were blocked (10d backtest)"},
    {"command": "pause", "description": "Pause market scanning"},
    {"command": "resume", "description": "Resume market scanning"},
    {"command": "help", "description": "All configurable /set keys"},
]


def _arrow(d: int) -> str:
    return "▲" if d == 1 else ("▼" if d == -1 else "■")


def register_commands() -> None:
    if not TELEGRAM_TOKEN:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/setMyCommands", json={"commands": BOT_COMMANDS}, timeout=10)
    except Exception:
        pass


def send_telegram(message: str, reply_markup: dict | None = None) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM DRY-RUN]\n" + message)
        return
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML", "disable_web_page_preview": True}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage", json=payload, timeout=10)
    r.raise_for_status()


def send_photo(png_buf, caption: str = "") -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"},
            files={"photo": ("chart.png", png_buf, "image/png")},
            timeout=15,
        )
    except Exception as e:
        print(f"[CHART SEND ERROR] {e}")


from datetime import datetime, timezone

def edit_telegram(message_id: int, message: str, reply_markup: dict | None = None) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "message_id": message_id,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    try:
        r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageText", json=payload, timeout=10)
        if not r.ok and "message is not modified" not in r.text:
            print(f"[EDIT TELEGRAM ERROR] {r.text}")
    except Exception as e:
        print(f"[EDIT TELEGRAM EXC] {e}")


def answer_callback(callback_id: str, text: str = "") -> None:
    if not TELEGRAM_TOKEN:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/answerCallbackQuery", json={"callback_query_id": callback_id, "text": text}, timeout=10)
    except Exception:
        pass


_BT_CACHE = {"ts": 0.0, "data": None}


def _get_bt_data(config: dict):
    sym = config.get("symbols", ["SOL-USDT"])[0]
    api_cfg = config.get("api", {})
    if time.time() - _BT_CACHE["ts"] > 300 or _BT_CACHE["data"] is None:
        df15 = bingx_api.fetch_klines(sym, "15m", 1000, api_cfg)
        time.sleep(0.6)
        df1h = bingx_api.fetch_klines(sym, "1h", 300, api_cfg)
        time.sleep(0.6)
        df4h = bingx_api.fetch_klines(sym, "4h", 300, api_cfg)
        _BT_CACHE["data"] = (df15, df1h, df4h)
        _BT_CACHE["ts"] = time.time()
    return _BT_CACHE["data"]


def _run_config_diff(old_cfg: dict, new_cfg: dict) -> str:
    try:
        df15, df1h, df4h = _get_bt_data(new_cfg)
        df_btc = None
        if old_cfg["strategy"].get("btc_mode") != "Off" or new_cfg["strategy"].get("btc_mode") != "Off":
            df_btc = bingx_api.fetch_klines(new_cfg.get("btc_symbol", "BTC-USDT"), "1h", 300, new_cfg.get("api", {}))
        b = backtester.run_backtest(df15, df1h, df4h, old_cfg, df_btc)
        a = backtester.run_backtest(df15, df1h, df4h, new_cfg, df_btc)
        return (
            f"\n📊 <b>10d Backtest Impact ({len(df15)} bars):</b>\n"
            f"• Trades: <b>{b['n']} → {a['n']}</b> | WR: <b>{b['wr']:.1f}% → {a['wr']:.1f}%</b>\n"
            f"• PF: <b>{b['pf']:.2f} → {a['pf']:.2f}</b> | Net: <b>${b['net']:.2f} → ${a['net']:.2f}</b> ({a['tot_r']:.2f}R)"
        )
    except Exception as e:
        return f"\n<i>(Backtest diff unavailable: {e})</i>"


def signal_keyboard(sig: dict) -> dict:
    entry_s, sl_s = f"{sig['entry']:.3f}", f"{sig['sl']:.3f}"
    tp_s = f"{sig['tp2']:.3f}" if sig.get("exit_mode") == "Fixed R:R" else f"{sig['tp1']:.3f}"
    tp_lbl = "TP" if sig.get("exit_mode") == "Fixed R:R" else "TP1"
    return {
        "inline_keyboard": [[
            {"text": f"📋 Entry {entry_s}", "copy_text": {"text": entry_s}},
            {"text": f"🛑 SL {sl_s}", "copy_text": {"text": sl_s}},
            {"text": f"🎯 {tp_lbl} {tp_s}", "copy_text": {"text": tp_s}},
        ]]
    }


def format_signal_alert(symbol: str, sig: dict, leverage: int, alerts_today: int, max_trades_day: int, alert_fmt: str = "Text") -> str:
    if alert_fmt == "JSON":
        return f"<code>{json.dumps({'action': 'buy' if sig['side'] == 'LONG' else 'sell', 'symbol': symbol, 'price': round(sig['entry'], 4), 'sl': round(sig['sl'], 4), 'tp1': round(sig['tp1'], 4), 'tp2': round(sig['tp2'], 4), 'qty': round(sig['qty'], 3), 'risk_usd': round(sig['risk_usd'], 2), 'score': sig['score'], 'strategy': sig['triggers']})}</code>"
    emoji = "🟢" if sig["side"] == "LONG" else "🔴"
    bar = "█" * int(sig["score"]) + "░" * (9 - int(sig["score"]))
    tp_line = (
        f"🎯 <b>TP:</b> <code>{sig['tp2']:.3f}</code> (+{sig['tp_pct']:.2f}%)"
        if sig["exit_mode"] == "Fixed R:R"
        else f"🎯 <b>TP1:</b> <code>{sig['tp1']:.3f}</code> | <b>TP2:</b> <code>{sig['tp2']:.3f}</code>"
    )
    return (
        f"{emoji} <b>{sig['side']} {symbol}</b>\n"
        f"<code>{sig['triggers']}</code> • Score: <b>{sig['score']}/9</b> <code>{bar}</code>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> <code>{sig['entry']:.3f}</code>\n"
        f"🛑 <b>SL:</b> <code>{sig['sl']:.3f}</code> (-{sig['sl_pct']:.2f}%)\n"
        f"{tp_line}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📦 <b>Qty:</b> <code>{sig['qty']:.3f}</code> | <b>Margin:</b> ${sig['qty'] * sig['entry'] / leverage:.2f}\n"
        f"⚖️ <b>Risk:</b> ${sig['risk_usd']:.2f} → <b>Reward:</b> ${sig['reward_usd']:.2f}\n"
        f"🧾 <b>Fees:</b> ~{sig['cost_pct']:.0f}% of risk • Alert <b>{alerts_today}/{max_trades_day}</b>"
    )


def _status_view(config: dict, state: dict) -> tuple[str, dict]:
    ctx = state.get("last_context", {})
    sym = config.get("symbols", ["SOL-USDT"])[0]
    open_tr = tracker.get_open_trade(sym)
    pos_txt = f"{open_tr['side']} {open_tr['qty']} @ {open_tr['entry']} (SL {open_tr['sl']})" if open_tr else "FLAT"
    paused = state.get("paused", False)
    refreshed_utc = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%H:%M:%S UTC")
    text = (
        f"🤖 <b>SOL-MTF v5.2 Status:</b> {'⏸ PAUSED' if paused else '✅ ACTIVE'}\n"
        f"📈 <b>Trend 15m/1h/4h:</b> {_arrow(ctx.get('trend15', 0))} {_arrow(ctx.get('dir1', 0))} {_arrow(ctx.get('dir2', 0))} ({config['strategy'].get('mtf_mode', 'Strict')})\n"
        f"📊 <b>RSI:</b> {ctx.get('rsi15', 0):.0f}/{ctx.get('rsi1', 0):.0f}/{ctx.get('rsi2', 0):.0f} | <b>ADX:</b> {ctx.get('adx15', 0):.0f}/{ctx.get('adx1', 0):.0f}/{ctx.get('adx2', 0):.0f}\n"
        f"🎯 <b>Scores:</b> L {ctx.get('scoreL', 0)}/9 • S {ctx.get('scoreS', 0)}/9 | <b>Regime:</b> {ctx.get('regime', '-')}\n"
        f"₿ <b>BTC (1h):</b> {_arrow(ctx.get('btc_dir', 0))} ({config['strategy'].get('btc_mode', 'Off')})\n"
        f"📌 <b>Position:</b> <code>{pos_txt}</code>\n"
        f"🕒 <b>Updated:</b> <code>{refreshed_utc}</code>\n"
        f"📅 <b>Today:</b> {state.get('alerts_today', 0)}/{config['risk']['max_trades_day']} tr • {state.get('losses_today', 0)}/{config['risk']['max_losses_day']} L • Eq: ${state.get('equity', 50.0):.2f}"
    )
    pause_btn = {"text": "▶️ Resume", "callback_data": "act:resume"} if paused else {"text": "⏸ Pause", "callback_data": "act:pause"}
    return text, {
        "inline_keyboard": [
            [{"text": "🔄 Refresh", "callback_data": "view:status"}, {"text": "📈 Chart", "callback_data": "act:chart"}, pause_btn],
            [{"text": "📊 Perf", "callback_data": "view:perf"}, {"text": "📋 Strats", "callback_data": "view:strategies"}, {"text": "⚙️ Config", "callback_data": "cfg:triggers"}],
        ]
    }


def _config_view(config: dict, tab: str = "triggers", diff_txt: str = "") -> tuple[str, dict]:
    r, s = config["risk"], config["strategy"]
    enabled = set(s.get("enabled_triggers", []))
    tabs = [[
        {"text": "• Triggers •" if tab == "triggers" else "Triggers", "callback_data": "cfg:triggers"},
        {"text": "• Risk & Fees •" if tab == "risk" else "Risk & Fees", "callback_data": "cfg:risk"},
        {"text": "• Filters & MTF •" if tab == "filters" else "Filters & MTF", "callback_data": "cfg:filters"},
    ]]

    if tab == "risk":
        body = (
            f"⚙️ <b>Risk, Sizing & Fees</b>\n"
            f"• <code>margin_usd</code>: ${r['margin_usd']} | <code>risk_usd</code>: ${r['risk_usd']} | <code>leverage</code>: {r['leverage']}x\n"
            f"• <code>exit_mode</code>: {r['exit_mode']} ({r['rr_fixed']}R) | <code>be_at_r</code>: {r.get('be_at_r', 0)}R\n"
            f"• <code>max_cost_pct</code>: {r['max_cost_pct']}% | <code>fee_pct_side</code>: {r['fee_pct_side']}% | <code>fee_usd_side</code>: ${r['fee_usd_side']}\n"
            f"• <code>max_trades_day</code>: {r['max_trades_day']} | <code>max_losses_day</code>: {r['max_losses_day']} | <code>max_daily_loss_pct</code>: {r['max_daily_loss_pct']}%\n"
            f"• <code>cd_win/cd_loss/opp</code>: {r['cd_win']}/{r['cd_loss']}/{r.get('cd_loss_opp', 2)} | <code>rev_size_mult</code>: {r.get('rev_size_mult', 0.5)}\n"
            f"<i>Edit any key: /set margin_usd 15</i>"
        )
        rows = tabs + [[{"text": "🤖 Back to Status", "callback_data": "view:status"}]]
    elif tab == "filters":
        body = (
            f"⚙️ <b>Filters, MTF & Memory</b>\n"
            f"• <code>min_score</code>: {s['min_score']}/9 | <code>mtf_mode</code>: <b>{s['mtf_mode']}</b>\n"
            f"• <code>mem_bars</code>: {s.get('mem_bars', 2)} | <code>max_chase_atr</code>: {s.get('max_chase_atr', 1.0)}\n"
            f"• <code>btc_mode</code>: <b>{s['btc_mode']}</b>\n"
            f"• <code>atr_rank_lo / hi</code>: {s['atr_rank_lo']} / {s['atr_rank_hi']} | <code>chop_max</code>: {s.get('chop_max', 0)}\n"
            f"<i>Edit any key: /set atr_rank_lo 10</i>"
        )
        rows = tabs + [
            [
                {"text": "Strict", "callback_data": "qset:mtf_mode:Strict"},
                {"text": "Dynamic", "callback_data": "qset:mtf_mode:Dynamic"},
                {"text": "TF1 only", "callback_data": "qset:mtf_mode:TF1 only"},
                {"text": "Off", "callback_data": "qset:mtf_mode:Off"},
            ],
            [
                {"text": "BTC: Off", "callback_data": "qset:btc_mode:Off"},
                {"text": "BTC: Not Against", "callback_data": "qset:btc_mode:BTC not against"},
                {"text": "BTC: Agrees", "callback_data": "qset:btc_mode:BTC trend agrees"},
            ],
            [{"text": "🤖 Back to Status", "callback_data": "view:status"}],
        ]
    else:
        body = f"⚙️ <b>Active Strategies (v5.2)</b> — tap to toggle\n• <code>min_score</code>: {s['min_score']}/9 | <code>mtf_mode</code>: {s['mtf_mode']} | <code>mem_bars</code>: {s.get('mem_bars', 2)}"
        r1 = [{"text": f"{'✅' if t in enabled else '❌'} {t}", "callback_data": f"tog:{t}"} for t in ALL_TRIGGERS[:4]]
        r2 = [{"text": f"{'✅' if t in enabled else '❌'} {t}", "callback_data": f"tog:{t}"} for t in ALL_TRIGGERS[4:]]
        rows = tabs + [r1, r2, [{"text": "🤖 Back to Status", "callback_data": "view:status"}]]

    return body + diff_txt, {"inline_keyboard": rows}


def _perf_view(config: dict) -> tuple[str, dict]:
    ov, _ = tracker.compute_stats(config["risk"].get("initial_capital", 50.0))
    text = (
        f"📊 <b>LIVE PERFORMANCE (trades.csv)</b>\n"
        f"• Trades: <b>{ov['n']}</b> ({ov['wins']}W / {ov['losses']}L / {ov['be']}BE)\n"
        f"• Win Rate: <b>{ov['wr']:.1f}%</b> | PF: <b>{ov['pf']:.2f}</b>\n"
        f"• Net P&L: <b>${ov['net']:.2f}</b> ({ov['net_pct']:.1f}%) | Total: <b>{ov['total_r']:.2f}R</b>\n"
        f"• Exits (TP/SL/Other): <b>{ov['tp']}/{ov['sl']}/{ov['other']}</b> | Max Streak: <b>{ov['max_streak']}</b>"
    )
    return text, {"inline_keyboard": [[{"text": "🔄 Refresh", "callback_data": "view:perf"}, {"text": "📋 Strats", "callback_data": "view:strategies"}, {"text": "🤖 Status", "callback_data": "view:status"}]]}


def _strategies_view(config: dict) -> tuple[str, dict]:
    _, by_t = tracker.compute_stats(config["risk"].get("initial_capital", 50.0))
    lines = ["📋 <b>BY STRATEGY (trades.csv)</b>"]
    for k, v in by_t.items():
        wr = v["wins"] / v["n"] * 100 if v["n"] > 0 else 0.0
        lines.append(f"• <code>{k}</code>: {v['n']} tr | {wr:.0f}% WR | ${v['gw'] - v['gl']:.2f}")
    return "\n".join(lines), {"inline_keyboard": [[{"text": "🔄 Refresh", "callback_data": "view:strategies"}, {"text": "📊 Perf", "callback_data": "view:perf"}, {"text": "🤖 Status", "callback_data": "view:status"}]]}


def _blocked_view(config: dict) -> str:
    df15, df1h, df4h = _get_bt_data(config)
    res = backtester.run_backtest(df15, df1h, df4h, config)
    blk = res["blocked"]
    tot = sum(blk.values()) or 1
    lines = [f"🚧 <b>WHY SETUPS WERE BLOCKED (10d / {len(df15)} bars)</b>"]
    for k, v in blk.items():
        if v > 0:
            lines.append(f"• {k}: <b>{v}</b> ({v / tot * 100:.1f}%)")
    return "\n".join(lines)


def _send_live_chart(config: dict) -> None:
    try:
        sym = config.get("symbols", ["SOL-USDT"])[0]
        df15 = bingx_api.fetch_klines(sym, "15m", 250, config.get("api", {}))
        png = charting.render_chart_png(df15, sym, config, tracker.get_open_trade(sym))
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": f"📈 <b>{sym} 15m Live Chart</b>", "parse_mode": "HTML"},
            files={"photo": ("chart.png", png, "image/png")},
            timeout=20,
        )
        if not r.ok:
            send_telegram(f"⚠️ Chart upload failed: <code>{r.text[:200]}</code>")
    except Exception as e:
        send_telegram(f"⚠️ Chart error: <code>{e}</code>")


def process_commands(config: dict, state: dict) -> tuple[bool, bool]:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False, False

    last_id = state.get("last_update_id", 0)
    try:
        r = requests.get(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates", params={"offset": last_id + 1, "timeout": 5}, timeout=10)
        r.raise_for_status()
        updates = r.json().get("result", [])
    except Exception:
        return False, False

    config_changed = state_changed = False

    for upd in updates:
        upd_id = upd.get("update_id", 0)
        if upd_id > state.get("last_update_id", 0):
            state["last_update_id"] = upd_id
            state_changed = True

        cb = upd.get("callback_query")
        if cb:
            if str(cb.get("message", {}).get("chat", {}).get("id", "")) != TELEGRAM_CHAT_ID:
                continue
            cb_id, msg_id, data = cb["id"], cb["message"]["message_id"], cb.get("data", "")

            if data == "view:status":
                txt, mk = _status_view(config, state)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Refreshed")
            elif data == "view:perf":
                txt, mk = _perf_view(config)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id)
            elif data == "view:strategies":
                txt, mk = _strategies_view(config)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id)
            elif data.startswith("cfg:"):
                txt, mk = _config_view(config, data.split(":", 1)[1])
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id)
            elif data == "act:chart":
                answer_callback(cb_id, "Rendering chart...")
                _send_live_chart(config)
            elif data in ("act:pause", "act:resume"):
                state["paused"] = data == "act:pause"
                state_changed = True
                txt, mk = _status_view(config, state)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Paused" if state["paused"] else "Resumed")
            elif data.startswith("tog:"):
                trig = data.split(":", 1)[1]
                if trig in ALL_TRIGGERS:
                    old_cfg = copy.deepcopy(config)
                    enabled = config.setdefault("strategy", {}).setdefault("enabled_triggers", ["PB", "BO", "ST", "MC", "RB"])
                    if trig in enabled:
                        enabled.remove(trig)
                    else:
                        enabled.append(trig)
                    config_changed = True
                    answer_callback(cb_id, f"Toggled {trig}, backtesting...")
                    diff = _run_config_diff(old_cfg, config)
                    txt, mk = _config_view(config, "triggers", diff)
                    edit_telegram(msg_id, txt, mk)
            elif data.startswith("qset:"):
                _, key, val = data.split(":", 2)
                if key in SETTINGS_SCHEMA:
                    old_cfg = copy.deepcopy(config)
                    config[SETTINGS_SCHEMA[key][0]][key] = val
                    config_changed = True
                    answer_callback(cb_id, f"{key} = {val}")
                    diff = _run_config_diff(old_cfg, config)
                    txt, mk = _config_view(config, "filters", diff)
                    edit_telegram(msg_id, txt, mk)
            continue

        msg = upd.get("message") or {}
        if str(msg.get("chat", {}).get("id", "")) != TELEGRAM_CHAT_ID:
            continue
        text = (msg.get("text") or "").strip()
        if not text.startswith("/"):
            continue

        parts = text.split()
        cmd = parts[0].lower().split("@")[0]

        if cmd == "/status":
            txt, mk = _status_view(config, state)
            send_telegram(txt, mk)
        elif cmd == "/config":
            txt, mk = _config_view(config, "triggers")
            send_telegram(txt, mk)
        elif cmd == "/chart":
            _send_live_chart(config)
        elif cmd == "/perf":
            txt, mk = _perf_view(config)
            send_telegram(txt, mk)
        elif cmd == "/strategies":
            txt, mk = _strategies_view(config)
            send_telegram(txt, mk)
        elif cmd == "/blocked":
            send_telegram(_blocked_view(config))
        elif cmd == "/help":
            lines = ["📖 <b>Configurable /set Keys:</b>"] + [f"• <code>{k}</code> — {d}" for k, (_, _, _, d) in SETTINGS_SCHEMA.items()]
            send_telegram("\n".join(lines))
        elif cmd in ("/pause", "/resume"):
            state["paused"] = cmd == "/pause"
            state_changed = True
            txt, mk = _status_view(config, state)
            send_telegram(txt, mk)
        elif cmd == "/set" and len(parts) >= 3:
            key, raw_val = parts[1].lower(), " ".join(parts[2:])
            if key not in SETTINGS_SCHEMA:
                send_telegram(f"❌ Unknown key <code>{key}</code>. Send /help to see all keys.")
                continue
            sec, cast, valid_fn, desc = SETTINGS_SCHEMA[key]
            try:
                val = cast(raw_val)
            except ValueError:
                send_telegram(f"❌ Invalid value for <code>{key}</code> ({desc}).")
                continue
            if not valid_fn(val):
                send_telegram(f"🛡️ Out of range for <code>{key}</code> ({desc}).")
                continue
            old_cfg = copy.deepcopy(config)
            config[sec][key] = val
            config_changed = True
            diff = _run_config_diff(old_cfg, config)
            send_telegram(f"✅ Updated <code>{key}</code> → <b>{val}</b>{diff}")

    return config_changed, state_changed
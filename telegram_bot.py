import json
import os
import requests
import tracker

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = str(os.getenv("TELEGRAM_CHAT_ID", ""))

ALL_TRIGGERS = ["PB", "BO", "ST", "MC", "RV", "SQ", "AV"]

GUARDRAILS = {
    "min_score": (1, 9, int, "strategy"),
    "max_trades_day": (1, 10, int, "risk"),
    "max_losses_day": (1, 10, int, "risk"),
    "leverage": (1, 50, int, "risk"),
    "cd_win": (0, 50, int, "risk"),
    "cd_loss": (0, 50, int, "risk"),
    "rr_fixed": (0.5, 10.0, float, "risk"),
}

BOT_COMMANDS = [
    {"command": "status", "description": "Live MTF context, position & quick controls"},
    {"command": "config", "description": "View settings & tap-to-toggle strategies"},
    {"command": "perf", "description": "Overall P&L, win rate, PF & R-multiples"},
    {"command": "strategies", "description": "Per-strategy performance breakdown"},
    {"command": "pause", "description": "Pause market scanning"},
    {"command": "resume", "description": "Resume market scanning"},
    {"command": "help", "description": "Command list & /set guardrails"},
]


def _arrow(d: int) -> str:
    return "▲" if d == 1 else ("▼" if d == -1 else "■")


def _api_post(method: str, payload: dict) -> dict:
    if not TELEGRAM_TOKEN:
        return {}
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/{method}"
    r = requests.post(url, json=payload, timeout=10)
    return r.json() if r.ok else {}


def register_commands() -> None:
    """Registers the native Telegram '/' menu on bot startup."""
    if not TELEGRAM_TOKEN:
        return
    try:
        _api_post("setMyCommands", {"commands": BOT_COMMANDS})
    except Exception:
        pass


def send_telegram(message: str, reply_markup: dict | None = None) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM DRY-RUN]\n" + message)
        return
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage", json=payload, timeout=10)
    r.raise_for_status()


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
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageText", json=payload, timeout=10)
    except Exception:
        pass


def answer_callback(callback_id: str, text: str = "") -> None:
    if not TELEGRAM_TOKEN:
        return
    try:
        _api_post("answerCallbackQuery", {"callback_query_id": callback_id, "text": text})
    except Exception:
        pass


# ═══════════════════════════ SIGNAL ALERTS & COPY BUTTONS ═══════════════════════════
def signal_keyboard(sig: dict) -> dict:
    """One-tap clipboard copy buttons for Entry, SL, and TP."""
    entry_s = f"{sig['entry']:.3f}"
    sl_s = f"{sig['sl']:.3f}"
    tp_s = f"{sig['tp2']:.3f}" if sig.get("exit_mode") == "Fixed R:R" else f"{sig['tp1']:.3f}"
    tp_label = "TP" if sig.get("exit_mode") == "Fixed R:R" else "TP1"

    row = [
        {"text": f"📋 Entry {entry_s}", "copy_text": {"text": entry_s}},
        {"text": f"🛑 SL {sl_s}", "copy_text": {"text": sl_s}},
        {"text": f"🎯 {tp_label} {tp_s}", "copy_text": {"text": tp_s}},
    ]
    return {"inline_keyboard": [row]}


def format_signal_alert(
    symbol: str, sig: dict, leverage: int, alerts_today: int, max_trades_day: int, alert_fmt: str = "Text"
) -> str:
    if alert_fmt == "JSON":
        payload = {
            "action": "buy" if sig["side"] == "LONG" else "sell",
            "symbol": symbol,
            "price": round(sig["entry"], 4),
            "sl": round(sig["sl"], 4),
            "tp1": round(sig["tp1"], 4),
            "tp2": round(sig["tp2"], 4),
            "qty": round(sig["qty"], 3),
            "notional": round(sig["qty"] * sig["entry"], 2),
            "margin": round(sig["qty"] * sig["entry"] / leverage, 2),
            "risk_usd": round(sig["risk_usd"], 2),
            "reward_usd": round(sig["reward_usd"], 2),
            "score": sig["score"],
            "strategy": sig["triggers"],
        }
        return f"<code>{json.dumps(payload)}</code>"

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
        f"📦 <b>Qty:</b> <code>{sig['qty']:.3f}</code>\n"
        f"💵 <b>Notional:</b> ${sig['qty'] * sig['entry']:.2f} | <b>Margin:</b> ${sig['qty'] * sig['entry'] / leverage:.2f}\n"
        f"⚖️ <b>Risk:</b> ${sig['risk_usd']:.2f} → <b>Reward:</b> ${sig['reward_usd']:.2f}\n"
        f"🧾 <b>Fees:</b> ~{sig['cost_pct']:.0f}% of risk • Alert <b>{alerts_today}/{max_trades_day}</b>"
    )


# ═══════════════════════════ INTERACTIVE VIEWS ═══════════════════════════
def _status_view(config: dict, state: dict) -> tuple[str, dict]:
    ctx = state.get("last_context", {})
    sym = config.get("symbols", ["SOL-USDT"])[0]
    open_tr = tracker.get_open_trade(sym)
    pos_txt = f"{open_tr['side']} {open_tr['qty']} @ {open_tr['entry']} (SL {open_tr['sl']})" if open_tr else "FLAT"
    paused = state.get("paused", False)
    status_txt = "⏸ PAUSED" if paused else "✅ ACTIVE"

    text = (
        f"🤖 <b>SOL-MTF v4 Status:</b> {status_txt}\n"
        f"📈 <b>Trend 15m/1h/4h:</b> {_arrow(ctx.get('trend15', 0))} {_arrow(ctx.get('dir1', 0))} {_arrow(ctx.get('dir2', 0))}\n"
        f"📊 <b>RSI:</b> {ctx.get('rsi15', 0):.0f}/{ctx.get('rsi1', 0):.0f}/{ctx.get('rsi2', 0):.0f} | "
        f"<b>ADX:</b> {ctx.get('adx15', 0):.0f}/{ctx.get('adx1', 0):.0f}/{ctx.get('adx2', 0):.0f}\n"
        f"🎯 <b>Scores:</b> L {ctx.get('scoreL', 0)}/9 • S {ctx.get('scoreS', 0)}/9 | <b>Regime:</b> {ctx.get('regime', '-')}\n"
        f"₿ <b>BTC (1h):</b> {_arrow(ctx.get('btc_dir', 0))} ({config['strategy'].get('btc_mode', 'Off')})\n"
        f"📌 <b>Position:</b> <code>{pos_txt}</code>\n"
        f"📅 <b>Today:</b> {state.get('alerts_today', 0)}/{config['risk']['max_trades_day']} trades • "
        f"{state.get('losses_today', 0)}/{config['risk']['max_losses_day']} losses • "
        f"Eq: ${state.get('equity', config['risk']['initial_capital']):.2f}"
    )
    pause_btn = (
        {"text": "▶️ Resume", "callback_data": "act:resume"}
        if paused
        else {"text": "⏸ Pause", "callback_data": "act:pause"}
    )
    markup = {
        "inline_keyboard": [
            [{"text": "🔄 Refresh", "callback_data": "view:status"}, pause_btn],
            [
                {"text": "📊 Perf", "callback_data": "view:perf"},
                {"text": "📋 Strategies", "callback_data": "view:strategies"},
                {"text": "⚙️ Config", "callback_data": "view:config"},
            ],
        ]
    }
    return text, markup


def _config_view(config: dict) -> tuple[str, dict]:
    r, s = config["risk"], config["strategy"]
    enabled = set(s.get("enabled_triggers", []))
    text = (
        f"⚙️ <b>Current Config</b>\n"
        f"• <code>min_score</code>: {s['min_score']} | <code>mtf_mode</code>: {s['mtf_mode']}\n"
        f"• <code>exit_mode</code>: {r['exit_mode']} | <code>rr_fixed</code>: {r['rr_fixed']}\n"
        f"• <code>leverage</code>: {r['leverage']}x | <code>max_trades_day</code>: {r['max_trades_day']}\n"
        f"• <code>cd_win/cd_loss</code>: {r['cd_win']}/{r['cd_loss']} bars\n\n"
        f"<i>Tap any strategy below to toggle ON/OFF:</i>"
    )
    row1 = [{"text": f"{'✅' if t in enabled else '❌'} {t}", "callback_data": f"tog:{t}"} for t in ALL_TRIGGERS[:4]]
    row2 = [{"text": f"{'✅' if t in enabled else '❌'} {t}", "callback_data": f"tog:{t}"} for t in ALL_TRIGGERS[4:]]
    row3 = [{"text": "🤖 Back to Status", "callback_data": "view:status"}]
    return text, {"inline_keyboard": [row1, row2, row3]}


def _perf_view(config: dict) -> tuple[str, dict]:
    ov, _ = tracker.compute_stats(config["risk"].get("initial_capital", 50.0))
    text = (
        f"📊 <b>PERFORMANCE (fees + slippage)</b>\n"
        f"• Trades: <b>{ov['n']}</b> ({ov['wins']}W / {ov['losses']}L / {ov['be']}BE)\n"
        f"• Win Rate: <b>{ov['wr']:.1f}%</b> | PF: <b>{ov['pf']:.2f}</b>\n"
        f"• Net P&L: <b>${ov['net']:.2f}</b> ({ov['net_pct']:.1f}%)\n"
        f"• Total R: <b>{ov['total_r']:.2f}R</b> | Exp: <b>{ov['exp_r']:.2f}R</b>\n"
        f"• Exits (TP/SL/Other): <b>{ov['tp']}/{ov['sl']}/{ov['other']}</b> | Max Loss Streak: <b>{ov['max_streak']}</b>"
    )
    markup = {
        "inline_keyboard": [[
            {"text": "🔄 Refresh", "callback_data": "view:perf"},
            {"text": "📋 Strategies", "callback_data": "view:strategies"},
            {"text": "🤖 Status", "callback_data": "view:status"},
        ]]
    }
    return text, markup


def _strategies_view(config: dict) -> tuple[str, dict]:
    _, by_t = tracker.compute_stats(config["risk"].get("initial_capital", 50.0))
    lines = ["📋 <b>BY STRATEGY</b>"]
    for k, v in by_t.items():
        wr = v["wins"] / v["n"] * 100 if v["n"] > 0 else 0.0
        net = v["gw"] - v["gl"]
        lines.append(f"• <code>{k}</code>: {v['n']} tr | {wr:.0f}% WR | ${net:.2f}")
    markup = {
        "inline_keyboard": [[
            {"text": "🔄 Refresh", "callback_data": "view:strategies"},
            {"text": "📊 Perf", "callback_data": "view:perf"},
            {"text": "🤖 Status", "callback_data": "view:status"},
        ]]
    }
    return "\n".join(lines), markup


def _help_text() -> str:
    keys = "\n".join(f"• <code>{k}</code> ({lo}–{hi})" for k, (lo, hi, _, _) in GUARDRAILS.items())
    return (
        f"📖 <b>SOL-MTF v4 Help</b>\n"
        f"/status — Live MTF context & quick controls\n"
        f"/config — Settings & tap-to-toggle strategies\n"
        f"/perf — Overall P&L & R-multiple stats\n"
        f"/strategies — Per-trigger breakdown\n"
        f"/toggle <code>SQ</code> — Toggle any trigger\n"
        f"/pause | /resume — Pause or resume scanner\n\n"
        f"<b>Allowed /set keys:</b>\n{keys}\n"
        f"<i>Example: /set min_score 7</i>"
    )


# ═══════════════════════════ COMMAND & BUTTON POLLING ═══════════════════════════
def process_commands(config: dict, state: dict) -> tuple[bool, bool]:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False, False

    last_id = state.get("last_update_id", 0)
    try:
        r = requests.get(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
            params={"offset": last_id + 1, "timeout": 5},
            timeout=10,
        )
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

        # 1. Handle Inline Button Taps
        cb = upd.get("callback_query")
        if cb:
            cb_chat = str(cb.get("message", {}).get("chat", {}).get("id", ""))
            if cb_chat != TELEGRAM_CHAT_ID:
                continue
            cb_id = cb["id"]
            msg_id = cb["message"]["message_id"]
            data = cb.get("data", "")

            if data == "view:status":
                txt, mk = _status_view(config, state)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Refreshed")
            elif data == "view:config":
                txt, mk = _config_view(config)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id)
            elif data == "view:perf":
                txt, mk = _perf_view(config)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Refreshed")
            elif data == "view:strategies":
                txt, mk = _strategies_view(config)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Refreshed")
            elif data in ("act:pause", "act:resume"):
                state["paused"] = data == "act:pause"
                state_changed = True
                txt, mk = _status_view(config, state)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Paused" if state["paused"] else "Resumed")
            elif data.startswith("tog:"):
                trig = data.split(":", 1)[1]
                if trig in ALL_TRIGGERS:
                    enabled = config.setdefault("strategy", {}).setdefault("enabled_triggers", ["PB", "BO", "ST", "MC"])
                    if trig in enabled:
                        enabled.remove(trig)
                        toast = f"{trig} OFF"
                    else:
                        enabled.append(trig)
                        toast = f"{trig} ON"
                    config_changed = True
                    txt, mk = _config_view(config)
                    edit_telegram(msg_id, txt, mk)
                    answer_callback(cb_id, toast)
            continue

        # 2. Handle Slash Commands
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
            txt, mk = _config_view(config)
            send_telegram(txt, mk)
        elif cmd == "/perf":
            txt, mk = _perf_view(config)
            send_telegram(txt, mk)
        elif cmd == "/strategies":
            txt, mk = _strategies_view(config)
            send_telegram(txt, mk)
        elif cmd == "/help":
            send_telegram(_help_text())
        elif cmd == "/pause":
            state["paused"] = True
            state_changed = True
            txt, mk = _status_view(config, state)
            send_telegram(txt, mk)
        elif cmd == "/resume":
            state["paused"] = False
            state_changed = True
            txt, mk = _status_view(config, state)
            send_telegram(txt, mk)
        elif cmd == "/toggle" and len(parts) == 2:
            trig = parts[1].upper()
            if trig not in ALL_TRIGGERS:
                send_telegram(f"❌ Unknown strategy <code>{trig}</code>. Use: {', '.join(ALL_TRIGGERS)}")
                continue
            enabled = config.setdefault("strategy", {}).setdefault("enabled_triggers", ["PB", "BO", "ST", "MC"])
            if trig in enabled:
                enabled.remove(trig)
            else:
                enabled.append(trig)
            config_changed = True
            txt, mk = _config_view(config)
            send_telegram(txt, mk)
        elif cmd == "/set" and len(parts) == 3:
            key, raw_val = parts[1].lower(), parts[2]
            if key not in GUARDRAILS:
                send_telegram(f"❌ Unknown setting <code>{key}</code>. Send /help to see allowed keys.")
                continue
            lo, hi, cast, section = GUARDRAILS[key]
            try:
                val = cast(raw_val)
            except ValueError:
                send_telegram(f"❌ Invalid value: <code>{raw_val}</code>")
                continue
            if not (lo <= val <= hi):
                send_telegram(f"🛡️ Guardrail: <code>{key}</code> must be between {lo} and {hi}.")
                continue
            config[section][key] = val
            config_changed = True
            send_telegram(f"✅ Updated <code>{key}</code> to <b>{val}</b>.")

    return config_changed, state_changed
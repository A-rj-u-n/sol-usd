import os
import requests

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = str(os.getenv("TELEGRAM_CHAT_ID", ""))

# Hardcoded safety guardrails for /set commands
GUARDRAILS = {
    "min_score": (5, 9, int),
    "max_trades_day": (1, 5, int),
    "leverage": (1, 10, int),
    "cooldown_bars": (1, 20, int),
}


def send_telegram(message: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM DRY-RUN]\n" + message)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    r = requests.post(
        url,
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=10,
    )
    r.raise_for_status()


def format_signal_alert(
    symbol: str,
    side: str,
    entry: float,
    sl: float,
    tp: float,
    sl_pct: float,
    tp_pct: float,
    qty: float,
    leverage: int,
    risk_usd: float,
    rr_fixed: float,
    cost_pct: float,
    score: int,
    triggers: str,
    alerts_today: int,
    max_trades_day: int,
) -> str:
    emoji = "🟢" if side == "LONG" else "🔴"
    bar = "█" * int(score) + "░" * (9 - int(score))
    return (
        f"{emoji} <b>{side} {symbol}</b>\n"
        f"<code>{triggers}</code> • Score: <b>{score}/9</b> <code>{bar}</code>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> <code>{entry:.3f}</code>\n"
        f"🛑 <b>SL:</b> <code>{sl:.3f}</code> (-{sl_pct:.2f}%)\n"
        f"🎯 <b>TP:</b> <code>{tp:.3f}</code> (+{tp_pct:.2f}%)\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📦 <b>Qty:</b> <code>{qty:.3f}</code>\n"
        f"💵 <b>Notional:</b> ${qty * entry:.2f} | <b>Margin:</b> ${qty * entry / leverage:.2f}\n"
        f"⚖️ <b>Risk:</b> ${risk_usd:.2f} → <b>Reward:</b> ${risk_usd * rr_fixed:.2f}\n"
        f"🧾 <b>Fees:</b> ~{cost_pct:.0f}% of risk • Alert <b>{alerts_today}/{max_trades_day}</b>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"<i>⏱ 1 trade at a time • 24h time stop</i>"
    )


def process_commands(config: dict, state: dict) -> tuple[bool, bool]:
    """
    Polls Telegram for /commands from the authorized chat ID.
    Returns (config_changed, state_changed).
    """
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False, False

    last_id = state.get("last_update_id", 0)
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates"
    try:
        r = requests.get(url, params={"offset": last_id + 1, "timeout": 5}, timeout=10)
        r.raise_for_status()
        updates = r.json().get("result", [])
    except Exception:
        return False, False

    config_changed = False
    state_changed = False

    for upd in updates:
        upd_id = upd.get("update_id", 0)
        if upd_id > state.get("last_update_id", 0):
            state["last_update_id"] = upd_id
            state_changed = True

        msg = upd.get("message") or {}
        chat_id = str(msg.get("chat", {}).get("id", ""))
        text = (msg.get("text") or "").strip()

        # Ignore messages from anyone else
        if chat_id != TELEGRAM_CHAT_ID or not text.startswith("/"):
            continue

        parts = text.split()
        cmd = parts[0].lower()

        if cmd == "/status":
            paused = state.get("paused", False)
            status_txt = "⏸ PAUSED" if paused else "✅ ACTIVE"
            send_telegram(
                f"🤖 <b>Bot Status:</b> {status_txt}\n"
                f"📊 Alerts today: <b>{state.get('alerts_today', 0)}/{config['risk']['max_trades_day']}</b>\n"
                f"🎯 Min Score: <b>{config['strategy']['min_score']}/9</b> | "
                f"Leverage: <b>{config['risk']['leverage']}x</b>"
            )

        elif cmd == "/config":
            send_telegram(
                f"⚙️ <b>Current Config</b>\n"
                f"• <code>min_score</code>: {config['strategy']['min_score']} (5–9)\n"
                f"• <code>max_trades_day</code>: {config['risk']['max_trades_day']} (1–5)\n"
                f"• <code>leverage</code>: {config['risk']['leverage']} (1–10)\n"
                f"• <code>cooldown_bars</code>: {config['risk']['cooldown_bars']} (1–20)\n\n"
                f"<i>Change with: /set min_score 7</i>"
            )

        elif cmd == "/pause":
            state["paused"] = True
            state_changed = True
            send_telegram("⏸ Scanner <b>paused</b>. Send /resume to restart.")

        elif cmd == "/resume":
            state["paused"] = False
            state_changed = True
            send_telegram("▶️ Scanner <b>resumed</b>.")

        elif cmd == "/set" and len(parts) == 3:
            key, raw_val = parts[1].lower(), parts[2]
            if key not in GUARDRAILS:
                send_telegram(f"❌ Unknown setting <code>{key}</code>. Send /config to see allowed keys.")
                continue
            lo, hi, cast = GUARDRAILS[key]
            try:
                val = cast(raw_val)
            except ValueError:
                send_telegram(f"❌ Invalid number: <code>{raw_val}</code>")
                continue
            if not (lo <= val <= hi):
                send_telegram(f"🛡️ Guardrail blocked: <code>{key}</code> must be between {lo} and {hi}.")
                continue

            if key == "min_score":
                config["strategy"]["min_score"] = val
            else:
                config["risk"][key] = val
            config_changed = True
            send_telegram(f"✅ Updated <code>{key}</code> to <b>{val}</b>.")

    return config_changed, state_changed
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


def _arrow(d: int) -> str:
    return "▲" if d == 1 else ("▼" if d == -1 else "■")


def send_telegram(message: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM DRY-RUN]\n" + message)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    r = requests.post(
        url,
        json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML", "disable_web_page_preview": True},
        timeout=10,
    )
    r.raise_for_status()


def format_signal_alert(symbol: str, sig: dict, leverage: int, alerts_today: int, max_trades_day: int, alert_fmt: str = "Text") -> str:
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

        msg = upd.get("message") or {}
        if str(msg.get("chat", {}).get("id", "")) != TELEGRAM_CHAT_ID:
            continue
        text = (msg.get("text") or "").strip()
        if not text.startswith("/"):
            continue

        parts = text.split()
        cmd = parts[0].lower()

        if cmd == "/status":
            ctx = state.get("last_context", {})
            sym = config.get("symbols", ["SOL-USDT"])[0]
            open_tr = tracker.get_open_trade(sym)
            pos_txt = f"{open_tr['side']} {open_tr['qty']} @ {open_tr['entry']} (SL {open_tr['sl']})" if open_tr else "FLAT"
            status_txt = "⏸ PAUSED" if state.get("paused") else "✅ ACTIVE"
            send_telegram(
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

        elif cmd == "/perf":
            ov, _ = tracker.compute_stats(config["risk"].get("initial_capital", 50.0))
            send_telegram(
                f"📊 <b>PERFORMANCE (fees + slippage)</b>\n"
                f"• Trades: <b>{ov['n']}</b> ({ov['wins']}W / {ov['losses']}L / {ov['be']}BE)\n"
                f"• Win Rate: <b>{ov['wr']:.1f}%</b> | PF: <b>{ov['pf']:.2f}</b>\n"
                f"• Net P&L: <b>${ov['net']:.2f}</b> ({ov['net_pct']:.1f}%)\n"
                f"• Total R: <b>{ov['total_r']:.2f}R</b> | Exp: <b>{ov['exp_r']:.2f}R</b>\n"
                f"• Exits (TP/SL/Other): <b>{ov['tp']}/{ov['sl']}/{ov['other']}</b> | Max Loss Streak: <b>{ov['max_streak']}</b>"
            )

        elif cmd == "/strategies":
            _, by_t = tracker.compute_stats(config["risk"].get("initial_capital", 50.0))
            lines = ["📋 <b>BY STRATEGY</b>"]
            for k, v in by_t.items():
                wr = v["wins"] / v["n"] * 100 if v["n"] > 0 else 0.0
                net = v["gw"] - v["gl"]
                lines.append(f"• <code>{k}</code>: {v['n']} tr | {wr:.0f}% WR | ${net:.2f}")
            send_telegram("\n".join(lines))

        elif cmd == "/config":
            r, s = config["risk"], config["strategy"]
            enabled = set(s.get("enabled_triggers", []))
            trig_status = " ".join(f"{t}:{'✅' if t in enabled else '❌'}" for t in ALL_TRIGGERS)
            send_telegram(
                f"⚙️ <b>Current Config</b>\n"
                f"• <code>min_score</code>: {s['min_score']} | <code>mtf_mode</code>: {s['mtf_mode']}\n"
                f"• <b>Triggers:</b> <code>{trig_status}</code>\n"
                f"• <code>exit_mode</code>: {r['exit_mode']} | <code>rr_fixed</code>: {r['rr_fixed']}\n"
                f"• <code>leverage</code>: {r['leverage']}x | <code>max_trades_day</code>: {r['max_trades_day']}\n"
                f"• <code>cd_win/cd_loss</code>: {r['cd_win']}/{r['cd_loss']} bars\n\n"
                f"<i>Toggle: /toggle SQ • Set: /set min_score 7</i>"
            )

        elif cmd == "/pause":
            state["paused"] = True
            state_changed = True
            send_telegram("⏸ Scanner <b>paused</b>. Send /resume to restart.")

        elif cmd == "/toggle" and len(parts) == 2:
            trig = parts[1].upper()
            if trig not in ALL_TRIGGERS:
                send_telegram(f"❌ Unknown strategy <code>{trig}</code>. Use: {', '.join(ALL_TRIGGERS)}")
                continue
            enabled = config.setdefault("strategy", {}).setdefault("enabled_triggers", ["PB", "BO", "ST", "MC"])
            if trig in enabled:
                enabled.remove(trig)
                state_msg = "OFF"
            else:
                enabled.append(trig)
                state_msg = "ON"
            config_changed = True
            send_telegram(
                f"🔁 Strategy <code>{trig}</code> is now <b>{state_msg}</b>.\n"
                f"Active: <code>{', '.join(enabled) or 'none'}</code>"
            )

        elif cmd == "/resume":
            state["paused"] = False
            state_changed = True
            send_telegram("▶️ Scanner <b>resumed</b>.")

        elif cmd == "/set" and len(parts) == 3:
            key, raw_val = parts[1].lower(), parts[2]
            if key not in GUARDRAILS:
                send_telegram(f"❌ Unknown setting <code>{key}</code>. Allowed: {', '.join(GUARDRAILS)}")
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
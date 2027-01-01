import copy
import json
import os
import threading
import time
import requests
import html
from datetime import datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo
    _IST = ZoneInfo("Asia/Kolkata")
except Exception:
    _IST = timezone(timedelta(hours=5, minutes=30))

import ai_analyst
import alert_router
import analog_search
import anomaly_radar
import backtester
import bingx_api
import charting
import drift_auditor
import ephemeral_engine
import execution
import ghost_tracker
import hive_mind
import intel_feed
import market_specs
import mimir_telemetry
import ml_scorer
import news_sentinel
import onboard_lab
import ops_copilot
import ops_tools
import pair_radar
import state_io
import strategies
import strategy_registry
import sweep
import tactical_strategist
import tracker
import vm_hygiene
import vlm_jury

_CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
_CHART_LOCK = threading.Lock()
_CHART_STATE: dict = {"running": False, "thread": None}


def _primary_symbol(config: dict) -> str:
    pairs = tracker.get_configured_pairs(config)
    return next(iter(pairs), "SOL-USDT")


def _snapshot_cfg(config: dict, reason: str) -> None:
    """Persists a pre-mutation config backup (latest 5 kept) before any Telegram config change."""
    state_io.save_config_snapshot(_CONFIG_FILE, data=config, reason=reason)


def _pair_state_for(state: dict, sym: str) -> dict:
    ps = (state.get("pair_states") or {}).get(sym.upper())
    if isinstance(ps, dict):
        return ps
    return {}

ai_analyst.load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = str(os.getenv("TELEGRAM_CHAT_ID", ""))

ALL_TRIGGERS = ["PB", "BO", "ST", "MC", "RV", "SQ", "AV", "RB", "SW"]
MODE_FILTERS = {"all", "vst", "paper", "live"}


def _parse_bool(v: str) -> bool:
    if v.lower() in ("true", "1", "on", "yes"):
        return True
    if v.lower() in ("false", "0", "off", "no"):
        return False
    raise ValueError("bool")


SETTINGS_SCHEMA = {
    "margin_usd":               ("risk", "margin_usd", float, lambda x: 1 <= x <= 10000, "Margin per trade ($)", True),
    "risk_usd":                 ("risk", "risk_usd", float, lambda x: 0.5 <= x <= 5000, "Max loss per trade ($)", True),
    "sizing_mode":              ("risk", "sizing_mode", str, lambda x: x in ("fixed", "percent"), "fixed | percent", True),
    "risk_pct":                 ("risk", "risk_pct", float, lambda x: 0.25 <= x <= 25.0, "Equity risk % per trade", True),
    "maker_tp":                 ("risk", "maker_tp", _parse_bool, lambda x: True, "Maker TP limit order (true|false)", True),
    "chop_mode":                ("regime", "chop_mode", str, lambda x: x in ("off", "pause", "half_size", "profile"), "off|pause|half_size|profile", True),
    "leverage":                 ("risk", "leverage", int, lambda x: 1 <= x <= 50, "Leverage (1-50x)", True),
    "exit_mode":                ("risk", "exit_mode", str, lambda x: x in ("Fixed R:R", "Scaled"), "Fixed R:R | Scaled", True),
    "rr_fixed":                 ("risk", "rr_fixed", float, lambda x: 0.5 <= x <= 10.0, "Fixed R:R target", True),
    "be_at_r":                  ("risk", "be_at_r", float, lambda x: 0.0 <= x <= 5.0, "Fixed-mode BE at R (0=off)", True),
    "rev_size_mult":            ("risk", "rev_size_mult", float, lambda x: 0.1 <= x <= 1.0, "RB/SW size mult (0.1-1.0)", True),
    "max_stop_pct":             ("risk", "max_stop_pct", float, lambda x: 0.2 <= x <= 10.0, "Max SL % of price", True),
    "max_open_trades":          ("risk", "max_open_trades", int, lambda x: 1 <= x <= 5, "Max concurrent open trades (1-5)", True),
    "allow_pyramid":            ("risk", "allow_pyramid", _parse_bool, lambda x: True, "Same-side pyramiding (true|false)", True),
    "pyramid_min_r":            ("risk", "pyramid_min_r", float, lambda x: 0.0 <= x <= 3.0, "Min +R on Trade #1 to pyramid", True),
    "allow_opp_rb":             ("risk", "allow_opp_rb", _parse_bool, lambda x: True, "Allow opposite RB/SW while open", True),
    "anti_tilt":                ("risk", "anti_tilt", _parse_bool, lambda x: True, "Halve size after losing streak", True),
    "anti_tilt_losses":         ("risk", "anti_tilt_losses", int, lambda x: 1 <= x <= 5, "Consecutive losses for anti-tilt", True),
    "anti_tilt_mult":           ("risk", "anti_tilt_mult", float, lambda x: 0.2 <= x <= 1.0, "Anti-tilt size multiplier", True),
    "allow_long":               ("risk", "allow_long", _parse_bool, lambda x: True, "true | false", True),
    "allow_short":              ("risk", "allow_short", _parse_bool, lambda x: True, "true | false", True),
    "max_trades_day":           ("risk", "max_trades_day", int, lambda x: 1 <= x <= 20, "Max trades/day", False),
    "max_losses_day":           ("risk", "max_losses_day", int, lambda x: 1 <= x <= 10, "Max losses/day", False),
    "max_daily_loss_pct":       ("risk", "max_daily_loss_pct", float, lambda x: 0.2 <= x <= 50.0, "Max daily loss %", False),
    "max_weekly_loss_pct":      ("risk", "max_weekly_loss_pct", float, lambda x: 0.0 <= x <= 50.0, "Max weekly loss % (0=off)", False),
    "cd_win":                   ("risk", "cd_win", int, lambda x: 0 <= x <= 50, "Cooldown after win (bars)", True),
    "cd_loss":                  ("risk", "cd_loss", int, lambda x: 0 <= x <= 50, "Cooldown same side after loss", True),
    "cd_loss_opp":              ("risk", "cd_loss_opp", int, lambda x: 0 <= x <= 50, "Cooldown opposite side after loss", True),
    "max_bars":                 ("risk", "max_bars", int, lambda x: 0 <= x <= 500, "Time stop bars (0=off)", True),
    "use_cost_filter":          ("risk", "use_cost_filter", _parse_bool, lambda x: True, "true | false", True),
    "max_cost_pct":             ("risk", "max_cost_pct", float, lambda x: 1.0 <= x <= 100.0, "Max fee % of risk", True),
    "fee_pct_side":             ("risk", "fee_pct_side", float, lambda x: 0.0 <= x <= 1.0, "Fee % per side", True),
    "fee_usd_side":             ("risk", "fee_usd_side", float, lambda x: 0.0 <= x <= 50.0, "Fixed fee $ per side", True),
    "min_score":                ("strategy", "min_score", int, lambda x: 1 <= x <= 9, "Min score (1-9)", True),
    "mtf_mode":                 ("strategy", "mtf_mode", str, lambda x: x in ("Strict", "Moderate", "TF1 only", "Dynamic", "Off"), "Strict|Moderate|TF1 only|Dynamic|Off", True),
    "btc_mode":                 ("strategy", "btc_mode", str, lambda x: x in ("Off", "BTC trend agrees", "BTC not against"), "Off|BTC trend agrees|BTC not against", True),
    "mem_bars":                 ("strategy", "mem_bars", int, lambda x: 0 <= x <= 6, "Trigger memory bars (0-6)", True),
    "max_chase_atr":            ("strategy", "max_chase_atr", float, lambda x: 0.1 <= x <= 5.0, "Trigger memory max chase (x ATR)", True),
    "atr_rank_lo":              ("strategy", "atr_rank_lo", float, lambda x: 0 <= x <= 100, "Min ATR percentile", True),
    "atr_rank_hi":              ("strategy", "atr_rank_hi", float, lambda x: 0 <= x <= 100, "Max ATR percentile", True),
    "chop_max":                 ("strategy", "chop_max", float, lambda x: 0 <= x <= 100, "Max choppiness (0=off, 61.8)", True),
    "adx_min":                  ("strategy", "adx_min", float, lambda x: 5 <= x <= 60, "ADX minimum", True),
    "htf_rsi_max":              ("strategy", "htf_rsi_max", float, lambda x: 55 <= x <= 95, "1h RSI ceiling", True),
    "bo_vol_mult":              ("strategy", "bo_vol_mult", float, lambda x: 1.0 <= x <= 5.0, "Breakout vol mult", True),
    "rev_lookback":             ("strategy", "rev_lookback", int, lambda x: 5 <= x <= 80, "RB swing lookback bars", True),
    "room_atr":                 ("strategy", "room_atr", float, lambda x: 0.0 <= x <= 5.0, "Min room x ATR", True),
    "stop_mode":                ("strategy", "stop_mode", str, lambda x: x in ("Swing", "ATR"), "Swing | ATR", True),
    "sl_mult":                  ("strategy", "sl_mult", float, lambda x: 0.5 <= x <= 5.0, "ATR SL mult", True),
    "trade_session":            ("strategy", "trade_session", str, lambda x: len(x) == 9 and "-" in x, "UTC window e.g. 0000-2359", False),
    "shock_enabled":            ("shock_and_ai", "enabled", _parse_bool, lambda x: True, "Enable shock tripwire & AI", True),
    "gemini_model":             ("shock_and_ai", "gemini_model", str, lambda x: len(x) >= 6, "Gemini model ID (e.g. gemini-3.5-flash-lite)", False),
    "ai_auto_paper":            ("shock_and_ai", "ai_auto_paper", _parse_bool, lambda x: True, "Auto take AI shock triggers", False),
    "ai_shock_entries":         ("shock_and_ai", "ai_shock_entries", _parse_bool, lambda x: True, "Enable legacy AI shock entry proposals (false=off)", False),
    "auto_macro_calendar":      ("shock_and_ai", "auto_macro_calendar", _parse_bool, lambda x: True, "Auto-sync USD High-Impact macro calendar", False),
    "macro_defense_min_before": ("shock_and_ai", "macro_defense_min_before", int, lambda x: 0 <= x <= 120, "Minutes before macro event to lock", False),
    "macro_defense_min_after":  ("shock_and_ai", "macro_defense_min_after", int, lambda x: 0 <= x <= 120, "Minutes after macro event to lock", False),
    "shock_atr_mult":           ("shock_and_ai", "shock_atr_mult", float, lambda x: 1.5 <= x <= 8.0, "Shock range x ATR threshold", True),
    "shock_vol_mult":           ("shock_and_ai", "shock_vol_mult", float, lambda x: 1.5 <= x <= 10.0, "Shock volume x VolMA threshold", True),
    "shock_pause_bars":         ("shock_and_ai", "shock_pause_bars", int, lambda x: 0 <= x <= 10, "Bars to pause trend after shock", True),
    "notify_on_close":          ("notifications", "notify_on_close", _parse_bool, lambda x: True, "true | false", False),
    "send_chart_on_sig":        ("notifications", "send_chart_on_sig", _parse_bool, lambda x: True, "true | false", False),
    "daily_heartbeat":          ("notifications", "daily_heartbeat", _parse_bool, lambda x: True, "true | false (00:00 UTC summary)", False),
    "proximity_alert_pct":      ("notifications", "proximity_alert_pct", float, lambda x: 0.0 <= x <= 5.0, "SL/TP proximity alert % (0=off)", False),
    "alert_fmt":                ("notifications", "alert_fmt", str, lambda x: x in ("Text", "JSON"), "Text | JSON", False),
    "max_portfolio_risk_pct":   ("risk", "max_portfolio_risk_pct", float, lambda x: 1.0 <= x <= 15.0, "Global max open risk % across pairs (1.0-15.0)", False),
    "max_total_open_positions": ("risk", "max_total_open_positions", int, lambda x: 1 <= x <= 5, "Global max open positions across pairs (1-5)", False),
    "ai_gov_enabled":           ("ai_governor", "enabled", _parse_bool, lambda x: True, "Enable AI Risk Governor (true|false)", False),
    "ai_gov_mode":              ("ai_governor", "mode", lambda s: str(s).strip().lower(), lambda x: x in ("shadow", "live"), "shadow | live (live requires readiness gate)", False),
    "ai_gov_min_trades":        ("ai_governor", "min_shadow_trades", int, lambda x: 10 <= x <= 200, "Min closed shadow trades before live veto (10-200)", False),
    "anomaly_enabled":          ("anomaly_radar", "enabled", _parse_bool, lambda x: True, "Enable Anomaly Radar (true|false)", False),
    "anomaly_min_1h_pct":       ("anomaly_radar", "min_1h_pct", float, lambda x: 3.0 <= x <= 25.0, "Anomaly 1h move trigger % (3.0-25.0)", False),
    "anomaly_min_vol_usd":      ("anomaly_radar", "min_vol_24h_usd", float, lambda x: 1000000 <= x <= 100000000, "Anomaly min 24h quote volume USD (1M-100M)", False),
    "ws_enabled":               ("ws_bus", "enabled", _parse_bool, lambda x: True, "Enable BingX WebSocket bus (true|false)", False),
}

BOT_COMMANDS = [
    {"command": "status", "description": "Live perp price, funding, positions & controls"},
    {"command": "pairs", "description": "Multi-pair dashboard, modes, regimes & quick toggles"},
    {"command": "pair", "description": "Manage pairs (add | set | test | research | mode)"},
    {"command": "radar", "description": "Two-tier BingX pair radar (Hot Now & Evergreen)"},
    {"command": "scan", "description": "On-demand AI anomaly dossier (/scan <SYMBOL>)"},
    {"command": "anomalies", "description": "Early ignition radar (now|on|off|mute|unmute)"},
    {"command": "balance", "description": "BingX VST/USDT balance & live exchange positions"},
    {"command": "live", "description": "Toggle BingX execution (on | off | vst | live)"},
    {"command": "panic", "description": "Emergency cancel all orders & close BingX positions"},
    {"command": "config", "description": "Interactive settings, v7 AI/pairs & 9 strategies"},
    {"command": "chart", "description": "Live 15m chart for any BingX perp (/chart [SYM])"},
    {"command": "replay", "description": "Annotated trade replay PNG (/replay [TRADE_ID|latest])"},
    {"command": "onboard", "description": "Fit-to-microstructure lab (/onboard <SYM> [days] [spot])"},
    {"command": "tactical", "description": "AI Regime & Tactical playbook strategist (/tactical [now])"},
    {"command": "playbooks", "description": "Active & retired ephemeral playbooks (/playbooks)"},
    {"command": "ask", "description": "Read-only Ops Copilot (/ask <question>)"},
    {"command": "audit", "description": "Drift & autopsy auditor (/audit [SYMBOL])"},
    {"command": "dna", "description": "Historical analog DNA match (/dna <SYM> [LONG|SHORT] | refresh)"},
    {"command": "hive", "description": "Cross-pod Hive Mind regime matrix & whale alerts"},
    {"command": "shield", "description": "Per-pod News Shields (/shield [status|clear|set])"},
    {"command": "digest", "description": "Daily P2 digest & multi-pod equity sparkline"},
    {"command": "hygiene", "description": "Run 1GB VM cache/buffer hygiene & disk stats"},
    {"command": "undo", "description": "Restore previous config.json snapshot"},
    {"command": "perf", "description": "Live P&L, WR & PF (/perf vst | paper | all)"},
    {"command": "strategies", "description": "Per-strategy performance (/strategies vst | paper)"},
    {"command": "autopsy", "description": "2-axis autopsy (/autopsy | vst | manual | PB | RB)"},
    {"command": "hours", "description": "Session win-rate heatmap (/hours vst | paper)"},
    {"command": "news", "description": "On-demand Gemini AI market & headlines brief"},
    {"command": "last", "description": "TradingView parity diagnostics for last bar"},
    {"command": "blocked", "description": "30d backtest blockers & autopsy summary"},
    {"command": "macro", "description": "Upcoming USD High-Impact events & manual shields"},
    {"command": "close_paper", "description": "Force-close all OPEN paper trades at live price"},
    {"command": "clear", "description": "Delete cluttered chat messages (last 48h)"},
    {"command": "pause", "description": "Pause market scanning"},
    {"command": "resume", "description": "Resume market scanning"},
    {"command": "help", "description": "All configurable /set keys"},
]


def _arrow(d: int) -> str:
    return "▲" if d == 1 else ("▼" if d == -1 else "■")


def _exec_badge(config: dict) -> str:
    ex = config.get("execution", {})
    if not ex.get("enabled", False):
        return "📝 PAPER"
    return "🧪 VST DEMO" if ex.get("mode", "vst").lower() == "vst" else "💸 LIVE USDT"


def _track_msg_id(state: dict | None, msg_id: int | None) -> None:
    if state is None or not msg_id:
        return
    ids = state.setdefault("tracked_msg_ids", [])
    mid = int(msg_id)
    if mid not in ids:
        ids.append(mid)
        if len(ids) > 180:
            del ids[:-180]


def register_commands() -> None:
    if not TELEGRAM_TOKEN:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/setMyCommands", json={"commands": BOT_COMMANDS}, timeout=10)
    except Exception:
        pass


setup_bot_menu = register_commands


def _split_html_chunks(text: str, limit: int = 3900) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks, cur = [], ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > limit and cur:
            chunks.append(cur.rstrip("\n"))
            cur = line
        else:
            cur += line
    if cur:
        chunks.append(cur.rstrip("\n"))
    return chunks or [""]


def send_telegram(message: str, reply_markup: dict | None = None, state: dict | None = None) -> int | None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM DRY-RUN]\n" + message)
        return None
    chunks = _split_html_chunks(message, 3900)
    last_mid = None
    try:
        for idx_c, chunk in enumerate(chunks):
            payload = {"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": True}
            if reply_markup and idx_c == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage", json=payload, timeout=10)
            if not r.ok:
                print(f"[SEND TELEGRAM ERROR] {r.status_code}: {r.text[:200]}")
                continue
            last_mid = r.json().get("result", {}).get("message_id")
            _track_msg_id(state, last_mid)
    except Exception as e:
        print(f"[SEND TELEGRAM EXC] {type(e).__name__}")
    return last_mid

def send_photo(png_buf, caption: str = "", state: dict | None = None) -> int | None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return None
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"},
            files={"photo": ("chart.png", png_buf, "image/png")},
            timeout=20,
        )
        if r.ok:
            mid = r.json().get("result", {}).get("message_id")
            _track_msg_id(state, mid)
            return mid
        print(f"[CHART SEND ERROR] {r.text[:200]}")
    except Exception as e:
        print(f"[CHART SEND ERROR] {e}")
    return None


def edit_telegram(message_id: int, message: str, reply_markup: dict | None = None) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    safe_msg = _split_html_chunks(message, 3950)[0]
    payload = {
        "chat_id": TELEGRAM_CHAT_ID, "message_id": message_id,
        "text": safe_msg, "parse_mode": "HTML", "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageText", json=payload, timeout=10)
        if not r.ok and "message is not modified" not in r.text:
            print(f"[EDIT TELEGRAM ERROR] {r.text[:200]}")
    except Exception as e:
        print(f"[EDIT TELEGRAM EXC] {e}")


def answer_callback(callback_id: str, text: str = "") -> None:
    if not TELEGRAM_TOKEN:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/answerCallbackQuery", json={"callback_query_id": callback_id, "text": text}, timeout=10)
    except Exception:
        pass


def clear_chat_messages(state: dict, keep_ids: set[int] | None = None) -> int:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return 0
    keep = keep_ids or set()
    ids = [m for m in state.get("tracked_msg_ids", []) if m not in keep]
    deleted = 0
    for i in range(0, len(ids), 100):
        batch = ids[i : i + 100]
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/deleteMessages",
                json={"chat_id": TELEGRAM_CHAT_ID, "message_ids": batch},
                timeout=12,
            )
            if r.ok:
                deleted += len(batch)
            else:
                for mid in batch:
                    requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/deleteMessage", json={"chat_id": TELEGRAM_CHAT_ID, "message_id": mid}, timeout=5)
        except Exception:
            pass
    state["tracked_msg_ids"] = list(keep)
    return deleted


def prune_expired_ai_signals(state: dict, ttl_sec: int = 1800) -> bool:
    """Moves unclicked AI proposals older than 30 mins into shadow_signals.csv and cleans state."""
    pending = state.get("pending_ai_signals", {})
    if not pending:
        return False
    now = time.time()
    expired_keys = [k for k, v in pending.items() if (now - float(v.get("ts", 0))) > ttl_sec]
    for k in expired_keys:
        item = pending.pop(k)
        tracker.log_shadow_signal(item["sig"], item["symbol"], item["bar_ts"], ctx=item.get("ctx"))
    return bool(expired_keys)


_BT_CACHE = {"ts": 0.0, "data": None, "btc_ts": 0.0, "btc": None}


def _get_bt_data(config: dict, need_btc: bool = False, symbol: str | None = None):
    sym = normalize_symbol(symbol) if symbol else _primary_symbol(config)
    api_cfg = config.get("api", {})
    cache_key = f"{sym}"
    if time.time() - _BT_CACHE["ts"] > 300 or _BT_CACHE["data"] is None or _BT_CACHE.get("sym") != cache_key:
        df15 = bingx_api.fetch_klines_paginated(sym, "15m", 3000, api_cfg)
        df1h = bingx_api.fetch_klines_paginated(sym, "1h", 800, api_cfg)
        df4h = bingx_api.fetch_klines(sym, "4h", 250, api_cfg)
        _BT_CACHE["data"] = (df15, df1h, df4h)
        _BT_CACHE["ts"] = time.time()
        _BT_CACHE["sym"] = cache_key

    df_btc = None
    if need_btc:
        if time.time() - _BT_CACHE["btc_ts"] > 300 or _BT_CACHE["btc"] is None:
            btc_sym = config.get("btc_symbol", "BTC-USDT")
            _BT_CACHE["btc"] = bingx_api.fetch_klines_paginated(btc_sym, "1h", 800, api_cfg)
            _BT_CACHE["btc_ts"] = time.time()
        df_btc = _BT_CACHE["btc"]

    return _BT_CACHE["data"], df_btc


def _run_config_diff(old_cfg: dict, new_cfg: dict) -> str:
    try:
        need_btc = (
            old_cfg.get("strategy", {}).get("btc_mode") != "Off"
            or new_cfg.get("strategy", {}).get("btc_mode") != "Off"
        )
        (df15, df1h, df4h), df_btc = _get_bt_data(new_cfg, need_btc=need_btc)
        b = backtester.run_backtest(df15, df1h, df4h, old_cfg, df_btc)
        a = backtester.run_backtest(df15, df1h, df4h, new_cfg, df_btc)
        return (
            f"\n📊 <b>30d Backtest Impact ({len(df15)} bars):</b>\n"
            f"• Trades: <b>{b['n']} → {a['n']}</b> | WR: <b>{b['wr']:.1f}% → {a['wr']:.1f}%</b>\n"
            f"• PF: <b>{b['pf']:.2f} → {a['pf']:.2f}</b> | Exp: <b>{b['exp_r']:+.2f}R → {a['exp_r']:+.2f}R</b>\n"
            f"• Net: <b>${b['net']:+.2f} → ${a['net']:+.2f}</b> | MaxDD: <b>{b['max_dd_pct']:.1f}% → {a['max_dd_pct']:.1f}%</b>"
        )
    except Exception as e:
        return f"\n<i>(Backtest diff unavailable: {html.escape(str(e))})</i>"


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


def ai_signal_keyboard(pending_id: str, sig: dict) -> dict:
    base_rows = signal_keyboard(sig)["inline_keyboard"]
    base_rows.append([
        {"text": "✅ Take Trade", "callback_data": f"ai_take:{pending_id}"},
        {"text": "❌ Skip (Shadow)", "callback_data": f"ai_skip:{pending_id}"},
    ])
    return {"inline_keyboard": base_rows}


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
    tilt_note = " • 🛡️ <i>Anti-Tilt 50%</i>" if sig.get("tilt_mult", 1.0) < 1.0 else ""
    return (
        f"{emoji} <b>{sig['side']} {symbol}</b>\n"
        f"<code>{sig['triggers']}</code> • Score: <b>{sig['score']}/9</b> <code>{bar}</code>{tilt_note}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> <code>{sig['entry']:.3f}</code>\n"
        f"🛑 <b>SL:</b> <code>{sig['sl']:.3f}</code> (-{sig['sl_pct']:.2f}%)\n"
        f"{tp_line}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📦 <b>Qty:</b> <code>{sig['qty']:.3f}</code> | <b>Margin:</b> ${sig['qty'] * sig['entry'] / leverage:.2f}\n"
        f"⚖️ <b>Risk:</b> ${sig['risk_usd']:.2f} → <b>Reward:</b> ${sig['reward_usd']:.2f}\n"
        f"🧾 <b>Fees:</b> ~{sig['cost_pct']:.0f}% of risk • Alert <b>{alerts_today}/{max_trades_day}</b>"
    )


def _balance_view(config: dict) -> tuple[str, dict]:
    sym = _primary_symbol(config)
    exec_cfg = config.get("execution", {})
    mode_lbl = "VST DEMO" if exec_cfg.get("mode", "vst").lower() == "vst" else "LIVE USDT"

    bal = execution.get_balance_summary(exec_cfg)
    if not bal.get("ok"):
        return (
            f"⚠️ <b>BingX {mode_lbl} Balance Error:</b>\n<code>{html.escape(str(bal.get('msg')))}</code>",
            {"inline_keyboard": [[{"text": "🤖 Back to Status", "callback_data": "view:status"}]]},
        )

    d = bal["data"]
    pos_res = execution.get_open_positions(sym, exec_cfg)
    pos_lines = ["📌 <b>Exchange Positions:</b> <code>FLAT</code>"]
    if pos_res.get("ok"):
        active = [
            p for p in (pos_res.get("data") or [])
            if isinstance(p, dict) and abs(float(p.get("positionAmt") or 0)) > 0
        ]
        if active:
            pos_lines = [f"📌 <b>Exchange Positions ({len(active)}):</b>"]
            for p in active:
                amt = abs(float(p.get("positionAmt") or 0))
                avg_px = float(p.get("avgPrice") or 0)
                upnl = float(p.get("unrealizedProfit") or 0)
                liq = float(p.get("liquidationPrice") or 0)
                lev = p.get("leverage", "-")
                pos_lines.append(
                    f"• <b>{p.get('positionSide')}</b> {amt} {p.get('symbol')} ({lev}x) @ <code>{avg_px:.3f}</code> | uPnL: <b>${upnl:+.2f}</b> | Liq: <code>{liq:.3f}</code>"
                )

    text = (
        f"💼 <b>BingX {mode_lbl} Account ({d['asset']})</b>\n"
        f"• Exec Status: <b>{_exec_badge(config)}</b>\n"
        f"• Wallet Balance: <b>{d['balance']:,.2f} {d['asset']}</b>\n"
        f"• Total Equity: <b>{d['equity']:,.2f} {d['asset']}</b> (uPnL: <b>{d['upnl']:+.2f}</b>)\n"
        f"• Available Margin: <b>{d['available']:,.2f}</b> | Used: <b>{d['used']:,.2f}</b>\n\n"
        + "\n".join(pos_lines)
    )
    return text, {
        "inline_keyboard": [
            [{"text": "🔄 Refresh Balance", "callback_data": "view:balance"}, {"text": "🤖 Status", "callback_data": "view:status"}],
        ]
    }


def _live_control_view(config: dict, notice: str = "") -> tuple[str, dict]:
    ex = config.get("execution", {})
    enabled = bool(ex.get("enabled", False))
    mode = ex.get("mode", "vst").lower()
    note_line = f"{notice}\n\n" if notice else ""
    text = (
        f"{note_line}🎛️ <b>Execution Control Panel</b>\n"
        f"• Active Mode: <b>{_exec_badge(config)}</b>\n"
        f"• Account Target: <code>{mode.upper()}</code> ({'open-api-vst.bingx.com' if mode == 'vst' else 'open-api.bingx.com'})\n"
        f"• Test-Only Dry Run: <code>{ex.get('test_only', False)}</code>\n\n"
        f"<i>Commands: /live on | /live off | /live vst | /live live | /balance | /panic</i>"
    )
    toggle_btn = (
        {"text": "🔴 Disable Exec (Paper Only)", "callback_data": "exec:off"}
        if enabled
        else {"text": f"🟢 Enable {mode.upper()} Execution", "callback_data": "exec:on"}
    )
    return text, {
        "inline_keyboard": [
            [toggle_btn],
            [{"text": "💼 Balance", "callback_data": "view:balance"}, {"text": "🤖 Status", "callback_data": "view:status"}],
        ]
    }


def _reload_fresh_state(fallback_state: dict | None = None) -> dict:
    """Reloads latest bot_state.json from disk so /shield, /digest, and /status stay 100% synced."""
    target = state_io.DEFAULT_STATE_FILE
    if os.path.exists(target):
        disk = state_io.load_state(path=target)
        if isinstance(disk, dict) and disk:
            if isinstance(fallback_state, dict):
                merged = dict(fallback_state)
                merged.update(disk)
                return merged
            return disk
    return dict(fallback_state) if isinstance(fallback_state, dict) else {}


def _status_view(config: dict, state: dict, symbol: str | None = None) -> tuple[str, dict]:
    """Tiered multi-pair portfolio /status overview, or /status <SYMBOL> deep dive."""
    state = _reload_fresh_state(state)
    pairs = tracker.get_configured_pairs(config)
    risk_cfg = config.get("risk", {})
    paused = state.get("paused", False)
    refreshed_ist = datetime.now(_IST).strftime("%H:%M:%S IST")

    # Deep-dive single-pair view
    if symbol:
        sym = normalize_symbol(symbol)
        p_info = pairs.get(sym, {"mode": "off", "strategy": "v6.1", "market": "perp", "exec_tf": "15m"})
        ps = _pair_state_for(state, sym)
        ctx = ps.get("last_context") or (state.get("last_context", {}) if sym == _primary_symbol(config) else {})
        tk = bingx_api.fetch_live_ticker(sym)
        live_px = tk.get("price") or ctx.get("price")
        chg, fr = tk.get("change_pct"), tk.get("funding_rate")
        px_line = f"<code>${charting._fmt_px(float(live_px))}</code>" if live_px else "N/A"
        if chg is not None:
            px_line += f" ({chg:+.2f}% 24h)"
        if fr is not None:
            px_line += f" | FR: <code>{fr:+.4f}%</code>"

        p_mode = str(p_info.get("mode", "shadow")).upper()
        p_strat = str(p_info.get("strategy", "v6.1"))
        p_mkt = str(p_info.get("market", "perp")).upper()
        p_tf = str(p_info.get("exec_tf", "15m"))
        cons_l = int(ps.get("consecutive_losses", 0) or 0)
        at_active = bool(ps.get("anti_tilt_active")) or (
            risk_cfg.get("anti_tilt", True) and cons_l >= int(risk_cfg.get("anti_tilt_losses", 2))
        )
        cd_loss_same = int(risk_cfg.get("cd_loss", 5))
        cd_loss_opp = int(risk_cfg.get("cd_loss_opp", 2))
        cd_win = int(risk_cfg.get("cd_win", 2))
        last_ex = int(ps.get("last_exit_ts", 0) or 0)
        cd_txt = f"lastExitSide={ps.get('last_exit_side') or '-'} | loss={ps.get('last_was_loss', False)} (cd {cd_win}/{cd_loss_same}/{cd_loss_opp}b)" if last_ex > 0 else "clear"

        open_trades = tracker.get_open_trades(sym, include_pending=True)
        if not open_trades:
            pos_block = "📌 <b>Positions:</b> <code>FLAT</code>"
        else:
            pos_lines = [f"📌 <b>Open / Pending ({len(open_trades)}):</b>"]
            for t in open_trades:
                entry, qty = float(t["entry"]), float(t["qty"])
                risk_u = max(float(t.get("risk_usd") or 1.0), 0.01)
                bars_h = t.get("bars_held") or "0"
                t_max_b = int(float(t.get("time_stop_bars") or risk_cfg.get("max_bars", 96)))
                m_tag = f"[{t['exec_mode'].upper()}] " if t.get("exec_mode") in ("vst", "live") else ""
                pnl_s = ""
                if live_px and t.get("status") == "OPEN":
                    sgn = 1 if t["side"] == "LONG" else -1
                    upnl = sgn * (float(live_px) - entry) * qty
                    pnl_s = f" | uPnL: <b>${upnl:+.2f}</b> ({upnl / risk_u:+.2f}R)"
                pos_lines.append(
                    f"• {m_tag}<code>{t.get('status')}</code> <b>{t['side']}</b> <code>{html.escape(str(t['trigger']))}</code> "
                    f"@ <code>{charting._fmt_px(entry)}</code> (SL {charting._fmt_px(float(t['sl']))} / TP {charting._fmt_px(float(t['tp2']))}){pnl_s} [{bars_h}/{t_max_b}b]"
                )
            pos_block = "\n".join(pos_lines)

        reg_st = ps.get("regime_state", (state.get("pair_regimes", {}).get(sym) or {}).get("state", "TREND"))
        reg_mult = float(ps.get("regime_risk_mult", 1.0))
        sh_badge = news_sentinel.shield_badge(ps)
        sh_line = f"\n🛡️ <b>News Shield:</b> <b>{html.escape(sh_badge)}</b> — <code>{html.escape(str(ps.get('shield_reason', '')))}</code>" if sh_badge else ""
        eph_block = ""
        if str(p_info.get("lifecycle", "")).lower() == "ephemeral":
            ttl_b = ephemeral_engine.ttl_badge(p_info)
            src_csv = tracker.SHADOW_FILE if p_mode == "SHADOW" else tracker.TRADES_FILE
            pod_rows = [r for r in tracker._read_rows(src_csv) if str(r.get("symbol") or "").upper() == sym]
            dm = ephemeral_engine._compute_pod_decay_metrics(pod_rows, base_capital=float(risk_cfg.get("initial_capital", 50.0)))
            fuses_cfg = p_info.get("expiry_fuses") or {}
            ri_cfg = fuses_cfg.get("regime_invalidation") or {}
            dk_cfg = fuses_cfg.get("live_decay_kill") or {}
            eph_block = (
                f"\n🧪 <b>Ephemeral Fuses:</b> {ttl_b} | "
                f"Breach <b>{int(ps.get('ephemeral_breach_bars', 0) or 0)}/{int(ri_cfg.get('min_bars', 3) or 3)}</b> | "
                f"Trades <b>{dm['trade_count']}/{int(dk_cfg.get('min_trades', 8) or 8)}</b> | "
                f"PF <b>{dm['rolling_pf']:.2f}</b> (kill&lt;{dk_cfg.get('min_pf_kill', 0.90)}) | "
                f"DD <b>{dm['dd_pct']:.1f}%</b> (max {dk_cfg.get('max_dd_pct', 12.0)}%)"
            )
        text = (
            f"🔎 <b>{html.escape(sym)} Deep Dive</b> • <code>{p_mkt}</code> | <b>{_pair_mode_badge(p_mode)}</b> | <code>{html.escape(p_strat)}</code> | <code>{html.escape(p_tf)}</code>\n"
            f"💰 <b>Price:</b> {px_line}\n"
            f"📈 <b>Trend ({p_tf}/HTF1/HTF2):</b> {_arrow(ctx.get('trend15', 0))} {_arrow(ctx.get('dir1', 0))} {_arrow(ctx.get('dir2', 0))}\n"
            f"📊 <b>RSI:</b> {ctx.get('rsi15', 0):.0f}/{ctx.get('rsi1', 0):.0f}/{ctx.get('rsi2', 0):.0f} | <b>ADX:</b> {ctx.get('adx15', 0):.0f}/{ctx.get('adx1', 0):.0f}/{ctx.get('adx2', 0):.0f}\n"
            f"🌊 <b>Chop:</b> {ctx.get('chop', 0):.1f} | <b>ATR Rank:</b> {ctx.get('atr_rank', 0):.1f}% | <b>4h Regime:</b> <b>{html.escape(str(reg_st))}</b> ({reg_mult:.2f}x)\n"
            f"📉 <b>EMA 21/50/200:</b> <code>{ctx.get('ema21', 0):.3f}</code> / <code>{ctx.get('ema50', 0):.3f}</code> / <code>{ctx.get('ema200', 0):.3f}</code>\n"
            f"🛡️ <b>Pair Anti-Tilt:</b> <b>{'ACTIVE 0.5x' if at_active else 'OFF'}</b> ({cons_l}L streak) | <b>Today Losses:</b> {int(ps.get('losses_today', 0) or 0)}\n"
            f"⏱ <b>Pair Cooldown:</b> <code>{html.escape(cd_txt)}</code>{sh_line}{eph_block}\n"
            f"{pos_block}\n"
            f"🕒 <b>Updated:</b> <code>{refreshed_ist}</code>"
        )
        return text, {
            "inline_keyboard": [
                [
                    {"text": "🔄 Refresh", "callback_data": f"view:status:{sym}"},
                    {"text": "📈 Chart", "callback_data": f"anom:chart:{sym}"},
                    {"text": "📊 Perf", "callback_data": f"view:perf:all:{sym}"},
                ],
                [
                    {"text": "🔬 Autopsy", "callback_data": f"view:autopsy:all:all:{sym}"},
                    {"text": "⬅️ Portfolio", "callback_data": "view:status"},
                ],
            ]
        }

    # Tiered Portfolio Overview
    eq = float(state.get("equity", risk_cfg.get("initial_capital", 50.0)))
    day_start = float(state.get("day_start_equity", risk_cfg.get("initial_capital", 50.0)))
    day_pnl = eq - day_start
    day_pct = (day_pnl / max(day_start, 1.0)) * 100.0
    all_open = tracker.get_open_trades(include_pending=True)
    open_ex = [t for t in all_open if t.get("exec_mode") in ("vst", "live")]
    max_pos = int(risk_cfg.get("max_total_open_positions", 2))
    max_port_risk = float(risk_cfg.get("max_portfolio_risk_pct", 6.0))
    active_risk_usd = sum(float(t.get("risk_usd") or 0.0) for t in open_ex)
    active_risk_pct = active_risk_usd / max(eq, 1.0) * 100.0
    max_dl = float(risk_cfg.get("max_daily_loss_pct", 15.0))
    day_locked = day_pct <= -max_dl or int(state.get("alerts_today", 0) or 0) >= int(risk_cfg.get("max_trades_day", 5))

    gov_cfg = config.get("ai_governor", {}) or {}
    gov_lbl = f"{str(gov_cfg.get('mode', 'shadow')).upper()}" if gov_cfg.get("enabled", True) else "OFF"
    anom_cfg = anomaly_radar.get_radar_cfg(config)
    anom_lbl = "ON" if anom_cfg["enabled"] else "OFF"

    macro = ai_analyst.check_macro_defense(config)
    shields = []
    if macro["active"]:
        shields.append(f"Macro Lock ({html.escape(str(macro['event']))})")
    elif macro["warning"]:
        shields.append(f"Macro in {macro['mins_to_event']}m")
    if day_locked:
        shields.append("Daily Lock")
    active_news_shields = news_sentinel.get_active_shields(state)
    for sh in active_news_shields:
        shields.append(f"🛡️ {html.escape(sh['symbol'])} ({sh['mins_left']}m)")
    shield_str = " | ".join(shields) if shields else "Clear"

    hive_info = hive_mind.compute_hive_regime(state, config)
    hive_lbl = html.escape(str(hive_info.get("regime", "NORMAL")))
    lines = [
        f"🤖 <b>SOL-MTF v7.4:</b> {'⏸ PAUSED' if paused else '✅ ACTIVE'} • <b>{_exec_badge(config)}</b>",
        f"💼 <b>Equity:</b> <b>${eq:.2f}</b> | <b>Day:</b> <b>${day_pnl:+.2f}</b> ({day_pct:+.2f}%) | <b>Lock:</b> {'🔒' if day_locked else '✅'}",
        f"📦 <b>Positions:</b> <b>{len(open_ex)}/{max_pos}</b> | <b>Active Risk:</b> <b>{active_risk_pct:.1f}%/{max_port_risk:.1f}%</b>",
        f"🧠 <b>AI Gov:</b> <code>{gov_lbl}</code> | <b>Radar:</b> <code>{anom_lbl}</code> | <b>Hive:</b> <code>{hive_lbl}</code> | <b>Shields:</b> {shield_str}",
        "",
        "<b>Configured Pairs:</b>",
    ]

    drill_btns: list[dict] = []
    pair_regimes = state.get("pair_regimes", {})
    for sym, p_cfg in pairs.items():
        p_mkt = str(p_cfg.get("market", "perp")).upper()
        p_mode = str(p_cfg.get("mode", "shadow")).upper()
        p_strat = str(p_cfg.get("strategy", "v6.1"))
        p_tf = str(p_cfg.get("exec_tf", "15m"))
        ps = _pair_state_for(state, sym)
        ctx = ps.get("last_context") or (state.get("last_context", {}) if sym == _primary_symbol(config) else {})
        px = ctx.get("price")
        if not px:
            px = bingx_api.fetch_live_ticker(sym).get("price")
        px_s = f"${charting._fmt_px(float(px))}" if px else "N/A"
        reg_i = pair_regimes.get(sym)
        reg_s = (
            f"{reg_i.get('state', 'TREND')}({reg_i.get('adx4', 0):.0f})"
            if isinstance(reg_i, dict)
            else str(ps.get("regime_state", "PENDING"))
        )
        sym_open = tracker.get_open_trades(sym, include_pending=True)
        sym_sh = tracker.get_open_shadow_trades(sym, include_pending=True)
        if sym_open:
            pos_badge = f"OPEN({sym_open[0]['side']})"
        elif sym_sh:
            pos_badge = f"SH:{sym_sh[0].get('status', 'OPEN')}"
        else:
            pos_badge = "FLAT"

        if p_strat in ("early_ifvg", "squeeze_ignition"):
            p_params = p_cfg.get("params") or {}
            fee_g = p_params.get("max_fee_to_r_pct", 0.10)
            key_ctx = f"{'IFVG' if p_strat == 'early_ifvg' else 'SQZ'} / FeeGate {fee_g}"
        else:
            key_ctx = f"L:{ctx.get('scoreL', 0)}/9 S:{ctx.get('scoreS', 0)}/9"
        l_streak = int(ps.get("consecutive_losses", 0) or 0)
        ttl_s = ephemeral_engine.ttl_badge(p_cfg)
        ttl_tag = f" | {ttl_s}" if ttl_s else ""
        sh_b = news_sentinel.shield_badge(ps)
        sh_tag = f" | {sh_b}" if sh_b else ""
        bkt = str(p_cfg.get("correlation_bucket") or "").strip()
        bkt_tag = f" | bkt:{html.escape(bkt)}" if bkt else ""
        lines.append(
            f"• <b>{html.escape(sym)}</b> | <code>{p_mkt}</code> | <b>{p_mode}</b> | <code>{html.escape(p_strat)}</code> | <code>{p_tf}</code>{bkt_tag}{ttl_tag}{sh_tag}\n"
            f"  {px_s} | 4h <b>{html.escape(reg_s)}</b> | <code>{pos_badge}</code> | {html.escape(key_ctx)} | {l_streak}L"
        )
        drill_btns.append({"text": f"🔎 {sym}", "callback_data": f"view:status:{sym}"})

    lines.append(f"\n🕒 <b>Updated:</b> <code>{refreshed_ist}</code>")
    pause_btn = {"text": "▶️ Resume", "callback_data": "act:resume"} if paused else {"text": "⏸ Pause", "callback_data": "act:pause"}
    kb_rows: list[list[dict]] = []
    for i in range(0, len(drill_btns), 2):
        kb_rows.append(drill_btns[i : i + 2])
    kb_rows.extend([
        [{"text": "🔄 Refresh", "callback_data": "view:status"}, {"text": "📈 Chart", "callback_data": "act:chart"}, pause_btn],
        [{"text": "🌐 Pairs", "callback_data": "view:pairs"}, {"text": "💼 Balance", "callback_data": "view:balance"}, {"text": "📊 Perf", "callback_data": "view:perf:all"}],
        [{"text": "🔬 Autopsy", "callback_data": "view:autopsy:all:all"}, {"text": "📋 Strats", "callback_data": "view:strategies:all"}, {"text": "⚙️ Config", "callback_data": "cfg:triggers"}],
        [{"text": "🧹 Clear", "callback_data": "act:clear"}],
    ])
    return "\n".join(lines), {"inline_keyboard": kb_rows}


_PAIR_TEST_LOCK = threading.Lock()
_PAIR_TEST_STATE: dict = {"running": False, "symbol": "", "thread": None}


def _pair_mode_badge(mode: str) -> str:
    m = (mode or "shadow").lower()
    if m == "live":
        return "💸 LIVE"
    if m == "vst":
        return "🧪 VST"
    if m == "shadow":
        return "👻 SHADOW"
    return "⚫ OFF"


def _has_open_exchange_position(symbol: str, config: dict) -> tuple[bool, str]:
    sym_u = symbol.upper()
    open_ex = [
        t for t in tracker.get_open_trades(sym_u)
        if t.get("exec_mode") in ("vst", "live")
    ]
    if open_ex:
        return True, f"{len(open_ex)} open exchange row(s) in trades.csv ({open_ex[0].get('signal_id')})"
    exec_cfg = config.get("execution", {})
    if exec_cfg.get("enabled", False):
        pos_res = execution.get_open_positions(sym_u, exec_cfg)
        if pos_res.get("ok") and isinstance(pos_res.get("data"), list):
            active = [
                p for p in pos_res["data"]
                if isinstance(p, dict)
                and str(p.get("symbol", "")).upper() == sym_u
                and abs(float(p.get("positionAmt") or 0)) > 0
            ]
            if active:
                return True, f"Live {active[0].get('positionSide')} position open on BingX"
    return False, ""


def _pairs_view(config: dict, state: dict, notice: str = "") -> tuple[str, dict]:
    pairs = tracker.get_configured_pairs(config)
    risk_cfg = config.get("risk", {})
    pair_regimes = state.get("pair_regimes", {})
    max_pos = int(risk_cfg.get("max_total_open_positions", 2))
    max_port_risk = float(risk_cfg.get("max_portfolio_risk_pct", 6.0))
    all_open = tracker.get_open_trades()
    open_risk = sum(float(t.get("risk_usd") or 0.0) for t in all_open if t.get("exec_mode") in ("vst", "live"))
    eq = max(float(state.get("equity", risk_cfg.get("initial_capital", 50.0))), 1.0)

    lines = []
    if notice:
        lines.append(notice + "\n")
    lines.append(
        f"🌐 <b>Multi-Pair Portfolio Dashboard</b>\n"
        f"• Risk Guard: <b>{len([t for t in all_open if t.get('exec_mode') in ('vst', 'live')])}/{max_pos}</b> pos | "
        f"Risk: <b>{open_risk / eq * 100.0:.1f}%/{max_port_risk:.1f}%</b>"
    )
    if _PAIR_TEST_STATE.get("running"):
        lines.append(f"• ⏳ Backtest running: <code>{html.escape(str(_PAIR_TEST_STATE.get('symbol')))}</code>")

    kb_rows: list[list[dict]] = []
    for sym, p_cfg in pairs.items():
        mode = str(p_cfg.get("mode", "shadow")).lower()
        strat_v = html.escape(str(p_cfg.get("strategy", "v6.1")))
        reg_info = pair_regimes.get(sym)
        if not reg_info and sym == next(iter(pairs), ""):
            reg_str = str(state.get("regime_state", "TREND"))
        elif isinstance(reg_info, dict):
            reg_str = f"{reg_info.get('state', 'TREND')} (ADX {reg_info.get('adx4', 0):.0f})"
        else:
            reg_str = "PENDING"
        sym_open = tracker.get_open_trades(sym)
        pos_str = f"{len(sym_open)} OPEN ({sym_open[0]['side']})" if sym_open else "FLAT"
        lines.append(
            f"\n<b>{html.escape(sym)}</b> • {_pair_mode_badge(mode)} (<code>{strat_v}</code> | <code>{html.escape(str(p_cfg.get('exec_tf', '15m')))}</code>)\n"
            f"  4h Regime: <b>{html.escape(reg_str)}</b> | Pos: <code>{pos_str}</code>"
        )
        kb_rows.append([
            {"text": f"{'• ' if mode == 'shadow' else ''}👻 {sym} Shadow", "callback_data": f"pair:set_mode:{sym}:shadow"},
            {"text": f"{'• ' if mode == 'vst' else ''}🧪 VST", "callback_data": f"pair:req_mode:{sym}:vst"},
            {"text": f"{'• ' if mode == 'off' else ''}⚫ Off", "callback_data": f"pair:set_mode:{sym}:off"},
            {"text": "📊 Test", "callback_data": f"pair:test:{sym}"},
        ])

    lines.append("\n<i>Commands: /pair add SYMBOL | /pair test SYMBOL days=150 | /pair mode SYMBOL shadow</i>")
    kb_rows.append([
        {"text": "🔄 Refresh", "callback_data": "view:pairs"},
        {"text": "🤖 Status", "callback_data": "view:status"},
    ])
    return "\n".join(lines), {"inline_keyboard": kb_rows}


def normalize_symbol(raw: str) -> str:
    """Normalizes shorthand like 'hype', 'HYPE', 'HYPEUSDT', 'hype/usdt' -> 'HYPE-USDT'."""
    s = str(raw or "").upper().strip().replace("/", "-").replace("_", "-")
    if not s:
        return ""
    if "-" in s:
        parts = [p for p in s.split("-") if p]
        if len(parts) == 2:
            return f"{parts[0]}-{parts[1]}"
        return s
    if s.endswith("USDT") and len(s) > 4:
        return f"{s[:-4]}-USDT"
    return f"{s}-USDT"


_PAIR_PARAM_SCHEMA = {
    "strategy":           ("root", str, lambda x: strategy_registry.is_registered_strategy(x), "registered core/custom strategy"),
    "exec_tf":            ("root", str, lambda x: x in ("15m", "1h", "4h"), "15m|1h|4h"),
    "market":             ("root", str, lambda x: x in ("perp", "spot"), "perp|spot"),
    "correlation_bucket": ("root", str, lambda x: 1 <= len(x.strip()) <= 32, "bucket name (e.g. high_flow_l1, btc_major)"),
    "entry_mode":       ("params", str, lambda x: x in ("taker", "maker_retest"), "taker|maker_retest"),
    "risk_pct":         ("params", float, lambda x: 0.5 <= x <= 5.0, "0.5..5.0"),
    "rr_fixed":         ("params", float, lambda x: 1.0 <= x <= 4.0, "1.0..4.0"),
    "time_stop_bars":   ("params", int, lambda x: 2 <= x <= 96, "2..96"),
    "retest_ttl_bars":  ("params", int, lambda x: 1 <= x <= 6, "1..6"),
    "max_fee_to_r_pct": ("params", float, lambda x: 0.05 <= x <= 0.20, "0.05..0.20"),
}


def _apply_pair_param_set(raw_symbol: str, key: str, raw_val: str, config: dict) -> tuple[bool, bool, str]:
    """Validates and writes per-pair overrides under config['pairs'][SYMBOL]."""
    sym_u = normalize_symbol(raw_symbol)
    if not sym_u:
        return False, False, "❌ Symbol is required."
    k = str(key or "").lower().strip()
    if k not in _PAIR_PARAM_SCHEMA:
        allowed = ", ".join(sorted(_PAIR_PARAM_SCHEMA.keys()))
        return False, False, f"❌ Unknown pair key <code>{html.escape(k)}</code>. Allowed: <code>{allowed}</code>"

    target, cast, valid_fn, desc = _PAIR_PARAM_SCHEMA[k]
    val_in = raw_val.strip().lower() if k in ("strategy", "entry_mode") else raw_val.strip()
    try:
        val = cast(val_in)
    except ValueError:
        return False, False, f"❌ Invalid value for <code>{html.escape(k)}</code> ({html.escape(desc)})."
    if not valid_fn(val):
        return False, False, f"🛡️ Out of range for <code>{html.escape(k)}</code> ({html.escape(desc)})."

    pairs_map = tracker.get_configured_pairs(config)
    pairs_sec = config.setdefault("pairs", {pk: dict(pv) for pk, pv in pairs_map.items()})
    if sym_u not in pairs_sec:
        base_u = config.get("api", {}).get("bingx_base_url", "https://open-api.bingx.com")
        vres = market_specs.validate_bingx_contract(sym_u, base_url=base_u)
        if not vres.get("ok"):
            return (
                False,
                False,
                f"❌ <b>{html.escape(sym_u)}</b> is not listed/active on BingX ({html.escape(str(vres.get('msg', 'unlisted')))}).",
            )
        pairs_sec[sym_u] = {"mode": "shadow", "strategy": "v6.1", "market": "perp", "exec_tf": "15m", "confirmed_exec": False}

    _snapshot_cfg(config, f"pair_set_{sym_u}")
    if target == "root":
        pairs_sec[sym_u][k] = val
    else:
        pairs_sec[sym_u].setdefault("params", {})[k] = val
    return True, True, f"✅ Updated <b>{html.escape(sym_u)}</b> <code>{html.escape(k)}</code> → <b>{html.escape(str(val))}</b>."


def _start_pair_test_worker(
    symbol: str,
    config: dict,
    days: int = 150,
    risk_pct: float = 3.0,
    rr_fixed: float = 2.0,
    mem_bars: int = 0,
    strategy: str = "",
    exec_tf: str = "",
    state: dict | None = None,
) -> tuple[bool, str]:
    sym_u = normalize_symbol(symbol)
    if not sym_u:
        return False, "❌ Usage: /pair test &lt;SYMBOL&gt; [strategy=v6.1|early_ifvg|squeeze_ignition] [tf=15m|1h] [days=180] [risk=3.0] [rr=2.0] [mem=0]"

    strat_req = str(strategy or "").strip().lower()
    if strat_req and strat_req not in strategies.STRATEGY_REGISTRY:
        return False, f"❌ Unknown strategy <code>{html.escape(strat_req)}</code>. Choices: <code>{', '.join(strategies.STRATEGY_REGISTRY)}</code>"

    tf_req = str(exec_tf or "").strip().lower()
    if tf_req and tf_req not in ("15m", "1h"):
        return False, "❌ Invalid tf. Use <code>15m</code> or <code>1h</code>."

    if not _PAIR_TEST_LOCK.acquire(blocking=False):
        running_sym = html.escape(str(_PAIR_TEST_STATE.get("symbol") or "another pair"))
        return False, f"⏳ A backtest is already running (<code>{running_sym}</code>). Please wait for it to finish."

    _PAIR_TEST_STATE["running"] = True
    _PAIR_TEST_STATE["symbol"] = sym_u
    cfg_snap = tracker.get_pair_config(config, sym_u)
    cfg_snap.setdefault("risk", {})["sizing_mode"] = "percent"
    cfg_snap["risk"]["risk_pct"] = float(risk_pct)
    cfg_snap["risk"]["rr_fixed"] = float(rr_fixed)
    cfg_snap.setdefault("strategy", {})["mem_bars"] = int(mem_bars)
    if strat_req:
        cfg_snap["strategy"]["name"] = strat_req
        cfg_snap.setdefault("early_catcher", {})["strategy"] = strat_req
        cfg_snap["early_catcher"]["rr_fixed"] = float(rr_fixed)
    if tf_req:
        cfg_snap["exec_tf"] = tf_req
        cfg_snap["strategy"]["exec_tf"] = tf_req
        cfg_snap["timeframes"] = {"entry": "1h", "htf_1": "4h", "htf_2": "1d"} if tf_req == "1h" else {"entry": "15m", "htf_1": "1h", "htf_2": "4h"}
    eff_strat = strategies.resolve_strategy_name(cfg_snap)
    eff_tf = str(cfg_snap.get("exec_tf") or "15m")

    def _worker() -> None:
        try:
            need_btc = cfg_snap.get("strategy", {}).get("btc_mode", "Off") != "Off"
            need_btc_15m = (
                eff_strat != "v6.1"
                and str(strategies.get_early_cfg(cfg_snap).get("rs_btc_mode", "off")).lower() == "confirm"
            )
            full_data = sweep.load_dataset(cfg_snap, days=days, need_btc=need_btc, refresh=False)
            df15, df1h, df4h, df_btc = full_data
            df_btc_15m = (
                (df15 if sym_u == cfg_snap.get("btc_symbol", "BTC-USDT").upper() else sweep.load_btc_15m(cfg_snap, days=days, refresh=False))
                if need_btc_15m else None
            )
            full = backtester.run_backtest(df15, df1h, df4h, cfg_snap, df_btc if need_btc else None, df_btc_15m=df_btc_15m)
            is_data, oos_data = sweep._slice_walk_forward(df15, df1h, df4h, df_btc, 0.7)
            r_is = backtester.run_backtest(is_data[0], is_data[1], is_data[2], cfg_snap, is_data[3] if need_btc else None, df_btc_15m=df_btc_15m) if is_data else None
            r_oos = backtester.run_backtest(oos_data[0], oos_data[1], oos_data[2], cfg_snap, oos_data[3] if need_btc else None, df_btc_15m=df_btc_15m) if oos_data else None

            init_cap = max(float(cfg_snap.get("risk", {}).get("initial_capital", 50.0)), 1.0)
            total_fees = float(full.get("total_fees", 0.0))
            fee_drag_pct = (total_fees / init_cap) * 100.0
            is_str = f"{r_is['pf']:.2f} ({r_is['n']}tr)" if r_is else "N/A"
            oos_str = f"{r_oos['pf']:.2f} ({r_oos['n']}tr)" if r_oos else "N/A"

            msg = (
                f"📊 <b>Backtest Scorecard — {html.escape(sym_u)} ({days}d | {html.escape(eff_tf)} | {html.escape(eff_strat)})</b>\n"
                f"• Params: <code>risk={risk_pct}%</code> | <code>rr={rr_fixed}</code> | <code>mem={mem_bars}</code> | Bars: <b>{len(df15)}</b>\n"
                f"• Full: <b>{full['n']}</b> tr | WR <b>{full['wr']:.1f}%</b> | PF <b>{full['pf']:.2f}</b> | Exp <b>{full['exp_r']:+.2f}R</b> | Net <b>${full['net']:+.2f}</b>\n"
                f"• IS / OOS PF: <b>{is_str}</b> / <b>{oos_str}</b>\n"
                f"• Closed DD vs Floating Eq DD: <b>{full['max_dd_pct']:.1f}%</b> vs <b>{full.get('max_eq_dd_pct', full['max_dd_pct']):.1f}%</b>\n"
                f"• Avg Adv Sel (1b / 3b): <b>{full.get('avg_adv_sel_1b_r', 0.0):+.2f}R</b> / <b>{full.get('avg_adv_sel_3b_r', 0.0):+.2f}R</b>\n"
                f"• Est. Fee Drag: <b>${total_fees:.2f}</b> ({fee_drag_pct:.1f}% of ${init_cap:.0f} cap)"
            )
            send_telegram(msg, state=state)
        except Exception as e:
            send_telegram(
                f"⚠️ <b>Pair Test Failed — {html.escape(sym_u)}</b>\n<code>{html.escape(str(e))}</code>",
                state=state,
            )
        finally:
            _PAIR_TEST_STATE["running"] = False
            _PAIR_TEST_STATE["symbol"] = ""
            _PAIR_TEST_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    _PAIR_TEST_STATE["thread"] = t
    t.start()
    return True, f"⏳ Started {days}d backtest for <b>{html.escape(sym_u)}</b> (<code>{html.escape(eff_tf)}</code> | <code>{html.escape(eff_strat)}</code>) in background (risk={risk_pct}%, rr={rr_fixed}, mem={mem_bars})."


_RADAR_LOCK = threading.Lock()
_RADAR_STATE: dict = {"running": False, "thread": None}

_RESEARCH_LOCK = threading.Lock()
_RESEARCH_STATE: dict = {"running": False, "symbol": "", "thread": None}

_SCAN_LOCK = threading.Lock()
_SCAN_STATE: dict = {"running": False, "symbol": "", "thread": None}

_ANOMALY_LOCK = threading.Lock()
_ANOMALY_STATE: dict = {"running": False, "last_trigger_ts": 0.0, "thread": None}

_ONBOARD_LOCK = threading.Lock()
_ONBOARD_STATE: dict = {"running": False, "symbol": "", "thread": None, "blueprints": {}}

_TACTICAL_LOCK = threading.Lock()
_TACTICAL_STATE: dict = {"running": False, "thread": None}

_ASK_LOCK = threading.Lock()
_SENTINEL_LOCK = threading.Lock()
_SENTINEL_STATE: dict = {"running": False, "last_trigger_ts": 0.0, "thread": None}
_AUDIT_LOCK = threading.Lock()


def _start_ask_worker(question: str, config: dict, state: dict) -> tuple[bool, str]:
    q = str(question or "").strip()
    if not q:
        return False, "❌ Usage: /ask &lt;your question&gt;"
    if not _ASK_LOCK.acquire(blocking=False):
        return False, "⏳ Ops Copilot is already answering a question. Please wait."
    cfg_snap = copy.deepcopy(config)
    st_snap = copy.deepcopy(state)

    def _worker() -> None:
        try:
            res = ops_tools.run_tool_calling_ask(q, cfg_snap, st_snap)
            out_txt = ops_copilot.format_copilot_html(q, res)
            t_used = res.get("tools_used") or []
            if t_used:
                out_txt += f"\n<i>Tools: <code>{html.escape(', '.join(t_used))}</code></i>"
            send_telegram(out_txt, state=state)
        except Exception as e:
            send_telegram(f"⚠️ <b>/ask Failed</b>\n<code>{html.escape(str(e))}</code>", state=state)
        finally:
            _ASK_LOCK.release()

    threading.Thread(target=_worker, daemon=True).start()
    return True, "💬 Asking Ops Copilot (read-only)..."


def start_drift_audit_worker(config: dict, symbol: str | None = None, state: dict | None = None) -> tuple[bool, str]:
    if not _AUDIT_LOCK.acquire(blocking=False):
        return False, "⏳ Drift audit is already running."
    sym_f = normalize_symbol(symbol) if symbol else None

    def _worker() -> None:
        try:
            rep = drift_auditor.run_drift_audit(cfg=config, symbol_filter=sym_f, use_ai=True)
            gh_sum = ghost_tracker.summarize_ghosts(csv_path=tracker.SHADOW_FILE, days=30)
            vlm_sum = vlm_jury.summarize_vlm_grades(trades_csv=tracker.TRADES_FILE, shadow_csv=tracker.SHADOW_FILE, days=30)
            ml_sum = ml_scorer.summarize_ml_audit(trades_csv=tracker.TRADES_FILE, shadow_csv=tracker.SHADOW_FILE, days=30)
            tel_html = ""
            try:
                tel_sum = mimir_telemetry.get_audit_summary(mimir_telemetry.DEFAULT_DB_PATH, lookback_days=30)
                tel_html = mimir_telemetry.format_telemetry_audit_html(tel_sum)
                p3_sum = mimir_telemetry.get_phase3_audit_summary(mimir_telemetry.DEFAULT_DB_PATH, lookback_days=30)
                if p3_sum.get("n_events", 0) > 0:
                    import mimir_sync as _ms

                    _act_m = _ms.load_active_manifest()
                    _ceil = str((_act_m or {}).get("mode_ceiling") or "SHADOW").upper()
                    p3_lines = [
                        f"\n• Ceiling: <code>{_ceil}</code> | Avg OOD: <b>{p3_sum['avg_ood_score']:.2f}</b> (ABSTAIN: <b>{p3_sum['ood_abstain_count']}</b>) | Avg E[R]: <b>{p3_sum['avg_expected_net_r']:+.3f}</b>"
                    ]
                    for sp_id, sp_info in sorted((p3_sum.get("specialists") or {}).items()):
                        p3_lines.append(
                            f"• Specialist <code>{html.escape(sp_id)}</code>: <b>{html.escape(sp_info['last_health_status'])}</b> ({sp_info['last_health_mult']:.1f}x | n={sp_info['count']})"
                        )
                    tel_html += "\n".join(p3_lines)
            except Exception:
                tel_html = ""
            msg = (
                drift_auditor.format_drift_audit_html(rep)
                + ghost_tracker.format_ghost_audit_html(gh_sum)
                + vlm_jury.format_vlm_audit_html(vlm_sum)
                + ml_scorer.format_ml_audit_html(ml_sum)
                + tel_html
            )
            send_telegram(msg, state=state)
        except Exception as e:
            send_telegram(f"⚠️ <b>/audit Failed</b>\n<code>{html.escape(str(e))}</code>", state=state)
        finally:
            _AUDIT_LOCK.release()

    threading.Thread(target=_worker, daemon=True).start()
    return True, f"🩺 Running read-only Drift &amp; Autopsy Audit{f' for {html.escape(sym_f)}' if sym_f else ''}..."


def maybe_start_periodic_news_sentinel(config: dict, state: dict | None = None) -> bool:
    scfg = news_sentinel.get_sentinel_cfg(config)
    if not scfg["enabled"]:
        return False
    interval_sec = scfg["poll_interval_min"] * 60.0
    last_ts = max(float(_SENTINEL_STATE.get("last_trigger_ts") or 0.0), float(news_sentinel.load_sentinel_state().get("last_poll_ts") or 0.0))
    if (time.time() - last_ts) < interval_sec:
        return False
    if not _SENTINEL_LOCK.acquire(blocking=False):
        return False
    _SENTINEL_STATE["running"] = True
    _SENTINEL_STATE["last_trigger_ts"] = time.time()

    def _worker() -> None:
        try:
            fresh_st = _reload_fresh_state(state)
            res = news_sentinel.poll_news_sentinel(config, fresh_st)
            if isinstance(state, dict) and isinstance(fresh_st.get("pair_states"), dict):
                state["pair_states"] = fresh_st["pair_states"]
            if isinstance(state, dict) and isinstance(fresh_st.get("sentinel_cooldowns"), dict):
                state["sentinel_cooldowns"] = fresh_st["sentinel_cooldowns"]
            for al in (res.get("alerts") or []):
                prio = str(al.get("priority") or "P0").upper()
                alert_router.route_alert(
                    prio,
                    al["message"],
                    category="news_sentinel",
                    send_fn=send_telegram,
                    state=fresh_st,
                    cfg=config,
                )
        except Exception:
            pass
        finally:
            _SENTINEL_STATE["running"] = False
            _SENTINEL_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    _SENTINEL_STATE["thread"] = t
    t.start()
    return True


def _shield_status_view(state: dict | None = None, notice: str = "") -> str:
    fresh_state = _reload_fresh_state(state)
    active = news_sentinel.get_active_shields(fresh_state)
    lines = ["🛡️ <b>Per-Pod News Sentinel Shields</b>"]
    if notice:
        lines.append(notice)
    if not active:
        lines.append("• <i>No active shields — all configured pods clear for entries.</i>")
    for sh in active:
        lines.append(
            f"• <b>{html.escape(sh['symbol'])}</b>: <b>{sh['mins_left']}m left</b> — "
            f"<code>{html.escape(sh['reason'])}</code>"
        )
    lines.append("\n<i>/shield status | /shield clear &lt;SYM|ALL&gt; | /shield set &lt;SYM&gt; &lt;MIN&gt;</i>")
    return "\n".join(lines)


def _send_digest_with_sparkline(config: dict, state: dict | None = None, clear_p2: bool = False) -> tuple[str, object]:
    fresh_state = _reload_fresh_state(state)
    items = alert_router.pop_p2_batch(clear=clear_p2)
    eq = float(fresh_state.get("equity", (config.get("risk") or {}).get("initial_capital", 50.0)))
    ds = float(fresh_state.get("day_start_equity", eq))
    pnl = eq - ds
    shields = news_sentinel.get_active_shields(fresh_state)
    sh_detail = f" ({', '.join(html.escape(s['symbol']) for s in shields)})" if shields else ""
    txt = (
        f"📬 <b>P2 Daily Digest</b>\n"
        f"• Equity: <b>${eq:.2f}</b> | Day P&amp;L: <b>${pnl:+.2f}</b> | Active Shields: <b>{len(shields)}</b>{sh_detail}\n\n"
        f"{alert_router.format_p2_digest_html(items)}"
    )
    buf = charting.render_equity_sparkline(tracker.TRADES_FILE, tracker.SHADOW_FILE)
    send_photo(buf, caption=txt, state=fresh_state)
    return txt, buf


def _start_tactical_worker(config: dict, state: dict | None = None) -> tuple[bool, str]:
    """Runs Market Weather + AI Tactical Strategist + 60d stress gate under _TACTICAL_LOCK."""
    if not _TACTICAL_LOCK.acquire(blocking=False):
        return False, "⏳ A /tactical strategist run is already in progress. Please wait."
    _TACTICAL_STATE["running"] = True

    def _worker() -> None:
        try:
            rep = tactical_strategist.generate_tactical_report(cfg=config, run_stress=True)
            txt, mk = tactical_strategist.format_tactical_html(rep)
            send_telegram(txt, reply_markup=mk, state=state)
        except Exception as e:
            send_telegram(f"⚠️ <b>/tactical Failed</b>\n<code>{html.escape(str(e))}</code>", state=state)
        finally:
            _TACTICAL_STATE["running"] = False
            _TACTICAL_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    _TACTICAL_STATE["thread"] = t
    t.start()
    return True, "🧠 Running Market Weather + AI Tactical Strategist + 60d stress gate in background..."


def _deploy_tactical_proposal(
    proposal_id: str,
    config: dict,
    state: dict | None = None,
    proposals_path: str | None = None,
    playbooks_dir: str | None = None,
    cfg_path: str | None = None,
) -> tuple[bool, bool, str]:
    """Deploys a pending tactical proposal as an isolated SHADOW ephemeral pod with /undo snapshot."""
    prop = tactical_strategist.get_proposal(proposal_id, path=proposals_path)
    if not prop:
        return False, False, f"⚠️ Tactical proposal <code>{html.escape(str(proposal_id))}</code> not found or expired."
    if str(prop.get("status", "pending")) == "dismissed":
        return False, False, "ℹ️ That tactical proposal was already dismissed."

    eph_cfg = tactical_strategist._get_eph_cfg(config)
    max_active = int(eph_cfg["max_active_ephemeral"])
    active_eph = ephemeral_engine.list_active_ephemeral_pods(config)
    pb = ephemeral_engine.validate_playbook(prop["playbook"])
    sym_u = pb["symbol"]
    if sym_u not in active_eph and len(active_eph) >= max_active:
        return (
            False,
            False,
            f"🛡️ Blocked: active ephemeral pod cap reached (<b>{len(active_eph)}/{max_active}</b>). Retire one via <code>/playbooks</code> first.",
        )

    target_cfg_path = cfg_path or _CONFIG_FILE
    state_io.save_config_snapshot(target_cfg_path, data=config, reason=f"tac_deploy_{sym_u}")
    ephemeral_engine.save_playbook(pb, playbooks_dir=playbooks_dir)

    now_dt = datetime.now(timezone.utc)
    ttl_days = int(pb["expiry_fuses"]["ttl_days"])
    exp_dt = now_dt + timedelta(days=ttl_days)
    pairs_map = tracker.get_configured_pairs(config)
    pairs_sec = config.setdefault("pairs", {k: dict(v) for k, v in pairs_map.items()})
    pairs_sec[sym_u] = {
        "mode": "shadow",
        "lifecycle": "ephemeral",
        "strategy": f"ephemeral:{pb['playbook_id']}",
        "playbook_id": pb["playbook_id"],
        "market": pb["market"],
        "exec_tf": pb["exec_tf"],
        "params": dict(pb["execution"]),
        "expiry_fuses": copy.deepcopy(pb["expiry_fuses"]),
        "deployed_at_utc": ephemeral_engine._fmt_utc(now_dt),
        "expires_at_utc": ephemeral_engine._fmt_utc(exp_dt),
    }
    state_io.atomic_write_json(target_cfg_path, config)
    tactical_strategist.mark_proposal_status(proposal_id, "deployed", path=proposals_path)
    if state is not None:
        ps = state.setdefault("pair_states", {}).setdefault(sym_u, {})
        ps["ephemeral_breach_bars"] = 0
        ps["ephemeral_pending_retire"] = None
    return (
        True,
        True,
        f"👌 <b>Deployed Ephemeral Pod (SHADOW) — {html.escape(sym_u)}</b>\n"
        f"• Playbook: <code>{html.escape(pb['playbook_id'])}</code> (<code>{html.escape(pb['entry_primitive'])}</code> | <code>{html.escape(pb['exec_tf'])}</code>)\n"
        f"• Expiry: <b>⏳ {ttl_days}d left</b> (<code>{pairs_sec[sym_u]['expires_at_utc']}</code>)\n"
        f"<i>Config snapshot saved — use /undo to revert or /playbooks to manage.</i>",
    )


def _playbooks_view(config: dict, state: dict, tab: str = "active", notice: str = "", retired_path: str | None = None) -> tuple[str, dict]:
    t_norm = "retired" if str(tab).lower() == "retired" else "active"
    active = ephemeral_engine.list_active_ephemeral_pods(config)
    retired = ephemeral_engine.load_retired_pods(retired_path)
    base_cap = float((config.get("risk") or {}).get("initial_capital", 50.0))

    lines = [f"📚 <b>Ephemeral Playbooks — {t_norm.upper()}</b> (Active: {len(active)} | Retired: {len(retired)})"]
    if notice:
        lines.append(notice)
    kb_rows: list[list[dict]] = []

    if t_norm == "active":
        if not active:
            lines.append("\n• <i>No active ephemeral pods. Run /tactical to generate a proposal.</i>")
        for sym, info in active.items():
            pid = str(info.get("playbook_id") or info.get("strategy", "")).replace("ephemeral:", "")
            ttl_b = ephemeral_engine.ttl_badge(info)
            ps = _pair_state_for(state, sym)
            src_csv = tracker.SHADOW_FILE if str(info.get("mode", "shadow")).lower() == "shadow" else tracker.TRADES_FILE
            pod_rows = [r for r in tracker._read_rows(src_csv) if str(r.get("symbol") or "").upper() == sym.upper()]
            dm = ephemeral_engine._compute_pod_decay_metrics(pod_rows, base_capital=base_cap)
            fuses_cfg = info.get("expiry_fuses") or {}
            ri = fuses_cfg.get("regime_invalidation") or {}
            dk = fuses_cfg.get("live_decay_kill") or {}
            lines.append(
                f"\n• <b>{html.escape(sym)}</b> • <code>{html.escape(pid)}</code> ({html.escape(str(info.get('mode', 'shadow')).upper())} | {html.escape(str(info.get('exec_tf', '15m')))})\n"
                f"  {ttl_b} | Breach <b>{int(ps.get('ephemeral_breach_bars', 0) or 0)}/{int(ri.get('min_bars', 3) or 3)}</b> | "
                f"Tr <b>{dm['trade_count']}/{int(dk.get('min_trades', 8) or 8)}</b> | PF <b>{dm['rolling_pf']:.2f}</b> | DD <b>{dm['dd_pct']:.1f}%</b> | Net <b>${dm['net_pnl']:+.2f}</b>"
            )
            kb_rows.append([
                {"text": f"🗑️ Retire {sym}", "callback_data": f"pb:retire:{pid}"},
                {"text": "🔄 Renew +7d", "callback_data": f"pb:renew:{pid}"},
            ])
    else:
        if not retired:
            lines.append("\n• <i>No retired ephemeral pods recorded yet.</i>")
        for r in list(reversed(retired))[:8]:
            lines.append(
                f"\n• <b>{html.escape(str(r.get('symbol', '?')))}</b> • <code>{html.escape(str(r.get('playbook_id', '?')))}</code>\n"
                f"  Reason: <code>{html.escape(str(r.get('reason', '?')))}</code> | "
                f"Tr <b>{r.get('live_trades', 0)}</b> | Net <b>${float(r.get('net_pnl') or 0):+.2f}</b> | "
                f"PF <b>{float(r.get('rolling_pf') or 0):.2f}</b> | <code>{html.escape(str(r.get('retired_at_utc', '')))}</code>"
            )

    kb_rows.append([
        {"text": "• Active •" if t_norm == "active" else "Active", "callback_data": "pb:active"},
        {"text": "• Retired •" if t_norm == "retired" else "Retired", "callback_data": "pb:retired"},
        {"text": "🧠 /tactical", "callback_data": "tac:run"},
    ])
    kb_rows.append([{"text": "🤖 Status", "callback_data": "view:status"}])
    return "\n".join(lines), {"inline_keyboard": kb_rows}


def _find_active_ephemeral_symbol(identifier: str, config: dict) -> str | None:
    ident_u = str(identifier or "").strip().upper()
    ident_l = str(identifier or "").strip().lower()
    for sym, info in ephemeral_engine.list_active_ephemeral_pods(config).items():
        pid = str(info.get("playbook_id") or "").lower()
        if sym.upper() == ident_u or pid == ident_l or str(info.get("strategy", "")).lower() == f"ephemeral:{ident_l}":
            return sym
    return None


def _start_onboard_worker(
    raw_symbol: str,
    config: dict,
    days: int = 180,
    market: str = "perp",
    state: dict | None = None,
) -> tuple[bool, str]:
    """Runs read-only 3-stage /onboard lab strictly serialized under _ONBOARD_LOCK (1GB VM safe)."""
    sym_u = normalize_symbol(raw_symbol)
    if not sym_u:
        return False, "❌ Usage: /onboard &lt;SYMBOL&gt; [days=180] [spot]"
    mkt = "spot" if str(market).lower() == "spot" else "perp"
    if not _ONBOARD_LOCK.acquire(blocking=False):
        cur_s = html.escape(str(_ONBOARD_STATE.get("symbol") or "another symbol"))
        return False, f"⏳ An /onboard lab run is already active (<code>{cur_s}</code>). Wait for it to finish (1-worker VM safety lock)."
    _ONBOARD_STATE["running"] = True
    _ONBOARD_STATE["symbol"] = sym_u

    def _worker() -> None:
        try:
            rep = onboard_lab.run_onboard(sym_u, days=int(days), market=mkt, cfg=config)
            bp = rep.best_blueprint or {}
            bp_key = f"{rep.symbol}:{rep.market}"
            if bp:
                _ONBOARD_STATE.setdefault("blueprints", {})[bp_key] = copy.deepcopy(bp)
            txt = onboard_lab.format_onboard_html(rep)
            kb_rows: list[list[dict]] = []
            if bp:
                kb_rows.append([{"text": "👁 Deploy Best to SHADOW", "callback_data": f"onb:deploy:{rep.symbol}:{rep.market}"}])
            kb_rows.append([
                {"text": "📊 Chart", "callback_data": f"anom:chart:{rep.symbol}"},
                {"text": "🔍 /scan Dossier", "callback_data": f"onb:scan:{rep.symbol}"},
            ])
            send_telegram(txt, reply_markup={"inline_keyboard": kb_rows}, state=state)
        except Exception as e:
            send_telegram(f"⚠️ <b>/onboard Failed — {html.escape(sym_u)}</b>\n<code>{html.escape(str(e))}</code>", state=state)
        finally:
            _ONBOARD_STATE["running"] = False
            _ONBOARD_STATE["symbol"] = ""
            _ONBOARD_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    _ONBOARD_STATE["thread"] = t
    t.start()
    return True, f"🧪 Started {days}d <b>/onboard</b> lab for <b>{html.escape(sym_u)}</b> (<code>{mkt.upper()}</code>) in background..."


def _anomaly_action_keyboard(symbol: str) -> dict:
    sym_u = normalize_symbol(symbol)
    return {
        "inline_keyboard": [
            [
                {"text": "📊 Chart", "callback_data": f"anom:chart:{sym_u}"},
                {"text": "🧪 Test IFVG", "callback_data": f"anom:test_ifvg:{sym_u}"},
            ],
            [
                {"text": "🧪 Onboard Matrix", "callback_data": f"onb:run:{sym_u}"},
                {"text": "👁 Add Shadow", "callback_data": f"anom:add_shadow:{sym_u}"},
            ],
            [
                {"text": "🔇 Mute 24h", "callback_data": f"anom:mute:{sym_u}"},
            ],
        ]
    }


def _format_anomaly_dossier(symbol: str, tape: dict, headlines: list[str], dossier: dict) -> tuple[str, dict]:
    sym_u = normalize_symbol(symbol)
    cls_tag = str(tape.get("classification") or "EARLY_IGNITION")
    cls_icon = "🚨" if cls_tag == "EXTENDED_SQUEEZE" else "⚡"
    ai_tag = "Gemini" if dossier.get("ai_status") == "ok" else "Fallback"
    spr_s = f"{float(tape['spread_bps']):.1f} bps" if tape.get("spread_bps") is not None else "N/A"
    oi_d = tape.get("oi_delta_pct")
    oi_s = f"{float(oi_d):+.2f}%" if oi_d is not None else "N/A"
    kl = dossier.get("key_levels") or {}
    risks = dossier.get("catalysts_or_risks") or []
    risk_lines = "\n".join(f"• {html.escape(str(rk))}" for rk in risks[:4])
    hl_lines = (
        "\n".join(f"• {html.escape(str(h))}" for h in (headlines or [])[:3])
        if headlines
        else f"• <i>{html.escape(ai_analyst.NO_NEWS_TEXT)}</i>"
    )
    txt = (
        f"{cls_icon} <b>{html.escape(cls_tag)} — {html.escape(sym_u)}</b> ({ai_tag})\n"
        f"• Px: <code>{charting._fmt_px(float(tape.get('price') or 0.0))}</code> | "
        f"15m/1h/4h/24h: <b>{tape.get('chg_15m_pct', 0):+.1f}%</b> / <b>{tape.get('chg_1h_pct', 0):+.1f}%</b> / "
        f"<b>{tape.get('chg_4h_pct', 0):+.1f}%</b> / <b>{tape.get('chg_24h_pct', 0):+.1f}%</b>\n"
        f"• Vol 15m/1h: <b>{tape.get('vol_mult_15m', 0):.1f}x</b> / <b>{tape.get('vol_mult_1h', 0):.1f}x</b> | "
        f"ATR/Fee: <b>{tape.get('atr_to_fee_ratio', 0):.1f}x</b>\n"
        f"• Funding: <b>{tape.get('funding_rate_pct', 0):+.4f}%</b> | OI Δ: <b>{oi_s}</b> | Spread: <b>{spr_s}</b>\n"
        f"• Driver: <code>{html.escape(str(dossier.get('driver', '?')))}</code> | "
        f"Verdict: <code>{html.escape(str(dossier.get('chase_verdict', '?')))}</code> | "
        f"Fit: <code>{html.escape(str(dossier.get('strategy_fit', 'avoid')))}</code>\n"
        f"• Levels: Pullback <code>{html.escape(str(kl.get('pullback_zone', 'N/A')))}</code> | "
        f"Inval <code>{html.escape(str(kl.get('invalidation', 'N/A')))}</code>\n\n"
        f"<b>Summary:</b> {html.escape(str(dossier.get('summary', '')))}\n\n"
        f"<b>Catalysts / Risks:</b>\n{risk_lines}\n\n"
        f"<b>Headlines:</b>\n{hl_lines}"
    )
    return txt, _anomaly_action_keyboard(sym_u)


def _anomalies_view(config: dict, notice: str = "") -> tuple[str, dict]:
    rcfg = anomaly_radar.get_radar_cfg(config)
    st = anomaly_radar.load_state()
    recent = anomaly_radar.get_recent_alerts(limit=6)
    status_lbl = "ON" if rcfg["enabled"] else "OFF"
    mutes = st.get("muted_until") or {}
    now = time.time()
    active_mutes = [s for s, ts in mutes.items() if float(ts or 0) > now]
    lines = [
        f"🚨 <b>Early Ignition Anomaly Radar</b> ({status_lbl})",
        f"• Cadence: <b>{rcfg['scan_interval_min']}m</b> | Vol ≥ <b>${rcfg['min_vol_24h_usd'] / 1e6:.1f}M</b> | 1h ≥ <b>{rcfg['min_1h_pct']:.1f}%</b> | 4h ≥ <b>{rcfg['min_4h_pct']:.1f}%</b>",
        f"• Snapshots: <b>{len(st.get('snapshots') or [])}</b>/36 | Muted: <code>{html.escape(', '.join(active_mutes) or 'None')}</code>",
    ]
    if notice:
        lines.append(notice)
    lines.append("\n<b>Recent Alerts:</b>")
    if not recent:
        lines.append("• <i>No anomalies recorded yet.</i>")
    for a in recent:
        t = a.get("tape") or {}
        d = a.get("dossier") or {}
        lines.append(
            f"• <b>{html.escape(str(a.get('symbol')))}</b> [<code>{html.escape(str(a.get('classification')))}</code>] "
            f"1h {t.get('chg_1h_pct', 0):+.1f}% | 24h {t.get('chg_24h_pct', 0):+.1f}% | "
            f"<code>{html.escape(str(d.get('chase_verdict', '')))}</code>"
        )
    lines.append("\n<i>/anomalies now | on | off | mute &lt;SYM&gt; | unmute &lt;SYM&gt; | /scan &lt;SYM&gt;</i>")
    mk = {
        "inline_keyboard": [
            [
                {"text": "🔄 Scan Now", "callback_data": "anom:scan_now"},
                {"text": "⚙️ Config v7", "callback_data": "cfg:v7"},
            ],
            [{"text": "🤖 Status", "callback_data": "view:status"}],
        ]
    }
    return "\n".join(lines), mk


def _start_scan_worker(raw_symbol: str, config: dict, state: dict | None = None) -> tuple[bool, str]:
    sym_u = normalize_symbol(raw_symbol)
    if not sym_u:
        return False, "❌ Usage: /scan &lt;SYMBOL&gt; (e.g., <code>/scan hype</code>)"
    if not _SCAN_LOCK.acquire(blocking=False):
        cur_s = html.escape(str(_SCAN_STATE.get("symbol") or "another symbol"))
        return False, f"⏳ A /scan worker is already running (<code>{cur_s}</code>). Please wait."
    _SCAN_STATE["running"] = True
    _SCAN_STATE["symbol"] = sym_u

    def _worker() -> None:
        try:
            base_u = config.get("api", {}).get("bingx_base_url", "https://open-api.bingx.com")
            vres = market_specs.validate_bingx_contract(sym_u, base_url=base_u)
            if not vres.get("ok"):
                send_telegram(
                    f"❌ <b>{html.escape(sym_u)}</b> is not an active BingX perp contract: "
                    f"<code>{html.escape(str(vres.get('msg', 'unlisted')))}</code>",
                    state=state,
                )
                return
            st = anomaly_radar.load_state()
            tape = anomaly_radar.fetch_stage2_tape(sym_u, config=config, oi_cache=st.setdefault("oi_cache", {}))
            anomaly_radar.save_state(st)
            intel_snap = intel_feed.load_cached_intel()
            headlines = anomaly_radar._relevant_headlines(sym_u, intel_snap)
            tape_clean = {k: v for k, v in tape.items() if k != "df_15m"}
            dossier = ai_analyst.generate_anomaly_dossier(sym_u, tape_clean, headlines, config)
            txt, mk = _format_anomaly_dossier(sym_u, tape_clean, headlines, dossier)
            send_telegram(txt, reply_markup=mk, state=state)
        except Exception as e:
            send_telegram(f"⚠️ <b>/scan Failed — {html.escape(sym_u)}</b>\n<code>{html.escape(str(e))}</code>", state=state)
        finally:
            _SCAN_STATE["running"] = False
            _SCAN_STATE["symbol"] = ""
            _SCAN_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    _SCAN_STATE["thread"] = t
    t.start()
    return True, f"🔎 Scanning <b>{html.escape(sym_u)}</b> (Stage-2 tape + RSS + AI dossier) in background..."


def _start_anomaly_sweep_worker(config: dict, state: dict | None = None, force_notify: bool = False) -> tuple[bool, str]:
    if not _ANOMALY_LOCK.acquire(blocking=False):
        return False, "⏳ Anomaly radar sweep is already running."
    _ANOMALY_STATE["running"] = True
    _ANOMALY_STATE["last_trigger_ts"] = time.time()

    def _worker() -> None:
        try:
            res = anomaly_radar.scan_anomalies(config=config, with_ai=True)
            if not res.get("ok"):
                if force_notify:
                    send_telegram(
                        f"⚠️ <b>Anomaly Sweep Error:</b> <code>{html.escape(str(res.get('msg', 'unknown')))}</code>",
                        state=state,
                    )
                return
            alerts = res.get("alerts") or []
            for a in alerts:
                txt, mk = _format_anomaly_dossier(a["symbol"], a["tape"], a["headlines"], a["dossier"])
                send_telegram(txt, reply_markup=mk, state=state)
            if force_notify and not alerts:
                send_telegram(
                    f"✅ <b>Anomaly Sweep Complete</b> — 0 new confirmed anomalies "
                    f"(eligible={res.get('universe_eligible', 0)}, cand={res.get('candidates', 0)}, snaps={res.get('snapshots_count', 0)}/36).",
                    state=state,
                )
        except Exception as e:
            if force_notify:
                send_telegram(f"⚠️ <b>Anomaly Sweep Failed:</b> <code>{html.escape(str(e))}</code>", state=state)
        finally:
            _ANOMALY_STATE["running"] = False
            _ANOMALY_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    _ANOMALY_STATE["thread"] = t
    t.start()
    return True, "🚨 Running 2-stage BingX anomaly sweep in background..."


def maybe_start_periodic_anomaly_sweep(config: dict, state: dict | None = None) -> bool:
    rcfg = anomaly_radar.get_radar_cfg(config)
    if not rcfg["enabled"]:
        return False
    interval_sec = rcfg["scan_interval_min"] * 60.0
    last_ts = max(float(_ANOMALY_STATE.get("last_trigger_ts") or 0.0), float(anomaly_radar.load_state().get("last_scan_ts") or 0.0))
    if (time.time() - last_ts) < interval_sec:
        return False
    ok, _ = _start_anomaly_sweep_worker(config, state=state, force_notify=False)
    return ok


def _register_pair_shadow(symbol: str, config: dict, strategy: str = "v6.1") -> tuple[bool, bool, str, dict | None]:
    """Validate symbol on BingX and register it in SHADOW mode without duplicates."""
    sym_req = normalize_symbol(symbol)
    if not sym_req:
        return False, False, "❌ Symbol is required.", None
    base_u = config.get("api", {}).get("bingx_base_url", "https://open-api.bingx.com")
    vres = market_specs.validate_bingx_contract(sym_req, base_url=base_u)
    if not vres.get("ok"):
        msg = (
            f"❌ <b>Rejected {html.escape(sym_req)}</b> (code {html.escape(str(vres.get('code', '')))}):\n"
            f"<code>{html.escape(str(vres.get('msg', 'Unsupported symbol')))}</code>"
        )
        return False, False, msg, None

    spec = vres["spec"]
    pairs_map = tracker.get_configured_pairs(config)
    pairs_sec = config.setdefault("pairs", {k: dict(v) for k, v in pairs_map.items()})
    if sym_req in pairs_sec:
        cur_mode = pairs_sec[sym_req].get("mode", "shadow")
        return True, False, f"ℹ️ <b>{html.escape(sym_req)}</b> is already registered in mode {_pair_mode_badge(cur_mode)}.", None

    _snapshot_cfg(config, f"pair_add_{sym_req}")
    pairs_sec[sym_req] = {"mode": "shadow", "strategy": strategy, "market": "perp", "exec_tf": "15m", "confirmed_exec": False}
    msg = (
        f"✅ <b>Added {html.escape(sym_req)}</b> in {_pair_mode_badge('shadow')} mode\n"
        f"• Contract cached: mintick=<code>{spec['mintick']}</code> | min_qty=<code>{spec['min_qty']}</code> | min_usdt=<code>${spec['min_usdt']}</code>\n"
        f"<i>Signals will log to shadow_signals.csv until you test &amp; promote it.</i>"
    )
    mk = {
        "inline_keyboard": [[
            {"text": "📊 Test 150d", "callback_data": f"pair:test:{sym_req}"},
            {"text": "🧪 Promote → VST", "callback_data": f"pair:req_mode:{sym_req}:vst"},
            {"text": "🌐 Pairs", "callback_data": "view:pairs"},
        ]]
    }
    return True, True, msg, mk


def _format_radar_digest(res: dict) -> tuple[str, dict]:
    if not res or not res.get("ok"):
        err = html.escape(str((res or {}).get("error", "scan_failed")))
        return f"❌ <b>Radar scan failed:</b> <code>{err}</code>", {
            "inline_keyboard": [[{"text": "🔄 Retry Radar", "callback_data": "view:radar"}]]
        }

    fg = res.get("fear_greed", {}) or {}
    fg_val = fg.get("value", "?")
    fg_cls = html.escape(str(fg.get("classification", "N/A")))
    lines = [
        "📡 <b>Two-Tier Pair Discovery Radar</b>",
        f"Universe: <b>{res.get('universe_count', 0)}</b> | F&amp;G: <b>{fg_val}</b> ({fg_cls})",
        "",
        "🔥 <b>Tier 1 — Hot Now (Rotational)</b>",
    ]
    hot = res.get("hot_now", []) or []
    if not hot:
        lines.append("• <i>No non-major pairs met $15M vol, &lt;8 bps &amp; ATR/Fee&gt;=4 criteria</i>")
    for idx, r in enumerate(hot[:5], 1):
        lines.append(
            f"{idx}. <b>{html.escape(r['symbol'])}</b> | Vol ${r['quote_volume_m']:.0f}M | "
            f"Spr {r['spread_bps']:.1f}bp | ATR {r['atr_pct_7d']:.2f}% | "
            f"RS {r['alt_btc_rs_7d']:+.1f}% | 4h {html.escape(str(r.get('regime_4h', '?')))} ({r['adx_4h']:.0f})"
        )

    lines.extend(["", "🏛️ <b>Tier 2 — Evergreen Core (Structural)</b>"])
    ever = res.get("evergreen_core", []) or []
    if not ever:
        lines.append("• <i>No pairs met $50M vol, &lt;4 bps &amp; ATR/Fee&gt;=4 criteria</i>")
    for idx, r in enumerate(ever[:5], 1):
        lines.append(
            f"{idx}. <b>{html.escape(r['symbol'])}</b> | Vol ${r['quote_volume_m']:.0f}M | "
            f"Spr {r['spread_bps']:.1f}bp | ATR/Fee {r['atr_to_fee_ratio']:.1f}x | "
            f"Stab {r['stability_score']:.2f}"
        )

    seen_syms: list[str] = []
    for item in hot[:3] + ever[:3]:
        s = item.get("symbol", "")
        if s and s not in seen_syms:
            seen_syms.append(s)

    kb: list[list[dict]] = []
    for s in seen_syms[:5]:
        kb.append([
            {"text": f"🔬 Research {s}", "callback_data": f"radar:research:{s}"},
            {"text": f"👁️ Add {s} SHADOW", "callback_data": f"radar:add_shadow:{s}"},
        ])
    kb.append([
        {"text": "🔄 Refresh Radar", "callback_data": "view:radar"},
        {"text": "🌐 Pairs", "callback_data": "view:pairs"},
    ])
    return "\n".join(lines), {"inline_keyboard": kb}


def _start_radar_worker(config: dict, state: dict | None = None) -> tuple[bool, str]:
    """Run universe radar scan + intel refresh in a non-blocking daemon thread."""
    with _RADAR_LOCK:
        if _RADAR_STATE["running"]:
            return False, "⏳ A radar scan is already running. Please wait."
        _RADAR_STATE["running"] = True

    def _worker():
        try:
            active_syms = list(tracker.get_configured_pairs(config).keys())
            intel_snap = intel_feed.refresh_intel_cache(active_symbols=active_syms, config=config)
            res = pair_radar.scan_universe(config=config, intel_snapshot=intel_snap)
            txt, mk = _format_radar_digest(res)
            send_telegram(txt, reply_markup=mk, state=state)
        except Exception as exc:
            send_telegram(f"❌ <b>Radar worker failed:</b> <code>{html.escape(str(exc))}</code>", state=state)
        finally:
            with _RADAR_LOCK:
                _RADAR_STATE["running"] = False

    t = threading.Thread(target=_worker, daemon=True)
    _RADAR_STATE["thread"] = t
    t.start()
    return True, "📡 Scanning BingX perpetual universe + live intel feeds in background..."


def _format_research_scorecard(symbol: str, fp: dict, prop: dict, eval_res: dict) -> tuple[str, dict]:
    sym_u = html.escape(symbol.upper().strip())
    if not eval_res.get("ok"):
        err = html.escape(str(eval_res.get("error", "evaluation_failed")))
        return f"❌ <b>Research failed for {sym_u}:</b> <code>{err}</code>", {
            "inline_keyboard": [[{"text": "📡 Radar", "callback_data": "view:radar"}]]
        }

    m = eval_res.get("metrics", {})
    passed = bool(eval_res.get("passed"))
    badge = "✅ <b>PASS ALL 5 GATES</b>" if passed else "❌ <b>REJECTED BY GATES</b>"
    strat = html.escape(str(m.get("strategy", prop.get("strategy", "?"))))
    src = html.escape(str(prop.get("source", "heuristic")))
    lines = [
        f"🔬 <b>AI Research &amp; WF Disposal: {sym_u}</b>",
        f"Status: {badge}",
        f"Strategy: <code>{strat}</code> ({src}) | Label: <code>{html.escape(str(m.get('selected_label', '')))}</code>",
        f"• OOS PF: <b>{m.get('stitched_oos_pf', 0):.2f}</b> | Trades: <b>{m.get('oos_trades', 0)}</b> | Net: <b>${m.get('oos_net', 0):+.2f}</b>",
        f"• Windows: <b>{m.get('profitable_windows', 0)}/{m.get('n_windows', 0)}</b> (min PF {m.get('min_window_pf', 0):.2f})",
        f"• Worst EqDD: <b>{m.get('worst_eq_dd_pct', 0):.1f}%</b> | Fees/Gross: <b>{m.get('fee_pct_gross', 0):.1f}%</b>",
        f"• Fingerprint: ATR%={fp.get('atr_pct_median', 0):.2f}% | Chop={fp.get('chop_4h_pct', 0):.0f}% | SweepRev={float(fp.get('sweep_reversal_rate', 0)) * 100:.0f}%",
    ]
    failed = eval_res.get("failed_gates", []) or []
    if failed:
        lines.append("• Failed: <code>" + html.escape(", ".join(failed)) + "</code>")
    elif eval_res.get("config_path"):
        lines.append(f"• Saved: <code>{html.escape(os.path.basename(eval_res['config_path']))}</code>")

    kb: list[list[dict]] = []
    if passed:
        kb.append([{"text": f"👁️ Promote {sym_u} to SHADOW", "callback_data": f"radar:add_shadow:{symbol.upper().strip()}"}])
    else:
        kb.append([{"text": f"👁️ Add {sym_u} to SHADOW anyway", "callback_data": f"radar:add_shadow:{symbol.upper().strip()}"}])
    kb.append([
        {"text": "📊 Quick Test 150d", "callback_data": f"pair:test:{symbol.upper().strip()}"},
        {"text": "📡 Radar", "callback_data": "view:radar"},
    ])
    return "\n".join(lines), {"inline_keyboard": kb}


def _start_pair_research_worker(
    symbol: str, config: dict, days: int = 180, state: dict | None = None
) -> tuple[bool, str]:
    """Run Fingerprint -> AI Proposal -> sweep.py Gate Disposal in a daemon thread."""
    sym_u = (symbol or "").upper().strip()
    if not sym_u:
        return False, "❌ Symbol is required."

    with _RESEARCH_LOCK:
        if _RESEARCH_STATE["running"]:
            return False, f"⏳ Research already running for <b>{html.escape(_RESEARCH_STATE['symbol'])}</b>. Wait for it to finish."
        _RESEARCH_STATE["running"] = True
        _RESEARCH_STATE["symbol"] = sym_u

    def _worker():
        try:
            fp = pair_radar.compute_pair_fingerprint(sym_u, days=days, config=config)
            if not fp.get("ok"):
                send_telegram(
                    f"❌ <b>Fingerprint failed for {html.escape(sym_u)}:</b> <code>{html.escape(str(fp.get('error', 'unknown')))}</code>",
                    state=state,
                )
                return
            prop = pair_radar.propose_pair_grid(sym_u, fp, cfg=config)
            eval_res = pair_radar.evaluate_proposal_gates(sym_u, prop, cfg=config, days=days)
            txt, mk = _format_research_scorecard(sym_u, fp, prop, eval_res)
            send_telegram(txt, reply_markup=mk, state=state)
        except Exception as exc:
            send_telegram(f"❌ <b>Research crashed for {html.escape(sym_u)}:</b> <code>{html.escape(str(exc))}</code>", state=state)
        finally:
            with _RESEARCH_LOCK:
                _RESEARCH_STATE["running"] = False
                _RESEARCH_STATE["symbol"] = ""

    t = threading.Thread(target=_worker, daemon=True)
    _RESEARCH_STATE["thread"] = t
    t.start()
    return True, f"🔬 Started {days}d AI Research &amp; WF Disposal for <b>{html.escape(sym_u)}</b> in background."


def _apply_pair_mode_change(
    sym_u: str,
    new_mode: str,
    config: dict,
    confirmed: bool = False,
) -> tuple[bool, bool, str, dict | None]:
    """
    Safely updates pair mode. Returns (ok, config_changed, message, optional_confirm_markup).
    """
    pairs = tracker.get_configured_pairs(config)
    if sym_u not in pairs:
        return False, False, f"❌ <code>{html.escape(sym_u)}</code> is not registered. Use <code>/pair add {html.escape(sym_u)}</code> first.", None

    new_m = new_mode.lower().strip()
    if new_m not in tracker.VALID_PAIR_MODES:
        return False, False, "❌ Invalid mode. Use: <code>off | shadow | vst | live</code>.", None

    cur_m = str(pairs[sym_u].get("mode", "shadow")).lower()
    if new_m != cur_m:
        has_open, reason = _has_open_exchange_position(sym_u, config)
        if has_open:
            return False, False, f"🛡️ Refused to switch <b>{html.escape(sym_u)}</b> ({cur_m} → {new_m}): {html.escape(reason)}.", None

    if new_m == "live":
        open_vst = [t for t in tracker.get_open_trades() if t.get("exec_mode") == "vst"]
        if open_vst:
            return False, False, f"🛡️ Cannot switch <b>{html.escape(sym_u)}</b> to LIVE while {len(open_vst)} VST trade(s) are open.", None
        if not confirmed:
            mk = {
                "inline_keyboard": [[
                    {"text": f"💸 CONFIRM {sym_u} LIVE", "callback_data": f"pair:confirm_mode:{sym_u}:live"},
                    {"text": "Cancel", "callback_data": "view:pairs"},
                ]]
            }
            return False, False, (
                f"⚠️ <b>Confirm LIVE USDT Mode for {html.escape(sym_u)}</b>\n"
                f"Orders will execute with real USDT on BingX. Confirm below:"
            ), mk
        live_probe = execution.get_balance_summary({"mode": "live"})
        if not live_probe.get("ok"):
            return False, False, f"⚠️ LIVE balance check failed: <code>{html.escape(str(live_probe.get('msg')))}</code>", None

    if new_m == "vst" and not confirmed and cur_m in ("shadow", "off") and not pairs[sym_u].get("confirmed_exec", False):
        mk = {
            "inline_keyboard": [[
                {"text": f"✅ Confirm {sym_u} → VST", "callback_data": f"pair:confirm_mode:{sym_u}:vst"},
                {"text": "👻 Keep SHADOW", "callback_data": "view:pairs"},
            ]]
        }
        return False, False, (
            f"🧪 <b>Confirm Promotion: {html.escape(sym_u)} ({cur_m.upper()} → VST)</b>\n"
            f"Newly added / shadow pairs require confirmation before enabling exchange execution:"
        ), mk

    _snapshot_cfg(config, f"pair_mode_{sym_u}")
    pairs_sec = config.setdefault("pairs", {k: dict(v) for k, v in pairs.items()})
    pairs_sec.setdefault(sym_u, dict(pairs[sym_u]))
    pairs_sec[sym_u]["mode"] = new_m
    if new_m in ("vst", "live"):
        pairs_sec[sym_u]["confirmed_exec"] = True
    return True, True, f"✅ <b>{html.escape(sym_u)}</b> mode set to {_pair_mode_badge(new_m)}.", None


def _remove_pair(raw_symbol: str, config: dict) -> tuple[bool, bool, str]:
    sym_u = normalize_symbol(raw_symbol)
    pairs = tracker.get_configured_pairs(config)
    if sym_u not in pairs:
        return False, False, f"❌ <code>{html.escape(sym_u)}</code> is not in configured pairs."
    if len(pairs) <= 1:
        return False, False, "🛡️ Cannot remove the last remaining configured pair."
    has_open, reason = _has_open_exchange_position(sym_u, config)
    if has_open:
        return False, False, f"🛡️ Cannot remove <b>{html.escape(sym_u)}</b>: {html.escape(reason)}."
    _snapshot_cfg(config, f"pair_rm_{sym_u}")
    pairs_sec = config.setdefault("pairs", {k: dict(v) for k, v in pairs.items()})
    pairs_sec.pop(sym_u, None)
    return True, True, f"🗑️ Removed <b>{html.escape(sym_u)}</b> from configured pairs (use <code>/undo</code> to restore)."


def _config_view(config: dict, tab: str = "triggers", diff_txt: str = "") -> tuple[str, dict]:
    r, s, ai = config["risk"], config["strategy"], config.get("shock_and_ai", {})
    enabled = set(s.get("enabled_triggers", []))
    tabs = [
        [
            {"text": "• Triggers •" if tab == "triggers" else "Triggers", "callback_data": "cfg:triggers"},
            {"text": "• Risk & Fees •" if tab == "risk" else "Risk & Fees", "callback_data": "cfg:risk"},
        ],
        [
            {"text": "• Filters & AI •" if tab == "filters" else "Filters & AI", "callback_data": "cfg:filters"},
            {"text": "• v7 / AI & Pairs •" if tab == "v7" else "v7 / AI & Pairs", "callback_data": "cfg:v7"},
        ],
    ]

    if tab == "v7":
        gov = config.get("ai_governor", {}) or {}
        anom = anomaly_radar.get_radar_cfg(config)
        pairs = tracker.get_configured_pairs(config)
        n_exec = sum(1 for p in pairs.values() if str(p.get("mode", "")).lower() in ("vst", "live"))
        n_sh = sum(1 for p in pairs.values() if str(p.get("mode", "")).lower() == "shadow")
        n_off = sum(1 for p in pairs.values() if str(p.get("mode", "")).lower() == "off")
        pair_tfs = ", ".join(f"{s}:{p.get('exec_tf', '15m')}" for s, p in pairs.items())
        body = (
            f"⚙️ <b>v7.4 — AI Governor, Portfolio Caps, Pairs &amp; Anomaly Radar</b>\n"
            f"• AI Risk Governor: <code>enabled={gov.get('enabled', True)}</code> | <code>mode={html.escape(str(gov.get('mode', 'shadow')))}</code> | <code>min_shadow_trades={gov.get('min_shadow_trades', 30)}</code>\n"
            f"• Portfolio Caps: <code>max_portfolio_risk_pct={r.get('max_portfolio_risk_pct', 6.0)}%</code> | <code>max_total_open_positions={r.get('max_total_open_positions', 2)}</code>\n"
            f"• Anomaly Radar: <code>enabled={anom['enabled']}</code> | <code>1h≥{anom['min_1h_pct']}%</code> | <code>vol≥${anom['min_vol_24h_usd']/1e6:.1f}M</code> | <code>{anom['scan_interval_min']}m</code>\n"
            f"• Pair Registry: <b>{n_exec}</b> VST/LIVE | <b>{n_sh}</b> SHADOW | <b>{n_off}</b> OFF (<code>{html.escape(pair_tfs)}</code>)\n"
            f"<i>Set: /pair set HYPE exec_tf 1h | /pair test HYPE tf=1h strategy=squeeze_ignition days=180</i>"
        )
        rows = tabs + [
            [
                {"text": "🌐 Open /pairs", "callback_data": "view:pairs"},
                {"text": "🚨 Anomalies", "callback_data": "view:anomalies"},
            ],
            [{"text": "🤖 Back to Status", "callback_data": "view:status"}],
        ]
    elif tab == "risk":
        body = (
            f"⚙️ <b>Risk, Sizing, Fees & Multi-Trade</b>\n"
            f"• <code>margin_usd</code>: ${r['margin_usd']} | <code>risk_usd</code>: ${r['risk_usd']} | <code>leverage</code>: {r['leverage']}x\n"
            f"• <code>max_open_trades</code>: {r.get('max_open_trades', 2)} | <code>allow_pyramid</code>: {r.get('allow_pyramid', True)} (≥{r.get('pyramid_min_r', 0.8)}R) | <code>allow_opp_rb</code>: {r.get('allow_opp_rb', True)}\n"
            f"• <code>anti_tilt</code>: {r.get('anti_tilt', True)} ({r.get('anti_tilt_losses', 2)}L → {r.get('anti_tilt_mult', 0.5)}x) | <code>rev_size_mult</code>: {r.get('rev_size_mult', 0.5)}\n"
            f"• <code>exit_mode</code>: {r['exit_mode']} ({r['rr_fixed']}R) | <code>be_at_r</code>: {r.get('be_at_r', 0)}R | <code>max_stop_pct</code>: {r['max_stop_pct']}%\n"
            f"• <code>max_cost_pct</code>: {r['max_cost_pct']}% | <code>fee_pct_side</code>: {r['fee_pct_side']}% | <code>fee_usd_side</code>: ${r['fee_usd_side']}\n"
            f"• <code>cd_win/loss/opp</code>: {r['cd_win']}/{r['cd_loss']}/{r.get('cd_loss_opp', 2)} | <code>max_trades/losses</code>: {r['max_trades_day']}/{r['max_losses_day']}\n"
            f"<i>Edit any key: /set margin_usd 30</i>"
        )
        rows = tabs + [[{"text": "🤖 Back to Status", "callback_data": "view:status"}]]
    elif tab == "filters":
        body = (
            f"⚙️ <b>Filters, MTF, Shock & AI</b>\n"
            f"• <code>min_score</code>: {s['min_score']}/9 | <code>mtf_mode</code>: <b>{s['mtf_mode']}</b> | <code>btc_mode</code>: <b>{s['btc_mode']}</b>\n"
            f"• <code>mem_bars</code>: {s.get('mem_bars', 2)} | <code>max_chase_atr</code>: {s.get('max_chase_atr', 1.0)} | <code>rev_lookback</code>: {s.get('rev_lookback', 20)}\n"
            f"• <code>atr_rank_lo / hi</code>: {s['atr_rank_lo']} / {s['atr_rank_hi']} | <code>chop_max</code>: {s.get('chop_max', 0)}\n"
            f"• <code>shock_enabled</code>: {ai.get('enabled', True)} | <code>shock_atr_mult</code>: {ai.get('shock_atr_mult', 3.0)} | <code>shock_pause_bars</code>: {ai.get('shock_pause_bars', 2)}\n"
            f"• <code>gemini_model</code>: <code>{ai.get('gemini_model', 'gemini-3.5-flash-lite')}</code> | <code>ai_auto_paper</code>: {ai.get('ai_auto_paper', False)}\n"
            f"• <code>auto_macro_calendar</code>: {ai.get('auto_macro_calendar', True)} | <code>proximity_alert_pct</code>: {config.get('notifications', {}).get('proximity_alert_pct', 0.2)}%\n"
            f"<i>Edit any key: /set ai_auto_paper true</i>"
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
        body = f"⚙️ <b>Active Strategies (v5.3)</b> — tap to toggle\n• <code>min_score</code>: {s['min_score']}/9 | <code>mtf_mode</code>: {s['mtf_mode']} | <code>mem_bars</code>: {s.get('mem_bars', 2)}"
        r1 = [{"text": f"{'✅' if t in enabled else '❌'} {t}", "callback_data": f"tog:{t}"} for t in ALL_TRIGGERS[:3]]
        r2 = [{"text": f"{'✅' if t in enabled else '❌'} {t}", "callback_data": f"tog:{t}"} for t in ALL_TRIGGERS[3:6]]
        r3 = [{"text": f"{'✅' if t in enabled else '❌'} {t}", "callback_data": f"tog:{t}"} for t in ALL_TRIGGERS[6:]]
        rows = tabs + [r1, r2, r3, [{"text": "🤖 Back to Status", "callback_data": "view:status"}]]

    return body + diff_txt, {"inline_keyboard": rows}


def _symbol_filter_row(prefix: str, config: dict | None, active_sym: str | None) -> list[dict]:
    cur_s = (active_sym or "all").upper() if (active_sym and str(active_sym).lower() != "all") else "ALL"
    syms = tracker.get_known_symbols(config)
    row = [{"text": "• ALL •" if cur_s == "ALL" else "ALL", "callback_data": f"{prefix}:all"}]
    for s in syms[:4]:
        short = s.split("-")[0]
        row.append({"text": f"• {short} •" if cur_s == s else short, "callback_data": f"{prefix}:{s}"})
    return row


def _perf_view(config: dict, mode_filter: str = "all", symbol_filter: str | None = None) -> tuple[str, dict]:
    mf = (mode_filter or "all").lower()
    sf = None if (not symbol_filter or str(symbol_filter).lower() == "all") else normalize_symbol(symbol_filter)
    lbl = f"{mf.upper()} | {sf}" if sf else mf.upper()
    ov, _ = tracker.compute_stats(config["risk"].get("initial_capital", 50.0), mode_filter=mf, symbol_filter=sf)
    text = (
        f"📊 <b>PERFORMANCE — {html.escape(lbl)} (trades.csv)</b>\n"
        f"• Trades: <b>{ov['n']}</b> ({ov['wins']}W / {ov['losses']}L / {ov['be']}BE)\n"
        f"• Win Rate: <b>{ov['wr']:.1f}%</b> | PF: <b>{ov['pf']:.2f}</b> | Exp: <b>{ov['exp_r']:+.2f}R</b>\n"
        f"• Net P&L: <b>${ov['net']:+.2f}</b> ({ov['net_pct']:+.1f}%) | Total: <b>{ov['total_r']:+.2f}R</b>\n"
        f"• Exits (TP/SL/Other): <b>{ov['tp']}/{ov['sl']}/{ov['other']}</b> | Best Win: <b>+{ov.get('max_win_streak', 0)}W</b> | Max Loss: <b>-{ov['max_streak']}L</b>"
    )
    sf_cb = sf or "all"
    return text, {
        "inline_keyboard": [
            [
                {"text": "• All •" if mf == "all" else "All", "callback_data": f"view:perf:all:{sf_cb}"},
                {"text": "• VST •" if mf == "vst" else "VST", "callback_data": f"view:perf:vst:{sf_cb}"},
                {"text": "• Paper •" if mf == "paper" else "Paper", "callback_data": f"view:perf:paper:{sf_cb}"},
            ],
            _symbol_filter_row(f"view:perf:{mf}", config, sf),
            [{"text": "🔬 Autopsy", "callback_data": f"view:autopsy:all:{mf}:{sf_cb}"}, {"text": "🤖 Status", "callback_data": "view:status"}],
        ]
    }


def _strategies_view(config: dict, mode_filter: str = "all", symbol_filter: str | None = None) -> tuple[str, dict]:
    mf = (mode_filter or "all").lower()
    sf = None if (not symbol_filter or str(symbol_filter).lower() == "all") else normalize_symbol(symbol_filter)
    lbl = f"{mf.upper()} | {sf}" if sf else mf.upper()
    _, by_t = tracker.compute_stats(config["risk"].get("initial_capital", 50.0), mode_filter=mf, symbol_filter=sf)
    lines = [f"📋 <b>BY STRATEGY — {html.escape(lbl)} (trades.csv)</b>"]
    for k, v in by_t.items():
        if v["n"] == 0 and k in ("NC_LONG", "NC_SHORT", "SW_LONG", "SW_SHORT"):
            continue
        wr = v["wins"] / v["n"] * 100 if v["n"] > 0 else 0.0
        lines.append(f"• <code>{k}</code>: {v['n']} tr | {wr:.0f}% WR | ${v['gw'] - v['gl']:+.2f}")
    sf_cb = sf or "all"
    return "\n".join(lines), {
        "inline_keyboard": [
            [
                {"text": "• All •" if mf == "all" else "All", "callback_data": f"view:strategies:all:{sf_cb}"},
                {"text": "• VST •" if mf == "vst" else "VST", "callback_data": f"view:strategies:vst:{sf_cb}"},
                {"text": "• Paper •" if mf == "paper" else "Paper", "callback_data": f"view:strategies:paper:{sf_cb}"},
            ],
            _symbol_filter_row(f"view:strategies:{mf}", config, sf),
            [{"text": "📊 Perf", "callback_data": f"view:perf:{mf}:{sf_cb}"}, {"text": "🤖 Status", "callback_data": "view:status"}],
        ]
    }


def _autopsy_view(
    scope: str = "all",
    mode_filter: str = "all",
    symbol_filter: str | None = None,
    config: dict | None = None,
) -> tuple[str, dict]:
    sc = (scope or "all").strip()
    mf = (mode_filter or "all").lower()
    if sc.lower() in MODE_FILTERS and mf == "all":
        mf = sc.lower()
        sc = "all"
    sf = None if (not symbol_filter or str(symbol_filter).lower() == "all") else normalize_symbol(symbol_filter)
    sf_cb = sf or "all"
    txt = tracker.compute_autopsy_report(sc, mode_filter=mf, symbol_filter=sf)
    return txt, {
        "inline_keyboard": [
            [
                {"text": "• All •" if mf == "all" else "All", "callback_data": f"view:autopsy:{sc}:all:{sf_cb}"},
                {"text": "• VST •" if mf == "vst" else "VST", "callback_data": f"view:autopsy:{sc}:vst:{sf_cb}"},
                {"text": "• Paper •" if mf == "paper" else "Paper", "callback_data": f"view:autopsy:{sc}:paper:{sf_cb}"},
                {"text": "✋ Manual", "callback_data": f"view:autopsy:manual:{mf}:{sf_cb}"},
            ],
            _symbol_filter_row(f"view:autopsy:{sc}:{mf}", config, sf),
            [
                {"text": "Summary", "callback_data": f"view:autopsy:all:{mf}:{sf_cb}"},
                {"text": "IFVG", "callback_data": f"view:autopsy:IFVG:{mf}:{sf_cb}"},
                {"text": "SQZ", "callback_data": f"view:autopsy:SQZ:{mf}:{sf_cb}"},
                {"text": "PB", "callback_data": f"view:autopsy:PB:{mf}:{sf_cb}"},
            ],
            [
                {"text": "BO", "callback_data": f"view:autopsy:BO:{mf}:{sf_cb}"},
                {"text": "ST", "callback_data": f"view:autopsy:ST:{mf}:{sf_cb}"},
                {"text": "MC", "callback_data": f"view:autopsy:MC:{mf}:{sf_cb}"},
                {"text": "RB", "callback_data": f"view:autopsy:RB:{mf}:{sf_cb}"},
            ],
            [
                {"text": "SW", "callback_data": f"view:autopsy:SW:{mf}:{sf_cb}"},
                {"text": "🤖 Status", "callback_data": "view:status"},
            ],
        ]
    }


def _last_diagnostics_view(state: dict, symbol: str | None = None, config: dict | None = None) -> str:
    sym = normalize_symbol(symbol) if symbol else (_primary_symbol(config) if config else "")
    ps = _pair_state_for(state, sym) if sym else {}
    ctx = ps.get("last_context") or (state.get("last_context", {}) if (not sym or not config or sym == _primary_symbol(config)) else {})
    if not ctx:
        return f"🔍 No bar context recorded yet{f' for {html.escape(sym)}' if sym else ''}."
    ph = f"{ctx['last_ph']:.4f}" if ctx.get("last_ph") is not None else "N/A"
    pl = f"{ctx['last_pl']:.4f}" if ctx.get("last_pl") is not None else "N/A"
    hdr_sym = f" — {html.escape(sym)}" if sym else ""
    return (
        f"🔍 <b>Last {html.escape(str(ctx.get('exec_tf', '15m')))} Bar Parity Diagnostics{hdr_sym}</b>\n"
        f"• Close: <code>{ctx.get('price', 0):.4f}</code> | ATR(14): <code>{ctx.get('atr', 0):.4f}</code> (Rank {ctx.get('atr_rank', 0):.1f}%)\n"
        f"• Range/ATR: <b>{ctx.get('range_atr', 0)}x</b> | Vol/VolMA: <b>{ctx.get('vol_mult', 0)}x</b>\n"
        f"• EMAs 21/50/200: <code>{ctx.get('ema21', 0):.3f}</code> / <code>{ctx.get('ema50', 0):.3f}</code> / <code>{ctx.get('ema200', 0):.3f}</code>\n"
        f"• Pivots (5,5): PH <code>{ph}</code> | PL <code>{pl}</code>\n"
        f"• RSI 15m/1h/4h: <b>{ctx.get('rsi15', 0):.1f}</b> / {ctx.get('rsi1', 0):.1f} / {ctx.get('rsi2', 0):.1f}\n"
        f"• ADX 15m/1h/4h: <b>{ctx.get('adx15', 0):.1f}</b> / {ctx.get('adx1', 0):.1f} / {ctx.get('adx2', 0):.1f}\n"
        f"• Scores: L <b>{ctx.get('scoreL', 0)}/9</b> | S <b>{ctx.get('scoreS', 0)}/9</b> | Chop: {ctx.get('chop', 0):.1f}"
    )


def _blocked_view(config: dict, symbol: str | None = None) -> str:
    sym = normalize_symbol(symbol) if symbol else _primary_symbol(config)
    p_cfg = tracker.get_pair_config(config, sym)
    need_btc = p_cfg.get("strategy", {}).get("btc_mode", "Off") != "Off"
    (df15, df1h, df4h), df_btc = _get_bt_data(p_cfg, need_btc=need_btc, symbol=sym)
    res = backtester.run_backtest(df15, df1h, df4h, p_cfg, df_btc)
    blk = res["blocked"]
    tot = sum(blk.values()) or 1
    lines = [f"🚧 <b>30d BLOCKERS & AUTOPSY — {html.escape(sym)} ({len(df15)} bars)</b>"]
    for k, v in blk.items():
        if v > 0:
            lines.append(f"• {k}: <b>{v}</b> ({v / tot * 100:.1f}%)")
    aut = res.get("autopsy", {})
    if any(aut.values()):
        lines.append("\n🔬 <b>30d Backtest Autopsy:</b>")
        for k, v in aut.items():
            if v > 0:
                lines.append(f"• {k}: <b>{v}</b>")
    lines.append(f"\n📈 <b>30d Summary:</b> {res['n']} tr | {res['wr']:.1f}% WR | PF {res['pf']:.2f} | MaxDD {res['max_dd_pct']:.1f}%")
    return "\n".join(lines)


def _send_live_chart(config: dict, state: dict | None = None, symbol: str | None = None) -> None:
    try:
        sym = normalize_symbol(symbol) if symbol else _primary_symbol(config)
        if symbol:
            base_u = config.get("api", {}).get("bingx_base_url", "https://open-api.bingx.com")
            vres = market_specs.validate_bingx_contract(sym, base_url=base_u)
            if not vres.get("ok"):
                send_telegram(
                    f"❌ <b>{html.escape(sym)}</b> is not an active BingX perp contract: <code>{html.escape(str(vres.get('msg', 'unlisted')))}</code>",
                    state=state,
                )
                return
        df15 = bingx_api.fetch_klines(sym, "15m", 250, config.get("api", {}))
        png = charting.render_chart_png(df15, sym, config, tracker.get_open_trades(sym))
        send_photo(png, caption=f"📈 <b>{html.escape(sym)} 15m Live Chart</b>", state=state)
    except Exception as e:
        send_telegram(f"⚠️ Chart error: <code>{html.escape(str(e))}</code>", state=state)


def _start_replay_worker(trade_id: str | None, config: dict, state: dict | None = None) -> tuple[bool, str]:
    """Renders an annotated closed-trade replay PNG asynchronously via _CHART_LOCK."""
    row, src_lbl = tracker.find_trade_by_id(trade_id)
    if not row:
        q = html.escape(str(trade_id or "latest"))
        return False, f"❌ Closed trade <code>{q}</code> not found in trades.csv or shadow_signals.csv."
    if not _CHART_LOCK.acquire(blocking=False):
        return False, "⏳ Another chart/replay render is currently running. Please wait."
    _CHART_STATE["running"] = True
    sym = str(row.get("symbol") or _primary_symbol(config)).upper()
    tf = str(row.get("exec_tf") or "15m").lower()
    if tf not in ("15m", "1h"):
        tf = "15m"

    def _worker() -> None:
        try:
            df = bingx_api.fetch_klines(sym, tf, 350, config.get("api", {}))
            if df is None or df.empty:
                raise ValueError(f"Empty {tf} klines for {sym}")
            ent_ms = tracker._parse_ts_ms(row.get("timestamp_utc", ""))
            ext_ms = tracker._parse_ts_ms(row.get("exit_time_utc", "")) or ent_ms
            bar_ms = 3_600_000 if tf == "1h" else 900_000
            win_df = df[(df["ts"] >= ent_ms - 30 * bar_ms) & (df["ts"] <= ext_ms + 20 * bar_ms)].reset_index(drop=True)
            if len(win_df) < 15:
                win_df = df.iloc[-90:].reset_index(drop=True)
            png = charting.render_chart_png(win_df, sym, config, closed_trade=row, bars=len(win_df))
            sv = html.escape(str(row.get("setup_verdict") or row.get("autopsy_tag") or "-"))
            ev = html.escape(str(row.get("exit_verdict") or "-"))
            cap = (
                f"🎞 <b>Replay — {html.escape(sym)}</b> (<code>{html.escape(str(row.get('signal_id', '')))}</code> | {src_lbl})\n"
                f"{html.escape(str(row.get('side', '')))} <code>{html.escape(str(row.get('trigger', '')))}</code> | "
                f"<b>{html.escape(str(row.get('r_multiple', '0')))}R</b> ({html.escape(str(row.get('status', '')))}) | "
                f"<code>{sv}</code> / <code>{ev}</code>"
            )
            send_photo(png, caption=cap, state=state)
        except Exception as e:
            send_telegram(f"⚠️ <b>Replay Failed — {html.escape(sym)}</b>\n<code>{html.escape(str(e))}</code>", state=state)
        finally:
            _CHART_STATE["running"] = False
            _CHART_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    _CHART_STATE["thread"] = t
    t.start()
    return True, f"🎞 Rendering replay for <code>{html.escape(str(row.get('signal_id', '')))}</code> ({html.escape(sym)})..."


def _run_on_demand_news(config: dict, state: dict) -> str:
    sym = _primary_symbol(config)
    ctx = state.get("last_context", {})
    tk = bingx_api.fetch_live_ticker(sym)
    candle = {
        "open": ctx.get("open", ctx.get("price", 0)),
        "high": ctx.get("high", ctx.get("price", 0)),
        "low": ctx.get("low", ctx.get("price", 0)),
        "close": tk.get("price") or ctx.get("price", 0),
        "range_atr": ctx.get("range_atr", 1.0),
        "vol_mult": ctx.get("vol_mult", 1.0),
    }
    res = ai_analyst.analyze_market_with_gemini(sym, candle, tk.get("funding_rate"), config, is_shock=False)
    hl_txt = "\n".join(f"• {html.escape(str(h))}" for h in res.get("headlines", [])[:4]) or "• None fetched"
    summary = html.escape(str(res.get("summary", "")))
    return (
        f"🧠 <b>AI Market & News Brief ({sym})</b>\n"
        f"• Regime: <b>{res.get('classification')}</b> | Bias: <code>{res.get('trigger')}</code> ({res.get('confidence', 0)}%)\n"
        f"• Summary: {summary}\n\n"
        f"<b>Latest Headlines:</b>\n{hl_txt}"
    )


def _parse_autopsy_args(args: list[str]) -> tuple[str, str, str | None]:
    scope, mode_filter, sym_filter = "all", "all", None
    for a in args[:3]:
        al = a.lower()
        if al in MODE_FILTERS:
            mode_filter = al
        elif al in ("all", "manual", "ifvg", "sqz", "pb", "bo", "st", "mc", "rb", "sw", "rv", "sq", "av"):
            scope = a
        elif "-" in a or len(a) >= 2:
            sym_filter = normalize_symbol(a)
        else:
            scope = a
    return scope, mode_filter, sym_filter


def process_commands(config: dict, state: dict) -> tuple[bool, bool]:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False, False

    state_changed = prune_expired_ai_signals(state)
    config_changed = False

    last_id = state.get("last_update_id", 0)
    try:
        r = requests.get(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates", params={"offset": last_id + 1, "timeout": 5}, timeout=10)
        r.raise_for_status()
        updates = r.json().get("result", [])
    except Exception as e:
        print(f"[GETUPDATES ERR] {type(e).__name__}")
        return False, state_changed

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
            _track_msg_id(state, msg_id)

            if data == "view:status" or data.startswith("view:status:"):
                sym_s = data.split(":", 2)[2] if data.count(":") >= 2 else None
                txt, mk = _status_view(config, state, symbol=sym_s)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Refreshed live price")
            elif data == "view:balance":
                txt, mk = _balance_view(config)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Refreshed BingX balance")
            elif data == "view:perf" or data.startswith("view:perf:"):
                segs = data.split(":")
                mf = segs[2] if len(segs) >= 3 else "all"
                sf = segs[3] if len(segs) >= 4 else None
                txt, mk = _perf_view(config, mf, symbol_filter=sf)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id)
            elif data == "view:strategies" or data.startswith("view:strategies:"):
                segs = data.split(":")
                mf = segs[2] if len(segs) >= 3 else "all"
                sf = segs[3] if len(segs) >= 4 else None
                txt, mk = _strategies_view(config, mf, symbol_filter=sf)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id)
            elif data == "view:autopsy" or data.startswith("view:autopsy:"):
                segs = data.split(":")
                sc = segs[2] if len(segs) >= 3 else "all"
                mf = segs[3] if len(segs) >= 4 else "all"
                sf = segs[4] if len(segs) >= 5 else None
                txt, mk = _autopsy_view(sc, mf, symbol_filter=sf, config=config)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id)
            elif data == "view:hours" or data.startswith("view:hours:"):
                segs = data.split(":")
                mf = segs[2] if len(segs) >= 3 else "all"
                sf = segs[3] if len(segs) >= 4 else None
                sf_cb = sf or "all"
                edit_telegram(msg_id, tracker.compute_session_heatmap(mf, symbol_filter=sf), {"inline_keyboard": [_symbol_filter_row(f"view:hours:{mf}", config, sf), [{"text": "🔬 Autopsy", "callback_data": f"view:autopsy:all:{mf}:{sf_cb}"}, {"text": "🤖 Status", "callback_data": "view:status"}]]})
                answer_callback(cb_id)
            elif data.startswith("cfg:"):
                txt, mk = _config_view(config, data.split(":", 1)[1])
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id)
            elif data == "act:chart":
                answer_callback(cb_id, "Rendering chart...")
                _send_live_chart(config, state)
                state_changed = True
            elif data == "act:clear":
                answer_callback(cb_id, "Clearing chat...")
                clear_chat_messages(state)
                txt, mk = _status_view(config, state)
                send_telegram(txt, mk, state=state)
                state_changed = True
            elif data in ("act:pause", "act:resume"):
                state["paused"] = data == "act:pause"
                state_changed = True
                txt, mk = _status_view(config, state)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Paused" if state["paused"] else "Resumed")
            elif data in ("exec:on", "exec:off"):
                _snapshot_cfg(config, "exec_toggle")
                ex = config.setdefault("execution", {"enabled": False, "mode": "vst", "test_only": False})
                ex["enabled"] = (data == "exec:on")
                config_changed = True
                txt, mk = _live_control_view(config, f"✅ Execution {'ENABLED' if ex['enabled'] else 'DISABLED'}.")
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Execution updated")
            elif data == "exec:confirm_live":
                open_vst = [t for t in tracker.get_open_trades() if t.get("exec_mode") == "vst"]
                if open_vst:
                    ids_txt = ", ".join(html.escape(str(t.get("signal_id", ""))) for t in open_vst[:3])
                    edit_telegram(
                        msg_id,
                        f"🛡️ <b>Cannot switch to LIVE USDT yet!</b>\n"
                        f"Found <b>{len(open_vst)}</b> open VST trade(s) in <code>trades.csv</code>:\n"
                        f"<code>{ids_txt}</code>\n"
                        f"Close/reconcile them on VST first so they don't reconcile against the LIVE endpoint.",
                        reply_markup={"inline_keyboard": [[{"text": "💼 Balance", "callback_data": "view:balance"}, {"text": "🤖 Status", "callback_data": "view:status"}]]},
                    )
                    answer_callback(cb_id, "Close open VST trades first")
                else:
                    live_probe = execution.get_balance_summary({"mode": "live"})
                    if not live_probe.get("ok"):
                        edit_telegram(
                            msg_id,
                            f"⚠️ <b>LIVE USDT Check Failed</b>\n<code>{html.escape(str(live_probe.get('msg')))}</code>\nStaying on current mode.",
                            reply_markup={"inline_keyboard": [[{"text": "🤖 Status", "callback_data": "view:status"}]]},
                        )
                        answer_callback(cb_id, "Live balance check failed")
                    else:
                        _snapshot_cfg(config, "exec_confirm_live")
                        ex = config.setdefault("execution", {"enabled": False, "mode": "vst", "test_only": False})
                        ex["mode"] = "live"
                        ex["enabled"] = True
                        config_changed = True
                        txt, mk = _live_control_view(config, "💸 <b>LIVE USDT EXECUTION ENABLED!</b>")
                        edit_telegram(msg_id, txt, mk)
                        answer_callback(cb_id, "LIVE USDT active")
            elif data == "act:panic_confirm":
                sym = _primary_symbol(config)
                exec_cfg = config.get("execution", {})
                p_res = execution.panic_close_all(sym, exec_cfg)
                tk = bingx_api.fetch_live_ticker(sym, exec_cfg=exec_cfg)
                px = tk.get("price") or state.get("last_context", {}).get("price", 0.0)
                c_ok = bool(p_res.get("cancel", {}).get("ok"))
                x_ok = bool(p_res.get("close", {}).get("ok"))
                n_closed = 0
                if x_ok:
                    n_closed, est_pnl = tracker.mark_exchange_trades_panicked(sym, float(px), config.get("risk", {}))
                    if n_closed:
                        state["equity"] = round(state.get("equity", 50.0) + est_pnl, 2)
                        state["last_exit_ts"] = (int(time.time()) // 900 - 1) * 900_000
                        state["last_was_loss"] = est_pnl < 0
                        if est_pnl < 0:
                            state["losses_today"] = state.get("losses_today", 0) + n_closed
                            state["consecutive_losses"] = state.get("consecutive_losses", 0) + n_closed
                        elif est_pnl > 0:
                            state["consecutive_losses"] = 0
                        state_changed = True
                c_lbl = "OK" if c_ok else html.escape(str(p_res.get("cancel", {}).get("msg")))
                x_lbl = "OK" if x_ok else html.escape(str(p_res.get("close", {}).get("msg")))
                warn_line = (
                    "\n⚠️ <b>CSV rows kept OPEN because exchange close failed — check BingX immediately!</b>"
                    if not x_ok
                    else f"\n• Synced {n_closed} CSV row(s) @ <code>{float(px):.3f}</code>"
                )
                edit_telegram(
                    msg_id,
                    f"🚨 <b>PANIC FLATTEN EXECUTED ({sym})</b>\n"
                    f"• Cancel All Orders: <b>{c_lbl}</b>\n"
                    f"• Close All Positions: <b>{x_lbl}</b>{warn_line}",
                    reply_markup={"inline_keyboard": [[{"text": "💼 Check Balance", "callback_data": "view:balance"}, {"text": "🤖 Status", "callback_data": "view:status"}]]},
                )
                answer_callback(cb_id, "Panic flatten sent!" if x_ok else "Close FAILED — check BingX!")
            elif data.startswith("ai_take:") or data.startswith("ai_skip:"):
                action, pid = data.split(":", 1)
                pending = state.setdefault("pending_ai_signals", {})
                item = pending.pop(pid, None)
                state_changed = True
                orig_txt = html.escape(cb.get("message", {}).get("text", ""))
                if not item:
                    answer_callback(cb_id, "Expired or already handled.")
                elif time.time() - float(item.get("ts", 0)) > 1800:
                    tracker.log_shadow_signal(item["sig"], item["symbol"], item["bar_ts"], ctx=item.get("ctx"))
                    edit_telegram(msg_id, orig_txt + "\n\n⏱ <b>Expired (>30m) — Shadow Tracked</b>", reply_markup={"inline_keyboard": []})
                    answer_callback(cb_id, "Expired (>30m old)")
                elif action == "ai_take":
                    exec_cfg = config.get("execution", {})
                    risk_cfg = config.get("risk", {})
                    macro = ai_analyst.check_macro_defense(config)
                    live_px = float(bingx_api.fetch_live_ticker(item["symbol"], exec_cfg=exec_cfg).get("price") or item["sig"]["entry"])
                    live_pos = None
                    live_pos_all = None
                    if exec_cfg.get("enabled", False):
                        lp_all = execution.get_open_positions(None, exec_cfg)
                        if lp_all.get("ok") and isinstance(lp_all.get("data"), list):
                            live_pos_all = lp_all.get("data")
                            live_pos = [p for p in live_pos_all if str(p.get("symbol", "")).upper() == item["symbol"].upper()]
                    can_open, stack_reason = tracker.can_stack_trade(
                        item["sig"], tracker.get_open_trades(item["symbol"]), live_px, risk_cfg,
                        exec_enabled=bool(exec_cfg.get("enabled", False)),
                        live_positions=live_pos,
                    )
                    port_ok, port_reason = tracker.check_portfolio_risk_caps(
                        item["sig"], item["symbol"], config, state.get("equity", 50.0), live_positions_all=live_pos_all
                    )
                    sl_px = float(item["sig"]["sl"])
                    tp_px = float(item["sig"].get("tp2") or item["sig"].get("tp1"))
                    side_u = str(item["sig"]["side"]).upper()
                    bracket_ok = (sl_px < live_px < tp_px) if side_u == "LONG" else (tp_px < live_px < sl_px)
                    if state.get("paused", False):
                        block_msg = "Scanner is paused"
                    elif macro["active"]:
                        block_msg = f"Macro Shield active ({macro['event']})"
                    elif not can_open:
                        block_msg = stack_reason
                    elif not port_ok:
                        block_msg = port_reason
                    elif not bracket_ok:
                        block_msg = f"Stale bracket vs live {live_px:.3f} (SL {sl_px:.3f} / TP {tp_px:.3f})"
                    else:
                        block_msg = ""

                    if block_msg:
                        tracker.log_shadow_signal(item["sig"], item["symbol"], item["bar_ts"], ctx=item.get("ctx"))
                        edit_telegram(msg_id, orig_txt + f"\n\n🛡️ <b>Blocked (Shadow):</b> <code>{html.escape(block_msg)}</code>", reply_markup={"inline_keyboard": []})
                        answer_callback(cb_id, "Blocked by safety guard")
                    else:
                        ex_out = tracker.open_trade_with_execution(item["sig"], item["symbol"], item["bar_ts"], config, ctx=item.get("ctx"))
                        if ex_out.get("ok"):
                            taken_sig = ex_out["sig"]
                            state["alerts_today"] = state.get("alerts_today", 0) + 1
                            warn_s = f"\n⚠️ <code>{html.escape(str(ex_out['warning']))}</code>" if ex_out.get("warning") else ""
                            tag_lbl = (
                                f"✅ <b>Executed ({ex_out['mode'].upper()}) — Order {ex_out['order_id']}</b>{warn_s}"
                                if ex_out["mode"] != "paper"
                                else "✅ <b>Paper-Trade Taken</b>"
                            )
                            edit_telegram(msg_id, orig_txt + f"\n\n{tag_lbl}", reply_markup=signal_keyboard(taken_sig))
                            answer_callback(cb_id, "Trade logged & submitted!")
                        else:
                            edit_telegram(msg_id, orig_txt + f"\n\n⚠️ <b>Rejected:</b> <code>{html.escape(str(ex_out.get('msg')))}</code>", reply_markup={"inline_keyboard": []})
                            answer_callback(cb_id, "BingX rejected order")
                else:
                    tracker.log_shadow_signal(item["sig"], item["symbol"], item["bar_ts"], ctx=item.get("ctx"))
                    edit_telegram(msg_id, orig_txt + "\n\n❌ <b>Skipped (Shadow Tracked)</b>", reply_markup={"inline_keyboard": []})
                    answer_callback(cb_id, "Skipped (tracked in shadow CSV)")
            elif data == "view:pairs":
                txt, mk = _pairs_view(config, state)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Refreshed pairs")
            elif data == "view:radar":
                _, info_msg = _start_radar_worker(config, state=state)
                send_telegram(info_msg, state=state)
                answer_callback(cb_id, "Radar started")
            elif data == "view:anomalies":
                txt, mk = _anomalies_view(config)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Anomalies")
            elif data == "anom:scan_now":
                _, info_msg = _start_anomaly_sweep_worker(config, state=state, force_notify=True)
                send_telegram(info_msg, state=state)
                answer_callback(cb_id, "Anomaly sweep started")
            elif data.startswith("anom:chart:"):
                sym_c = normalize_symbol(data.split(":", 2)[2])
                _send_live_chart(config, state=state, symbol=sym_c)
                answer_callback(cb_id, f"Chart {sym_c}")
            elif data.startswith("anom:test_ifvg:"):
                sym_t = normalize_symbol(data.split(":", 2)[2])
                _, info_msg = _start_pair_test_worker(
                    sym_t, config, days=180, risk_pct=3.0, rr_fixed=1.6, mem_bars=0, strategy="early_ifvg", state=state
                )
                send_telegram(info_msg, state=state)
                answer_callback(cb_id, f"IFVG test {sym_t}")
            elif data.startswith("anom:add_shadow:"):
                sym_s = normalize_symbol(data.split(":", 2)[2])
                ok_s, chg_s, msg_s, mk_s = _register_pair_shadow(sym_s, config, strategy="early_ifvg")
                if chg_s:
                    config.setdefault("pairs", {}).setdefault(sym_s, {})["params"] = {
                        "entry_mode": "maker_retest",
                        "retest_ttl_bars": 2,
                        "time_stop_bars": 6,
                        "rr_fixed": 1.6,
                        "max_fee_to_r_pct": 0.10,
                        "risk_pct": 3.0,
                    }
                    config_changed = True
                send_telegram(msg_s, reply_markup=mk_s, state=state)
                answer_callback(cb_id, f"Shadow {sym_s}" if ok_s else "Rejected")
            elif data == "tac:run":
                _, info_msg = _start_tactical_worker(config, state=state)
                send_telegram(info_msg, state=state)
                answer_callback(cb_id, "Tactical strategist started")
            elif data.startswith("tac:deploy:"):
                pid_t = data.split(":", 2)[2]
                ok_d, chg_d, msg_d = _deploy_tactical_proposal(pid_t, config, state=state)
                if chg_d:
                    config_changed = True
                send_telegram(msg_d, state=state)
                answer_callback(cb_id, "Deployed SHADOW" if ok_d else "Blocked")
            elif data.startswith("tac:dismiss:"):
                pid_x = data.split(":", 2)[2]
                tactical_strategist.mark_proposal_status(pid_x, "dismissed")
                edit_telegram(msg_id, orig_txt + "\n\n🗑️ <b>Proposal Dismissed</b>", reply_markup={"inline_keyboard": []})
                answer_callback(cb_id, "Dismissed")
            elif data == "pb:active":
                txt, mk = _playbooks_view(config, state, tab="active")
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Active playbooks")
            elif data == "pb:retired":
                txt, mk = _playbooks_view(config, state, tab="retired")
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Retired playbooks")
            elif data.startswith("pb:retire:"):
                ident_r = data.split(":", 2)[2]
                sym_r = _find_active_ephemeral_symbol(ident_r, config)
                if not sym_r:
                    answer_callback(cb_id, "Already retired")
                else:
                    p_info = config["pairs"][sym_r]
                    src_csv = tracker.SHADOW_FILE if str(p_info.get("mode", "shadow")).lower() == "shadow" else tracker.TRADES_FILE
                    pod_rows = [r for r in tracker._read_rows(src_csv) if str(r.get("symbol") or "").upper() == sym_r.upper()]
                    ret_out = ephemeral_engine.retire_ephemeral_pod(sym_r, config, reason="MANUAL_RETIRE", pod_trades=pod_rows, state=state, cfg_path=_CONFIG_FILE)
                    config_changed = True
                    txt, mk = _playbooks_view(config, state, tab="active", notice=ret_out["message"])
                    edit_telegram(msg_id, txt, mk)
                    answer_callback(cb_id, f"Retired {sym_r}")
            elif data.startswith("pb:renew:"):
                ident_n = data.split(":", 2)[2]
                ok_n, msg_n = ephemeral_engine.renew_ephemeral_pod(ident_n, days=7, config=config, cfg_path=_CONFIG_FILE)
                if ok_n:
                    config_changed = True
                txt, mk = _playbooks_view(config, state, tab="active", notice=msg_n)
                edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Renewed +7d" if ok_n else "Not found")
            elif data.startswith("onb:run:"):
                sym_o = normalize_symbol(data.split(":", 2)[2])
                _, info_msg = _start_onboard_worker(sym_o, config, days=180, market="perp", state=state)
                send_telegram(info_msg, state=state)
                answer_callback(cb_id, f"Onboard {sym_o}")
            elif data.startswith("onb:scan:"):
                sym_sc = normalize_symbol(data.split(":", 2)[2])
                _, info_msg = _start_scan_worker(sym_sc, config, state=state)
                send_telegram(info_msg, state=state)
                answer_callback(cb_id, f"Scan {sym_sc}")
            elif data.startswith("onb:deploy:"):
                segs = data.split(":")
                sym_d = normalize_symbol(segs[2]) if len(segs) >= 3 else ""
                mkt_d = segs[3].lower() if len(segs) >= 4 else "perp"
                bp = (_ONBOARD_STATE.get("blueprints") or {}).get(f"{sym_d}:{mkt_d}")
                if not bp:
                    send_telegram(f"⚠️ No cached /onboard blueprint found for <b>{html.escape(sym_d)}</b> ({mkt_d}). Re-run <code>/onboard {html.escape(sym_d)}</code>.", state=state)
                    answer_callback(cb_id, "Blueprint expired")
                else:
                    _snapshot_cfg(config, f"onb_deploy_{sym_d}")
                    pairs_map = tracker.get_configured_pairs(config)
                    pairs_sec = config.setdefault("pairs", {k: dict(v) for k, v in pairs_map.items()})
                    bp_copy = copy.deepcopy(bp)
                    bp_copy["mode"] = "shadow"  # Always deploy safely into SHADOW first
                    pairs_sec[sym_d] = bp_copy
                    state_io.atomic_write_json(_CONFIG_FILE, config)
                    config_changed = True
                    send_telegram(
                        f"👁 <b>Deployed {html.escape(sym_d)} to SHADOW</b>\n"
                        f"• Strategy: <code>{html.escape(str(bp_copy.get('strategy')))}</code> | TF: <code>{html.escape(str(bp_copy.get('exec_tf')))}</code> | Market: <code>{html.escape(str(bp_copy.get('market')))}</code>\n"
                        f"<i>Previous config saved — use /undo to revert anytime.</i>",
                        state=state,
                    )
                    answer_callback(cb_id, f"Deployed {sym_d} SHADOW")
            elif data.startswith("anom:mute:"):
                sym_m = normalize_symbol(data.split(":", 2)[2])
                anomaly_radar.mute_symbol(sym_m, hours=24.0)
                send_telegram(f"🔇 Muted <b>{html.escape(sym_m)}</b> in Anomaly Radar for <b>24h</b>.", state=state)
                answer_callback(cb_id, f"Muted {sym_m} 24h")
            elif data.startswith("radar:research:"):
                sym_r = data.split(":", 2)[2]
                _, info_msg = _start_pair_research_worker(sym_r, config, state=state)
                send_telegram(info_msg, state=state)
                answer_callback(cb_id, f"Research {sym_r}")
            elif data.startswith("radar:add_shadow:"):
                sym_a = data.split(":", 2)[2]
                _, chg_a, msg_a, mk_a = _register_pair_shadow(sym_a, config)
                if chg_a:
                    config_changed = True
                send_telegram(msg_a, reply_markup=mk_a, state=state)
                answer_callback(cb_id, f"Shadow {sym_a}")
            elif data.startswith("pair:test:"):
                sym_t = data.split(":", 2)[2]
                _, info_msg = _start_pair_test_worker(sym_t, config, state=state)
                send_telegram(info_msg, state=state)
                answer_callback(cb_id, f"Test {sym_t}")
            elif data.startswith("pair:set_mode:") or data.startswith("pair:req_mode:") or data.startswith("pair:confirm_mode:"):
                segs = data.split(":", 3)
                act_kind, sym_p, mode_p = segs[1], segs[2].upper(), segs[3].lower()
                is_confirmed = act_kind == "confirm_mode"
                ok_m, chg_m, msg_m, mk_m = _apply_pair_mode_change(sym_p, mode_p, config, confirmed=is_confirmed)
                if chg_m:
                    config_changed = True
                if mk_m is not None:
                    edit_telegram(msg_id, msg_m, mk_m)
                else:
                    txt, mk = _pairs_view(config, state, notice=msg_m)
                    edit_telegram(msg_id, txt, mk)
                answer_callback(cb_id, "Updated" if ok_m else "Action blocked / confirm")
            elif data.startswith("tog:"):
                trig = data.split(":", 1)[1]
                if trig in ALL_TRIGGERS:
                    old_cfg = copy.deepcopy(config)
                    _snapshot_cfg(config, f"tog_{trig}")
                    enabled = config.setdefault("strategy", {}).setdefault("enabled_triggers", ["PB", "BO", "ST", "MC", "RB", "SW"])
                    if trig in enabled:
                        enabled.remove(trig)
                    else:
                        enabled.append(trig)
                    config_changed = True
                    answer_callback(cb_id, f"Toggled {trig}, running 30d backtest...")
                    diff = _run_config_diff(old_cfg, config)
                    txt, mk = _config_view(config, "triggers", diff)
                    edit_telegram(msg_id, txt, mk)
            elif data.startswith("qset:"):
                _, key, val = data.split(":", 2)
                if key in SETTINGS_SCHEMA:
                    sec, cfg_k = SETTINGS_SCHEMA[key][0], SETTINGS_SCHEMA[key][1]
                    old_cfg = copy.deepcopy(config)
                    _snapshot_cfg(config, f"qset_{key}")
                    config.setdefault(sec, {})[cfg_k] = val
                    config_changed = True
                    answer_callback(cb_id, f"{key} = {val}")
                    diff = _run_config_diff(old_cfg, config)
                    txt, mk = _config_view(config, "filters", diff)
                    edit_telegram(msg_id, txt, mk)
            continue

        msg = upd.get("message") or {}
        if str(msg.get("chat", {}).get("id", "")) != TELEGRAM_CHAT_ID:
            continue
        _track_msg_id(state, msg.get("message_id"))
        state_changed = True

        text = (msg.get("text") or "").strip()
        if not text.startswith("/"):
            continue

        parts = text.split()
        cmd = parts[0].lower().split("@")[0]

        if cmd == "/status":
            s_arg = parts[1] if len(parts) >= 2 else None
            txt, mk = _status_view(config, state, symbol=s_arg)
            send_telegram(txt, mk, state=state)
        elif cmd == "/undo":
            ok_u, restored_u, diffs_u, name_u = state_io.restore_latest_config_snapshot(_CONFIG_FILE, current_cfg=config)
            if ok_u and restored_u is not None:
                config.clear()
                config.update(restored_u)
                config_changed = True
                diff_txt = "\n".join(f"• <code>{html.escape(d)}</code>" for d in diffs_u[:12]) or "• <i>(No key differences)</i>"
                send_telegram(
                    f"↩️ <b>Config Restored</b> from <code>{html.escape(name_u)}</code>\n{diff_txt}",
                    state=state,
                )
            else:
                send_telegram(f"⚠️ <b>/undo failed:</b> <code>{html.escape(name_u)}</code>", state=state)
        elif cmd == "/replay":
            tid = parts[1] if len(parts) >= 2 else "latest"
            _, info_msg = _start_replay_worker(tid, config, state=state)
            send_telegram(info_msg, state=state)
        elif cmd == "/radar":
            _, info_msg = _start_radar_worker(config, state=state)
            send_telegram(info_msg, state=state)
        elif cmd == "/onboard":
            raw_sym = parts[1] if len(parts) >= 2 else ""
            o_days = 180
            o_mkt = "perp"
            for tok in parts[2:]:
                tl = tok.lower().strip()
                if tl == "spot":
                    o_mkt = "spot"
                elif tl.startswith("days="):
                    try:
                        o_days = max(60, min(730, int(tl.split("=", 1)[1])))
                    except ValueError:
                        pass
                elif tl.isdigit():
                    o_days = max(60, min(730, int(tl)))
            _, info_msg = _start_onboard_worker(raw_sym, config, days=o_days, market=o_mkt, state=state)
            send_telegram(info_msg, state=state)
        elif cmd == "/tactical":
            _, info_msg = _start_tactical_worker(config, state=state)
            send_telegram(info_msg, state=state)
        elif cmd == "/ask":
            q_txt = text[len(parts[0]):].strip()
            _, info_msg = _start_ask_worker(q_txt, config, state)
            send_telegram(info_msg, state=state)
        elif cmd == "/audit":
            sym_arg = parts[1] if len(parts) >= 2 else None
            _, info_msg = start_drift_audit_worker(config, symbol=sym_arg, state=state)
            send_telegram(info_msg, state=state)
        elif cmd == "/hive":
            fresh_hv = _reload_fresh_state(state)
            send_telegram(hive_mind.format_hive_html(fresh_hv, config), state=state)
        elif cmd == "/dna":
            sub_d = parts[1].lower() if len(parts) >= 2 else ""
            if sub_d == "refresh":
                pairs_d = tracker.get_configured_pairs(config)
                lines_d = ["🧬 <b>DNA Analog Index Refresh</b>"]
                for s_k, p_info in pairs_d.items():
                    tf_k = str(p_info.get("exec_tf") or "15m").lower()
                    idx_d = analog_search.build_analog_index(s_k, tf_k)
                    if idx_d is None:
                        lines_d.append(f"• <b>{html.escape(s_k)}</b> ({tf_k}): <i>no cached klines</i>")
                    else:
                        lines_d.append(f"• <b>{html.escape(s_k)}</b> ({tf_k}): <b>{int(idx_d['Z'].shape[0])}</b> indexed bars")
                send_telegram("\n".join(lines_d), state=state)
            elif len(parts) >= 2:
                sym_d = normalize_symbol(parts[1])
                side_arg = parts[2].upper() if len(parts) >= 3 else ""
                sides = [side_arg] if side_arg in ("LONG", "SHORT") else ["LONG", "SHORT"]
                p_info = tracker.get_configured_pairs(config).get(sym_d) or {}
                tf_d = str(p_info.get("exec_tf") or "15m").lower()
                idx_d = analog_search.load_or_build_index(sym_d, tf_d)
                try:
                    df_cur = bingx_api.fetch_klines(sym_d, tf_d, 250, config.get("api", {}))
                    df_4h_cur = bingx_api.fetch_klines(sym_d, "4h", 120, config.get("api", {})) if tf_d != "4h" else None
                    feats_cur = analog_search.compute_bar_features(df_cur, df_4h=df_4h_cur, tf=tf_d)
                    res_d = {sd: analog_search.query_analogs(idx_d, feats_cur, sd, top_k=10, min_gap_bars=24) for sd in sides}
                    send_telegram(analog_search.format_dna_command_html(sym_d, tf_d, res_d), state=state)
                except Exception as e:
                    send_telegram(f"⚠️ <b>/dna Failed — {html.escape(sym_d)}</b>\n<code>{html.escape(str(e))}</code>", state=state)
            else:
                send_telegram("Usage: <code>/dna &lt;SYM&gt; [LONG|SHORT]</code> or <code>/dna refresh</code>", state=state)
        elif cmd == "/shield":
            sub_s = parts[1].lower() if len(parts) >= 2 else "status"
            fresh_sh_st = _reload_fresh_state(state)
            if sub_s == "clear":
                if len(parts) < 3:
                    send_telegram("Usage: <code>/shield clear &lt;SYM&gt;</code> or <code>/shield clear ALL</code>", state=state)
                    continue
                target_raw = parts[2].strip()
                if target_raw.upper() == "ALL":
                    cleared_syms = news_sentinel.clear_all_shields(fresh_sh_st)
                    state["pair_states"] = fresh_sh_st.get("pair_states", {})
                    state_changed = True
                    note = (
                        f"✅ Cleared shields on: <code>{html.escape(', '.join(cleared_syms))}</code>."
                        if cleared_syms
                        else "ℹ️ No active shields to clear."
                    )
                    send_telegram(_shield_status_view(fresh_sh_st, notice=note), state=state)
                else:
                    sym_c = normalize_symbol(target_raw)
                    had = news_sentinel.clear_pod_shield(fresh_sh_st, sym_c)
                    state["pair_states"] = fresh_sh_st.get("pair_states", {})
                    state_changed = True
                    note = f"✅ Cleared shield on <b>{html.escape(sym_c)}</b>." if had else f"ℹ️ No active shield on <b>{html.escape(sym_c)}</b>."
                    send_telegram(_shield_status_view(fresh_sh_st, notice=note), state=state)
            elif sub_s == "set" and len(parts) >= 4:
                sym_s = normalize_symbol(parts[2])
                try:
                    mins_s = int(parts[3])
                except ValueError:
                    send_telegram("❌ Usage: /shield set &lt;SYMBOL&gt; &lt;MINUTES 1..180&gt;", state=state)
                    continue
                res_sh = news_sentinel.set_pod_shield(fresh_sh_st, sym_s, mins_s, reason="Manual /shield override")
                state["pair_states"] = fresh_sh_st.get("pair_states", {})
                state_changed = True
                send_telegram(_shield_status_view(fresh_sh_st, notice=f"🛡️ Set <b>{res_sh['shield_minutes']}m</b> shield on <b>{html.escape(sym_s)}</b>."), state=state)
            else:
                send_telegram(_shield_status_view(fresh_sh_st), state=state)
        elif cmd == "/digest":
            _send_digest_with_sparkline(config, state=state, clear_p2=False)
        elif cmd == "/hygiene":
            h_stats = vm_hygiene.run_nightly_hygiene(os.path.dirname(os.path.abspath(__file__)), config)
            send_telegram(html.escape(vm_hygiene.format_hygiene_line(h_stats)), state=state)
        elif cmd == "/playbooks":
            sub_p = parts[1].lower() if len(parts) >= 2 else "active"
            if sub_p == "retired":
                txt, mk = _playbooks_view(config, state, tab="retired")
                send_telegram(txt, mk, state=state)
            elif sub_p == "retire" and len(parts) >= 3:
                sym_r = _find_active_ephemeral_symbol(parts[2], config)
                if not sym_r:
                    send_telegram(f"❌ Active ephemeral pod <code>{html.escape(parts[2])}</code> not found.", state=state)
                else:
                    p_info = config["pairs"][sym_r]
                    src_csv = tracker.SHADOW_FILE if str(p_info.get("mode", "shadow")).lower() == "shadow" else tracker.TRADES_FILE
                    pod_rows = [r for r in tracker._read_rows(src_csv) if str(r.get("symbol") or "").upper() == sym_r.upper()]
                    ret_out = ephemeral_engine.retire_ephemeral_pod(sym_r, config, reason="MANUAL_RETIRE", pod_trades=pod_rows, state=state, cfg_path=_CONFIG_FILE)
                    config_changed = True
                    send_telegram(ret_out["message"], state=state)
            elif sub_p == "renew" and len(parts) >= 3:
                add_d = 7
                if len(parts) >= 4:
                    try:
                        add_d = max(1, min(30, int(parts[3])))
                    except ValueError:
                        add_d = 7
                ok_n, msg_n = ephemeral_engine.renew_ephemeral_pod(parts[2], days=add_d, config=config, cfg_path=_CONFIG_FILE)
                if ok_n:
                    config_changed = True
                send_telegram(msg_n, state=state)
            else:
                txt, mk = _playbooks_view(config, state, tab="active")
                send_telegram(txt, mk, state=state)
        elif cmd == "/scan":
            raw_sym = parts[1] if len(parts) >= 2 else ""
            _, info_msg = _start_scan_worker(raw_sym, config, state=state)
            send_telegram(info_msg, state=state)
        elif cmd == "/anomalies":
            sub_a = parts[1].lower() if len(parts) >= 2 else ""
            if sub_a == "now":
                _, info_msg = _start_anomaly_sweep_worker(config, state=state, force_notify=True)
                send_telegram(info_msg, state=state)
            elif sub_a in ("on", "off"):
                _snapshot_cfg(config, f"anom_{sub_a}")
                config.setdefault("anomaly_radar", {})["enabled"] = (sub_a == "on")
                config_changed = True
                txt, mk = _anomalies_view(config, notice=f"✅ Anomaly Radar turned <b>{sub_a.upper()}</b>.")
                send_telegram(txt, mk, state=state)
            elif sub_a == "mute" and len(parts) >= 3:
                sym_m = normalize_symbol(parts[2])
                anomaly_radar.mute_symbol(sym_m, hours=24.0)
                txt, mk = _anomalies_view(config, notice=f"🔇 Muted <b>{html.escape(sym_m)}</b> for 24h.")
                send_telegram(txt, mk, state=state)
            elif sub_a == "unmute" and len(parts) >= 3:
                sym_u = normalize_symbol(parts[2])
                anomaly_radar.unmute_symbol(sym_u)
                txt, mk = _anomalies_view(config, notice=f"🔔 Unmuted <b>{html.escape(sym_u)}</b>.")
                send_telegram(txt, mk, state=state)
            else:
                txt, mk = _anomalies_view(config)
                send_telegram(txt, mk, state=state)
        elif cmd == "/pairs":
            txt, mk = _pairs_view(config, state)
            send_telegram(txt, mk, state=state)
        elif cmd == "/pair":
            sub = parts[1].lower() if len(parts) >= 2 else ""
            if sub == "add" and len(parts) >= 3:
                _, chg_a, msg_a, mk_a = _register_pair_shadow(parts[2], config)
                if chg_a:
                    config_changed = True
                send_telegram(msg_a, reply_markup=mk_a, state=state)
            elif sub == "remove" and len(parts) >= 3:
                _, chg_r, msg_r = _remove_pair(parts[2], config)
                if chg_r:
                    config_changed = True
                send_telegram(msg_r, state=state)
            elif sub == "research" and len(parts) >= 3:
                sym_r = normalize_symbol(parts[2])
                r_days = 180
                for tok in parts[3:]:
                    if "=" in tok and tok.lower().startswith("days="):
                        try:
                            r_days = max(30, min(730, int(tok.split("=", 1)[1])))
                        except ValueError:
                            pass
                _, info_msg = _start_pair_research_worker(sym_r, config, days=r_days, state=state)
                send_telegram(info_msg, state=state)
            elif sub == "set" and len(parts) >= 5:
                ok_s, chg_s, msg_s = _apply_pair_param_set(parts[2], parts[3], parts[4], config)
                if chg_s:
                    config_changed = True
                send_telegram(msg_s, state=state)
            elif sub == "test" and len(parts) >= 3:
                sym_t = normalize_symbol(parts[2])
                t_days, t_risk, t_rr, t_mem, t_strat, t_tf = 180, 3.0, 2.0, 0, "", ""
                for tok in parts[3:]:
                    if "=" not in tok:
                        continue
                    k_t, v_t = tok.split("=", 1)
                    k_tl = k_t.lower().strip()
                    try:
                        if k_tl == "days":
                            t_days = max(30, min(730, int(v_t)))
                        elif k_tl == "risk":
                            t_risk = max(0.25, min(25.0, float(v_t)))
                        elif k_tl == "rr":
                            t_rr = max(0.5, min(10.0, float(v_t)))
                        elif k_tl == "mem":
                            t_mem = max(0, min(6, int(v_t)))
                        elif k_tl == "strategy":
                            t_strat = v_t.strip().lower()
                        elif k_tl in ("tf", "exec_tf"):
                            t_tf = v_t.strip().lower()
                    except ValueError:
                        pass
                _, info_msg = _start_pair_test_worker(
                    sym_t, config, days=t_days, risk_pct=t_risk, rr_fixed=t_rr, mem_bars=t_mem, strategy=t_strat, exec_tf=t_tf, state=state
                )
                send_telegram(info_msg, state=state)
            elif sub == "mode" and len(parts) >= 4:
                sym_m = normalize_symbol(parts[2])
                mode_m = parts[3].lower().strip()
                confirmed_flag = mode_m == "vst"
                ok_m, chg_m, msg_m, mk_m = _apply_pair_mode_change(sym_m, mode_m, config, confirmed=confirmed_flag)
                if chg_m:
                    config_changed = True
                send_telegram(msg_m, reply_markup=mk_m, state=state)
            else:
                send_telegram(
                    "🌐 <b>Pair Commands:</b>\n"
                    "• <code>/pairs</code> — Multi-pair inline dashboard\n"
                    "• <code>/radar</code> — Two-tier universe discovery radar\n"
                    "• <code>/pair add &lt;SYMBOL&gt;</code> — Validate &amp; register in SHADOW\n"
                    "• <code>/pair remove &lt;SYMBOL&gt;</code> — Remove pair (if flat)\n"
                    "• <code>/pair set &lt;SYMBOL&gt; &lt;key&gt; &lt;val&gt;</code> — Override strategy/exec_tf/entry_mode/risk_pct/rr_fixed/time_stop_bars/retest_ttl_bars/max_fee_to_r_pct\n"
                    "• <code>/pair research &lt;SYMBOL&gt; [days=180]</code> — Fingerprint + AI grid + WF gates\n"
                    "• <code>/pair test &lt;SYMBOL&gt; [strategy=v6.1|early_ifvg|squeeze_ignition] [tf=15m|1h] [days=180] [risk=3.0] [rr=2.0] [mem=0]</code>\n"
                    "• <code>/pair mode &lt;SYMBOL&gt; &lt;off|shadow|vst|live&gt;</code>",
                    state=state,
                )
        elif cmd == "/balance":
            txt, mk = _balance_view(config)
            send_telegram(txt, mk, state=state)
        elif cmd == "/live":
            ex = config.setdefault("execution", {"enabled": False, "mode": "vst", "test_only": False})
            arg = parts[1].lower() if len(parts) >= 2 else ""
            if arg == "on":
                _snapshot_cfg(config, "live_on")
                ex["enabled"] = True
                config_changed = True
                txt, mk = _live_control_view(config, f"✅ Execution <b>ENABLED</b> ({ex.get('mode', 'vst').upper()}).")
                send_telegram(txt, mk, state=state)
            elif arg == "off":
                _snapshot_cfg(config, "live_off")
                ex["enabled"] = False
                config_changed = True
                txt, mk = _live_control_view(config, "🛑 Execution <b>DISABLED</b> (Paper-only mode).")
                send_telegram(txt, mk, state=state)
            elif arg == "vst":
                _snapshot_cfg(config, "live_vst")
                ex["mode"] = "vst"
                config_changed = True
                txt, mk = _live_control_view(config, "🧪 Switched target account to <b>VST DEMO</b>.")
                send_telegram(txt, mk, state=state)
            elif arg == "live":
                send_telegram(
                    "⚠️ <b>Confirm Real USDT Live Trading</b>\n"
                    "This switches execution to <code>open-api.bingx.com</code> using real USDT funds.\n"
                    "Tap below to confirm:",
                    reply_markup={
                        "inline_keyboard": [[
                            {"text": "💸 CONFIRM LIVE USDT", "callback_data": "exec:confirm_live"},
                            {"text": "🧪 Stay on VST", "callback_data": "view:status"},
                        ]]
                    },
                    state=state,
                )
            else:
                txt, mk = _live_control_view(config)
                send_telegram(txt, mk, state=state)
        elif cmd == "/panic":
            sym = _primary_symbol(config)
            mode_lbl = config.get("execution", {}).get("mode", "vst").upper()
            send_telegram(
                f"🚨 <b>EMERGENCY FLATTEN ({sym} — {mode_lbl})</b>\n"
                f"This will cancel all open orders and market-close all open positions on BingX.\n"
                f"Tap below to confirm:",
                reply_markup={
                    "inline_keyboard": [[
                        {"text": f"🚨 CONFIRM PANIC CLOSE ({sym})", "callback_data": "act:panic_confirm"},
                        {"text": "Cancel", "callback_data": "view:status"},
                    ]]
                },
                state=state,
            )
        elif cmd == "/config":
            txt, mk = _config_view(config, "triggers")
            send_telegram(txt, mk, state=state)
        elif cmd == "/chart":
            chart_sym = parts[1] if len(parts) >= 2 else None
            _send_live_chart(config, state, symbol=chart_sym)
        elif cmd == "/perf":
            mf, sf = "all", None
            for a in parts[1:3]:
                if a.lower() in MODE_FILTERS:
                    mf = a.lower()
                else:
                    sf = normalize_symbol(a)
            txt, mk = _perf_view(config, mf, symbol_filter=sf)
            send_telegram(txt, mk, state=state)
        elif cmd == "/strategies":
            mf, sf = "all", None
            for a in parts[1:3]:
                if a.lower() in MODE_FILTERS:
                    mf = a.lower()
                else:
                    sf = normalize_symbol(a)
            txt, mk = _strategies_view(config, mf, symbol_filter=sf)
            send_telegram(txt, mk, state=state)
        elif cmd == "/autopsy":
            sc, mf, sf = _parse_autopsy_args(parts[1:])
            txt, mk = _autopsy_view(sc, mf, symbol_filter=sf, config=config)
            send_telegram(txt, mk, state=state)
        elif cmd == "/hours":
            mf, sf = "all", None
            for a in parts[1:3]:
                if a.lower() in MODE_FILTERS:
                    mf = a.lower()
                else:
                    sf = normalize_symbol(a)
            send_telegram(tracker.compute_session_heatmap(mf, symbol_filter=sf), state=state)
        elif cmd == "/last":
            last_sym = parts[1] if len(parts) >= 2 else None
            send_telegram(_last_diagnostics_view(state, symbol=last_sym, config=config), state=state)
        elif cmd == "/news":
            send_telegram(_run_on_demand_news(config, state), state=state)
        elif cmd == "/blocked":
            blk_sym = parts[1] if len(parts) >= 2 else None
            send_telegram(_blocked_view(config, symbol=blk_sym), state=state)
        elif cmd == "/close_paper":
            sym = normalize_symbol(parts[1]) if len(parts) >= 2 else _primary_symbol(config)
            tk = bingx_api.fetch_live_ticker(sym, exec_cfg=config.get("execution", {}))
            ps = _pair_state_for(state, sym)
            px = tk.get("price") or ps.get("last_context", {}).get("price", 0.0) or state.get("last_context", {}).get("price", 0.0)
            n, pnl = tracker.force_close_all_open(sym, float(px), config.get("risk", {}))
            if n:
                state["equity"] = round(state.get("equity", 50.0) + pnl, 2)
                open_ids = {t["signal_id"] for t in tracker.get_open_trades()}
                state["proximity_alerted"] = [
                    k for k in state.get("proximity_alerted", []) if k.rsplit(":", 1)[0] in open_ids
                ]
            send_telegram(f"🧹 Closed <b>{n}</b> open paper trade(s) for {sym} @ <code>{px:.3f}</code> (Net: <b>${pnl:+.2f}</b> | Eq: <b>${state['equity']:.2f}</b>).", state=state)
        elif cmd == "/clear":
            clear_chat_messages(state)
            txt, mk = _status_view(config, state)
            send_telegram(txt, mk, state=state)
        elif cmd == "/macro":
            events = config.setdefault("shock_and_ai", {}).setdefault("macro_events_utc", [])
            if len(parts) >= 4 and parts[1].lower() == "add":
                _snapshot_cfg(config, "macro_add")
                ev = f"{parts[2]} {parts[3]}"
                events.append(ev)
                config_changed = True
                send_telegram(f"🛡️ Added manual Macro Shield: <code>{ev} UTC</code>", state=state)
            elif len(parts) >= 2 and parts[1].lower() == "clear":
                _snapshot_cfg(config, "macro_clear")
                events.clear()
                config_changed = True
                send_telegram("🛡️ Cleared manual Macro Shield events.", state=state)
            elif len(parts) >= 2 and parts[1].lower() == "refresh":
                auto_ev = ai_analyst.fetch_auto_macro_events(force=True)
                send_telegram(f"🔄 Synced <b>{len(auto_ev)}</b> High-Impact USD macro events for this week.", state=state)
            else:
                macro = ai_analyst.check_macro_defense(config)
                up_lines = [f"• <code>{html.escape(str(e['label']))}</code>" for e in macro.get("upcoming", [])] or ["• None upcoming this week"]
                send_telegram(
                    "🛡️ <b>Upcoming Macro Defense Events (Auto + Manual):</b>\n"
                    + "\n".join(up_lines)
                    + "\n<i>Commands: /macro add YYYY-MM-DD HH:MM | /macro refresh | /macro clear</i>",
                    state=state,
                )
        elif cmd == "/help":
            lines = (
                ["📖 <b>Configurable /set Keys:</b>"]
                + [f"• <code>{k}</code> — {d}" for k, (_, _, _, _, d, _) in SETTINGS_SCHEMA.items()]
                + [
                    "",
                    "🌐 <b>Pair Commands:</b>",
                    "• <code>/pair add &lt;sym&gt;</code> (shorthand e.g. <code>hype</code> OK)",
                    "• <code>/pair set &lt;sym&gt; &lt;strategy|entry_mode|risk_pct|rr_fixed|time_stop_bars|retest_ttl_bars|max_fee_to_r_pct&gt; &lt;val&gt;</code>",
                    "• <code>/pair test &lt;sym&gt; [strategy=...] [days=150] [risk=3.0] [rr=2.0] [mem=0]</code>",
                    "• <code>/pair research &lt;sym&gt; [days=180]</code> | <code>/pair mode &lt;sym&gt; &lt;off|shadow|vst|live&gt;</code>",
                    "",
                    "🚨 <b>Radar &amp; QoL Commands:</b>",
                    "• <code>/scan &lt;sym&gt;</code> — Stage-2 tape + RSS + AI trade dossier",
                    "• <code>/anomalies [now|on|off|mute &lt;sym&gt;|unmute &lt;sym&gt;]</code>",
                    "• <code>/chart [sym]</code> — Live 15m chart for any BingX perp",
                    "• <code>/replay [trade_id|latest]</code> — Annotated entry/SL/TP/exit replay PNG",
                    "• <code>/onboard &lt;sym&gt; [days=180] [spot]</code> — Read-only microstructure lab &amp; SHADOW blueprint",
                    "• <code>/tactical [now]</code> — AI Market Weather + Track-3 playbook strategist + 60d stress gate",
                    "• <code>/playbooks [active|retired|retire &lt;ID&gt;|renew &lt;ID&gt; [days]]</code> — Manage ephemeral pods",
                    "• <code>/ask &lt;question&gt;</code> — Read-only AI Ops Copilot",
                    "• <code>/audit [sym]</code> — Read-only Drift &amp; Autopsy Auditor",
                    "• <code>/dna &lt;sym&gt; [LONG|SHORT] | /dna refresh</code> — Historical analog DNA match",
                    "• <code>/hive</code> — Cross-pod Hive Mind regime matrix &amp; whale alerts",
                    "• <code>/shield [status|clear &lt;sym&gt;|set &lt;sym&gt; &lt;min&gt;]</code> — Manage News Sentinel Shields",
                    "• <code>/digest</code> — P2 Daily Digest &amp; multi-pod equity sparkline",
                    "• <code>/hygiene</code> — Run 1GB VM cache/buffer hygiene &amp; disk stats",
                    "• <code>/undo</code> — Restore previous config.json snapshot (last 5 kept)",
                    "• <code>/status [sym]</code> — Portfolio overview or single-pair deep dive",
                ]
            )
            send_telegram("\n".join(lines), state=state)
        elif cmd in ("/pause", "/resume"):
            state["paused"] = cmd == "/pause"
            txt, mk = _status_view(config, state)
            send_telegram(txt, mk, state=state)
        elif cmd == "/set" and len(parts) >= 3:
            key, raw_val = parts[1].lower(), " ".join(parts[2:])
            if key not in SETTINGS_SCHEMA:
                send_telegram(f"❌ Unknown key <code>{key}</code>. Send /help to see all keys.", state=state)
                continue
            sec, cfg_k, cast, valid_fn, desc, run_bt = SETTINGS_SCHEMA[key]
            try:
                val = cast(raw_val)
            except ValueError:
                send_telegram(f"❌ Invalid value for <code>{key}</code> ({desc}).", state=state)
                continue
            if not valid_fn(val):
                send_telegram(f"🛡️ Out of range for <code>{key}</code> ({desc}).", state=state)
                continue
            if key == "ai_gov_mode" and val == "live":
                min_tr = int(config.get("ai_governor", {}).get("min_shadow_trades", 30))
                init_cap = float(config.get("risk", {}).get("initial_capital", 50.0))
                gov = tracker.get_ai_governor_readiness(min_shadow_trades=min_tr, initial_capital=init_cap)
                if not gov["ready"]:
                    send_telegram(
                        f"🛡️ <b>Blocked: cannot switch AI Governor to LIVE veto yet!</b>\n"
                        f"• Closed shadow trades: <b>{gov['n']}/{min_tr}</b> | Raw PF: <b>{gov['raw_pf']:.2f}</b> vs AI PF: <b>{gov['ai_pf']:.2f}</b>\n"
                        f"• Status: <code>{gov['badge']}</code>",
                        state=state,
                    )
                    continue
            old_cfg = copy.deepcopy(config)
            _snapshot_cfg(config, f"set_{key}")
            config.setdefault(sec, {})[cfg_k] = val
            config_changed = True
            diff = _run_config_diff(old_cfg, config) if run_bt else ""
            send_telegram(f"✅ Updated <code>{key}</code> → <b>{val}</b>{diff}", state=state)

    return config_changed, state_changed
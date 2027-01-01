import json
import math
import os
import sys
import time
import traceback
import uuid
import html
import io
from datetime import datetime, timezone

import ai_analyst
ai_analyst.load_dotenv()  # Ensure .env is populated before telegram_bot reads env vars

import alert_router
import analog_search
import bingx_api
import charting
import drift_auditor
import ephemeral_engine
import execution
import fetch_mimir_derivatives
import ghost_tracker
import hive_mind
import indicators
import intel_feed
import market_specs
import mimir_router
import mimir_sync
import mimir_telemetry
import ml_scorer
import news_sentinel
import prosecutor
import regime
import state_io
import strategies
import strategy_registry
import telegram_bot
import tracker
import vlm_jury
import vm_hygiene
import whale_whisperer
import ws_bus

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
CONFIG_EXAMPLE_FILE = os.path.join(BASE_DIR, "config.example.json")
STATE_FILE = os.path.join(BASE_DIR, "bot_state.json")
LOCK_FILE = os.path.join(BASE_DIR, ".bot.lock")
MIMIR_TELEMETRY_DB = os.path.join(BASE_DIR, "mimir_telemetry.db")
MIMIR_ARTIFACTS_ROOT = os.path.join(BASE_DIR, "artifacts")
MIMIR_REGIME_BRIEF_PATH = os.path.join(MIMIR_ARTIFACTS_ROOT, "regime_brief.json")


def _parse_iso_to_ms(raw_ts: str | None) -> int | None:
    if not raw_ts:
        return None
    try:
        dt = datetime.fromisoformat(str(raw_ts).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except Exception:
        return None


_MIMIR_LOG_WARN_STATE = {"last_ts": 0.0, "suppressed": 0}


def _log_mimir_event(event_base: dict | None, is_ghost: int, abstention_reason: str | None = None) -> None:
    if not event_base:
        return
    try:
        payload = dict(event_base)
        payload["is_ghost"] = 1 if is_ghost else 0
        if abstention_reason:
            payload["abstention_reason"] = abstention_reason
        mimir_telemetry.log_signal_event(MIMIR_TELEMETRY_DB, payload)
    except Exception as exc:
        now_s = time.time()
        if (now_s - float(_MIMIR_LOG_WARN_STATE["last_ts"])) >= 60.0:
            sup = int(_MIMIR_LOG_WARN_STATE["suppressed"])
            suffix = f" (+{sup} suppressed)" if sup > 0 else ""
            print(f"[MIMIR TELEMETRY WARN] log_signal_event failed{suffix}: {exc}")
            _MIMIR_LOG_WARN_STATE["last_ts"] = now_s
            _MIMIR_LOG_WARN_STATE["suppressed"] = 0
        else:
            _MIMIR_LOG_WARN_STATE["suppressed"] = int(_MIMIR_LOG_WARN_STATE["suppressed"]) + 1


def _resolve_mimir_row(row: dict, config: dict | None = None) -> None:
    try:
        sym = str(row.get("symbol") or "").upper().strip()
        ts_open_ms = _parse_iso_to_ms(row.get("timestamp_utc"))
        if not sym or ts_open_ms is None:
            return
        strat_id = strategies.resolve_strategy_name(config or {})
        ev_id = mimir_telemetry.make_event_id(sym, strat_id, ts_open_ms)
        ts_close_ms = _parse_iso_to_ms(row.get("exit_time_utc")) or int(time.time() * 1000)
        exit_px = float(row.get("exit_price") or 0.0)
        mfe_r = float(row["mfe_r"]) if row.get("mfe_r") not in (None, "") else None
        mae_r = float(row["mae_r"]) if row.get("mae_r") not in (None, "") else None
        realized_r = float(row.get("r_multiple") or 0.0)
        exit_reason = str(row.get("status") or "CLOSED")
        slippage_bps = 0.0
        try:
            planned_px = float(row.get("planned_exit") or 0.0)
            if planned_px > 0.0 and exit_px > 0.0:
                slippage_bps = round(abs(exit_px - planned_px) / planned_px * 10_000.0, 2)
        except (TypeError, ValueError):
            slippage_bps = 0.0
        mimir_telemetry.resolve_event(
            MIMIR_TELEMETRY_DB,
            event_id=ev_id,
            ts_close_ms=ts_close_ms,
            exit_price=exit_px,
            mfe_r=mfe_r,
            mae_r=mae_r,
            realized_r=realized_r,
            exit_reason=exit_reason,
            slippage_bps=slippage_bps,
        )
    except Exception:
        pass


def load_json(path: str, default: dict) -> dict:
    return state_io.load_json_safe(path, default)


def save_json(path: str, data: dict) -> None:
    state_io.atomic_write_json(path, data)


def _load_config() -> dict:
    cfg, added = state_io.load_and_merge_config(CONFIG_FILE, CONFIG_EXAMPLE_FILE)
    if added:
        print(f"[CONFIG] Merged missing default keys from config.example.json: {', '.join(added)}")
    return cfg


def _default_pair_state(seed_legacy: dict | None = None) -> dict:
    src = seed_legacy or {}
    return {
        "consecutive_losses": int(src.get("consecutive_losses", 0) or 0),
        "anti_tilt_active": bool(src.get("anti_tilt_active", False)),
        "last_exit_ts": int(src.get("last_exit_ts", 0) or 0),
        "last_exit_side": src.get("last_exit_side"),
        "last_was_loss": bool(src.get("last_was_loss", False)),
        "losses_today": int(src.get("losses_today", 0) or 0),
        "alerts_today": int(src.get("alerts_today", 0) or 0),
        "trigger_mem": dict(src.get("trigger_mem") or {"LONG": None, "SHORT": None}),
        "regime_state": str(src.get("regime_state", "TREND") or "TREND"),
        "regime_risk_mult": float(src.get("regime_risk_mult", 1.0) or 1.0),
        "last_shock_bar_ts": int(src.get("last_shock_bar_ts", 0) or 0),
        "shock_pause_until_ts": int(src.get("shock_pause_until_ts", 0) or 0),
        "shock_allow_sw": bool(src.get("shock_allow_sw", False)),
        "last_context": dict(src.get("last_context") or {}),
        "last_scanned_bar_ts": dict(src.get("last_scanned_bar_ts") or {}) if isinstance(src.get("last_scanned_bar_ts"), dict) else {},
        "ephemeral_breach_bars": int(src.get("ephemeral_breach_bars", 0) or 0),
        "ephemeral_pending_retire": src.get("ephemeral_pending_retire"),
        "shield_until_ts": int(src.get("shield_until_ts", 0) or 0),
        "shield_reason": str(src.get("shield_reason") or ""),
    }


def _migrate_pair_states(st: dict, primary_symbol: str = "SOL-USDT", symbols: list[str] | None = None) -> bool:
    """One-time safe initialization/migration of strictly isolated per-pair states."""
    changed = False
    p_states = st.get("pair_states")
    if not isinstance(p_states, dict):
        p_states = {}
        st["pair_states"] = p_states
        changed = True
    legacy_scan_map = st.get("last_scanned_bar_ts") if isinstance(st.get("last_scanned_bar_ts"), dict) else {}
    sym_list = list(symbols or [])
    if primary_symbol and primary_symbol not in sym_list:
        sym_list.insert(0, primary_symbol)
    for sym in set(list(p_states.keys()) + sym_list):
        sym_u = str(sym).upper().strip()
        if not sym_u:
            continue
        if sym_u not in p_states or not isinstance(p_states.get(sym_u), dict):
            seed = st if sym_u == primary_symbol.upper() and not st.get("_pair_state_migrated") else None
            p_states[sym_u] = _default_pair_state(seed)
            changed = True
        else:
            ps = p_states[sym_u]
            dflt = _default_pair_state()
            for dk, dv in dflt.items():
                if dk not in ps:
                    ps[dk] = dv
                    changed = True
            if not isinstance(ps.get("trigger_mem"), dict):
                ps["trigger_mem"] = {"LONG": None, "SHORT": None}
                changed = True
            if not isinstance(ps.get("last_scanned_bar_ts"), dict):
                ps["last_scanned_bar_ts"] = {}
                changed = True
        # Migrate legacy top-level last_scanned_bar_ts entries into pair_states[sym]["last_scanned_bar_ts"]
        ps = p_states[sym_u]
        for lk, lv in list(legacy_scan_map.items()):
            if lk == sym_u and "15m" not in ps["last_scanned_bar_ts"]:
                ps["last_scanned_bar_ts"]["15m"] = lv
                changed = True
            elif lk.startswith(f"{sym_u}:"):
                tf_k = lk.split(":", 1)[1].lower()
                if tf_k not in ps["last_scanned_bar_ts"]:
                    ps["last_scanned_bar_ts"][tf_k] = lv
                    changed = True
    if not st.get("_pair_state_migrated"):
        st["_pair_state_migrated"] = True
        changed = True
    return changed


def _build_daily_heartbeat_text(day_str: str, st: dict, initial_capital: float) -> str:
    eq = float(st.get("equity", initial_capital))
    day_start = float(st.get("day_start_equity", initial_capital))
    day_pnl = eq - day_start
    day_pct = (day_pnl / max(day_start, 1.0)) * 100.0
    lines = [
        f"🌅 <b>Daily Heartbeat ({html.escape(str(day_str))} UTC)</b>",
        f"• Portfolio Day P&L: <b>${day_pnl:+.2f}</b> ({day_pct:+.2f}%) | Equity: <b>${eq:.2f}</b>",
        f"• Status: {'⏸ PAUSED' if st.get('paused') else '✅ ACTIVE'}",
    ]
    # Group closed & opened activity by (symbol, mode) for that UTC date
    grouped: dict[tuple[str, str], dict] = {}
    for src_path, default_mode in ((tracker.TRADES_FILE, "paper"), (tracker.SHADOW_FILE, "shadow")):
        for r in tracker._read_rows(src_path):
            ts_exit = str(r.get("exit_time_utc") or "")
            ts_ent = str(r.get("timestamp_utc") or "")
            if not (ts_exit.startswith(day_str) or ts_ent.startswith(day_str)):
                continue
            sym = str(r.get("symbol") or "UNKNOWN").upper()
            mode = (str(r.get("exec_mode") or default_mode).upper() if src_path == tracker.TRADES_FILE else "SHADOW")
            g = grouped.setdefault((sym, mode), {"n": 0, "wins": 0, "losses": 0, "pnl": 0.0, "r": 0.0})
            if ts_exit.startswith(day_str) and r.get("status") not in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED"):
                pnl_v = tracker._f(r.get("pnl_usd"))
                rm_v = tracker._f(r.get("r_multiple"))
                g["n"] += 1
                g["pnl"] += pnl_v
                g["r"] += rm_v
                if pnl_v > 0:
                    g["wins"] += 1
                elif pnl_v < 0:
                    g["losses"] += 1
    if grouped:
        lines.append("\n<b>By Symbol &amp; Mode:</b>")
        for (sym, mode), g in sorted(grouped.items()):
            lines.append(
                f"• <b>{html.escape(sym)}</b> [<code>{html.escape(mode)}</code>]: "
                f"{g['n']} closed ({g['wins']}W/{g['losses']}L) | <b>${g['pnl']:+.2f}</b> ({g['r']:+.2f}R)"
            )
    else:
        lines.append(f"• Trades: <b>{st.get('alerts_today', 0)}</b> | Losses: <b>{st.get('losses_today', 0)}</b>")
    p2_items = alert_router.pop_p2_batch(clear=True)
    if p2_items:
        lines.append("\n" + alert_router.format_p2_digest_html(p2_items))
    return "\n".join(lines)


def load_state(
    initial_capital: float = 50.0,
    notify_heartbeat: bool = True,
    primary_symbol: str = "SOL-USDT",
    configured_symbols: list[str] | None = None,
) -> dict:
    now = datetime.now(timezone.utc)
    today, week = now.strftime("%Y-%m-%d"), now.strftime("%Y-W%W")
    defaults = {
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
        "last_scanned_bar_ts": {}, "pair_states": {}, "pair_regimes": {},
        "sentinel_cooldowns": {},
        "open_ghosts": [],
        "whale_telemetry": {},
        "whale_cooldowns": {},
        "hive_matrix": {},
        "_pair_state_migrated": False,
    }
    st = load_json(STATE_FILE, defaults)
    for k, dv in defaults.items():
        if k not in st:
            st[k] = dict(dv) if isinstance(dv, dict) else (list(dv) if isinstance(dv, list) else dv)
    if not isinstance(st.get("last_scanned_bar_ts"), dict):
        st["last_scanned_bar_ts"] = {}
    if not isinstance(st.get("pair_states"), dict):
        st["pair_states"] = {}
    if not isinstance(st.get("pair_regimes"), dict):
        st["pair_regimes"] = {}

    mig_changed = _migrate_pair_states(st, primary_symbol=primary_symbol, symbols=configured_symbols)
    if mig_changed:
        save_json(STATE_FILE, st)

    if st.get("day") != today:
        if notify_heartbeat and st.get("day"):
            telegram_bot.send_telegram(
                _build_daily_heartbeat_text(st["day"], st, initial_capital),
                state=st,
            )
        st["day"], st["alerts_today"], st["losses_today"] = today, 0, 0
        for ps in st.get("pair_states", {}).values():
            if isinstance(ps, dict):
                ps["losses_today"] = 0
                ps["alerts_today"] = 0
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
    risk_cfg = config.get("risk", {})
    pairs = tracker.get_configured_pairs(config)
    primary_symbol = next(iter(pairs), "SOL-USDT")
    for tr in closed:
        tr_sym = str(tr.get("symbol") or primary_symbol).upper().strip()
        ps = _get_pair_state(state, tr_sym, primary_symbol)
        pnl = float(tr["pnl_usd"])
        state["equity"] = round(state.get("equity", 50.0) + pnl, 2)
        ps["last_exit_ts"] = exit_bar_ts
        ps["last_exit_side"] = tr["side"]
        ps["last_was_loss"] = pnl < 0
        if pnl < 0:
            ps["losses_today"] = int(ps.get("losses_today", 0) or 0) + 1
            ps["consecutive_losses"] = int(ps.get("consecutive_losses", 0) or 0) + 1
            state["losses_today"] = state.get("losses_today", 0) + 1
        elif pnl > 0:
            ps["consecutive_losses"] = 0
        ps["anti_tilt_active"] = bool(
            risk_cfg.get("anti_tilt", True)
            and int(ps.get("consecutive_losses", 0) or 0) >= int(risk_cfg.get("anti_tilt_losses", 2))
        )
        _sync_primary_state(state, ps, tr_sym, primary_symbol)
        save_json(STATE_FILE, state)

        mode_tag = f" [{tr['exec_mode'].upper()}]" if tr.get("exec_mode") in ("vst", "live") else ""
        sv = tr.get("setup_verdict") or tr.get("autopsy_tag") or "PENDING_4H"
        ev = tr.get("exit_verdict") or "PENDING_4H"
        _resolve_mimir_row(tr, config)
        print(f"[CLOSED] {tr['signal_id']}{mode_tag}: {tr['status']} (${pnl:.2f} / {tr['r_multiple']}R) [{sv} / {ev}]")

        if notif_cfg.get("notify_on_close", True):
            is_em = "EMERGENCY" in str(tr.get("status", ""))
            icon = "🚨" if is_em else ("✅" if pnl > 0 else ("🛑" if pnl < 0 else "⏱"))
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

    exec_cfg = config.get("execution", {})
    for sym, trades in by_sym.items():
        live_px = bingx_api.fetch_live_ticker(sym, exec_cfg=exec_cfg).get("price")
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


def _build_ai_event_signal(
    symbol: str,
    trig: str,
    ctx: dict,
    risk_cfg: dict,
    equity: float,
    state: dict | None = None,
    config: dict | None = None,
) -> dict | None:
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

    sizing_mode = risk_cfg.get("sizing_mode", "fixed")
    if sizing_mode == "percent":
        eff_risk_usd = max(float(equity), 1.0) * (float(risk_cfg.get("risk_pct", 3.0)) / 100.0)
        eff_margin_usd = max(float(equity), 1.0) * (float(risk_cfg.get("margin_pct", 60.0)) / 100.0)
    else:
        eff_risk_usd = float(risk_cfg.get("risk_usd", 3.0))
        eff_margin_usd = min(float(risk_cfg.get("margin_usd", 30.0)), max(float(equity), 1.0))

    tilt_mult = 1.0
    if state is not None and risk_cfg.get("anti_tilt", True):
        if state.get("consecutive_losses", 0) >= risk_cfg.get("anti_tilt_losses", 2):
            tilt_mult = float(risk_cfg.get("anti_tilt_mult", 0.5))

    reg_cfg = (config or {}).get("regime", {})
    chop_mode = reg_cfg.get("chop_mode", "off")
    cur_regime = (state or {}).get("regime_state", "TREND")
    regime_risk_mult = (
        float((state or {}).get("regime_risk_mult", reg_cfg.get("chop_risk_mult", 0.75)))
        if (chop_mode in ("half_size", "profile") and cur_regime == "CHOP")
        else 1.0
    )

    qty = min(eff_risk_usd / dist, eff_margin_usd * leverage / c) * float(risk_cfg.get("rev_size_mult", 0.5)) * tilt_mult * regime_risk_mult
    risk_usd = qty * dist
    return {
        "side": side, "score": 7, "triggers": trig, "entry": c, "sl": sl, "tp1": tp, "tp2": tp,
        "sl_pct": sl_pct, "tp_pct": abs(tp - c) / c * 100, "qty": qty,
        "risk_usd": risk_usd, "reward_usd": risk_usd * rr,
        "cost_pct": 10.0, "exit_mode": "Fixed R:R", "atr": a,
        "tilt_mult": tilt_mult, "regime_risk_mult": regime_risk_mult, "sizing_mode": sizing_mode,
    }


def _can_stack_trade(
    sig: dict,
    open_trades: list[dict],
    live_px: float,
    risk_cfg: dict,
    exec_enabled: bool = False,
    live_positions: list[dict] | None = None,
) -> tuple[bool, str]:
    return tracker.can_stack_trade(
        sig, open_trades, live_px, risk_cfg,
        exec_enabled=exec_enabled, live_positions=live_positions,
    )


def _handle_watchdog_events(events: list[dict], config: dict, state: dict) -> None:
    if not events:
        return
    for ev in events:
        etype = ev.get("type", "")
        sym = ev.get("symbol", "")
        side = ev.get("side", "")
        if etype == "ADOPTED_POSITION":
            telegram_bot.send_telegram(
                f"🛟 <b>ORPHAN POSITION ADOPTED — {sym}</b>\n"
                f"Side: <b>{side}</b> Qty: <code>{ev.get('qty')}</code> @ <code>{ev.get('entry')}</code>\n"
                f"SL ID: <code>{ev.get('sl_order_id') or 'MISSING'}</code> | TP ID: <code>{ev.get('tp_order_id') or 'NONE'}</code>",
                state=state,
            )
        elif etype == "WATCHDOG_SL_REPAIRED":
            telegram_bot.send_telegram(
                f"🛠️ <b>WATCHDOG REPAIRED MISSING SL — {sym}</b>\n"
                f"Side: <b>{side}</b> Qty: <code>{ev.get('qty')}</code> | SL: <code>{ev.get('sl')}</code>\n"
                f"New SL Order: <code>{ev.get('sl_order_id')}</code>",
                state=state,
            )
        elif etype == "WATCHDOG_EMERGENCY_CLOSE":
            telegram_bot.send_telegram(
                f"🚨 <b>WATCHDOG EMERGENCY CLOSE — {sym}</b>\n"
                f"Side: <b>{side}</b> Qty: <code>{ev.get('qty')}</code> | Close OK: <b>{ev.get('close_ok')}</b>\n"
                f"Reason: <code>{html.escape(str(ev.get('reason', '')))}</code>",
                state=state,
            )
        elif etype in ("WATCHDOG_SL_MISSING_CRITICAL", "WATCHDOG_ORPHAN_NO_SL"):
            telegram_bot.send_telegram(
                f"🚨 <b>UNPROTECTED POSITION — {sym}</b>\n"
                f"Event: <code>{etype}</code> | Side: <b>{side}</b> Qty: <code>{ev.get('qty')}</code>\n"
                f"Reason: <code>{html.escape(str(ev.get('reason', 'No tracked SL available')))}</code>",
                state=state,
            )


def _get_pair_state(state: dict, symbol: str, primary_symbol: str) -> dict:
    sym_u = str(symbol).upper().strip()
    p_states = state.setdefault("pair_states", {})
    if sym_u not in p_states or not isinstance(p_states.get(sym_u), dict):
        p_states[sym_u] = _default_pair_state()
    else:
        ps_cur = p_states[sym_u]
        dflt = _default_pair_state()
        for dk, dv in dflt.items():
            if dk not in ps_cur:
                ps_cur[dk] = dv
    return p_states[sym_u]


def _sync_primary_state(state: dict, ps: dict, symbol: str, primary_symbol: str) -> None:
    if str(symbol).upper().strip() != str(primary_symbol).upper().strip():
        return
    for k in (
        "trigger_mem", "regime_state", "regime_risk_mult",
        "last_shock_bar_ts", "shock_pause_until_ts", "shock_allow_sw", "last_context",
        "consecutive_losses", "last_exit_ts", "last_exit_side", "last_was_loss",
    ):
        if k in ps:
            state[k] = ps[k]


def _attach_ai_governor_telemetry(
    symbol: str,
    sig: dict,
    ctx: dict,
    pair_exec: dict,
    config: dict,
) -> dict | None:
    """Evaluates Shadow/Live AI Risk Governor after deterministic signal formation without blocking."""
    gov_cfg = config.get("ai_governor", {})
    if not gov_cfg.get("enabled", True):
        return None
    try:
        deriv = bingx_api.fetch_symbol_derivatives_snapshot(symbol, exec_cfg=pair_exec)
    except Exception:
        deriv = {}
    intel = intel_feed.load_cached_intel()
    gov = ai_analyst.evaluate_risk_governor(
        symbol=symbol,
        side=sig["side"],
        trigger=sig["triggers"],
        signal_ctx=ctx,
        intel_snapshot=intel,
        deriv_snapshot=deriv,
        cfg=config,
    )
    ctx["ai_mult"] = gov.get("ai_mult", 1.0)
    ctx["ai_reason"] = gov.get("ai_reason", "")
    if deriv.get("spread_bps") is not None:
        ctx["spread_bps"] = deriv["spread_bps"]
    if deriv.get("funding_rate") is not None:
        ctx["funding_rate"] = deriv["funding_rate"]
    if deriv.get("mins_to_funding") is not None:
        ctx["mins_to_funding"] = deriv["mins_to_funding"]
    # Shadow mode strictly preserves 1.0x live position sizing
    return gov


def _handle_time_stop_request(
    ev: dict,
    pair_cfg: dict,
    state: dict,
    bar_ts: int,
    df_15m=None,
) -> None:
    """Closes an expired exchange position; reconciles flat positions cleanly instead of looping."""
    sym = ev["symbol"]
    side_u = str(ev["side"]).upper()
    pair_exec = pair_cfg.get("execution", {})
    c_res = execution.close_position_side(
        sym, ev["side"], ev["qty"], pair_exec,
        tracked_order_ids=ev.get("tracked_order_ids") or None,
    )
    if c_res.get("ok"):
        time.sleep(0.5)
        ts_closed = tracker.reconcile_exchange_trades(
            sym, pair_cfg, status_override={ev["signal_id"]: "TIME_STOP"}
        )
        _handle_closed_trades(ts_closed, pair_cfg, state, bar_ts, df_15m=df_15m)
        return

    err_msg = str(c_res.get("msg", "Unknown error"))
    no_pos_msg = any(tok in err_msg.lower() for tok in ("no position", "position not exist", "position is 0"))
    already_flat = False
    pos_res = execution.get_open_positions(sym, pair_exec)
    if pos_res.get("ok") and isinstance(pos_res.get("data"), list):
        active_amt = sum(
            abs(float(p.get("positionAmt") or 0))
            for p in pos_res["data"]
            if isinstance(p, dict)
            and str(p.get("symbol", "")).upper() == sym.upper()
            and str(p.get("positionSide", "")).upper() == side_u
        )
        already_flat = active_amt <= 0.0
    elif no_pos_msg:
        already_flat = True

    if already_flat or no_pos_msg:
        print(f"[TIME_STOP] {sym} {side_u} already flat on BingX ({err_msg}) — reconciling true exit.")
        ts_closed = tracker.reconcile_exchange_trades(sym, pair_cfg, confirm_missing=False)
        _handle_closed_trades(ts_closed, pair_cfg, state, bar_ts, df_15m=df_15m)
        return

    telegram_bot.send_telegram(
        f"⚠️ <b>TIME STOP CLOSE FAILED — {sym}</b>\n"
        f"Side: <b>{ev['side']}</b> | SL/TP left intact!\n"
        f"Reason: <code>{html.escape(err_msg)}</code>",
        state=state,
    )


def run_once(now_utc=None) -> None:
    now_dt = now_utc or datetime.now(timezone.utc)
    now_str = now_dt.strftime("%H:%M")
    config = _load_config()
    risk_cfg = config.get("risk", {})
    strat_cfg = config.get("strategy", {})
    shock_cfg = config.get("shock_and_ai", {})
    notif_cfg = config.get("notifications", {})
    exec_cfg = config.get("execution", {})
    api_cfg = config.get("api", {})
    pairs = tracker.get_configured_pairs(config)
    primary_symbol = next(iter(pairs), "SOL-USDT")

    state = load_state(
        risk_cfg.get("initial_capital", 50.0),
        notif_cfg.get("daily_heartbeat", True),
        primary_symbol=primary_symbol,
        configured_symbols=list(pairs.keys()),
    )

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

    # Note: pairs / primary_symbol loaded at top of run_once()
    intel_feed.maybe_refresh_intel_async(list(pairs.keys()), config)

    # Pre-fetch BTC 15m only if any active non-BTC pair enables Early Catcher rs_btc_mode='confirm'
    btc_sym = config.get("btc_symbol", "BTC-USDT")
    df_btc_15m = None
    df_btc_4h_mimir = None
    for s_k in pairs:
        if str(pairs[s_k].get("mode", "off")).lower() == "off":
            continue
        p_c = tracker.get_pair_config(config, s_k)
        s_n = strategies.resolve_strategy_name(p_c)
        if s_n != "v6.1" and s_k != btc_sym and str(strategies.get_early_cfg(p_c).get("rs_btc_mode", "off")).lower() == "confirm":
            df_btc_15m = bingx_api.fetch_klines(btc_sym, tf_cfg["entry"], limits.get("15m", 1000), api_cfg)
            time.sleep(spacing)
            break

    for symbol, pair_info in list(pairs.items()):
        pair_mode = str(pair_info.get("mode", "shadow")).lower()
        if pair_mode == "off":
            continue

        pair_cfg = tracker.get_pair_config(config, symbol)
        pair_risk = pair_cfg.get("risk", {})
        pair_strat = pair_cfg.get("strategy", {})
        pair_shock = pair_cfg.get("shock_and_ai", {})
        pair_exec = pair_cfg.get("execution", {})
        pair_tf = str(pair_cfg.get("exec_tf") or "15m").lower()
        pair_market = str(pair_info.get("market") or pair_cfg.get("market") or "perp").lower()
        if pair_tf == "4h":
            pair_tfs = {"entry": "4h", "htf_1": "1d", "htf_2": "1d"}
            pair_bar_ms = 14_400_000
            if (now_dt.hour % 4) != 0 or now_dt.minute >= 15:
                continue
        elif pair_tf == "1h":
            pair_tfs = pair_cfg.get("timeframes", {"entry": "1h", "htf_1": "4h", "htf_2": "1d"})
            pair_bar_ms = 3_600_000
            if now_dt.minute >= 15:
                continue
        else:
            pair_tfs = pair_cfg.get("timeframes", tf_cfg)
            pair_bar_ms = 900_000
        pair_state = _get_pair_state(state, symbol, primary_symbol)
        # Spot OCO execution lands in v8.0 Phase 4 — force SHADOW mode safely for spot pairs
        is_shadow_pair = (pair_mode == "shadow") or (pair_market == "spot")

        if pair_risk.get("use_live_commission_rate", True):
            live_comm = market_specs.get_live_commission_rates(pair_exec.get("mode", "live"))
            pair_risk["fee_pct_side"] = float(live_comm["taker_pct"])
            pair_risk["maker_fee_pct"] = float(live_comm["maker_pct"])

        try:
            df_15m = bingx_api.fetch_klines(symbol, pair_tfs["entry"], limits.get(pair_tfs["entry"], 1000), api_cfg)
            if df_15m is None or df_15m.empty:
                raise ValueError(f"Empty {pair_tfs['entry']} dataframe")
        except Exception as e:
            print(f"[{now_str}] {symbol} | {pair_tfs['entry']} kline fetch error (fail-safe skip): {e}")
            traceback.print_exc()
            continue
        bar_ts = int(df_15m["ts"].iloc[-1])

        # Ghost Mode: advance open counterfactuals for this symbol on every closed bar (zero extra API calls)
        ghost_tracker.update_ghosts(
            state,
            symbol,
            float(df_15m["high"].iloc[-1]),
            float(df_15m["low"].iloc[-1]),
            float(df_15m["close"].iloc[-1]),
            bar_ts,
            csv_path=tracker.SHADOW_FILE,
            bot_state_path=STATE_FILE,
        )

        # 1a. Reconcile BingX VST/live positions first so exchange SL/TP hits sync immediately
        if not is_shadow_pair:
            ex_closed = tracker.reconcile_exchange_trades(symbol, pair_cfg)
            _handle_closed_trades(ex_closed, pair_cfg, state, bar_ts, df_15m=df_15m)

        # 1b. Grade OPEN paper trades, MFE/MAE on exchange trades, shadow signals & 4h post-exit autopsy
        sh_closed: list[dict] = []
        closed, events = tracker.grade_open_trades(symbol, df_15m, pair_risk, shadow_closed_out=sh_closed)
        for sh_row in sh_closed:
            _resolve_mimir_row(sh_row, pair_cfg)
        for ev in events:
            if ev["type"] == "TIME_STOP_REQ":
                _handle_time_stop_request(ev, pair_cfg, state, bar_ts, df_15m=df_15m)
            elif notif_cfg.get("notify_on_close", True):
                if ev["type"] == "TP1":
                    telegram_bot.send_telegram(f"🎯 <b>TP1 HIT — {ev['symbol']}</b>\nMove SL to <code>{ev['sl']:.3f}</code> (breakeven)", state=state)
                elif ev["type"] == "BE":
                    telegram_bot.send_telegram(f"🛡️ <b>BREAKEVEN — {ev['symbol']}</b>\nReached {ev['be_at_r']}R → move SL to <code>{ev['sl']:.3f}</code>", state=state)

        _handle_closed_trades(closed, pair_cfg, state, bar_ts, df_15m=df_15m)

        # 2. Fetch HTF context & evaluate closed bar (fail-safe skip on any missing/empty HTF)
        try:
            time.sleep(spacing)
            df_1h = bingx_api.fetch_klines(symbol, pair_tfs["htf_1"], limits.get(pair_tfs["htf_1"], 300), api_cfg)
            if df_1h is None or df_1h.empty:
                raise ValueError(f"Empty {pair_tfs['htf_1']} dataframe")
            ctx1 = indicators.compute_htf_context(df_1h, pair_strat.get("htf_fast", 20), pair_strat.get("htf_slow", 50))

            time.sleep(spacing)
            df_4h = bingx_api.fetch_klines(symbol, pair_tfs["htf_2"], limits.get(pair_tfs["htf_2"], 300), api_cfg)
            if df_4h is None or df_4h.empty:
                raise ValueError(f"Empty {pair_tfs['htf_2']} dataframe")
            ctx2 = indicators.compute_htf_context(df_4h, pair_strat.get("htf_fast", 20), pair_strat.get("htf_slow", 50))
        except Exception as e:
            print(f"[{now_str}] {symbol} | HTF kline fetch error (fail-safe skip, bar NOT marked scanned): {e}")
            traceback.print_exc()
            continue

        reg_cfg = pair_cfg.get("regime", {})
        chop_mode = reg_cfg.get("chop_mode", "off")
        prev_regime = pair_state.get("regime_state", "TREND")
        if pair_tf == "4h":
            reg_df = df_15m
        elif pair_tf == "1h":
            reg_df = df_1h
        else:
            reg_df = df_4h
        reg_series = regime.compute_4h_regime_series(reg_df, reg_cfg)
        cur_regime = str(reg_series["state"][-1]) if len(reg_series["state"]) else "TREND"
        raw_adx4 = float(reg_series["adx"][-1]) if len(reg_series["adx"]) else 0.0
        raw_er4 = float(reg_series["er"][-1]) if len(reg_series["er"]) else 0.0
        cur_adx4 = 0.0 if math.isnan(raw_adx4) else raw_adx4
        cur_er4 = 0.0 if math.isnan(raw_er4) else raw_er4

        pair_state["regime_state"] = cur_regime
        pair_state["regime_risk_mult"] = (
            float(reg_cfg.get("chop_risk_mult", 0.75))
            if (chop_mode in ("half_size", "profile") and cur_regime == "CHOP")
            else 1.0
        )
        state.setdefault("pair_regimes", {})[symbol] = {
            "state": cur_regime,
            "adx4": round(cur_adx4, 1),
            "er4": round(cur_er4, 2),
        }

        # Phase 4A Whale Whisperer (fail-open) + Phase 4B Hive Mind Regime Matrix
        whale_res = {"oi_delta_pct": 0.0, "funding_rate": 0.0, "funding_z": 0.0, "flags": [], "should_alert_p1": False, "message": ""}
        hive_res = {"regime": "NORMAL", "risk_mult": 1.0}
        try:
            w_cfg = whale_whisperer.get_whale_cfg(pair_cfg)
            micro = whale_whisperer.fetch_bingx_microstructure(symbol, timeout_sec=w_cfg["timeout_sec"]) if w_cfg["enabled"] else None
            bar_rng = float(df_15m["high"].iloc[-1]) - float(df_15m["low"].iloc[-1])
            bar_atr = float(indicators.atr(df_15m, 14).iloc[-1]) if len(df_15m) >= 15 else 0.0
            if math.isnan(bar_atr):
                bar_atr = 0.0
            whale_res = whale_whisperer.evaluate_whale_signals(
                state, symbol, bar_rng, bar_atr, micro, pair_cfg, now_ts=now_dt.timestamp(), bot_state_path=STATE_FILE
            )
            if whale_res.get("should_alert_p1") and whale_res.get("message"):
                alert_router.route_alert(
                    "P1",
                    f"🐋 {html.escape(whale_res['message'])}",
                    category="whale_whisperer",
                    dedupe_key=f"whale:{symbol}",
                    send_fn=telegram_bot.send_telegram,
                    state=state,
                    cfg=config,
                )
            fr_vote = float((micro or {}).get("funding_rate") if (micro or {}).get("funding_rate") is not None else whale_res.get("funding_rate", 0.0))
            hive_mind.update_pod_vote(state, symbol, int(ctx1.get("dir", 0)), cur_regime, fr_vote, now_ts=now_dt.timestamp(), bot_state_path=STATE_FILE)
            hive_res = hive_mind.compute_hive_regime(state, config, now_ts=now_dt.timestamp())
        except Exception:
            pass

        if chop_mode != "off" and cur_regime != prev_regime and not is_shadow_pair:
            telegram_bot.send_telegram(
                f"🧭 <b>4H REGIME SHIFT — {symbol}</b>\n"
                f"State: <b>{prev_regime} → {cur_regime}</b> (Mode: <code>{chop_mode}</code>)\n"
                f"4h ADX: <b>{cur_adx4:.1f}</b> | 4h ER: <b>{cur_er4:.2f}</b> | Size Mult: <b>{pair_state['regime_risk_mult']:.2f}x</b>",
                state=state,
            )

        pair_strat_name = strategies.resolve_strategy_name(pair_cfg)
        is_ephemeral_pod = str(pair_info.get("lifecycle", "")).lower() == "ephemeral"
        eph_funding_rate: float | None = None
        if is_ephemeral_pod:
            # Fetch production funding rate when ephemeral pod monitors funding fuse/primitive
            f_cfg = ((pair_info.get("expiry_fuses") or {}).get("regime_invalidation") or {})
            if float(f_cfg.get("min_abs_funding", 0.0) or 0.0) > 0.0 or pair_strat_name.startswith("ephemeral:"):
                try:
                    prem = bingx_api.fetch_premium_index(symbol, exec_cfg={"mode": "live"})
                    if prem.get("ok") and prem.get("funding_rate") is not None:
                        eph_funding_rate = float(prem["funding_rate"])
                except Exception:
                    eph_funding_rate = None

            pod_trades = (
                tracker.get_trades_for_symbol(symbol, shadow=True)
                if (is_shadow_pair and hasattr(tracker, "get_trades_for_symbol"))
                else [
                    r for r in tracker._read_rows(tracker.SHADOW_FILE if is_shadow_pair else tracker.TRADES_FILE)
                    if str(r.get("symbol") or "").upper() == symbol.upper()
                ]
            )
            fuse_res = ephemeral_engine.evaluate_expiry_fuses(
                pair_info,
                pair_state,
                htf_metrics={"adx_4h": cur_adx4, "funding_rate": eph_funding_rate},
                pod_trades=pod_trades,
                now_utc=now_dt,
                base_capital=float(pair_risk.get("initial_capital", 50.0)),
            )
            if fuse_res.get("tripped") or pair_state.get("ephemeral_pending_retire"):
                retire_reason = str(pair_state.get("ephemeral_pending_retire") or fuse_res.get("reason") or "EXPIRED")
                open_ex_pod = [] if is_shadow_pair else tracker.get_open_trades(symbol, include_pending=True)
                if open_ex_pod:
                    if not pair_state.get("ephemeral_pending_retire"):
                        pair_state["ephemeral_pending_retire"] = retire_reason
                        telegram_bot.send_telegram(
                            f"⏸ <b>Ephemeral Pod Expiry Armed — {html.escape(symbol)}</b>\n"
                            f"Reason: <code>{html.escape(retire_reason)}</code>\n"
                            f"Open exchange position detected — pausing new entries; will auto-retire once flat.",
                            state=state,
                        )
                    _sync_primary_state(state, pair_state, symbol, primary_symbol)
                    save_json(STATE_FILE, state)
                    continue
                ret_out = ephemeral_engine.retire_ephemeral_pod(
                    symbol,
                    config,
                    reason=retire_reason,
                    pod_trades=pod_trades,
                    state=state,
                    cfg_path=CONFIG_FILE,
                    now_utc=now_dt,
                )
                telegram_bot.send_telegram(ret_out["message"], state=state)
                save_json(STATE_FILE, state)
                continue

        is_pure_early = pair_strat_name in ("early_ifvg", "squeeze_ignition") or pair_strat_name.startswith("ephemeral:")
        if (not is_pure_early) and chop_mode == "pause" and cur_regime == "CHOP":
            try:
                probe_state = dict(pair_state)
                probe_state["trigger_mem"] = dict(pair_state.get("trigger_mem") or {"LONG": None, "SHORT": None})
                probe_res = strategy_registry.evaluate_registered_strategy(
                    pair_strat_name, symbol, df_15m, ctx1, ctx2, btc_dir, pair_cfg, state["equity"], probe_state,
                    cur_regime=cur_regime, df_btc_15m=df_btc_15m if pair_tf == "15m" else None,
                    htf_adx=cur_adx4, funding_rate=eph_funding_rate if is_ephemeral_pod else None,
                )
                p_sig = probe_res.get("signal")
                if p_sig:
                    ghost_tracker.spawn_ghost(
                        state, symbol, pair_tf, pair_strat_name, "CHOP",
                        f"ADX4={cur_adx4:.1f}, ER4={cur_er4:.2f}",
                        p_sig["side"], float(p_sig["entry"]), float(p_sig["sl"]),
                        float(p_sig.get("tp2") or p_sig.get("tp1") or p_sig["entry"]),
                        float(p_sig.get("risk_usd") or 0.0), cur_regime, bar_ts,
                        bot_state_path=STATE_FILE,
                    )
            except Exception:
                pass
            pair_state["trigger_mem"] = {"LONG": None, "SHORT": None}
            _sync_primary_state(state, pair_state, symbol, primary_symbol)
            print(f"[{now_str}] {symbol} | 4h Regime CHOP pause active (ADX4={cur_adx4:.1f}, ER4={cur_er4:.2f}).")
            save_json(STATE_FILE, state)
            continue

        # Deduplicate repeated scans of the exact same closed bar (strictly per pair + exec_tf)
        # Only marked AFTER all required timeframes (exec_tf, htf_1, htf_2) fetched cleanly above.
        pair_scan_map = pair_state.setdefault("last_scanned_bar_ts", {})
        if pair_scan_map.get(pair_tf) == bar_ts:
            _sync_primary_state(state, pair_state, symbol, primary_symbol)
            print(f"[{now_str}] {symbol} ({pair_tf}) | Bar {bar_ts} already scanned — skipping duplicate entry check.")
            continue
        pair_scan_map[pair_tf] = bar_ts
        scan_key = symbol if pair_tf == "15m" else f"{symbol}:{pair_tf}"
        state.setdefault("last_scanned_bar_ts", {})[scan_key] = bar_ts
        save_json(STATE_FILE, state)

        res = strategy_registry.evaluate_registered_strategy(
            pair_strat_name,
            symbol,
            df_15m,
            ctx1,
            ctx2,
            btc_dir,
            pair_cfg,
            state["equity"],
            pair_state,
            cur_regime=cur_regime,
            df_btc_15m=df_btc_15m if pair_tf == "15m" else None,
            htf_adx=cur_adx4,
            funding_rate=eph_funding_rate if is_ephemeral_pod else None,
        )
        ctx = res["context"]
        ctx["exec_tf"] = pair_tf
        ctx["regime_state"] = cur_regime
        ctx["adx4"] = round(cur_adx4, 1)
        ctx["er4"] = round(cur_er4, 2)
        ctx["oi_delta"] = whale_res.get("oi_delta_pct", 0.0)
        ctx["funding_z"] = whale_res.get("funding_z", 0.0)
        ctx["funding_rate"] = whale_res.get("funding_rate", 0.0)
        ctx["hive_regime"] = hive_res.get("regime", "NORMAL")
        pair_state["last_context"] = ctx
        _sync_primary_state(state, pair_state, symbol, primary_symbol)
        save_json(STATE_FILE, state)

        pair_state["anti_tilt_active"] = bool(
            pair_risk.get("anti_tilt", True)
            and int(pair_state.get("consecutive_losses", 0) or 0) >= int(pair_risk.get("anti_tilt_losses", 2))
        )

        # Layer 2 & 3: Volatility Shock Tripwire + optional Gemini AI Analyst (legacy entry proposals gated off by default)
        ai_fired_bar = False
        ai_shock_entries = bool(pair_shock.get("ai_shock_entries", False))
        if (not is_shadow_pair) and ctx.get("shock_detected") and pair_shock.get("enabled", True) and pair_state.get("last_shock_bar_ts") != bar_ts:
            pair_state["last_shock_bar_ts"] = bar_ts
            pause_bars = int(pair_shock.get("shock_pause_bars", 2))
            pair_state["shock_pause_until_ts"] = bar_ts + pause_bars * pair_bar_ms

            tk = bingx_api.fetch_live_ticker(symbol, exec_cfg=pair_exec)
            ai_res = ai_analyst.analyze_market_with_gemini(symbol, ctx, tk.get("funding_rate"), pair_cfg, is_shock=True)
            trig = ai_res.get("trigger", "STAND_DOWN")
            pair_state["shock_allow_sw"] = (ai_res.get("classification") == "LIQUIDATION_SWEEP")
            hl_txt = "\n".join(f"• {html.escape(str(h))}" for h in ai_res.get("headlines", [])[:3]) or "• None"
            ai_summary = html.escape(str(ai_res.get("summary", "")))

            brief = (
                f"🚨 <b>VOLATILITY SHOCK — {symbol}</b>\n"
                f"Range: <b>{ctx['range_atr']}x ATR</b> | Vol: <b>{ctx['vol_mult']}x MA</b> (Trend paused {pause_bars} bars)\n"
                f"🧠 <b>AI Verdict:</b> <code>{ai_res.get('classification')}</code> → <b>{trig}</b> ({ai_res.get('confidence', 0)}%)\n"
                f"📝 {ai_summary}\n\n<b>Headlines:</b>\n{hl_txt}"
            )
            ai_sig = (
                _build_ai_event_signal(symbol, trig, ctx, pair_risk, state["equity"], state=pair_state, config=pair_cfg)
                if ai_shock_entries and trig in ("NC_LONG", "NC_SHORT", "SW_LONG", "SW_SHORT")
                else None
            )

            if ai_sig:
                ai_fired_bar = True
                if pair_shock.get("ai_auto_paper", False):
                    ai_open_trades = tracker.get_open_trades(symbol)
                    ai_live_pos = None
                    ai_live_all = None
                    if pair_exec.get("enabled", False):
                        lp_all = execution.get_open_positions(None, pair_exec)
                        if lp_all.get("ok") and isinstance(lp_all.get("data"), list):
                            ai_live_all = lp_all.get("data")
                            ai_live_pos = [p for p in ai_live_all if str(p.get("symbol", "")).upper() == symbol.upper()]
                    ai_can_open, ai_stack_reason = _can_stack_trade(
                        ai_sig, ai_open_trades, ctx["price"], pair_risk,
                        exec_enabled=bool(pair_exec.get("enabled", False)),
                        live_positions=ai_live_pos,
                    )
                    port_ok_ai, port_reason_ai = tracker.check_portfolio_risk_caps(
                        ai_sig, symbol, config, state["equity"], live_positions_all=ai_live_all
                    )
                    day_pnl_pct_ai = (state["equity"] / max(state.get("day_start_equity", 50.0), 1.0) - 1) * 100
                    wk_pnl_pct_ai = (state["equity"] / max(state.get("week_start_equity", 50.0), 1.0) - 1) * 100
                    max_wk_ai = pair_risk.get("max_weekly_loss_pct", 0.0)
                    daily_locked_ai = (
                        state["alerts_today"] >= pair_risk.get("max_trades_day", 5)
                        or int(pair_state.get("losses_today", 0) or 0) >= pair_risk.get("max_losses_day", 3)
                        or day_pnl_pct_ai <= -pair_risk.get("max_daily_loss_pct", 7.0)
                        or (max_wk_ai > 0 and wk_pnl_pct_ai <= -max_wk_ai)
                    )
                    if macro["active"] or daily_locked_ai or not ai_can_open or not port_ok_ai:
                        reason_blk = (
                            "Macro Shield active" if macro["active"]
                            else ("Daily/weekly lock active" if daily_locked_ai else (port_reason_ai if not port_ok_ai else ai_stack_reason))
                        )
                        tracker.log_shadow_signal(ai_sig, symbol, bar_ts, ctx=ctx)
                        telegram_bot.send_telegram(brief + f"\n\n🛡️ <b>Auto Entry Blocked (Shadow):</b> <code>{html.escape(str(reason_blk))}</code>", state=state)
                    else:
                        ex_out = tracker.open_trade_with_execution(ai_sig, symbol, bar_ts, pair_cfg, ctx=ctx)
                        if ex_out.get("ok"):
                            ai_sig = ex_out["sig"]
                            state["alerts_today"] += 1
                            warn_txt = f"\n⚠️ <code>{html.escape(str(ex_out['warning']))}</code>" if ex_out.get("warning") else ""
                            ex_note = (
                                f"\n\n✅ <b>Auto Executed ({ex_out['mode'].upper()})!</b> Order <code>{ex_out['order_id']}</code>{warn_txt}"
                                if ex_out["mode"] != "paper"
                                else "\n\n✅ <b>Auto Paper-Trade Logged!</b>"
                            )
                            telegram_bot.send_telegram(brief + ex_note, reply_markup=telegram_bot.signal_keyboard(ai_sig), state=state)
                        else:
                            if ex_out.get("closed_row"):
                                _handle_closed_trades([ex_out["closed_row"]], pair_cfg, state, bar_ts, df_15m=df_15m)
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
            _sync_primary_state(state, pair_state, symbol, primary_symbol)
            save_json(STATE_FILE, state)

        # 3. Regular strategy signal + News Sentinel Shield + SHADOW routing / concurrent stacking / portfolio risk guard
        sig = res["signal"]
        if not sig:
            rsn_s = str(res.get("reason") or "")
            blk_sig = res.get("blocked_signal")
            if blk_sig and "feegate" in rsn_s.lower():
                ghost_tracker.spawn_ghost(
                    state, symbol, pair_tf, pair_strat_name, "FeeGate", rsn_s,
                    blk_sig["side"], float(blk_sig["entry"]), float(blk_sig["sl"]),
                    float(blk_sig.get("tp2") or blk_sig.get("tp1") or blk_sig["entry"]),
                    float(blk_sig.get("risk_usd") or 0.0), cur_regime, bar_ts,
                    bot_state_path=STATE_FILE,
                )
            print(f"[{now_str}] {symbol} ({pair_mode}/{pair_tf}) | {rsn_s}")
            continue

        # Per-pod News Sentinel Shield: skips NEW entries only; open SL/TP brackets are untouched above.
        shielded, sh_mins, sh_reason = news_sentinel.is_pod_shielded(pair_state, now_ts=now_dt.timestamp())
        if shielded:
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            ghost_tracker.spawn_ghost(
                state, symbol, pair_tf, pair_strat_name, "SHIELD", f"{sh_mins}m left: {sh_reason}",
                sig["side"], float(sig["entry"]), float(sig["sl"]),
                float(sig.get("tp2") or sig.get("tp1") or sig["entry"]),
                float(sig.get("risk_usd") or 0.0), cur_regime, bar_ts,
                bot_state_path=STATE_FILE,
            )
            print(f"[{now_str}] {symbol} | News Sentinel SHIELD active ({sh_mins}m left: {sh_reason}) — skipping new entry.")
            continue

        # Phase 2B DNA Analog Match (strictly advisory / telemetry — NEVER blocks or resizes live trades)
        dna_res = {"count": 0, "win_rate": 0.0, "avg_net_r": 0.0, "summary_line": ""}
        try:
            dna_idx = analog_search.load_or_build_index(symbol, pair_tf)
            if dna_idx is not None:
                cur_dna_feats = analog_search.compute_bar_features(df_15m, df_4h=(df_4h if pair_tf != "4h" else None), tf=pair_tf)
                cur_dna_feats["oi_delta"] = float(whale_res.get("oi_delta_pct", 0.0) or 0.0)
                cur_dna_feats["funding_z"] = float(whale_res.get("funding_z", 0.0) or 0.0)
                dna_res = analog_search.query_analogs(dna_idx, cur_dna_feats, sig["side"], top_k=10, min_gap_bars=24)
                if dna_res.get("count", 0) > 0:
                    ctx["dna_win_rate"] = dna_res["win_rate"]
                    ctx["dna_avg_r"] = dna_res["avg_net_r"]
                    sig["dna_win_rate"] = dna_res["win_rate"]
                    sig["dna_avg_r"] = dna_res["avg_net_r"]
        except Exception:
            pass

        # Phase 3 Adversarial Devil's Advocate Prosecutor (fail-open; SHADOW = 1.0x, HALF_RISK = 0.5x on trap)
        pros_res = {"trap_score": 0, "verdict": "PASS", "red_flags": [], "case": "", "risk_mult": 1.0}
        try:
            pros_payload = {
                "symbol": symbol,
                "side": sig["side"],
                "strategy": pair_strat_name,
                "entry_px": float(sig["entry"]),
                "sl_px": float(sig["sl"]),
                "tp_px": float(sig.get("tp2") or sig.get("tp1") or sig["entry"]),
                "regime_4h": cur_regime,
                "atr_rank": ctx.get("atr_rank"),
                "funding_rate": eph_funding_rate if is_ephemeral_pod else ctx.get("funding_rate"),
                "oi_delta": ctx.get("oi_delta"),
                "spread_bps": ctx.get("spread_bps"),
                "recent_headlines": [],
                "dna_summary": dna_res.get("summary_line", ""),
            }
            pros_res = prosecutor.evaluate_setup(pros_payload, pair_cfg)
            ctx["trap_score"] = pros_res.get("trap_score", 0)
            ctx["trap_verdict"] = pros_res.get("verdict", "")
            sig["trap_score"] = pros_res.get("trap_score", 0)
            sig["trap_verdict"] = pros_res.get("verdict", "")
            sig["hive_regime"] = hive_res.get("regime", "NORMAL")
        except Exception:
            pass

        # Phase 4D / Mimir v2.1 Lightweight ML Meta-Labeler (fail-open; SHADOW = 1.0x advisory only)
        ml_feats: dict = {}
        ml_res = {"ml_prob": None, "ml_tier": "UNAVAILABLE", "risk_mult": 1.0, "mode": "SHADOW"}
        try:
            ml_feats = dict(analog_search.compute_bar_features(df_15m, df_4h=(df_4h if pair_tf != "4h" else None), tf=pair_tf))
            ml_feats["oi_delta"] = float(whale_res.get("oi_delta_pct", 0.0) or 0.0)
            ml_feats["funding_z"] = float(whale_res.get("funding_z", 0.0) or 0.0)
            side_flag = 1.0 if str(sig.get("side") or "").upper() == "LONG" else -1.0
            ml_feats["side_flag"] = side_flag
            ml_feats["regime_4h_code"] = ml_scorer.regime_to_code(cur_regime)
            ml_feats["strategy_id"] = ml_scorer.strategy_to_id(pair_strat_name)
            # Mimir v2.1 trade-aligned veteran context (BTC context fail-open as NaN if unavailable; no UTC clock)
            is_btc_sym = (symbol.upper() == btc_sym.upper())
            btc_ctx_df = df_15m if is_btc_sym else (df_btc_15m if pair_tf == "15m" else None)
            btc_ctx_4h = df_4h if (is_btc_sym and pair_tf != "4h") else df_btc_4h_mimir
            if (not is_btc_sym) and btc_ctx_df is None:
                try:
                    btc_ctx_df = bingx_api.fetch_klines(btc_sym, pair_tf, min(limits.get(pair_tf, 300), 300), api_cfg)
                    if pair_tf == "15m" and btc_ctx_df is not None:
                        df_btc_15m = btc_ctx_df
                except Exception:
                    btc_ctx_df = None
            if (not is_btc_sym) and btc_ctx_4h is None:
                try:
                    btc_ctx_4h = bingx_api.fetch_klines(btc_sym, "4h", 120, api_cfg)
                    if btc_ctx_4h is not None:
                        df_btc_4h_mimir = btc_ctx_4h
                except Exception:
                    btc_ctx_4h = None
            _, live_atr_arr = analog_search.compute_feature_matrix(df_15m, df_4h=(df_4h if pair_tf != "4h" else None), tf=pair_tf)
            live_atr_rank_arr = _.copy()[:, 1] if _.shape[0] else None
            last_atr = float(live_atr_arr[-1]) if len(live_atr_arr) else 0.0
            live_sl_dist = abs(float(sig["entry"]) - float(sig["sl"]))
            live_sl_mult = (live_sl_dist / last_atr) if (last_atr > 0.0 and live_sl_dist > 0.0) else 1.0
            vet_feats = ml_scorer.compute_veteran_context_bar_features(
                df_15m,
                df_btc=btc_ctx_df,
                df_btc_4h=btc_ctx_4h,
                tf=pair_tf,
                atr=live_atr_arr,
                sl_atr_mult=live_sl_mult,
                entry_mode=str(sig.get("entry_mode") or "maker"),
                is_btc=is_btc_sym,
            )
            ml_feats.update(ml_scorer.trade_align_veteran_features(vet_feats, side_flag))
            # Mimir Phase 2 (v2.5) fail-open live derivatives parity (same eval_ts = bar_ts + bar_ms - 1 cutoff)
            drv_ctx: dict = {"ok": False, "df_metrics": None, "oi_delta": None}
            try:
                eval_ts_ms = int(bar_ts) + int(pair_bar_ms) - 1
                drv_ctx = fetch_mimir_derivatives.get_live_derivatives_context(
                    symbol, ttl_sec=300, timeout_sec=5, eval_ts_ms=eval_ts_ms
                )
                drv_feats = ml_scorer.compute_derivatives_bar_features(
                    df_15m,
                    df_metrics=drv_ctx.get("df_metrics"),
                    side_flag=side_flag,
                    atr=live_atr_arr,
                    atr_rank=live_atr_rank_arr,
                    funding_z=ml_feats.get("funding_z", 0.0),
                    tf=pair_tf,
                )
                ml_feats.update(drv_feats)
            except Exception:
                pass
            ml_res = ml_scorer.score_setup(ml_feats, pair_cfg)
            if ml_res.get("ml_prob") is not None:
                ctx["ml_prob"] = ml_res["ml_prob"]
                ctx["ml_tier"] = ml_res["ml_tier"]
                sig["ml_prob"] = ml_res["ml_prob"]
                sig["ml_tier"] = ml_res["ml_tier"]
        except Exception:
            pass

        # Mimir Phase 1 (v2.2) advisory brief & unified telemetry payload (strictly SHADOW/fail-open)
        mimir_event_base = None
        try:
            brief_path = str((pair_cfg.get("ml_brain") or {}).get("regime_brief_path") or MIMIR_REGIME_BRIEF_PATH)
            _regime_brief = mimir_sync.load_regime_brief(brief_path)
            _tier_raw = str(ml_res.get("ml_tier") or "UNAVAILABLE").upper().strip()
            _dec_map = {"FULL_RISK": "FULL_RISK", "HALF_RISK": "HALF_RISK", "VETO": "VETO"}
            _decision = _dec_map.get(_tier_raw, "ABSTAIN")
            _abst_reason = None if _decision != "ABSTAIN" else "model_unavailable"
            _side_i = 1 if str(sig.get("side") or "").upper() == "LONG" else -1
            # Phase 3 (v3.0) fail-open metadata inside features_json["_mimir_v3"] (schema stays locked at 24 cols)
            _spec_id = f"{pair_strat_name}_{pair_tf}"
            _health_info = {"status": "ACTIVE", "health_mult": 1.0}
            _macro_info = {"phase": "NORMAL", "shock_mult": 1.0}
            try:
                _ht = mimir_router.SpecialistHealthTracker.load_from_telemetry_db(MIMIR_TELEMETRY_DB, eval_ts_ms=int(bar_ts))
                _health_info = _ht.get_health(_spec_id, _side_i, eval_ts_ms=int(bar_ts))
                _macro_info = mimir_router.evaluate_macro_shock(
                    atr_ratio=ml_feats.get("atr_14_to_100_ratio"),
                    basket_funding_dispersion=ml_feats.get("basket_funding_dispersion"),
                    bar_ts_ms=int(bar_ts),
                    bar_ms=int(pair_bar_ms),
                )
                if _macro_info.get("abstain") or _health_info.get("health_mult", 1.0) <= 0.0:
                    _decision = "ABSTAIN"
                    _abst_reason = "macro_shock" if _macro_info.get("abstain") else "specialist_quarantined"
            except Exception:
                pass
            _feats_payload = dict(ml_feats)
            _feats_payload["_mimir_v3"] = {
                "ood_score": float(ml_res.get("ood_score", 0.0) or 0.0),
                "ood_status": str(ml_res.get("ood_status") or "NO_PROFILE"),
                "expected_net_r": ml_res.get("expected_net_r"),
                "specialist_id": _spec_id,
                "health_status": str(_health_info.get("status") or "ACTIVE"),
                "health_mult": float(_health_info.get("health_mult", 1.0)),
                "macro_shock_phase": str(_macro_info.get("phase") or "NORMAL"),
            }
            mimir_event_base = {
                "symbol": symbol,
                "strategy_id": pair_strat_name,
                "ts_open_ms": int(bar_ts),
                "regime_id": str(cur_regime or "UNKNOWN"),
                "side_flag": _side_i,
                "execution_mode": str(ml_res.get("mode") or "SHADOW").upper(),
                "decision": _decision,
                "mimir_score": float(ml_res["ml_prob"]) if ml_res.get("ml_prob") is not None else 0.0,
                "model_version": str(ml_res.get("model_version") or "unknown"),
                "entry_price": float(sig["entry"]),
                "funding_z": float(whale_res["funding_z"]) if whale_res.get("funding_z") not in (None, "") else None,
                "oi_delta": (
                    float(drv_ctx["oi_delta"])
                    if (drv_ctx.get("oi_delta") is not None)
                    else (float(whale_res["oi_delta_pct"]) if whale_res.get("oi_delta_pct") not in (None, "") else None)
                ),
                "abstention_reason": _abst_reason,
                "features_json": _feats_payload,
                "brief_is_stale": bool(_regime_brief.get("is_stale", True)),
            }
        except Exception:
            mimir_event_base = None

        sig["exec_tf"] = pair_tf
        _attach_ai_governor_telemetry(symbol, sig, ctx, pair_exec, config)
        _mimir_logged = False

        if is_shadow_pair:
            if sig.get("brain") and tracker.get_open_shadow_trades(symbol, include_pending=True):
                if mimir_event_base and mimir_event_base.get("decision") in ("VETO", "ABSTAIN"):
                    _log_mimir_event(mimir_event_base, is_ghost=1)
                print(f"[{now_str}] {symbol} [SHADOW] | Active/pending shadow trade — skipping duplicate {sig['triggers']}.")
                continue
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            _log_mimir_event(mimir_event_base, is_ghost=1)
            _mimir_logged = True
            mode_tag = f"PENDING_LIMIT@{sig['entry']:.4f}" if sig.get("entry_mode") == "maker_retest" else "OPEN"
            print(f"[{now_str}] {symbol} [SHADOW] | Signal {sig['side']} {sig['triggers']} ({mode_tag}) logged to shadow_signals.csv.")
            continue

        first_trig = sig["triggers"].split()[0]
        if ai_fired_bar and first_trig == "SW":
            if not _mimir_logged:
                _log_mimir_event(mimir_event_base, is_ghost=1)
                _mimir_logged = True
            continue

        if macro["active"]:
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            _log_mimir_event(mimir_event_base, is_ghost=1)
            print(f"[{now_str}] {symbol} | Macro Shield active — logged as shadow.")
            continue

        if bar_ts < pair_state.get("shock_pause_until_ts", 0):
            if not (first_trig == "SW" and pair_state.get("shock_allow_sw", False)):
                tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
                _log_mimir_event(mimir_event_base, is_ghost=1)
                print(f"[{now_str}] {symbol} | Shock pause active — logged as shadow.")
                continue

        if not in_session(pair_strat.get("trade_session", "0000-2359")):
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            _log_mimir_event(mimir_event_base, is_ghost=1)
            print(f"[{now_str}] {symbol} | Outside UTC session — logged as shadow.")
            continue

        day_pnl_pct = (state["equity"] / max(state.get("day_start_equity", 50.0), 1.0) - 1) * 100
        wk_pnl_pct = (state["equity"] / max(state.get("week_start_equity", 50.0), 1.0) - 1) * 100
        max_wk = pair_risk.get("max_weekly_loss_pct", 0.0)
        if (
            state["alerts_today"] >= pair_risk.get("max_trades_day", 5)
            or int(pair_state.get("losses_today", 0) or 0) >= pair_risk.get("max_losses_day", 3)
            or day_pnl_pct <= -pair_risk.get("max_daily_loss_pct", 7.0)
            or (max_wk > 0 and wk_pnl_pct <= -max_wk)
        ):
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            _log_mimir_event(mimir_event_base, is_ghost=1)
            print(f"[{now_str}] {symbol} | Daily/weekly lock active — logged as shadow.")
            continue

        open_trades = tracker.get_open_trades(symbol, include_pending=True)
        live_pos = None
        live_pos_all = None
        if pair_exec.get("enabled", False):
            lp_all_res = execution.get_open_positions(None, pair_exec)
            if lp_all_res.get("ok") and isinstance(lp_all_res.get("data"), list):
                live_pos_all = lp_all_res.get("data")
                live_pos = [p for p in live_pos_all if str(p.get("symbol", "")).upper() == symbol.upper()]
        can_open, stack_reason = _can_stack_trade(
            sig, open_trades, ctx["price"], pair_risk,
            exec_enabled=bool(pair_exec.get("enabled", False)),
            live_positions=live_pos,
        )
        if not can_open:
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            _log_mimir_event(mimir_event_base, is_ghost=1)
            if "max" in str(stack_reason).lower():
                ghost_tracker.spawn_ghost(
                    state, symbol, pair_tf, pair_strat_name, "MAX_POS", str(stack_reason),
                    sig["side"], float(sig["entry"]), float(sig["sl"]),
                    float(sig.get("tp2") or sig.get("tp1") or sig["entry"]),
                    float(sig.get("risk_usd") or 0.0), cur_regime, bar_ts,
                    bot_state_path=STATE_FILE,
                )
            print(f"[{now_str}] {symbol} | {stack_reason} — logged as shadow.")
            continue

        port_ok, port_reason = tracker.check_portfolio_risk_caps(
            sig, symbol, config, state["equity"], live_positions_all=live_pos_all
        )
        if not port_ok:
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            _log_mimir_event(mimir_event_base, is_ghost=1)
            pr_s = str(port_reason or "")
            g_rsn = "BUCKET_CAP" if "BUCKET_CAP" in pr_s else ("MAX_POS" if "max open positions" in pr_s.lower() else "")
            if g_rsn:
                ghost_tracker.spawn_ghost(
                    state, symbol, pair_tf, pair_strat_name, g_rsn, pr_s,
                    sig["side"], float(sig["entry"]), float(sig["sl"]),
                    float(sig.get("tp2") or sig.get("tp1") or sig["entry"]),
                    float(sig.get("risk_usd") or 0.0), cur_regime, bar_ts,
                    bot_state_path=STATE_FILE,
                )
            print(f"[{now_str}] {symbol} | {port_reason} — logged as shadow.")
            continue

        # 4. Directional cooldown check (strictly per-pair state!)
        cd_loss_same, cd_loss_opp, cd_win = pair_risk.get("cd_loss", 5), pair_risk.get("cd_loss_opp", 2), pair_risk.get("cd_win", 2)
        cd_req = (
            (cd_loss_same if sig["side"] == pair_state.get("last_exit_side") else cd_loss_opp)
            if pair_state.get("last_was_loss")
            else cd_win
        )
        p_last_exit = int(pair_state.get("last_exit_ts", 0) or 0)
        bars_since = (bar_ts - p_last_exit) // pair_bar_ms
        if p_last_exit > 0 and bars_since < cd_req:
            tracker.log_shadow_signal(sig, symbol, bar_ts, ctx=ctx)
            _log_mimir_event(mimir_event_base, is_ghost=1)
            print(f"[{now_str}] {symbol} | Cooldown active ({bars_since}/{cd_req} bars) — logged as shadow.")
            continue

        # 5. Execute on BingX (if enabled) + log, alert & chart
        ex_out = tracker.open_trade_with_execution(sig, symbol, bar_ts, pair_cfg, ctx=ctx)
        if not ex_out.get("ok"):
            if ex_out.get("postonly_rejected"):
                if not _mimir_logged:
                    _log_mimir_event(mimir_event_base, is_ghost=1)
                    _mimir_logged = True
                print(f"[{now_str}] {symbol} | [POSTONLY_REJECTED] {ex_out.get('msg')} — logged to shadow_signals.csv.")
                continue
            if not _mimir_logged:
                _log_mimir_event(mimir_event_base, is_ghost=1)
                _mimir_logged = True
            if ex_out.get("closed_row"):
                _handle_closed_trades([ex_out["closed_row"]], pair_cfg, state, bar_ts, df_15m=df_15m)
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
        if not _mimir_logged:
            _m_dec = str((mimir_event_base or {}).get("decision") or "").upper()
            _m_mode = str((mimir_event_base or {}).get("execution_mode") or "SHADOW").upper()
            _is_g = 1 if (_m_dec in ("VETO", "ABSTAIN") or _m_mode == "SHADOW") else 0
            _log_mimir_event(mimir_event_base, is_ghost=_is_g)
            _mimir_logged = True
        state["alerts_today"] += 1
        pair_state["alerts_today"] = int(pair_state.get("alerts_today", 0) or 0) + 1

        msg = telegram_bot.format_signal_alert(
            symbol=symbol, sig=sig, leverage=pair_risk.get("leverage", 10),
            alerts_today=state["alerts_today"], max_trades_day=pair_risk.get("max_trades_day", 5),
            alert_fmt=notif_cfg.get("alert_fmt", "Text"),
        )
        if stack_reason in ("PYRAMID_OK", "OPP_REV_OK"):
            msg = f"⚡ <b>STACKED ENTRY ({stack_reason})</b>\n" + msg
        if ex_out["mode"] != "paper":
            badge = "🧪 VST DEMO" if "vst" in ex_out["mode"] else "💸 LIVE USDT"
            msg += f"\n🔗 <b>{badge} Filled</b> • Order <code>{ex_out['order_id']}</code>"
            if ex_out.get("sl_order_id"):
                msg += f" | SL <code>{ex_out['sl_order_id']}</code>"
            if ex_out.get("warning"):
                msg += f"\n⚠️ <code>{html.escape(str(ex_out['warning']))}</code>"
        if dna_res.get("count", 0) > 0 and dna_res.get("summary_line"):
            msg += f"\n{html.escape(dna_res['summary_line'])}"
        pros_line = prosecutor.format_prosecutor_line(pros_res, escape_html=True)
        if pros_line:
            msg += f"\n{pros_line}"
        ml_badge = ml_scorer.format_ml_badge(ml_res)
        if ml_badge:
            msg += f"\n{html.escape(ml_badge)}"

        print(msg)
        telegram_bot.send_telegram(msg, reply_markup=telegram_bot.signal_keyboard(sig), state=state)
        if notif_cfg.get("send_chart_on_sig", True):
            chart_buf = charting.render_chart_png(df_15m, symbol, pair_cfg, tracker.get_open_trades(symbol))
            chart_bytes = chart_buf.getvalue() if hasattr(chart_buf, "getvalue") else b""
            telegram_bot.send_photo(io.BytesIO(chart_bytes) if chart_bytes else chart_buf, state=state)
            if vlm_jury.get_vlm_cfg(pair_cfg)["enabled"] and chart_bytes:
                vlm_jury.grade_setup_async(
                    chart_bytes,
                    {
                        "ts": bar_ts,
                        "symbol": symbol,
                        "timeframe": pair_tf,
                        "strategy": pair_strat_name,
                        "side": sig["side"],
                        "entry_px": sig["entry"],
                        "sl_px": sig["sl"],
                        "tp_px": sig.get("tp2") or sig.get("tp1"),
                        "trap_score": pros_res.get("trap_score", 0),
                        "trap_verdict": pros_res.get("verdict", ""),
                    },
                    pair_cfg,
                )
        save_json(STATE_FILE, state)


if __name__ == "__main__":
    with state_io.ProcessLock(LOCK_FILE) as proc_lock:
        if not proc_lock.acquired:
            print("[LOCK] Another sol-usd bot instance is already running (.bot.lock). Exiting cleanly.")
            sys.exit(0)

        if "--once" in sys.argv:
            run_once()
        else:
            print("Started SOL-MTF v8.0 Scanner + Execution + Watchdog...")
            telegram_bot.register_commands()
            init_cfg = _load_config()
            ws_client = ws_bus.BingXWebSocketBus(init_cfg)
            ws_subs = [
                (s, str(pi.get("exec_tf") or "15m"))
                for s, pi in tracker.get_configured_pairs(init_cfg).items()
                if str(pi.get("mode", "shadow")).lower() != "off" and str(pi.get("market", "perp")).lower() == "perp"
            ]
            if ws_client.start(ws_subs):
                print(f"[WS BUS] Connected subscriptions: {len(ws_subs)}")
            next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
            next_prox = time.time() + 30
            while True:
                try:
                    config = _load_config()
                    pairs_loop = tracker.get_configured_pairs(config)
                    primary_loop = next(iter(pairs_loop), "SOL-USDT")
                    state = load_state(
                        config.get("risk", {}).get("initial_capital", 50.0),
                        config.get("notifications", {}).get("daily_heartbeat", True),
                        primary_symbol=primary_loop,
                        configured_symbols=list(pairs_loop.keys()),
                    )
                    cfg_changed, state_changed = telegram_bot.process_commands(config, state)
                    if cfg_changed:
                        save_json(CONFIG_FILE, config)
                    if state_changed:
                        save_json(STATE_FILE, state)

                    if time.time() >= next_prox:
                        # Use last CLOSED 15m bar open timestamp (consistent with run_once())
                        closed_bar_ts = (math.floor(time.time() / 900) - 1) * 900_000
                        exec_cfg = config.get("execution", {})
                        risk_cfg = config.get("risk", {})
                        if risk_cfg.get("use_live_commission_rate", True):
                            live_comm = market_specs.get_live_commission_rates(exec_cfg.get("mode", "live"))
                            risk_cfg["fee_pct_side"] = float(live_comm["taker_pct"])
                            risk_cfg["maker_fee_pct"] = float(live_comm["maker_pct"])

                        reconcile_syms = [
                            sym for sym, p_info in tracker.get_configured_pairs(config).items()
                            if str(p_info.get("mode", "shadow")).lower() in ("vst", "live")
                        ]
                        for row_ex in tracker.get_open_trades(None, include_pending=True):
                            rs = str(row_ex.get("symbol") or "").upper().strip()
                            if rs and row_ex.get("exec_mode") in ("vst", "live") and rs not in reconcile_syms:
                                reconcile_syms.append(rs)

                        for sym in reconcile_syms:
                            try:
                                pair_cfg = tracker.get_pair_config(config, sym)
                                pair_exec = pair_cfg.get("execution", {})
                                ex_closed = tracker.reconcile_exchange_trades(sym, pair_cfg)
                                _handle_closed_trades(ex_closed, pair_cfg, state, closed_bar_ts)
                                if pair_exec.get("enabled", False):
                                    wd_events = tracker.watchdog_check_exchange_protection(sym, pair_cfg)
                                    _handle_watchdog_events(wd_events, pair_cfg, state)
                            except Exception as rec_exc:
                                print(f"[RECONCILE/WATCHDOG ERROR] {sym}: {rec_exc}")
                                traceback.print_exc()

                        if not state.get("paused", False) and check_live_proximity(config, state):
                            save_json(STATE_FILE, state)
                        if not state.get("paused", False):
                            telegram_bot.maybe_start_periodic_anomaly_sweep(config, state)
                            telegram_bot.maybe_start_periodic_news_sentinel(config, state)
                            if drift_auditor.should_run_weekly_audit():
                                telegram_bot.start_drift_audit_worker(config, state=state)
                            if vm_hygiene.should_run_nightly_hygiene():
                                h_stats = vm_hygiene.run_nightly_hygiene(BASE_DIR, config)
                                alert_router.route_alert("P2", vm_hygiene.format_hygiene_line(h_stats), category="vm_hygiene", cfg=config)
                        ws_client.maybe_renew_listen_key()
                        fill_evs = ws_client.pop_fill_events()
                        if fill_evs:
                            for sym in reconcile_syms:
                                try:
                                    pair_cfg = tracker.get_pair_config(config, sym)
                                    ex_closed = tracker.reconcile_exchange_trades(sym, pair_cfg)
                                    _handle_closed_trades(ex_closed, pair_cfg, state, closed_bar_ts)
                                except Exception as ws_rec_exc:
                                    print(f"[WS RECONCILE ERROR] {sym}: {ws_rec_exc}")
                        next_prox = time.time() + 30

                    if time.time() >= next_scan:
                        run_once()
                        next_scan = (math.floor(time.time() / 900) + 1) * 900 + 3
                except Exception as e:
                    print(f"[ERROR] {e}")
                    traceback.print_exc()
                time.sleep(3)
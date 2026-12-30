"""
Natural-Language Read-Only Ops Copilot (/ask).

Builds a compact, sanitized, secret-free context snapshot from local bot files and answers
plain-English operational questions via Gemini with a deterministic fallback.
STRICTLY READ-ONLY: NEVER mutates config, state, or orders.
"""

from __future__ import annotations

import csv
import html
import os
from typing import Any

import ai_analyst
import anomaly_radar
import ephemeral_engine
import news_sentinel
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE = os.path.join(BASE_DIR, "trades.csv")
SHADOW_FILE = os.path.join(BASE_DIR, "shadow_signals.csv")

_SECRET_SUBSTRS = ("key", "secret", "token", "password", "passphrase", "webhook", "credential")


def _sanitize_obj(obj: Any) -> Any:
    """Recursively strips any secret/credential fields before building LLM or output context."""
    if isinstance(obj, dict):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(s in kl for s in _SECRET_SUBSTRS):
                continue
            clean[k] = _sanitize_obj(v)
        return clean
    if isinstance(obj, list):
        return [_sanitize_obj(x) for x in obj[:25]]
    return obj


def _tail_csv(path: str, limit: int = 8) -> list[dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return rows[-limit:]
    except Exception:
        return []


def build_sanitized_context(
    cfg: dict[str, Any] | None,
    state: dict[str, Any] | None,
    trades_csv: str | None = None,
    shadow_csv: str | None = None,
    retired_path: str | None = None,
    sentinel_state_path: str | None = None,
) -> dict[str, Any]:
    """Builds compact secret-free operational snapshot for /ask."""
    st = state or {}
    c_san = _sanitize_obj(cfg or {})
    pair_states_summary = {}
    for sym, ps in (st.get("pair_states") or {}).items():
        if not isinstance(ps, dict):
            continue
        pair_states_summary[sym] = {
            "consecutive_losses": int(ps.get("consecutive_losses", 0) or 0),
            "anti_tilt_active": bool(ps.get("anti_tilt_active", False)),
            "regime_state": str(ps.get("regime_state", "TREND")),
            "losses_today": int(ps.get("losses_today", 0) or 0),
            "ephemeral_breach_bars": int(ps.get("ephemeral_breach_bars", 0) or 0),
            "shield_badge": news_sentinel.shield_badge(ps),
            "shield_reason": str(ps.get("shield_reason") or ""),
            "last_price": (ps.get("last_context") or {}).get("price"),
        }

    recent_t = [
        {k: r.get(k) for k in ("signal_id", "symbol", "side", "trigger", "status", "exec_mode", "pnl_usd", "r_multiple", "timestamp_utc")}
        for r in _tail_csv(trades_csv or TRADES_FILE, 8)
    ]
    recent_s = [
        {k: r.get(k) for k in ("signal_id", "symbol", "side", "trigger", "status", "pnl_usd", "r_multiple", "timestamp_utc")}
        for r in _tail_csv(shadow_csv or SHADOW_FILE, 8)
    ]
    retired = [
        {k: r.get(k) for k in ("symbol", "playbook_id", "reason", "live_trades", "net_pnl", "retired_at_utc")}
        for r in ephemeral_engine.load_retired_pods(retired_path)[-5:]
    ]
    anom = [
        {"symbol": a.get("symbol"), "classification": a.get("classification")}
        for a in anomaly_radar.get_recent_alerts(limit=5)
    ]
    sent_st = news_sentinel.load_sentinel_state(sentinel_state_path)
    sent_events = [
        {"severity": e.get("severity"), "category": e.get("category"), "summary": e.get("summary"), "affected_pods": e.get("affected_pods")}
        for e in (sent_st.get("recent_events") or [])[-5:]
    ]

    return _sanitize_obj({
        "paused": bool(st.get("paused", False)),
        "equity": st.get("equity"),
        "day_start_equity": st.get("day_start_equity"),
        "alerts_today": st.get("alerts_today"),
        "pairs_config": c_san.get("pairs") or {},
        "risk_caps": {
            "max_portfolio_risk_pct": (c_san.get("risk") or {}).get("max_portfolio_risk_pct"),
            "max_total_open_positions": (c_san.get("risk") or {}).get("max_total_open_positions"),
            "max_daily_loss_pct": (c_san.get("risk") or {}).get("max_daily_loss_pct"),
        },
        "pair_states": pair_states_summary,
        "recent_trades": recent_t,
        "recent_shadow": recent_s,
        "retired_pods": retired,
        "recent_anomalies": anom,
        "recent_sentinel_events": sent_events,
    })


def ask_copilot(
    question: str,
    cfg: dict[str, Any] | None,
    state: dict[str, Any] | None,
    trades_csv: str | None = None,
    shadow_csv: str | None = None,
    retired_path: str | None = None,
    sentinel_state_path: str | None = None,
) -> dict[str, Any]:
    q = str(question or "").strip()
    if not q:
        return {"ai_status": "fallback", "answer": "Usage: /ask <your question about bot state, pairs, shields, or trades>"}
    ctx = build_sanitized_context(
        cfg, state,
        trades_csv=trades_csv, shadow_csv=shadow_csv,
        retired_path=retired_path, sentinel_state_path=sentinel_state_path,
    )
    return ai_analyst.answer_ops_question(q, ctx, cfg or {})


def format_copilot_html(question: str, res: dict[str, Any]) -> str:
    src = "Gemini" if res.get("ai_status") == "ok" else "Fallback"
    return (
        f"💬 <b>Ops Copilot</b> ({src}, read-only)\n"
        f"<b>Q:</b> <i>{html.escape(str(question)[:180])}</i>\n\n"
        f"{html.escape(str(res.get('answer') or 'No answer available.'))}"
    )

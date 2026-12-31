"""
Alert Priority Router (P0 / P1 / P2).

Tiers:
  - P0: Instant push (fills, TP/SL closes, critical News Shields, errors).
  - P1: Cooldown-gated push (anomalies, tactical proposals, shadow signals).
        If suppressed by cooldown, demoted safely into the P2 daily batch.
  - P2: Batched silently into alert_router_state.json for the 00:00 UTC Daily Digest / /digest.
"""

from __future__ import annotations

import html
import os
import time
from datetime import datetime, timezone
from typing import Any, Callable

import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROUTER_STATE_FILE = os.path.join(BASE_DIR, "alert_router_state.json")
MAX_P2_BATCH = 100
DEFAULT_P1_COOLDOWN_SEC = 300.0


def load_router_state(path: str | None = None) -> dict[str, Any]:
    data = state_io.load_json_safe(path or ROUTER_STATE_FILE, {"p1_last_ts": {}, "p2_batch": []})
    if not isinstance(data.get("p1_last_ts"), dict):
        data["p1_last_ts"] = {}
    if not isinstance(data.get("p2_batch"), list):
        data["p2_batch"] = []
    return data


def save_router_state(st: dict[str, Any], path: str | None = None, now_ts: float | None = None) -> None:
    if len(st.get("p2_batch", [])) > MAX_P2_BATCH:
        st["p2_batch"] = st["p2_batch"][-MAX_P2_BATCH:]
    # Trim old P1 cooldown entries (>24h)
    now = float(now_ts if now_ts is not None else time.time())
    p1 = st.get("p1_last_ts") or {}
    st["p1_last_ts"] = {k: v for k, v in p1.items() if (now - float(v or 0)) < 86_400}
    state_io.atomic_write_json(path or ROUTER_STATE_FILE, st)


def route_alert(
    priority: str,
    message: str,
    category: str = "general",
    dedupe_key: str = "",
    cooldown_sec: float | None = None,
    send_fn: Callable[..., Any] | None = None,
    reply_markup: dict | None = None,
    state: dict | None = None,
    cfg: dict | None = None,
    router_state_path: str | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """
    Routes an alert according to P0 / P1 / P2 priority rules.
    Returns {"priority", "action": "sent"|"batched"|"suppressed_to_p2", "delivered": bool}.
    """
    prio = str(priority or "P1").upper().strip()
    if prio not in ("P0", "P1", "P2"):
        prio = "P1"
    now = float(now_ts if now_ts is not None else time.time())
    r_path = router_state_path or ROUTER_STATE_FILE
    cd = float(
        cooldown_sec
        if cooldown_sec is not None
        else (((cfg or {}).get("alert_router") or {}).get("p1_cooldown_sec", DEFAULT_P1_COOLDOWN_SEC))
    )

    if prio == "P0":
        delivered = False
        if send_fn is not None:
            send_fn(message, reply_markup=reply_markup, state=state)
            delivered = True
        return {"priority": "P0", "action": "sent", "delivered": delivered}

    rst = load_router_state(r_path)
    if prio == "P1":
        dk = str(dedupe_key or f"{category}:{message[:64]}")
        last_sent = float((rst.get("p1_last_ts") or {}).get(dk, 0.0) or 0.0)
        if last_sent > 0.0 and (now - last_sent) < cd:
            rst["p2_batch"].append({
                "ts_utc": datetime.fromtimestamp(now, tz=timezone.utc).strftime("%H:%M UTC"),
                "category": str(category)[:32],
                "text": str(message)[:240],
                "origin": "P1_COOLDOWN",
            })
            save_router_state(rst, r_path, now_ts=now)
            return {"priority": "P1", "action": "suppressed_to_p2", "delivered": False}
        rst["p1_last_ts"][dk] = now
        save_router_state(rst, r_path, now_ts=now)
        delivered = False
        if send_fn is not None:
            send_fn(message, reply_markup=reply_markup, state=state)
            delivered = True
        return {"priority": "P1", "action": "sent", "delivered": delivered}

    # P2: batch silently for 00:00 UTC Daily Digest
    rst["p2_batch"].append({
        "ts_utc": datetime.fromtimestamp(now, tz=timezone.utc).strftime("%H:%M UTC"),
        "category": str(category)[:32],
        "text": str(message)[:240],
        "origin": "P2",
    })
    save_router_state(rst, r_path, now_ts=now)
    return {"priority": "P2", "action": "batched", "delivered": False}


def format_p2_digest_html(items: list[dict[str, Any]], max_items: int = 12) -> str:
    if not items:
        return "<i>No batched P2 events since last digest.</i>"
    import ai_analyst
    lines = [f"<b>Batched P2 Events ({len(items)}):</b>"]
    for it in items[-max_items:]:
        ts_s = html.escape(str(it.get("ts_utc") or ""))
        cat = html.escape(str(it.get("category") or "info"))
        txt = html.escape(ai_analyst.trim_summary(str(it.get("text") or ""), 140))
        lines.append(f"• <code>{ts_s}</code> [<code>{cat}</code>] {txt}")
    if len(items) > max_items:
        lines.append(f"• <i>…and {len(items) - max_items} earlier event(s)</i>")
    return "\n".join(lines)


def pop_p2_batch(router_state_path: str | None = None, clear: bool = True) -> list[dict[str, Any]]:
    r_path = router_state_path or ROUTER_STATE_FILE
    rst = load_router_state(r_path)
    items = list(rst.get("p2_batch") or [])
    if clear and items:
        rst["p2_batch"] = []
        save_router_state(rst, r_path)
    return items

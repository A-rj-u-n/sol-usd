"""
Real-Time News & Unlock Sentinel (Per-Pod Entry Shield).

SAFETY INVARIANTS:
  - Treats all external headlines/feeds strictly as untrusted data (prompt-injection firewall).
  - Gemini JSON outputs are validated strictly against hard enum/bound allowlists.
  - Deterministic keyword fallback runs whenever Gemini is offline, times out, or returns invalid output.
  - Per-pod shield_until_ts ONLY skips NEW entries — NEVER touches or closes open SL/TP brackets.
  - Seen headline IDs are persisted in news_sentinel_state.json (capped at 200 entries) via state_io.atomic_write_json.
"""

from __future__ import annotations

import hashlib
import html
import os
import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

import ai_analyst
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SENTINEL_STATE_FILE = os.path.join(BASE_DIR, "news_sentinel_state.json")
MAX_SEEN_IDS = 200
MAX_RECENT_EVENTS = 30


def get_sentinel_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("news_sentinel") or {}
    return {
        "enabled": bool(raw.get("enabled", True)),
        "poll_interval_min": max(1, int(raw.get("poll_interval_min", 5) or 5)),
        "default_shield_minutes": max(0, min(180, int(raw.get("default_shield_minutes", 60) or 60))),
        "feeds": list(raw.get("feeds") or []),
    }


def load_sentinel_state(path: str | None = None) -> dict[str, Any]:
    data = state_io.load_json_safe(
        path or SENTINEL_STATE_FILE,
        {"seen_ids": [], "recent_events": [], "last_poll_ts": 0.0},
    )
    if not isinstance(data.get("seen_ids"), list):
        data["seen_ids"] = []
    if not isinstance(data.get("recent_events"), list):
        data["recent_events"] = []
    return data


def save_sentinel_state(st: dict[str, Any], path: str | None = None) -> None:
    st["seen_ids"] = list(st.get("seen_ids") or [])[-MAX_SEEN_IDS:]
    st["recent_events"] = list(st.get("recent_events") or [])[-MAX_RECENT_EVENTS:]
    state_io.atomic_write_json(path or SENTINEL_STATE_FILE, st)


def _headline_id(text: str) -> str:
    norm = " ".join(str(text or "").lower().split())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def fetch_sentinel_headlines(cfg: dict[str, Any] | None = None, limit: int = 16) -> list[str]:
    scfg = get_sentinel_cfg(cfg)
    urls = list(scfg["feeds"]) if scfg["feeds"] else list(ai_analyst.RSS_FEEDS)
    out: list[str] = []
    for url in urls:
        try:
            r = requests.get(str(url), timeout=6, headers={"User-Agent": "sol-bot-sentinel/8.0"})
            if not r.ok:
                continue
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:6]:
                title = (item.findtext("title") or "").strip()
                if title and title not in out:
                    out.append(title)
                if len(out) >= limit:
                    return out
        except Exception:
            continue
    return out[:limit]


def set_pod_shield(
    state: dict[str, Any],
    symbol: str,
    minutes: int,
    reason: str = "Manual/Sentinel shield",
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Sets per-pod shield_until_ts (clamped 0..180 min) inside state['pair_states'][symbol]."""
    sym_u = str(symbol or "").upper().strip()
    mins = max(0, min(180, int(minutes)))
    now = float(now_ts if now_ts is not None else time.time())
    ps = state.setdefault("pair_states", {}).setdefault(sym_u, {})
    until = int(now + mins * 60) if mins > 0 else 0
    ps["shield_until_ts"] = until
    ps["shield_reason"] = str(reason)[:160] if mins > 0 else ""
    return {"symbol": sym_u, "shield_until_ts": until, "shield_minutes": mins, "shield_reason": ps["shield_reason"]}


def clear_pod_shield(state: dict[str, Any], symbol: str) -> bool:
    sym_u = str(symbol or "").upper().strip()
    ps = (state.get("pair_states") or {}).get(sym_u)
    if not isinstance(ps, dict):
        return False
    had = int(ps.get("shield_until_ts", 0) or 0) > 0
    ps["shield_until_ts"] = 0
    ps["shield_reason"] = ""
    return had


def shield_badge(pod_state: dict[str, Any] | None, now_ts: float | None = None) -> str:
    if not isinstance(pod_state, dict):
        return ""
    until = float(pod_state.get("shield_until_ts", 0) or 0)
    now = float(now_ts if now_ts is not None else time.time())
    if until <= now:
        return ""
    mins_left = max(1, int((until - now + 59) // 60))
    return f"🛡️ SHIELD ({mins_left}m left)"


def is_pod_shielded(pod_state: dict[str, Any] | None, now_ts: float | None = None) -> tuple[bool, int, str]:
    if not isinstance(pod_state, dict):
        return False, 0, ""
    until = float(pod_state.get("shield_until_ts", 0) or 0)
    now = float(now_ts if now_ts is not None else time.time())
    if until <= now:
        return False, 0, ""
    mins_left = max(1, int((until - now + 59) // 60))
    return True, mins_left, str(pod_state.get("shield_reason") or "News Sentinel Shield")


def get_active_shields(state: dict[str, Any], now_ts: float | None = None) -> list[dict[str, Any]]:
    now = float(now_ts if now_ts is not None else time.time())
    out = []
    for sym, ps in sorted((state.get("pair_states") or {}).items()):
        active, mins_left, reason = is_pod_shielded(ps, now_ts=now)
        if active:
            out.append({
                "symbol": sym,
                "mins_left": mins_left,
                "shield_until_ts": int(ps.get("shield_until_ts", 0) or 0),
                "reason": reason,
            })
    return out


def format_sentinel_alert_html(event: dict[str, Any], affected: list[str]) -> str:
    sev = html.escape(str(event.get("severity") or "HIGH"))
    cat = html.escape(str(event.get("category") or "MACRO_SHOCK"))
    src = "Gemini" if event.get("ai_status") == "ok" else "Fallback"
    mins = int(event.get("shield_minutes", 0) or 0)
    syms_s = html.escape(", ".join(affected) if affected else "NONE")
    summary = html.escape(str(event.get("summary") or ""))
    return (
        f"🛡️ <b>P0 NEWS SENTINEL SHIELD — {sev}</b> ({src})\n"
        f"• Category: <code>{cat}</code> | Shield: <b>{mins}m</b>\n"
        f"• Pods shielded: <code>{syms_s}</code>\n"
        f"• Summary: {summary}\n"
        f"<i>New entries paused only — existing SL/TP brackets remain untouched.</i>"
    )


def poll_news_sentinel(
    cfg: dict[str, Any],
    state: dict[str, Any],
    tracked_symbols: list[str] | None = None,
    headlines_override: list[str] | None = None,
    state_path: str | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """
    Fetches & deduplicates headlines, classifies via Gemini (with prompt-injection firewall
    and deterministic keyword fallback), and sets per-pod shield_until_ts on CRITICAL/HIGH.
    """
    scfg = get_sentinel_cfg(cfg)
    now = float(now_ts if now_ts is not None else time.time())
    st_path = state_path or SENTINEL_STATE_FILE
    sst = load_sentinel_state(st_path)
    sst["last_poll_ts"] = now

    if not scfg["enabled"] and headlines_override is None:
        save_sentinel_state(sst, st_path)
        return {"ok": True, "skipped": True, "reason": "disabled", "new_count": 0, "alerts": []}

    raw_headlines = list(headlines_override) if headlines_override is not None else fetch_sentinel_headlines(cfg)
    seen_set = set(sst.get("seen_ids") or [])
    new_headlines: list[str] = []
    for h in raw_headlines:
        ht = str(h or "").strip()
        if not ht:
            continue
        hid = _headline_id(ht)
        if hid in seen_set:
            continue
        seen_set.add(hid)
        sst["seen_ids"].append(hid)
        new_headlines.append(ht)

    if not new_headlines:
        save_sentinel_state(sst, st_path)
        return {"ok": True, "new_count": 0, "alerts": [], "event": None}

    pairs_map = cfg.get("pairs") if isinstance(cfg.get("pairs"), dict) else {}
    syms = [str(s).upper() for s in (tracked_symbols if tracked_symbols is not None else list(pairs_map.keys()))]
    event = ai_analyst.classify_news_catalyst(new_headlines, syms, cfg)
    sev = str(event.get("severity") or "NOISE").upper()
    alerts: list[dict[str, Any]] = []
    affected_pods: list[str] = []

    if sev in ("CRITICAL", "HIGH"):
        mins = int(event.get("shield_minutes", 0) or 0)
        if mins <= 0:
            mins = scfg["default_shield_minutes"]
        raw_aff = [str(x).upper() for x in (event.get("affected_symbols") or [])]
        if "ALL" in raw_aff or event.get("category") == "MACRO_SHOCK":
            affected_pods = list(syms)
        else:
            affected_pods = [s for s in syms if s in raw_aff]
            if not affected_pods and syms and event.get("category") == "EXPLOIT_DELIST":
                affected_pods = list(syms)

        reason_txt = f"{event.get('category')}: {event.get('summary', '')}"[:140]
        for sym in affected_pods:
            set_pod_shield(state, sym, mins, reason=reason_txt, now_ts=now)

        event_rec = {**event, "ts": int(now), "affected_pods": affected_pods, "headlines": new_headlines[:3]}
        sst["recent_events"].append(event_rec)
        if affected_pods:
            alerts.append({
                "priority": "P0",
                "affected_pods": affected_pods,
                "event": event_rec,
                "message": format_sentinel_alert_html(event_rec, affected_pods),
            })

    save_sentinel_state(sst, st_path)
    return {
        "ok": True,
        "new_count": len(new_headlines),
        "event": event,
        "affected_pods": affected_pods,
        "alerts": alerts,
    }

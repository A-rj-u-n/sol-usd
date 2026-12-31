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

import email.utils
import hashlib
import html
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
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
        "max_article_age_hours": max(0.5, float(raw.get("max_article_age_hours", 8) or 8)),
        "topic_cooldown_minutes": max(0, int(raw.get("topic_cooldown_minutes", 180) if raw.get("topic_cooldown_minutes") is not None else 180)),
        "shield_on_macro_high": bool(raw.get("shield_on_macro_high", False)),
        "feeds": list(raw.get("feeds") or []),
    }


def parse_pubdate_utc(pubdate_str: str | None) -> datetime | None:
    """Safely parses RSS pubDate to timezone-aware UTC datetime; returns None if missing/malformed."""
    if not pubdate_str or not str(pubdate_str).strip():
        return None
    try:
        dt = email.utils.parsedate_to_datetime(str(pubdate_str).strip())
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def filter_recent_items(
    items: list[dict[str, Any] | str],
    max_age_hours: float = 8.0,
    now_ts: float | None = None,
) -> list[str]:
    """
    Filters RSS items (dict with title/pubDate OR plain title string), dropping items
    whose valid pubDate is strictly older than max_age_hours. Malformed/missing dates fail open.
    """
    now_dt = datetime.fromtimestamp(float(now_ts if now_ts is not None else time.time()), tz=timezone.utc)
    max_age_sec = max(0.0, float(max_age_hours)) * 3600.0
    out: list[str] = []
    for item in items:
        if isinstance(item, dict):
            title = str(item.get("title") or "").strip()
            pub_dt = parse_pubdate_utc(item.get("pubDate") or item.get("pub_date"))
        else:
            title = str(item or "").strip()
            pub_dt = None
        if not title:
            continue
        if pub_dt is not None and max_age_sec > 0.0 and (now_dt - pub_dt).total_seconds() > max_age_sec:
            continue
        if title not in out:
            out.append(title)
    return out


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


def fetch_sentinel_headlines(cfg: dict[str, Any] | None = None, limit: int = 16, now_ts: float | None = None) -> list[str]:
    scfg = get_sentinel_cfg(cfg)
    urls = list(scfg["feeds"]) if scfg["feeds"] else list(ai_analyst.RSS_FEEDS)
    raw_items: list[dict[str, str]] = []
    for url in urls:
        try:
            r = requests.get(str(url), timeout=6, headers={"User-Agent": "sol-bot-sentinel/8.0"})
            if not r.ok:
                continue
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                if title:
                    raw_items.append({"title": title, "pubDate": pub_date})
        except Exception:
            continue
    recent = filter_recent_items(raw_items, max_age_hours=scfg["max_article_age_hours"], now_ts=now_ts)
    return recent[:limit]


def set_pod_shield(
    state: dict[str, Any],
    symbol: str,
    minutes: int,
    reason: str = "Manual/Sentinel shield",
    now_ts: float | None = None,
    bot_state_path: str | None = None,
) -> dict[str, Any]:
    """Sets per-pod shield_until_ts (clamped 0..180 min) and flushes bot_state.json atomically."""
    sym_u = str(symbol or "").upper().strip()
    mins = max(0, min(180, int(minutes)))
    now = float(now_ts if now_ts is not None else time.time())
    ps = state.setdefault("pair_states", {}).setdefault(sym_u, {})
    until = int(now + mins * 60) if mins > 0 else 0
    ps["shield_until_ts"] = until
    ps["shield_reason"] = ai_analyst.trim_summary(reason, 160) if mins > 0 else ""
    state_io.save_state(state, path=bot_state_path)
    return {"symbol": sym_u, "shield_until_ts": until, "shield_minutes": mins, "shield_reason": ps["shield_reason"]}


def clear_pod_shield(
    state: dict[str, Any],
    symbol: str,
    bot_state_path: str | None = None,
) -> bool:
    """Clears a single pod's shield and flushes bot_state.json atomically."""
    sym_u = str(symbol or "").upper().strip()
    ps = (state.get("pair_states") or {}).get(sym_u)
    if not isinstance(ps, dict):
        return False
    had = int(ps.get("shield_until_ts", 0) or 0) > 0
    ps["shield_until_ts"] = 0
    ps["shield_reason"] = ""
    state_io.save_state(state, path=bot_state_path)
    return had


def clear_all_shields(
    state: dict[str, Any],
    bot_state_path: str | None = None,
) -> list[str]:
    """Clears active shields on ALL pods and flushes bot_state.json atomically."""
    cleared: list[str] = []
    for sym, ps in (state.get("pair_states") or {}).items():
        if isinstance(ps, dict) and int(ps.get("shield_until_ts", 0) or 0) > 0:
            ps["shield_until_ts"] = 0
            ps["shield_reason"] = ""
            cleared.append(str(sym).upper())
    state_io.save_state(state, path=bot_state_path)
    return sorted(cleared)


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


def format_sentinel_alert_html(event: dict[str, Any], affected: list[str], priority: str = "P0", shielded: bool = True) -> str:
    sev = html.escape(str(event.get("severity") or "HIGH"))
    cat = html.escape(str(event.get("category") or "MACRO_SHOCK"))
    src = "Gemini" if event.get("ai_status") == "ok" else "Fallback"
    mins = int(event.get("shield_minutes", 0) or 0)
    syms_s = html.escape(", ".join(affected) if affected else "NONE")
    summary = html.escape(ai_analyst.trim_summary(str(event.get("summary") or ""), 200))
    if shielded:
        hdr = f"🛡️ <b>{html.escape(priority)} NEWS SENTINEL SHIELD — {sev}</b> ({src})"
        line2 = f"• Category: <code>{cat}</code> | Shield: <b>{mins}m</b>"
        line3 = f"• Pods shielded: <code>{syms_s}</code>"
        foot = "<i>New entries paused only — existing SL/TP brackets remain untouched.</i>"
    else:
        hdr = f"📰 <b>{html.escape(priority)} MACRO NEWS ALERT — {sev}</b> ({src})"
        line2 = f"• Category: <code>{cat}</code> | Shield: <b>NONE (entries open)</b>"
        line3 = f"• Scope: <code>{syms_s}</code>"
        foot = "<i>Advisory only — shield_on_macro_high=false keeps entries active.</i>"
    return f"{hdr}\n{line2}\n{line3}\n• Summary: {summary}\n{foot}"


def poll_news_sentinel(
    cfg: dict[str, Any],
    state: dict[str, Any],
    tracked_symbols: list[str] | None = None,
    headlines_override: list[str | dict[str, Any]] | None = None,
    state_path: str | None = None,
    bot_state_path: str | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """
    Fetches & deduplicates recent headlines, classifies via Gemini (with prompt-injection firewall
    and deterministic keyword fallback), enforces per-(category, symbol) topic cooldowns via
    bot_state.json['sentinel_cooldowns'], and sets per-pod shield_until_ts according to severity rules.
    """
    scfg = get_sentinel_cfg(cfg)
    now = float(now_ts if now_ts is not None else time.time())
    st_path = state_path or SENTINEL_STATE_FILE
    sst = load_sentinel_state(st_path)
    sst["last_poll_ts"] = now

    if not scfg["enabled"] and headlines_override is None:
        save_sentinel_state(sst, st_path)
        return {"ok": True, "skipped": True, "reason": "disabled", "new_count": 0, "alerts": []}

    if headlines_override is not None:
        raw_headlines = filter_recent_items(list(headlines_override), max_age_hours=scfg["max_article_age_hours"], now_ts=now)
    else:
        raw_headlines = fetch_sentinel_headlines(cfg, now_ts=now)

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
    event["summary"] = ai_analyst.trim_summary(str(event.get("summary") or ""), 200)
    sev = str(event.get("severity") or "NOISE").upper()
    cat = str(event.get("category") or "NOISE").upper()
    alerts: list[dict[str, Any]] = []
    affected_pods: list[str] = []
    demoted_p2: list[str] = []

    if sev in ("CRITICAL", "HIGH"):
        mins = int(event.get("shield_minutes", 0) or 0)
        if mins <= 0:
            mins = scfg["default_shield_minutes"]
        raw_aff = [str(x).upper() for x in (event.get("affected_symbols") or [])]
        if "ALL" in raw_aff or cat == "MACRO_SHOCK":
            target_pods = list(syms)
            cd_scope = ["ALL"]
        else:
            target_pods = [s for s in syms if s in raw_aff]
            if not target_pods and syms and cat == "EXPLOIT_DELIST":
                target_pods = list(syms)
                cd_scope = ["ALL"]
            else:
                cd_scope = list(target_pods)

        # Per-(category, symbol) cooldown persisted in bot_state.json['sentinel_cooldowns']
        cd_sec = max(0, int(scfg["topic_cooldown_minutes"])) * 60.0
        cooldowns = state.setdefault("sentinel_cooldowns", {})
        if not isinstance(cooldowns, dict):
            cooldowns = {}
            state["sentinel_cooldowns"] = cooldowns

        active_cd_keys = []
        suppressed = False
        if cd_sec > 0 and cd_scope:
            all_on_cd = True
            for cs in cd_scope:
                ck = f"{cat}:{cs}"
                last_t = float(cooldowns.get(ck, 0.0) or 0.0)
                if last_t <= 0.0 or (now - last_t) >= cd_sec:
                    all_on_cd = False
                    active_cd_keys.append(ck)
            suppressed = all_on_cd
        else:
            active_cd_keys = [f"{cat}:{cs}" for cs in cd_scope]

        should_shield = (sev == "CRITICAL") or (cat != "MACRO_SHOCK") or bool(scfg["shield_on_macro_high"])

        if suppressed:
            demoted_p2 = list(target_pods or cd_scope)
            event_rec = {**event, "ts": int(now), "affected_pods": [], "demoted_p2": True, "headlines": new_headlines[:3]}
            sst["recent_events"].append(event_rec)
            alerts.append({
                "priority": "P2",
                "demoted": True,
                "affected_pods": [],
                "event": event_rec,
                "message": f"[COOLDOWN {cat}] {event['summary']}",
            })
        else:
            for ck in active_cd_keys:
                cooldowns[ck] = now
            # Trim old cooldown entries (>48h)
            state["sentinel_cooldowns"] = {k: v for k, v in cooldowns.items() if (now - float(v or 0)) < 172_800}

            if should_shield:
                affected_pods = list(target_pods)
                reason_txt = ai_analyst.trim_summary(f"{cat}: {event.get('summary', '')}", 160)
                for sym in affected_pods:
                    set_pod_shield(state, sym, mins, reason=reason_txt, now_ts=now, bot_state_path=bot_state_path)
                event_rec = {**event, "ts": int(now), "affected_pods": affected_pods, "headlines": new_headlines[:3]}
                sst["recent_events"].append(event_rec)
                if affected_pods:
                    alerts.append({
                        "priority": "P0",
                        "shielded": True,
                        "affected_pods": affected_pods,
                        "event": event_rec,
                        "message": format_sentinel_alert_html(event_rec, affected_pods, priority="P0", shielded=True),
                    })
                else:
                    state_io.save_state(state, path=bot_state_path)
            else:
                # MACRO_SHOCK HIGH with shield_on_macro_high=false -> P1 alert without pausing entries
                event_rec = {**event, "ts": int(now), "affected_pods": [], "shielded": False, "headlines": new_headlines[:3]}
                sst["recent_events"].append(event_rec)
                state_io.save_state(state, path=bot_state_path)
                alerts.append({
                    "priority": "P1",
                    "shielded": False,
                    "affected_pods": [],
                    "event": event_rec,
                    "message": format_sentinel_alert_html(event_rec, ["ALL (no shield)"], priority="P1", shielded=False),
                })

    save_sentinel_state(sst, st_path)
    return {
        "ok": True,
        "new_count": len(new_headlines),
        "event": event,
        "affected_pods": affected_pods,
        "demoted_p2": demoted_p2,
        "alerts": alerts,
    }

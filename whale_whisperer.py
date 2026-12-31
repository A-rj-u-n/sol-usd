"""
Phase 4A — On-Chain / Whale Whisperer (Pure Python, Strictly Fail-Open).

Reads public BingX microstructure endpoints (/openApi/swap/v2/quote/openInterest and
/openApi/swap/v2/quote/premiumIndex), maintains a bounded 24-sample rolling buffer per
symbol in state['whale_telemetry'], flags COILED_SPRING / FUNDING_CROWDED / funding_evader_warn,
and gates P1 SQUEEZE_WATCH alerts via per-symbol cooldown in state['whale_cooldowns'].
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import requests

import ai_analyst
import state_io

PROD_BINGX_BASE = "https://open-api.bingx.com"
MAX_SAMPLES = 24


def get_whale_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("whale_whisperer") or {}
    return {
        "enabled": bool(raw.get("enabled", True)),
        "oi_spike_pct": float(raw.get("oi_spike_pct", 4.0) or 4.0),
        "price_compression_atr": float(raw.get("price_compression_atr", 0.8) or 0.8),
        "extreme_funding_rate": float(raw.get("extreme_funding_rate", 0.0005) or 0.0005),
        "funding_evader_mins": float(raw.get("funding_evader_mins", 15.0) or 15.0),
        "alert_cooldown_minutes": max(0.0, float(raw.get("alert_cooldown_minutes", 180.0) if raw.get("alert_cooldown_minutes") is not None else 180.0)),
        "webhook_url": str(raw.get("webhook_url") or "").strip(),
        "timeout_sec": max(1.0, float(raw.get("timeout_sec", 5.0) or 5.0)),
    }


def fetch_bingx_microstructure(
    symbol: str,
    timeout_sec: float = 5.0,
    http_client: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    """
    Fetches public openInterest and premiumIndex from production BingX (no auth required).
    Strictly fail-open: returns None on timeout/HTTP/parse failure, never raises.
    """
    sym_u = str(symbol or "").upper().strip()
    if not sym_u:
        return None
    getter = http_client if http_client is not None else requests.get
    oi_val: float | None = None
    fr_val: float | None = None
    next_fts: int | None = None

    try:
        r_oi = getter(f"{PROD_BINGX_BASE}/openApi/swap/v2/quote/openInterest", params={"symbol": sym_u}, timeout=timeout_sec)
        if r_oi is not None and getattr(r_oi, "ok", False):
            j = r_oi.json()
            if isinstance(j, dict) and int(j.get("code", -1) or 0) == 0:
                d = j.get("data")
                item = d[0] if (isinstance(d, list) and d) else (d if isinstance(d, dict) else {})
                raw_oi = item.get("openInterest")
                if raw_oi is not None:
                    oi_val = float(raw_oi)
    except Exception:
        pass

    try:
        r_pm = getter(f"{PROD_BINGX_BASE}/openApi/swap/v2/quote/premiumIndex", params={"symbol": sym_u}, timeout=timeout_sec)
        if r_pm is not None and getattr(r_pm, "ok", False):
            j = r_pm.json()
            if isinstance(j, dict) and int(j.get("code", -1) or 0) == 0:
                d = j.get("data")
                item = d[0] if (isinstance(d, list) and d) else (d if isinstance(d, dict) else {})
                raw_fr = item.get("lastFundingRate")
                if raw_fr is not None:
                    fr_val = float(raw_fr)
                raw_nf = item.get("nextFundingTime")
                if raw_nf is not None:
                    next_fts = int(float(raw_nf))
    except Exception:
        pass

    if oi_val is None and fr_val is None:
        return None
    return {
        "symbol": sym_u,
        "open_interest": oi_val,
        "funding_rate": fr_val,
        "next_funding_ts": next_fts,
    }


def parse_whale_webhook_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalizes optional external whale/liquidation webhook payloads (no-op when empty/invalid)."""
    if not isinstance(payload, dict) or not payload:
        return None
    event_type = str(payload.get("type") or payload.get("event") or "").upper().strip()
    sym = str(payload.get("symbol") or "").upper().strip()
    if not event_type:
        return None
    try:
        usd_val = float(payload.get("amount_usd") or payload.get("value_usd") or 0.0)
    except Exception:
        usd_val = 0.0
    note = ai_analyst.trim_summary(str(payload.get("summary") or payload.get("note") or f"{event_type} ${usd_val:,.0f}"), 160)
    return {"type": event_type, "symbol": sym, "amount_usd": usd_val, "note": note}


def _calc_zscore(samples: list[float], cur_val: float) -> float:
    if len(samples) < 2:
        return 0.0
    mean = sum(samples) / float(len(samples))
    var = sum((x - mean) ** 2 for x in samples) / float(len(samples))
    std = math.sqrt(var)
    if std <= 1e-12:
        return 0.0
    return (cur_val - mean) / std


def evaluate_whale_signals(
    state: dict[str, Any],
    symbol: str,
    bar_range: float,
    atr: float,
    micro_data: dict[str, Any] | None,
    cfg: dict[str, Any] | None,
    now_ts: float | None = None,
    side_hint: str = "",
    bot_state_path: str | None = None,
) -> dict[str, Any]:
    """
    Updates bounded 24-sample telemetry buffer for `symbol`, detects COILED_SPRING,
    FUNDING_CROWDED, and funding_evader_warn, and enforces alert_cooldown_minutes.
    """
    wcfg = get_whale_cfg(cfg)
    sym_u = str(symbol or "").upper().strip()
    now = float(now_ts if now_ts is not None else time.time())
    empty = {
        "symbol": sym_u,
        "oi_delta_pct": 0.0,
        "funding_rate": 0.0,
        "funding_z": 0.0,
        "mins_to_funding": None,
        "flags": [],
        "funding_evader_warn": False,
        "should_alert_p1": False,
        "message": "",
    }
    if not wcfg["enabled"] or not isinstance(micro_data, dict):
        return empty

    tel_map = state.setdefault("whale_telemetry", {})
    if not isinstance(tel_map, dict):
        tel_map = {}
        state["whale_telemetry"] = tel_map
    buf = tel_map.setdefault(sym_u, [])
    if not isinstance(buf, list):
        buf = []
        tel_map[sym_u] = buf

    cur_oi = micro_data.get("open_interest")
    cur_fr = micro_data.get("funding_rate")
    next_fts = micro_data.get("next_funding_ts")

    prev_oi_vals = [float(x["oi"]) for x in buf if isinstance(x, dict) and x.get("oi") is not None]
    prev_fr_vals = [float(x["fr"]) for x in buf if isinstance(x, dict) and x.get("fr") is not None]

    oi_delta_pct = 0.0
    if cur_oi is not None and prev_oi_vals and prev_oi_vals[-1] > 0.0:
        oi_delta_pct = (float(cur_oi) - prev_oi_vals[-1]) / prev_oi_vals[-1] * 100.0

    fr_num = float(cur_fr) if cur_fr is not None else 0.0
    funding_z = _calc_zscore(prev_fr_vals + ([fr_num] if cur_fr is not None else []), fr_num) if cur_fr is not None else 0.0

    buf.append({
        "ts": int(now),
        "oi": float(cur_oi) if cur_oi is not None else None,
        "fr": float(cur_fr) if cur_fr is not None else None,
    })
    if len(buf) > MAX_SAMPLES:
        del buf[:-MAX_SAMPLES]

    mins_to_funding: float | None = None
    if next_fts is not None:
        nft_sec = float(next_fts) / 1000.0 if float(next_fts) > 1e11 else float(next_fts)
        mins_to_funding = round((nft_sec - now) / 60.0, 1)

    flags: list[str] = []
    if float(atr or 0.0) > 0.0 and float(bar_range or 0.0) <= (wcfg["price_compression_atr"] * float(atr)) and oi_delta_pct >= wcfg["oi_spike_pct"]:
        flags.append("COILED_SPRING")
    if cur_fr is not None and abs(fr_num) >= wcfg["extreme_funding_rate"]:
        flags.append("FUNDING_CROWDED")

    funding_evader_warn = False
    if mins_to_funding is not None and 0.0 <= mins_to_funding <= wcfg["funding_evader_mins"] and abs(fr_num) >= wcfg["extreme_funding_rate"]:
        side_u = str(side_hint or "").upper()
        if not side_u:
            funding_evader_warn = True
        elif (side_u == "LONG" and fr_num > 0) or (side_u == "SHORT" and fr_num < 0):
            funding_evader_warn = True

    should_alert = False
    msg = ""
    if flags:
        cd_map = state.setdefault("whale_cooldowns", {})
        if not isinstance(cd_map, dict):
            cd_map = {}
            state["whale_cooldowns"] = cd_map
        last_alert = float(cd_map.get(sym_u, 0.0) or 0.0)
        cd_sec = wcfg["alert_cooldown_minutes"] * 60.0
        if last_alert <= 0.0 or (now - last_alert) >= cd_sec:
            should_alert = True
            cd_map[sym_u] = now
            parts = [f"SQUEEZE_WATCH {sym_u}: {'+'.join(flags)}"]
            parts.append(f"OIΔ {oi_delta_pct:+.1f}% | FR {fr_num * 100:+.4f}% (z={funding_z:+.2f})")
            if funding_evader_warn and mins_to_funding is not None:
                parts.append(f"Settlement in {mins_to_funding:.0f}m")
            msg = ai_analyst.trim_summary(" | ".join(parts), 200)

    # Persist latest telemetry / cooldown summary atomically
    summary_map = state.setdefault("whale_latest", {})
    if isinstance(summary_map, dict):
        summary_map[sym_u] = {
            "ts": int(now),
            "oi_delta_pct": round(oi_delta_pct, 2),
            "funding_rate": round(fr_num, 6),
            "funding_z": round(funding_z, 2),
            "mins_to_funding": mins_to_funding,
            "flags": flags,
            "funding_evader_warn": funding_evader_warn,
        }
    state_io.save_state(state, path=bot_state_path)

    return {
        "symbol": sym_u,
        "oi_delta_pct": round(oi_delta_pct, 2),
        "funding_rate": round(fr_num, 6),
        "funding_z": round(funding_z, 2),
        "mins_to_funding": mins_to_funding,
        "flags": flags,
        "funding_evader_warn": funding_evader_warn,
        "should_alert_p1": should_alert,
        "message": msg,
    }

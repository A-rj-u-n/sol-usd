"""
Phase 4B — Cross-Pod Hive Mind Regime Matrix (Pure Python, Strictly Fail-Open).

Aggregates per-pod votes (1h trend, 4h regime, funding sign) into a cross-pod
consensus regime (NORMAL | DEFENSIVE_SHORT | GLOBAL_CHOP), excluding stale pods.
"""

from __future__ import annotations

import html
import time
from typing import Any

import state_io


def get_hive_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("hive_mind") or {}
    mode = str(raw.get("mode", "SHADOW")).upper().strip()
    if mode not in ("SHADOW", "HALF_RISK"):
        mode = "SHADOW"
    return {
        "enabled": bool(raw.get("enabled", True)),
        "mode": mode,
        "consensus_threshold": max(0.5, min(1.0, float(raw.get("consensus_threshold", 0.75) or 0.75))),
        "min_active_pods": max(1, int(raw.get("min_active_pods", 3) or 3)),
        "stale_pod_minutes": max(5.0, float(raw.get("stale_pod_minutes", 90.0) or 90.0)),
    }


def _norm_trend(trend_1h: Any) -> str:
    if isinstance(trend_1h, (int, float)):
        return "UP" if trend_1h > 0 else ("DOWN" if trend_1h < 0 else "FLAT")
    s = str(trend_1h or "FLAT").upper().strip()
    if s in ("UP", "BULL", "LONG", "1"):
        return "UP"
    if s in ("DOWN", "BEAR", "SHORT", "-1"):
        return "DOWN"
    return "FLAT"


def _norm_regime(regime_4h: Any) -> str:
    s = str(regime_4h or "TREND").upper().strip()
    return "CHOP" if s == "CHOP" else "TREND"


def _funding_sign(funding_rate: Any) -> int:
    try:
        v = float(funding_rate or 0.0)
    except Exception:
        return 0
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0


def update_pod_vote(
    state: dict[str, Any],
    symbol: str,
    trend_1h: Any,
    regime_4h: Any,
    funding_rate: Any = 0.0,
    now_ts: float | None = None,
    bot_state_path: str | None = None,
) -> dict[str, Any]:
    """Upserts a pod vote in state['hive_matrix'][symbol] and flushes atomically."""
    sym_u = str(symbol or "").upper().strip()
    now = float(now_ts if now_ts is not None else time.time())
    matrix = state.setdefault("hive_matrix", {})
    if not isinstance(matrix, dict):
        matrix = {}
        state["hive_matrix"] = matrix
    vote = {
        "trend_1h": _norm_trend(trend_1h),
        "regime_4h": _norm_regime(regime_4h),
        "funding_sign": _funding_sign(funding_rate),
        "updated_ts": int(now),
    }
    matrix[sym_u] = vote
    state_io.save_state(state, path=bot_state_path)
    return vote


def compute_hive_regime(
    state: dict[str, Any] | None,
    cfg: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Computes cross-pod consensus regime while excluding stale pods."""
    hcfg = get_hive_cfg(cfg)
    now = float(now_ts if now_ts is not None else time.time())
    default_out = {
        "regime": "NORMAL",
        "risk_mult": 1.0,
        "mode": hcfg["mode"],
        "active_pods": 0,
        "bearish_ratio": 0.0,
        "chop_ratio": 0.0,
        "votes": {},
    }
    if not hcfg["enabled"] or not isinstance(state, dict):
        return default_out

    matrix = state.get("hive_matrix") or {}
    if not isinstance(matrix, dict):
        return default_out

    stale_sec = hcfg["stale_pod_minutes"] * 60.0
    active_votes: dict[str, dict[str, Any]] = {}
    for sym, v in matrix.items():
        if not isinstance(v, dict):
            continue
        upd = float(v.get("updated_ts", 0.0) or 0.0)
        if upd <= 0.0 or (now - upd) > stale_sec:
            continue
        active_votes[str(sym).upper()] = v

    n = len(active_votes)
    if n < hcfg["min_active_pods"]:
        return {**default_out, "active_pods": n, "votes": active_votes}

    bearish_cnt = sum(
        1 for v in active_votes.values()
        if v.get("trend_1h") == "DOWN" and int(v.get("funding_sign", 0) or 0) < 0
    )
    chop_cnt = sum(1 for v in active_votes.values() if v.get("regime_4h") == "CHOP")
    bearish_ratio = round(bearish_cnt / float(n), 3)
    chop_ratio = round(chop_cnt / float(n), 3)

    if bearish_ratio >= hcfg["consensus_threshold"]:
        regime = "DEFENSIVE_SHORT"
    elif chop_ratio >= hcfg["consensus_threshold"]:
        regime = "GLOBAL_CHOP"
    else:
        regime = "NORMAL"

    risk_mult = 0.5 if (hcfg["mode"] == "HALF_RISK" and regime in ("DEFENSIVE_SHORT", "GLOBAL_CHOP")) else 1.0
    return {
        "regime": regime,
        "risk_mult": risk_mult,
        "mode": hcfg["mode"],
        "active_pods": n,
        "bearish_ratio": bearish_ratio,
        "chop_ratio": chop_ratio,
        "votes": active_votes,
    }


def format_hive_html(
    state: dict[str, Any] | None,
    cfg: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> str:
    st = state if isinstance(state, dict) else {}
    hive = compute_hive_regime(st, cfg, now_ts=now_ts)
    lines = [
        "🐝 <b>Cross-Pod Hive Mind Regime Matrix</b>",
        f"• <b>Consensus:</b> <code>{html.escape(hive['regime'])}</code> | Mode: <code>{html.escape(hive['mode'])}</code> | Risk Mult: <b>{hive['risk_mult']:.2f}x</b>",
        f"• Active Pods: <b>{hive['active_pods']}</b> | Bearish: <b>{hive['bearish_ratio'] * 100:.0f}%</b> | Chop: <b>{hive['chop_ratio'] * 100:.0f}%</b>",
        "",
        "<b>Pod Votes:</b>",
    ]
    votes = hive.get("votes") or {}
    if not votes:
        lines.append("• <i>No fresh pod votes recorded yet.</i>")
    for sym, v in sorted(votes.items()):
        fs = int(v.get("funding_sign", 0) or 0)
        f_lbl = "+" if fs > 0 else ("-" if fs < 0 else "0")
        lines.append(
            f"• <b>{html.escape(sym)}</b>: 1h <code>{html.escape(str(v.get('trend_1h')))}</code> | "
            f"4h <code>{html.escape(str(v.get('regime_4h')))}</code> | FR <code>{f_lbl}</code>"
        )

    whale_latest = st.get("whale_latest") or {}
    flagged = {s: w for s, w in whale_latest.items() if isinstance(w, dict) and (w.get("flags") or w.get("funding_evader_warn"))}
    lines.append("\n<b>🐋 Whale / Squeeze Alerts:</b>")
    if not flagged:
        lines.append("• <i>No active SQUEEZE_WATCH or funding-evader flags.</i>")
    for sym, w in sorted(flagged.items()):
        fl_str = ", ".join(w.get("flags") or []) or "FUNDING_WARN"
        lines.append(
            f"• <b>{html.escape(str(sym))}</b>: <code>{html.escape(fl_str)}</code> | "
            f"OIΔ {w.get('oi_delta_pct', 0):+.1f}% | FR {float(w.get('funding_rate', 0)) * 100:+.4f}% (z={w.get('funding_z', 0):+.2f})"
        )
    return "\n".join(lines)

"""
Phase 3 — Strictly Read-Only Tool Registry & Bounded Tool-Calling Loop for /ask.

HARD SAFETY INVARIANT:
  - TOOL_REGISTRY contains ONLY read-only inspection helpers.
  - ZERO order placement, config mutation, or state mutation functions exist here.
  - execute_tool_call() explicitly rejects any name not in TOOL_REGISTRY.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Callable

import requests

import ai_analyst
import analog_search
import ephemeral_engine
import ghost_tracker
import hive_mind
import ml_scorer
import news_sentinel
import ops_copilot
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRADES_CSV = os.path.join(BASE_DIR, "trades.csv")
DEFAULT_SHADOW_CSV = os.path.join(BASE_DIR, "shadow_signals.csv")


def get_live_status() -> dict[str, Any]:
    st = state_io.load_state()
    if not isinstance(st, dict):
        return {"ok": False, "error": "state_unavailable"}
    p_states = st.get("pair_states") or {}
    regimes = {
        sym: {
            "regime": ps.get("regime_state", "TREND"),
            "losses_today": int(ps.get("losses_today", 0) or 0),
            "consecutive_losses": int(ps.get("consecutive_losses", 0) or 0),
            "shield": news_sentinel.shield_badge(ps),
        }
        for sym, ps in p_states.items() if isinstance(ps, dict)
    }
    eq = float(st.get("equity", 0.0) or 0.0)
    ds = float(st.get("day_start_equity", eq) or eq)
    return {
        "paused": bool(st.get("paused", False)),
        "equity": round(eq, 2),
        "daily_pnl": round(eq - ds, 2),
        "alerts_today": int(st.get("alerts_today", 0) or 0),
        "open_ghosts": len(st.get("open_ghosts") or []),
        "pod_regimes": regimes,
    }


def get_active_shields() -> dict[str, Any]:
    st = state_io.load_state()
    return {"active_shields": news_sentinel.get_active_shields(st)}


def get_ghost_audit(days: int = 30, csv_path: str | None = None) -> dict[str, Any]:
    return ghost_tracker.summarize_ghosts(csv_path=csv_path or DEFAULT_SHADOW_CSV, days=max(1, min(365, int(days or 30))))


def get_recent_trades(limit: int = 10, trades_csv: str | None = None) -> dict[str, Any]:
    path = trades_csv or DEFAULT_TRADES_CSV
    lim = max(1, min(50, int(limit or 10)))
    if not path or not os.path.exists(path):
        return {"trades": [], "count": 0}
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        tail = rows[-lim:]
        keep = ("signal_id", "symbol", "side", "trigger", "status", "exec_mode", "pnl_usd", "r_multiple", "timestamp_utc")
        clean = [{k: r.get(k, "") for k in keep} for r in tail]
        return {"trades": clean, "count": len(clean)}
    except Exception as e:
        return {"trades": [], "count": 0, "error": str(e)}


def get_dna_snapshot(symbol: str, side: str = "BOTH", tf: str = "15m", cache_dir: str = ".cache/analogs") -> dict[str, Any]:
    sym_u = str(symbol or "").upper().strip()
    if not sym_u:
        return {"error": "symbol_required"}
    idx = analog_search.load_analog_index(sym_u, tf, cache_dir=cache_dir)
    if idx is None:
        return {"symbol": sym_u, "tf": tf, "count": 0, "note": "analog_cache_missing"}
    zero_feats = {k: 0.0 for k in analog_search.FEATURE_NAMES}
    side_u = str(side or "BOTH").upper().strip()
    sides = [side_u] if side_u in ("LONG", "SHORT") else ["LONG", "SHORT"]
    return {
        "symbol": sym_u,
        "tf": tf,
        "results": {s: analog_search.query_analogs(idx, zero_feats, s, top_k=10, min_gap_bars=24) for s in sides},
    }


def get_retired_pods(retired_path: str | None = None) -> dict[str, Any]:
    items = ephemeral_engine.load_retired_pods(retired_path)
    compact = [
        {
            "symbol": r.get("symbol"),
            "playbook_id": r.get("playbook_id"),
            "reason": r.get("reason"),
            "live_trades": r.get("live_trades"),
            "net_pnl": r.get("net_pnl"),
            "retired_at_utc": r.get("retired_at_utc"),
        }
        for r in items[-10:]
    ]
    return {"retired_pods": compact, "count": len(compact)}


def get_hive_regime(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    st = state_io.load_state()
    return hive_mind.compute_hive_regime(st, cfg)


def get_whale_signals(symbol: str | None = None) -> dict[str, Any]:
    st = state_io.load_state()
    latest = st.get("whale_latest") or {}
    if symbol:
        sym_u = str(symbol).upper().strip()
        return {"symbol": sym_u, "data": latest.get(sym_u)}
    return {"signals": latest, "count": len(latest)}


def get_ml_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    return ml_scorer.get_model_status(cfg)


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "get_live_status": get_live_status,
    "get_active_shields": get_active_shields,
    "get_ghost_audit": get_ghost_audit,
    "get_recent_trades": get_recent_trades,
    "get_dna_snapshot": get_dna_snapshot,
    "get_retired_pods": get_retired_pods,
    "get_hive_regime": get_hive_regime,
    "get_whale_signals": get_whale_signals,
    "get_ml_status": get_ml_status,
}


def execute_tool_call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Executes ONLY whitelisted read-only tools; rejects any unknown/mutating name."""
    t_name = str(name or "").strip()
    if t_name not in TOOL_REGISTRY:
        return {"ok": False, "error": f"Rejected unknown or non-read-only tool '{t_name}'."}
    fn = TOOL_REGISTRY[t_name]
    try:
        res = fn(**(args or {})) if isinstance(args, dict) else fn()
        return {"ok": True, "tool": t_name, "data": res}
    except Exception as e:
        return {"ok": False, "tool": t_name, "error": str(e)}


def run_tool_calling_ask(
    question: str,
    cfg: dict[str, Any] | None,
    state: dict[str, Any] | None,
    llm_client: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """
    Bounded read-only tool-calling loop for /ask (max ask_max_tool_rounds = 3).
    Falls back cleanly to ops_copilot.ask_copilot() if tool-calling fails or is unsupported.
    """
    q = str(question or "").strip()
    if not q:
        return {"ai_status": "fallback", "answer": "Usage: /ask <your question>", "tools_used": []}

    cap = max(1, min(5, int(max_rounds if max_rounds is not None else (((cfg or {}).get("ai_meta_layer") or {}).get("ask_max_tool_rounds", 3) or 3))))
    tools_desc = ", ".join(sorted(TOOL_REGISTRY.keys()))
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"Read-only trading bot ops copilot. Available tools: [{tools_desc}]. "
                "Never tell the user to run a tool themselves. If the user's question requires multiple tools "
                "(e.g., shields AND open positions), call all needed tools within your tool-call budget before "
                "writing your final answer. "
                'Reply with JSON: {"tool_call": {"name": "...", "args": {...}}} OR {"answer": "..."}.'
            ),
        },
        {"role": "user", "content": q},
    ]
    tools_used: list[str] = []

    def _call_gemini(msgs: list[dict[str, Any]]) -> dict[str, Any] | None:
        ai_analyst.load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return None
        model = ((cfg or {}).get("shock_and_ai") or {}).get("gemini_model", "gemini-3.5-flash-lite")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        prompt = "\n".join(f"[{m['role'].upper()}] {m['content']}" for m in msgs)
        r = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": 450}},
            timeout=10.0,
        )
        if not r.ok:
            return None
        return json.loads(ai_analyst._extract_json_text(r.json()))

    try:
        for _ in range(cap):
            reply = llm_client(messages) if llm_client is not None else _call_gemini(messages)
            if not isinstance(reply, dict):
                break
            tc = reply.get("tool_call")
            if isinstance(tc, dict) and tc.get("name"):
                t_name = str(tc["name"])
                t_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                out = execute_tool_call(t_name, t_args)
                tools_used.append(t_name)
                messages.append({"role": "tool", "content": json.dumps(out)})
                continue
            ans = str(reply.get("answer") or "").strip()
            if ans:
                return {"ai_status": "ok", "answer": ans[:1200], "tools_used": tools_used}
            break
    except Exception:
        pass

    # Clean fallback to existing summary prompt (always read-only)
    fb = ops_copilot.ask_copilot(q, cfg, state)
    fb["tools_used"] = tools_used
    return fb

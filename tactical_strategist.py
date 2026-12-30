"""
AI Regime & Tactical Strategist (Track-3 Ephemeral Playbook Proposal Pipeline).

Workflow:
  1) build_market_weather_context(): BTC 4h/1d trend & ADX + anomaly_state.json leaders
     + top liquid funding/volatility outliers via production BingXPerpAdapter.
  2) ai_analyst.generate_tactical_proposal(): Gemini gemini-3.5-flash-lite structured JSON
     with flat compact response_schema + strict validate_playbook() verification.
     100% deterministic fail-open fallback (ai_status="fallback") on any error/timeout/invalid bounds.
  3) run_stress_gate(): mandatory 60-day strict-fill backtest via backtester.py + .cache/klines/.
  4) Persists pending proposals in tactical_proposals.json (gitignored, capped to last 10).
"""

from __future__ import annotations

import copy
import html
import re
import uuid
from datetime import datetime, timezone
from typing import Any
import os

import numpy as np

import adapters
import ai_analyst
import anomaly_radar
import backtester
import ephemeral_engine
import indicators
import state_io
import sweep

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROPOSALS_FILE = os.path.join(BASE_DIR, "tactical_proposals.json")
MAX_PROPOSALS = 10
REGIMES = ("TRENDING_RISK_ON", "TRENDING_RISK_OFF", "CHOPPY_RANGE", "SHORT_SQUEEZE_SEASON")


def _get_eph_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("ephemeral_playbooks") or {}
    return {
        "enabled": bool(raw.get("enabled", True)),
        "default_mode": str(raw.get("default_mode", "shadow")).lower(),
        "max_active_ephemeral": max(1, int(raw.get("max_active_ephemeral", 3) or 3)),
        "stress_test_days": max(14, min(180, int(raw.get("stress_test_days", 60) or 60))),
        "min_stress_pf": float(raw.get("min_stress_pf", 1.15) or 1.15),
        "min_stress_trades": max(1, int(raw.get("min_stress_trades", 8) or 8)),
    }


def _slug(s: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(s or "").lower()).strip("_")
    return clean[:20] or "tac"


def build_market_weather_context(
    cfg: dict[str, Any] | None = None,
    adapter: adapters.MarketAdapter | None = None,
) -> dict[str, Any]:
    """Collects compact cross-market weather context using production public market data."""
    base_cfg = cfg or {}
    adp = adapter or adapters.get_adapter("bingx", "perp", cfg=base_cfg)

    btc_4h_dir = 0
    btc_4h_adx = 0.0
    btc_1d_dir = 0
    btc_px = 0.0
    try:
        df4 = adp.fetch_klines("BTC-USDT", "4h", limit=180)
        if df4 is not None and len(df4) >= 60:
            c4 = indicators.compute_htf_context(df4, 20, 50)
            btc_4h_dir = int(c4.get("dir", 0))
            btc_4h_adx = round(float(c4.get("adx", 0.0) or 0.0), 1)
            btc_px = float(df4["close"].iloc[-1])
    except Exception:
        pass
    try:
        df1d = adp.fetch_klines("BTC-USDT", "1d", limit=120)
        if df1d is not None and len(df1d) >= 55:
            c1d = indicators.compute_htf_context(df1d, 20, 50)
            btc_1d_dir = int(c1d.get("dir", 0))
    except Exception:
        pass

    # Recent anomaly radar leaders
    anom_leaders: list[dict[str, Any]] = []
    try:
        for a in anomaly_radar.get_recent_alerts(limit=5):
            tp = a.get("tape") or {}
            anom_leaders.append({
                "symbol": str(a.get("symbol", "")).upper(),
                "chg_1h_pct": round(float(tp.get("chg_1h_pct") or 0.0), 2),
                "chg_4h_pct": round(float(tp.get("chg_4h_pct") or 0.0), 2),
                "funding_rate_pct": round(float(tp.get("funding_rate_pct") or 0.0), 4),
                "classification": str(a.get("classification") or ""),
            })
    except Exception:
        pass

    # Top liquid funding / volatility outliers via production adapter
    funding_outliers: list[dict[str, Any]] = []
    vol_outliers: list[dict[str, Any]] = []
    try:
        tk_res = adp.fetch_universe_tickers() if hasattr(adp, "fetch_universe_tickers") else {}
        pm_res = adp.fetch_universe_premium_index() if hasattr(adp, "fetch_universe_premium_index") else {}
        tickers = tk_res.get("tickers") if isinstance(tk_res, dict) and tk_res.get("ok") else {}
        prems = pm_res.get("items") if isinstance(pm_res, dict) and pm_res.get("ok") else {}
        min_vol = float(((base_cfg.get("anomaly_radar") or {}).get("min_vol_24h_usd")) or 5_000_000.0)
        rows = []
        for sym, t in tickers.items():
            if not sym.endswith("-USDT"):
                continue
            qv = float(t.get("quote_volume") or 0.0)
            if qv < min_vol:
                continue
            pr = prems.get(sym) or {}
            fr = pr.get("funding_rate")
            rows.append({
                "symbol": sym,
                "vol_m": round(qv / 1e6, 1),
                "chg_24h_pct": round(float(t.get("change_pct") or 0.0), 2),
                "funding_rate_pct": round(float(fr), 4) if fr is not None else 0.0,
                "spread_bps": t.get("spread_bps"),
            })
        rows_fr = sorted(rows, key=lambda r: abs(r["funding_rate_pct"]), reverse=True)
        rows_chg = sorted(rows, key=lambda r: abs(r["chg_24h_pct"]), reverse=True)
        funding_outliers = rows_fr[:5]
        vol_outliers = rows_chg[:5]
    except Exception:
        pass

    return {
        "as_of_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "btc": {
            "price": round(btc_px, 2),
            "dir_4h": btc_4h_dir,
            "adx_4h": btc_4h_adx,
            "dir_1d": btc_1d_dir,
        },
        "anomaly_leaders": anom_leaders,
        "funding_outliers": funding_outliers,
        "volatility_outliers": vol_outliers,
    }


def _classify_regime_deterministic(ctx: dict[str, Any]) -> str:
    btc = ctx.get("btc") or {}
    d4 = int(btc.get("dir_4h") or 0)
    d1 = int(btc.get("dir_1d") or 0)
    adx4 = float(btc.get("adx_4h") or 0.0)
    f_out = ctx.get("funding_outliers") or []
    neg_squeeze = any(float(x.get("funding_rate_pct") or 0.0) <= -0.05 for x in f_out[:3])
    if neg_squeeze:
        return "SHORT_SQUEEZE_SEASON"
    if adx4 >= 22.0 and (d4 > 0 or d1 > 0):
        return "TRENDING_RISK_ON"
    if adx4 >= 22.0 and (d4 < 0 or d1 < 0):
        return "TRENDING_RISK_OFF"
    return "CHOPPY_RANGE"


def build_deterministic_tactical_proposal(
    market_weather_ctx: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """100% deterministic rule-based Market Weather Report + candidate playbook (ai_status='fallback')."""
    ctx = market_weather_ctx or {}
    regime = _classify_regime_deterministic(ctx)
    btc = ctx.get("btc") or {}
    adx4 = float(btc.get("adx_4h") or 0.0)
    f_out = ctx.get("funding_outliers") or []
    v_out = ctx.get("volatility_outliers") or []
    anom = ctx.get("anomaly_leaders") or []
    stamp = datetime.now(timezone.utc).strftime("%m%d%H%M")

    if regime == "SHORT_SQUEEZE_SEASON" and f_out:
        pick = next((x for x in f_out if float(x.get("funding_rate_pct") or 0.0) <= -0.03), f_out[0])
        sym = str(pick["symbol"]).upper()
        fr = float(pick.get("funding_rate_pct") or -0.03)
        pb_raw = {
            "playbook_id": f"tac_sqz_{_slug(sym)}_{stamp}",
            "title": f"{sym} Short-Squeeze Continuation",
            "symbol": sym,
            "market": "perp",
            "exec_tf": "1h",
            "direction": "LONG_ONLY",
            "entry_primitive": "funding_squeeze_continuation",
            "entry_params": {"funding_abs_pct": 0.03, "vol_mult": 1.4, "body_atr_mult": 0.5},
            "gate_primitive": "funding_extreme",
            "gate_params": {"min_abs_funding_pct": 0.025},
            "execution": {"entry_mode": "taker", "risk_pct": 1.0, "sl_atr_mult": 1.8, "rr_fixed": 2.2, "time_stop_bars": 24, "max_fee_to_r_pct": 0.12},
            "expiry_fuses": {
                "ttl_days": 10,
                "regime_invalidation": {"adx_4h_min": 0.0, "adx_4h_max": 0.0, "min_abs_funding": 0.015, "min_bars": 3},
                "live_decay_kill": {"min_trades": 8, "min_pf_kill": 0.90, "max_dd_pct": 12.0},
            },
            "rationale": f"Extreme negative funding ({fr:+.4f}%) detected on liquid perp {sym}; riding continuation until funding normalizes.",
            "source": "fallback",
        }
    elif regime in ("TRENDING_RISK_ON", "TRENDING_RISK_OFF"):
        sym = str((v_out[0]["symbol"] if v_out else (anom[0]["symbol"] if anom else "BTC-USDT"))).upper()
        direction = "LONG_ONLY" if regime == "TRENDING_RISK_ON" else "SHORT_ONLY"
        pb_raw = {
            "playbook_id": f"tac_don_{_slug(sym)}_{stamp}",
            "title": f"{sym} Trend Donchian Breakout",
            "symbol": sym,
            "market": "perp",
            "exec_tf": "4h",
            "direction": direction,
            "entry_primitive": "donchian_breakout",
            "entry_params": {"donchian_len": 20},
            "gate_primitive": "htf_ema_aligned",
            "gate_params": {"adx_threshold": 20.0},
            "execution": {"entry_mode": "taker", "risk_pct": 1.0, "sl_atr_mult": 2.0, "rr_fixed": 2.5, "time_stop_bars": 36, "max_fee_to_r_pct": 0.12},
            "expiry_fuses": {
                "ttl_days": 14,
                "regime_invalidation": {"adx_4h_min": 16.0, "adx_4h_max": 0.0, "min_abs_funding": 0.0, "min_bars": 3},
                "live_decay_kill": {"min_trades": 8, "min_pf_kill": 0.90, "max_dd_pct": 12.0},
            },
            "rationale": f"BTC 4h ADX={adx4:.1f} signals active trend ({regime}); aligned {direction} Donchian breakout on {sym}.",
            "source": "fallback",
        }
    else:
        sym = str((anom[0]["symbol"] if anom else (v_out[0]["symbol"] if v_out else "SOL-USDT"))).upper()
        pb_raw = {
            "playbook_id": f"tac_rng_{_slug(sym)}_{stamp}",
            "title": f"{sym} Low-ADX Range Fade",
            "symbol": sym,
            "market": "perp",
            "exec_tf": "1h",
            "direction": "BOTH",
            "entry_primitive": "range_edge_fade",
            "entry_params": {"bb_len": 20, "bb_std": 2.0, "wick_ratio": 0.35, "adx_max": 24.0},
            "gate_primitive": "adx_below",
            "gate_params": {"adx_threshold": 24.0},
            "execution": {"entry_mode": "maker_retest", "risk_pct": 0.75, "sl_atr_mult": 1.5, "rr_fixed": 1.6, "time_stop_bars": 18, "retest_ttl_bars": 2, "max_fee_to_r_pct": 0.12},
            "expiry_fuses": {
                "ttl_days": 7,
                "regime_invalidation": {"adx_4h_min": 0.0, "adx_4h_max": 28.0, "min_abs_funding": 0.0, "min_bars": 3},
                "live_decay_kill": {"min_trades": 8, "min_pf_kill": 0.90, "max_dd_pct": 12.0},
            },
            "rationale": f"BTC 4h ADX={adx4:.1f} reflects choppy range conditions; fading BB extremes with wick rejection on {sym}.",
            "source": "fallback",
        }

    pb = ephemeral_engine.validate_playbook(pb_raw)
    return {
        "ai_status": "fallback",
        "regime": regime,
        "summary": f"Deterministic Weather ({regime}): BTC 4h dir={btc.get('dir_4h', 0)}, ADX={adx4:.1f}, 1d dir={btc.get('dir_1d', 0)}. Proposed {pb['entry_primitive']} on {pb['symbol']} ({pb['exec_tf']}).",
        "playbooks": [pb],
    }


def run_stress_gate(
    pb: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    days: int | None = None,
) -> dict[str, Any]:
    """
    Runs mandatory 60-day strict-fill stress backtest via backtester.py + .cache/klines/.
    Attaches stress_pf, stress_n, stress_dd, stress_fee_pct, stress_net, stress_verdict.
    """
    clean_pb = ephemeral_engine.validate_playbook(pb)
    eph_cfg = _get_eph_cfg(cfg)
    s_days = int(days if days is not None else eph_cfg["stress_test_days"])
    tf = clean_pb["exec_tf"]
    sym = clean_pb["symbol"]

    bt_cfg = copy.deepcopy(cfg or {})
    bt_cfg["symbols"] = [sym]
    bt_cfg["exec_tf"] = tf
    bt_cfg["market"] = clean_pb["market"]
    if tf == "4h":
        bt_cfg["timeframes"] = {"entry": "4h", "htf_1": "1d", "htf_2": "1d"}
    elif tf == "1h":
        bt_cfg["timeframes"] = {"entry": "1h", "htf_1": "4h", "htf_2": "1d"}
    else:
        bt_cfg["timeframes"] = {"entry": "15m", "htf_1": "1h", "htf_2": "4h"}

    bt_cfg.setdefault("strategy", {})["name"] = f"ephemeral:{clean_pb['playbook_id']}"
    bt_cfg["strategy"]["exec_tf"] = tf
    bt_cfg["strategy"]["btc_mode"] = "Off"
    bt_cfg["_ephemeral_playbook"] = clean_pb
    ex = clean_pb["execution"]
    risk = bt_cfg.setdefault("risk", {})
    risk["sizing_mode"] = "percent"
    risk["risk_pct"] = float(ex["risk_pct"])
    risk["rr_fixed"] = float(ex["rr_fixed"])
    risk["max_bars"] = int(ex["time_stop_bars"])
    risk["maker_tp"] = True
    risk["max_open_trades"] = 1
    risk["use_live_commission_rate"] = False
    bt_cfg["early_catcher"] = {
        "strategy": f"ephemeral:{clean_pb['playbook_id']}",
        "entry_mode": ex["entry_mode"],
        "retest_ttl_bars": int(ex["retest_ttl_bars"]),
        "time_stop_bars": int(ex["time_stop_bars"]),
        "rr_fixed": float(ex["rr_fixed"]),
        "max_fee_to_r_pct": float(ex["max_fee_to_r_pct"]),
        "maker_fill_penetration_pct": 0.05 if ex["entry_mode"] == "maker_retest" else 0.0,
    }

    try:
        df_e, df_h1, df_h2, _ = sweep.load_dataset(bt_cfg, days=s_days, need_btc=False, refresh=False, exec_tf=tf)
        res = backtester.run_backtest(df_e, df_h1, df_h2, bt_cfg, None)
        s_pf = round(float(res.get("pf", 0.0)), 2)
        s_n = int(res.get("n", 0))
        s_dd = round(float(res.get("max_eq_dd_pct", res.get("max_dd_pct", 0.0))), 1)
        s_fee = round(float(res.get("fee_pct_of_gross", 0.0)), 1)
        s_net = round(float(res.get("net", 0.0)), 2)
        passed = (s_pf >= eph_cfg["min_stress_pf"]) and (s_n >= eph_cfg["min_stress_trades"])
        return {
            "stress_days": s_days,
            "stress_pf": s_pf,
            "stress_n": s_n,
            "stress_dd": s_dd,
            "stress_fee_pct": s_fee,
            "stress_net": s_net,
            "stress_verdict": "PASS_STRESS" if passed else "REJECT_STRESS",
        }
    except Exception as e:
        return {
            "stress_days": s_days,
            "stress_pf": 0.0,
            "stress_n": 0,
            "stress_dd": 0.0,
            "stress_fee_pct": 0.0,
            "stress_net": 0.0,
            "stress_verdict": "REJECT_STRESS",
            "stress_error": str(e)[:120],
        }


def load_proposals(path: str | None = None) -> list[dict[str, Any]]:
    data = state_io.load_json_safe(path or PROPOSALS_FILE, {"proposals": []})
    items = data.get("proposals")
    return list(items) if isinstance(items, list) else []


def get_proposal(proposal_id: str, path: str | None = None) -> dict[str, Any] | None:
    pid = str(proposal_id or "").strip()
    for p in load_proposals(path):
        if str(p.get("proposal_id")) == pid:
            return p
    return None


def mark_proposal_status(proposal_id: str, status: str, path: str | None = None) -> bool:
    target = path or PROPOSALS_FILE
    items = load_proposals(target)
    found = False
    for p in items:
        if str(p.get("proposal_id")) == str(proposal_id):
            p["status"] = str(status)
            found = True
    if found:
        state_io.atomic_write_json(target, {"proposals": items[-MAX_PROPOSALS:]})
    return found


def generate_tactical_report(
    cfg: dict[str, Any] | None = None,
    adapter: adapters.MarketAdapter | None = None,
    run_stress: bool = True,
    proposals_path: str | None = None,
) -> dict[str, Any]:
    """Full pipeline: Weather Context -> Gemini Proposal (fail-open fallback) -> 60d Stress Gate -> Persist."""
    base_cfg = cfg or {}
    ctx = build_market_weather_context(base_cfg, adapter=adapter)

    ai_out = ai_analyst.generate_tactical_proposal(ctx, base_cfg)
    if not ai_out or not ai_out.get("playbooks"):
        ai_out = build_deterministic_tactical_proposal(ctx, base_cfg)

    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    target_path = proposals_path or PROPOSALS_FILE
    existing = load_proposals(target_path)

    wrapped_proposals: list[dict[str, Any]] = []
    for pb in (ai_out.get("playbooks") or [])[:2]:
        try:
            clean_pb = ephemeral_engine.validate_playbook(pb)
        except Exception:
            continue
        stress = run_stress_gate(clean_pb, base_cfg) if run_stress else {
            "stress_days": _get_eph_cfg(base_cfg)["stress_test_days"],
            "stress_pf": 0.0,
            "stress_n": 0,
            "stress_dd": 0.0,
            "stress_fee_pct": 0.0,
            "stress_net": 0.0,
            "stress_verdict": "REJECT_STRESS",
        }
        prop_id = uuid.uuid4().hex[:8]
        entry = {
            "proposal_id": prop_id,
            "created_at_utc": now_iso,
            "status": "pending",
            "ai_status": ai_out.get("ai_status", "fallback"),
            "regime": ai_out.get("regime", "CHOPPY_RANGE"),
            "playbook": clean_pb,
            **stress,
        }
        wrapped_proposals.append(entry)
        existing.append(entry)

    # Cap stored proposals to last 10
    existing = existing[-MAX_PROPOSALS:]
    state_io.atomic_write_json(target_path, {"proposals": existing})

    return {
        "as_of_utc": now_iso,
        "ai_status": ai_out.get("ai_status", "fallback"),
        "regime": ai_out.get("regime", "CHOPPY_RANGE"),
        "summary": ai_out.get("summary", ""),
        "weather": ctx,
        "proposals": wrapped_proposals,
    }


def format_tactical_html(report: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    regime = str(report.get("regime") or "CHOPPY_RANGE")
    ai_lbl = "Gemini" if report.get("ai_status") == "ok" else "Fallback"
    weather = report.get("weather") or {}
    btc = weather.get("btc") or {}
    lines = [
        f"🧠 <b>AI Tactical Strategist</b> ({html.escape(ai_lbl)})",
        f"• <b>Regime:</b> <code>{html.escape(regime)}</code>",
        f"• <b>BTC:</b> <code>${btc.get('price', 0):,.0f}</code> | 4h dir={btc.get('dir_4h', 0)} (ADX <b>{btc.get('adx_4h', 0):.1f}</b>) | 1d dir={btc.get('dir_1d', 0)}",
        f"• <b>Rationale:</b> {html.escape(str(report.get('summary') or ''))}",
    ]

    kb_rows: list[list[dict[str, str]]] = []
    props = report.get("proposals") or []
    if not props:
        lines.append("\n<i>No valid tactical playbooks generated.</i>")
    for idx, p in enumerate(props, 1):
        pb = p.get("playbook") or {}
        ex = pb.get("execution") or {}
        fuses = pb.get("expiry_fuses") or {}
        ri = fuses.get("regime_invalidation") or {}
        dk = fuses.get("live_decay_kill") or {}
        sv = str(p.get("stress_verdict") or "REJECT_STRESS")
        sv_icon = "✅" if sv == "PASS_STRESS" else "⚠️"
        lines.extend([
            "",
            f"<b>{idx}. {html.escape(str(pb.get('title') or pb.get('playbook_id')))}</b> (<code>{html.escape(str(pb.get('symbol')))}</code> | <code>{html.escape(str(pb.get('exec_tf')))}</code>)",
            f"  DSL: <code>{html.escape(str(pb.get('entry_primitive')))}</code> + gate <code>{html.escape(str(pb.get('gate_primitive')))}</code> | <code>{html.escape(str(pb.get('direction')))}</code>",
            f"  Exec: <code>{html.escape(str(ex.get('entry_mode')))}</code> | risk <b>{ex.get('risk_pct')}%</b> | SL <b>{ex.get('sl_atr_mult')}x ATR</b> | RR <b>{ex.get('rr_fixed')}</b> | TS <b>{ex.get('time_stop_bars')}b</b>",
            f"  Fuses: TTL <b>{fuses.get('ttl_days')}d</b> | ADX[{ri.get('adx_4h_min', 0)}..{ri.get('adx_4h_max', 0)}]/{ri.get('min_bars', 3)}b | Decay N≥{dk.get('min_trades', 8)} PF&lt;{dk.get('min_pf_kill', 0.9)} DD&gt;{dk.get('max_dd_pct', 12)}%",
            f"  {sv_icon} <b>{p.get('stress_days', 60)}d Stress:</b> <code>{html.escape(sv)}</code> | N=<b>{p.get('stress_n', 0)}</b> | PF <b>{p.get('stress_pf', 0):.2f}</b> | DD <b>{p.get('stress_dd', 0):.1f}%</b> | Fee%Gr <b>{p.get('stress_fee_pct', 0):.1f}%</b>",
        ])
        pid = str(p.get("proposal_id"))
        sym = str(pb.get("symbol") or "BTC-USDT")
        kb_rows.append([
            {"text": "👌 Deploy Ephemeral (SHADOW)", "callback_data": f"tac:deploy:{pid}"},
        ])
        kb_rows.append([
            {"text": "📊 Chart", "callback_data": f"anom:chart:{sym}"},
            {"text": "🗑️ Dismiss", "callback_data": f"tac:dismiss:{pid}"},
        ])
    kb_rows.append([{"text": "📚 /playbooks", "callback_data": "pb:active"}])
    return "\n".join(lines), {"inline_keyboard": kb_rows}

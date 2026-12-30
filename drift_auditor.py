"""
Weekly Drift & Autopsy Auditor (Strictly Read-Only Advisory).

Computes live rolling metrics per (symbol, strategy, exec_tf) from trades.csv & shadow_signals.csv,
flags HEALTHY | WATCH_DRIFT | EDGE_DECAY deterministically, and optionally enriches with a
concise Gemini diagnostic summary (deterministic fail-open fallback when offline).

NEVER modifies config.json, SL/TP orders, or pod modes.
"""

from __future__ import annotations

import csv
import html
import os
from datetime import datetime, timezone
from typing import Any

import ai_analyst
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE = os.path.join(BASE_DIR, "trades.csv")
SHADOW_FILE = os.path.join(BASE_DIR, "shadow_signals.csv")
AUDIT_STATE_FILE = os.path.join(BASE_DIR, "drift_audit_state.json")


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v in (None, ""):
            return default
        return float(v)
    except Exception:
        return default


def _read_csv_rows(path: str) -> list[dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def _classify_pod_drift(metrics: dict[str, Any], baseline: dict[str, Any]) -> tuple[str, list[str]]:
    n = int(metrics.get("n_trades", 0))
    pf = float(metrics.get("live_pf", 0.0))
    dd = float(metrics.get("max_dd_pct", 0.0))
    fee_pct = float(metrics.get("fee_pct_gross", 0.0))
    base_pf = float(baseline.get("expected_pf", 1.25))
    min_n = int(baseline.get("min_trades", 5))
    reasons: list[str] = []

    if n < min_n:
        return "HEALTHY", [f"warming_up ({n}/{min_n} closed trades)"]

    if pf < 0.85 or dd >= 18.0:
        if pf < 0.85:
            reasons.append(f"live_pf {pf:.2f} < 0.85")
        if dd >= 18.0:
            reasons.append(f"max_dd {dd:.1f}% >= 18.0%")
        return "EDGE_DECAY", reasons

    if pf < max(1.0, base_pf * 0.80) or dd >= 12.0 or fee_pct >= 35.0:
        if pf < max(1.0, base_pf * 0.80):
            reasons.append(f"pf_drift {pf:.2f} vs base {base_pf:.2f}")
        if dd >= 12.0:
            reasons.append(f"elevated_dd {dd:.1f}%")
        if fee_pct >= 35.0:
            reasons.append(f"high_fee_drag {fee_pct:.1f}%")
        return "WATCH_DRIFT", reasons

    return "HEALTHY", ["within_baseline"]


def run_drift_audit(
    cfg: dict[str, Any] | None = None,
    symbol_filter: str | None = None,
    trades_csv: str | None = None,
    shadow_csv: str | None = None,
    use_ai: bool = True,
) -> dict[str, Any]:
    """Read-only drift audit grouped by (symbol, strategy, exec_tf)."""
    base_cfg = cfg or {}
    pairs_cfg = base_cfg.get("pairs") if isinstance(base_cfg.get("pairs"), dict) else {}
    base_cap = max(float(((base_cfg.get("risk") or {}).get("initial_capital", 50.0)) or 50.0), 1.0)
    sym_f = str(symbol_filter or "").upper().strip() or None

    t_rows = _read_csv_rows(trades_csv or TRADES_FILE)
    s_rows = _read_csv_rows(shadow_csv or SHADOW_FILE)

    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def _ingest(rows: list[dict[str, Any]], source_lbl: str) -> None:
        for r in rows:
            sym = str(r.get("symbol") or "").upper().strip()
            if not sym:
                continue
            if sym_f and sym != sym_f:
                continue
            p_info = pairs_cfg.get(sym) if isinstance(pairs_cfg.get(sym), dict) else {}
            strat = str(r.get("strategy") or r.get("brain") or p_info.get("strategy") or "v6.1").strip()
            exec_tf = str(r.get("exec_tf") or p_info.get("exec_tf") or "15m").strip()
            key = (sym, strat, exec_tf, source_lbl)
            g = grouped.setdefault(key, {
                "symbol": sym,
                "strategy": strat,
                "exec_tf": exec_tf,
                "book": source_lbl,
                "total_signals": 0,
                "filled_signals": 0,
                "closed_rows": [],
            })
            st = str(r.get("status") or "").upper()
            g["total_signals"] += 1
            if st not in ("TTL_EXPIRED", "POSTONLY_REJECTED"):
                g["filled_signals"] += 1
            if st not in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED", ""):
                g["closed_rows"].append(r)

    _ingest(t_rows, "VST/LIVE")
    _ingest(s_rows, "SHADOW")

    pods: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        g = grouped[key]
        closed = g["closed_rows"]
        n = len(closed)
        wins = 0
        gw = gl = net = fees = r_sum = cum = peak = max_dd = 0.0
        slip_vals: list[float] = []
        for r in closed:
            pnl = _f(r.get("pnl_usd"))
            rm = _f(r.get("r_multiple"))
            fee = _f(r.get("fees_usd"))
            slip = r.get("slippage_bps")
            if slip not in (None, ""):
                slip_vals.append(_f(slip))
            net += pnl
            fees += fee
            r_sum += rm
            if pnl > 0:
                wins += 1
                gw += pnl
            elif pnl < 0:
                gl += -pnl
            cum += pnl
            peak = max(peak, cum)
            dd_p = ((peak - cum) / max(base_cap + peak, 1.0)) * 100.0
            max_dd = max(max_dd, dd_p)

        live_pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)
        wr = (wins / n * 100.0) if n > 0 else 0.0
        avg_r = (r_sum / n) if n > 0 else 0.0
        fill_rate = (g["filled_signals"] / max(g["total_signals"], 1)) * 100.0
        fee_pct_gr = (fees / gw * 100.0) if gw > 0 else (0.0 if fees <= 0 else 999.0)
        avg_slip = (sum(slip_vals) / len(slip_vals)) if slip_vals else 0.0

        p_info = pairs_cfg.get(g["symbol"]) if isinstance(pairs_cfg.get(g["symbol"]), dict) else {}
        baseline = {
            "expected_pf": float(p_info.get("expected_pf", 1.25) or 1.25),
            "min_trades": int(p_info.get("audit_min_trades", 5) or 5),
        }
        metrics = {
            "symbol": g["symbol"],
            "strategy": g["strategy"],
            "exec_tf": g["exec_tf"],
            "book": g["book"],
            "n_trades": n,
            "win_rate": round(wr, 1),
            "live_pf": round(live_pf, 2),
            "avg_r": round(avg_r, 3),
            "fill_rate": round(fill_rate, 1),
            "fee_pct_gross": round(fee_pct_gr, 1),
            "avg_slippage_bps": round(avg_slip, 2),
            "max_dd_pct": round(max_dd, 1),
            "net_pnl": round(net, 2),
            "baseline_pf": baseline["expected_pf"],
        }
        status, reasons = _classify_pod_drift(metrics, baseline)
        metrics["status"] = status
        metrics["reasons"] = reasons
        pods.append(metrics)

    ai_summary = (
        ai_analyst.generate_drift_audit(pods, base_cfg)
        if (use_ai and pods)
        else {"ai_status": "fallback", "summary": "Advisory audit complete — no closed pod trades matched filter." if not pods else "Deterministic audit complete."}
    )
    return {
        "as_of_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "symbol_filter": sym_f,
        "pods": pods,
        "ai_status": ai_summary.get("ai_status", "fallback"),
        "summary": ai_summary.get("summary", ""),
    }


def should_run_weekly_audit(now_utc: datetime | None = None, state_path: str | None = None) -> bool:
    """True once per week on Sunday >= 00:15 UTC."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if now.weekday() != 6 or (now.hour == 0 and now.minute < 15):
        return False
    week_key = now.strftime("%Y-W%W")
    path = state_path or AUDIT_STATE_FILE
    st = state_io.load_json_safe(path, {"last_week": ""})
    if st.get("last_week") == week_key:
        return False
    st["last_week"] = week_key
    state_io.atomic_write_json(path, st)
    return True


def format_drift_audit_html(report: dict[str, Any]) -> str:
    pods = report.get("pods") or []
    src = "Gemini" if report.get("ai_status") == "ok" else "Fallback"
    hdr_f = f" ({html.escape(report['symbol_filter'])})" if report.get("symbol_filter") else ""
    lines = [f"🩺 <b>Weekly Drift &amp; Autopsy Audit{hdr_f}</b> ({src})"]
    if not pods:
        lines.append("• <i>No matching pod records found in trades.csv / shadow_signals.csv.</i>")
    for p in pods:
        st = str(p.get("status") or "HEALTHY")
        icon = "✅" if st == "HEALTHY" else ("⚠️" if st == "WATCH_DRIFT" else "🚨")
        lines.append(
            f"\n{icon} <b>{html.escape(p['symbol'])}</b> [<code>{html.escape(p['book'])}</code> | <code>{html.escape(p['strategy'])}</code> | <code>{html.escape(p['exec_tf'])}</code>] → <b>{st}</b>\n"
            f"  N=<b>{p['n_trades']}</b> | WR <b>{p['win_rate']:.1f}%</b> | PF <b>{min(p['live_pf'], 99.0):.2f}</b> | AvgR <b>{p['avg_r']:+.2f}</b> | Net <b>${p['net_pnl']:+.2f}</b>\n"
            f"  Fill <b>{p['fill_rate']:.1f}%</b> | Fee%Gr <b>{min(p['fee_pct_gross'], 999.0):.1f}%</b> | Slip <b>{p['avg_slippage_bps']:.1f}bp</b> | DD <b>{p['max_dd_pct']:.1f}%</b>\n"
            f"  <i>{html.escape(', '.join(p.get('reasons') or []))}</i>"
        )
    if report.get("summary"):
        lines.append(f"\n<b>Advisory Note:</b> {html.escape(str(report['summary']))}")
    lines.append("<i>Read-only diagnostic — never alters config, SL/TP, or pod modes.</i>")
    return "\n".join(lines)

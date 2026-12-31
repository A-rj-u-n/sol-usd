"""
Phase 2 Ghost Mode — Pure-Python Counterfactual Gate Tracker (ZERO Pandas, low RAM).

Tracks valid signals blocked by SHIELD, BUCKET_CAP, CHOP, FeeGate, or MAX_POS using
closed-bar OHLC from the main scan loop (zero extra API calls) and logs resolved
counterfactual trades with BingX Perpetual Futures VIP 0 fees to shadow_signals.csv.
"""

from __future__ import annotations

import csv
import html
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_GHOST_CSV = os.path.join(BASE_DIR, "shadow_signals.csv")
MAX_OPEN_GHOSTS = 50
MAKER_FEE_RATE = 0.0002  # 0.02% VIP 0 maker (limit entry / TP)
TAKER_FEE_RATE = 0.0005  # 0.05% VIP 0 taker (SL / TIMEOUT)

GHOST_COLUMNS = [
    "ghost_id",
    "opened_ts",
    "closed_ts",
    "symbol",
    "timeframe",
    "strategy",
    "block_reason",
    "block_detail",
    "side",
    "entry_px",
    "sl_px",
    "tp_px",
    "exit_px",
    "risk_usd",
    "outcome",
    "bars_held",
    "gross_r",
    "fee_r",
    "net_r",
    "net_pnl_usd",
    "mfe_r",
    "mae_r",
    "regime_4h",
]


def _parse_ts_sec(val: Any) -> float | None:
    if val in (None, ""):
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return (v / 1000.0) if v > 1e11 else v
    s = str(val).strip()
    if not s:
        return None
    try:
        v = float(s)
        return (v / 1000.0) if v > 1e11 else v
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _compute_vip0_metrics(side: str, entry_px: float, sl_px: float, exit_px: float, risk_usd: float, outcome: str) -> dict[str, float]:
    sl_dist = abs(entry_px - sl_px)
    if sl_dist <= 0.0 or risk_usd <= 0.0 or entry_px <= 0.0:
        return {"gross_r": 0.0, "fee_r": 0.0, "net_r": 0.0, "net_pnl_usd": 0.0}
    sgn = 1.0 if str(side).upper() == "LONG" else -1.0
    gross_r = (sgn * (exit_px - entry_px)) / sl_dist
    exit_fee_rate = MAKER_FEE_RATE if outcome == "TP_HIT" else TAKER_FEE_RATE
    # qty = risk_usd / sl_dist -> fee_r = (entry_px * maker + exit_px * exit_rate) / sl_dist
    fee_r = ((entry_px * MAKER_FEE_RATE) + (exit_px * exit_fee_rate)) / sl_dist
    net_r = gross_r - fee_r
    net_pnl_usd = net_r * risk_usd
    return {
        "gross_r": round(gross_r, 4),
        "fee_r": round(fee_r, 4),
        "net_r": round(net_r, 4),
        "net_pnl_usd": round(net_pnl_usd, 4),
    }


def _append_ghost_row(csv_path: str, row: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(csv_path)) or "."
    os.makedirs(parent, exist_ok=True)
    need_header = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GHOST_COLUMNS, extrasaction="ignore")
        if need_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in GHOST_COLUMNS})
        f.flush()


def spawn_ghost(
    state: dict[str, Any],
    symbol: str,
    timeframe: str,
    strategy: str,
    block_reason: str,
    block_detail: str,
    side: str,
    entry_px: float,
    sl_px: float,
    tp_px: float,
    risk_usd: float,
    regime_4h: str = "TREND",
    opened_ts: Any = None,
    max_open_ghosts: int = MAX_OPEN_GHOSTS,
    bot_state_path: str | None = None,
) -> dict[str, Any] | None:
    """
    Registers a new counterfactual ghost trade in state['open_ghosts'].
      - Dedupes: max 1 active ghost per (symbol, strategy, side, block_reason).
      - Hard cap: max_open_ghosts (default 50).
      - Flushes state atomically via state_io.save_state().
    """
    sym_u = str(symbol or "").upper().strip()
    strat_s = str(strategy or "v6.1").strip()
    side_u = str(side or "").upper().strip()
    reason_u = str(block_reason or "").upper().strip()
    ent = float(entry_px or 0.0)
    sl = float(sl_px or 0.0)
    tp = float(tp_px or 0.0)
    r_usd = float(risk_usd or 0.0)

    if not sym_u or side_u not in ("LONG", "SHORT") or ent <= 0.0 or sl <= 0.0 or abs(ent - sl) <= 0.0 or r_usd <= 0.0:
        return None

    open_list = state.setdefault("open_ghosts", [])
    if not isinstance(open_list, list):
        open_list = []
        state["open_ghosts"] = open_list

    if len(open_list) >= max(1, int(max_open_ghosts)):
        return None

    dedupe_key = (sym_u, strat_s, side_u, reason_u)
    for g in open_list:
        if not isinstance(g, dict):
            continue
        gk = (
            str(g.get("symbol") or "").upper(),
            str(g.get("strategy") or ""),
            str(g.get("side") or "").upper(),
            str(g.get("block_reason") or "").upper(),
        )
        if gk == dedupe_key:
            return None

    ghost = {
        "ghost_id": f"gh_{uuid.uuid4().hex[:10]}",
        "opened_ts": opened_ts if opened_ts is not None else int(time.time() * 1000),
        "symbol": sym_u,
        "timeframe": str(timeframe or "15m").lower(),
        "strategy": strat_s,
        "block_reason": reason_u,
        "block_detail": str(block_detail or "")[:160],
        "side": side_u,
        "entry_px": ent,
        "sl_px": sl,
        "tp_px": tp,
        "risk_usd": r_usd,
        "regime_4h": str(regime_4h or "TREND"),
        "bars_held": 0,
        "mfe_r": 0.0,
        "mae_r": 0.0,
        "last_bar_ts": opened_ts if isinstance(opened_ts, (int, float)) else 0,
    }
    open_list.append(ghost)
    state_io.save_state(state, path=bot_state_path)
    return ghost


def update_ghosts(
    state: dict[str, Any],
    symbol: str,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    bar_ts: Any,
    csv_path: str = "shadow_signals.csv",
    max_bars: int = 48,
    bot_state_path: str | None = None,
) -> list[dict[str, Any]]:
    """
    Evaluates open ghosts for `symbol` on a single closed bar OHLC (zero extra API calls).
    Conservative tie-breaker: same-bar SL + TP always resolves as SL_HIT.
    """
    open_list = state.get("open_ghosts")
    if not isinstance(open_list, list) or not open_list:
        return []

    sym_u = str(symbol or "").upper().strip()
    hi = float(bar_high)
    lo = float(bar_low)
    cl = float(bar_close)
    resolved: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    mutated = False

    for g in open_list:
        if not isinstance(g, dict) or str(g.get("symbol") or "").upper() != sym_u:
            remaining.append(g)
            continue

        # Skip evaluating the exact bar the ghost was opened on (and prevent duplicate grading of same bar_ts)
        if isinstance(bar_ts, (int, float)) and g.get("last_bar_ts") == bar_ts:
            remaining.append(g)
            continue

        ent = float(g["entry_px"])
        sl = float(g["sl_px"])
        tp = float(g["tp_px"])
        r_usd = float(g["risk_usd"])
        side_u = str(g["side"]).upper()
        is_long = side_u == "LONG"
        sl_dist = abs(ent - sl)
        if sl_dist <= 0.0:
            mutated = True
            continue

        g["bars_held"] = int(g.get("bars_held", 0) or 0) + 1
        g["last_bar_ts"] = bar_ts
        mutated = True

        fav_r = ((hi - ent) if is_long else (ent - lo)) / sl_dist
        adv_r = ((ent - lo) if is_long else (hi - ent)) / sl_dist
        g["mfe_r"] = round(max(float(g.get("mfe_r", 0.0) or 0.0), fav_r), 4)
        g["mae_r"] = round(max(float(g.get("mae_r", 0.0) or 0.0), adv_r), 4)

        sl_hit = (lo <= sl) if is_long else (hi >= sl)
        tp_hit = (hi >= tp) if is_long else (lo <= tp)

        outcome: str | None = None
        exit_px: float = cl
        if sl_hit and tp_hit:
            # Conservative tie-breaker: ALWAYS SL_HIT
            outcome = "SL_HIT"
            exit_px = sl
        elif sl_hit:
            outcome = "SL_HIT"
            exit_px = sl
        elif tp_hit:
            outcome = "TP_HIT"
            exit_px = tp
        elif g["bars_held"] >= int(max_bars):
            outcome = "TIMEOUT"
            exit_px = cl

        if outcome is None:
            remaining.append(g)
            continue

        m = _compute_vip0_metrics(side_u, ent, sl, exit_px, r_usd, outcome)
        row = {
            "ghost_id": g["ghost_id"],
            "opened_ts": g["opened_ts"],
            "closed_ts": bar_ts,
            "symbol": sym_u,
            "timeframe": g.get("timeframe", "15m"),
            "strategy": g.get("strategy", "v6.1"),
            "block_reason": g.get("block_reason", ""),
            "block_detail": g.get("block_detail", ""),
            "side": side_u,
            "entry_px": ent,
            "sl_px": sl,
            "tp_px": tp,
            "exit_px": exit_px,
            "risk_usd": r_usd,
            "outcome": outcome,
            "bars_held": g["bars_held"],
            "gross_r": m["gross_r"],
            "fee_r": m["fee_r"],
            "net_r": m["net_r"],
            "net_pnl_usd": m["net_pnl_usd"],
            "mfe_r": g["mfe_r"],
            "mae_r": g["mae_r"],
            "regime_4h": g.get("regime_4h", "TREND"),
        }
        _append_ghost_row(csv_path, row)
        resolved.append(row)

    state["open_ghosts"] = remaining
    if mutated:
        state_io.save_state(state, path=bot_state_path)
    return resolved


def summarize_ghosts(
    csv_path: str = "shadow_signals.csv",
    days: int = 30,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """
    Pure-Python csv.DictReader aggregation over the last `days` grouped by block_reason.
    Sign convention:
      saved_usd = -sum(net_pnl_usd)  (positive = gate saved money by blocking losers)
      saved_r   = -sum(net_r)        (negative = gate cost money by blocking winners)
    """
    now = float(now_ts if now_ts is not None else time.time())
    cutoff = now - max(1, int(days)) * 86_400.0
    if not csv_path or not os.path.exists(csv_path):
        return {"days": int(days), "total_count": 0, "net_saved_usd": 0.0, "net_saved_r": 0.0, "by_reason": {}}

    by_reason: dict[str, dict[str, Any]] = {}
    total_n = 0
    total_pnl = 0.0
    total_r = 0.0

    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                reason = str(r.get("block_reason") or "").strip().upper()
                outcome = str(r.get("outcome") or "").strip().upper()
                if not reason or not outcome:
                    # Gracefully skip non-ghost legacy shadow rows if mixed in shadow_signals.csv
                    continue
                closed_sec = _parse_ts_sec(r.get("closed_ts"))
                if closed_sec is not None and closed_sec < cutoff:
                    continue
                try:
                    pnl = float(r.get("net_pnl_usd") or 0.0)
                    nr = float(r.get("net_r") or 0.0)
                except ValueError:
                    continue

                b = by_reason.setdefault(reason, {
                    "count": 0,
                    "wins": 0,
                    "losses": 0,
                    "sum_net_pnl_usd": 0.0,
                    "sum_net_r": 0.0,
                })
                b["count"] += 1
                if pnl > 0:
                    b["wins"] += 1
                elif pnl < 0:
                    b["losses"] += 1
                b["sum_net_pnl_usd"] += pnl
                b["sum_net_r"] += nr
                total_n += 1
                total_pnl += pnl
                total_r += nr
    except Exception:
        return {"days": int(days), "total_count": 0, "net_saved_usd": 0.0, "net_saved_r": 0.0, "by_reason": {}}

    out_reasons: dict[str, dict[str, Any]] = {}
    for reason, b in sorted(by_reason.items()):
        out_reasons[reason] = {
            "count": b["count"],
            "wins": b["wins"],
            "losses": b["losses"],
            "saved_usd": round(-b["sum_net_pnl_usd"], 2),
            "saved_r": round(-b["sum_net_r"], 2),
        }

    return {
        "days": int(days),
        "total_count": total_n,
        "net_saved_usd": round(-total_pnl, 2),
        "net_saved_r": round(-total_r, 2),
        "by_reason": out_reasons,
    }


def format_ghost_audit_html(summary: dict[str, Any]) -> str:
    days = int(summary.get("days", 30))
    total = int(summary.get("total_count", 0))
    lines = [f"\n\n👻 <b>Ghost Mode Counterfactuals (Last {days}d)</b>"]
    if total == 0:
        lines.append("• <i>No resolved ghost counterfactuals recorded yet.</i>")
        return "\n".join(lines)

    for reason, b in (summary.get("by_reason") or {}).items():
        su = float(b.get("saved_usd", 0.0))
        sr = float(b.get("saved_r", 0.0))
        lbl = f"Saved +${su:.2f}" if su >= 0 else f"Cost -${abs(su):.2f}"
        lines.append(
            f"• <code>{html.escape(reason)}</code>: <b>{b['count']}</b> ({b['wins']}W/{b['losses']}L) | "
            f"<b>{lbl}</b> ({sr:+.2f}R)"
        )
    net_u = float(summary.get("net_saved_usd", 0.0))
    net_r = float(summary.get("net_saved_r", 0.0))
    net_lbl = f"+${net_u:.2f}" if net_u >= 0 else f"-${abs(net_u):.2f}"
    lines.append(f"• <b>Net Gate Value:</b> <b>{net_lbl}</b> ({net_r:+.2f}R across {total} ghost(s))")
    return "\n".join(lines)

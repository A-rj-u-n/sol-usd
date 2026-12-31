"""
Phase 4C — Off-VM Nightly Mutation Lab (Standalone CLI + Importable Module).

Designed to run offline on a local laptop against synced CSVs & .cache/klines/.
NEVER modifies live config.json, bot_state.json, execution.py, or tracker.py.
Outputs winning research candidates to .cache/mutations/{symbol}_{ts}.json only.
"""

from __future__ import annotations

import argparse
import csv
import glob
import html
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests

import ai_analyst
import analog_search
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASE_PARAMS = {
    "atr_rank_lo": 15.0,
    "adx_min": 18.0,
    "rr_fixed": 2.0,
    "time_stop_bars": 48,
    "max_fee_to_r_pct": 15.0,
}

# Hard safety clamps enforced regardless of LLM output
PARAM_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "atr_rank_lo": (10.0, 60.0, False),
    "adx_min": (15.0, 35.0, False),
    "rr_fixed": (1.5, 4.0, False),
    "time_stop_bars": (12.0, 96.0, True),
    "max_fee_to_r_pct": (5.0, 25.0, False),
}

MAKER_FEE_RATE = 0.0002  # 0.02% VIP 0 maker (limit entry / TP)
TAKER_FEE_RATE = 0.0005  # 0.05% VIP 0 taker (SL / TIMEOUT)


def clamp_params(raw_params: dict[str, Any] | None, base_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merges raw_params over base_params and enforces hard numeric safety bounds."""
    out = dict(DEFAULT_BASE_PARAMS)
    if isinstance(base_params, dict):
        for k, v in base_params.items():
            if k in PARAM_BOUNDS:
                out[k] = v
    if isinstance(raw_params, dict):
        for k, v in raw_params.items():
            if k in PARAM_BOUNDS:
                out[k] = v
    for k, (lo, hi, is_int) in PARAM_BOUNDS.items():
        try:
            x = float(out[k])
        except Exception:
            x = float(DEFAULT_BASE_PARAMS[k])
        x = max(lo, min(hi, x))
        out[k] = int(round(x)) if is_int else round(x, 2)
    return out


def find_worst_cluster(
    trades_csv: str = "trades.csv",
    shadow_csv: str = "shadow_signals.csv",
    min_samples: int = 3,
    symbol_filter: str | None = None,
) -> dict[str, Any] | None:
    """
    Combines closed trades and resolved ghosts; groups by (symbol, strategy, regime_4h)
    and returns the worst losing cluster by total net_r (or None if none qualify).
    """
    sym_f = str(symbol_filter or "").upper().strip() or None
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}

    for path in (trades_csv, shadow_csv):
        if not path or not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    st = str(r.get("status") or r.get("outcome") or "").upper().strip()
                    if st in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED", ""):
                        continue
                    sym = str(r.get("symbol") or "").upper().strip()
                    if not sym:
                        continue
                    if sym_f and sym != sym_f:
                        continue
                    strat = str(r.get("strategy") or r.get("brain") or "v6.1").strip()
                    reg4 = str(r.get("regime_4h") or r.get("regime") or "TREND").upper().strip()
                    raw_r = r.get("net_r") if r.get("net_r") not in (None, "") else r.get("r_multiple")
                    try:
                        nr = float(raw_r)
                    except (TypeError, ValueError):
                        continue
                    g = groups.setdefault((sym, strat, reg4), {
                        "symbol": sym,
                        "strategy": strat,
                        "regime_4h": reg4,
                        "count": 0,
                        "wins": 0,
                        "losses": 0,
                        "total_net_r": 0.0,
                    })
                    g["count"] += 1
                    g["total_net_r"] += nr
                    if nr > 0:
                        g["wins"] += 1
                    elif nr < 0:
                        g["losses"] += 1
        except Exception:
            continue

    candidates = [g for g in groups.values() if g["count"] >= max(1, int(min_samples)) and g["total_net_r"] < 0.0]
    if not candidates:
        return None
    candidates.sort(key=lambda g: g["total_net_r"])
    worst = dict(candidates[0])
    worst["total_net_r"] = round(worst["total_net_r"], 3)
    worst["avg_net_r"] = round(worst["total_net_r"] / max(1, worst["count"]), 3)
    return worst


def _heuristic_mutations(base_params: dict[str, Any]) -> list[dict[str, Any]]:
    bp = clamp_params(base_params)
    return [
        {
            "name": "tighter_time_stop",
            "rationale": "Cut stagnant trades earlier to reduce adverse drift and timeout fees.",
            "params": clamp_params({"time_stop_bars": max(12, int(bp["time_stop_bars"] * 0.65))}, bp),
        },
        {
            "name": "higher_adx_atr_floor",
            "rationale": "Filter low-volatility chop by raising ADX and ATR percentile floors.",
            "params": clamp_params({"adx_min": bp["adx_min"] + 5.0, "atr_rank_lo": bp["atr_rank_lo"] + 15.0}, bp),
        },
        {
            "name": "stricter_rr_and_fee",
            "rationale": "Demand higher reward-to-risk and tighter fee-to-risk clearance.",
            "params": clamp_params({"rr_fixed": bp["rr_fixed"] + 0.5, "max_fee_to_r_pct": max(5.0, bp["max_fee_to_r_pct"] - 4.0)}, bp),
        },
    ]


def propose_mutations(
    cluster: dict[str, Any],
    base_params: dict[str, Any] | None = None,
    llm_client: Callable[[str], Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Proposes 3 bounded structural mutations via Gemini strict JSON, with hard clamping
    and deterministic heuristic fallback on any error/timeout/invalid JSON.
    """
    bp = clamp_params(base_params)
    fallback = _heuristic_mutations(bp)

    prompt = (
        "You are an offline quant researcher proposing 3 bounded parameter mutations for the worst losing cluster.\n"
        f"Worst Cluster: {json.dumps(cluster)}\n"
        f"Base Params: {json.dumps(bp)}\n"
        "Hard Bounds: atr_rank_lo [10..60], adx_min [15..35], rr_fixed [1.5..4.0], "
        "time_stop_bars [12..96], max_fee_to_r_pct [5.0..25.0].\n"
        'Return ONLY JSON array of 3 objects: [{"name":"mut1","rationale":"...","params":{...}}]'
    )
    try:
        raw: Any = None
        if llm_client is not None:
            raw = llm_client(prompt)
        else:
            ai_analyst.load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key:
                return fallback
            model = ((cfg or {}).get("shock_and_ai") or {}).get("gemini_model", "gemini-3.5-flash-lite")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            r = requests.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": 512}},
                timeout=10.0,
            )
            if not r.ok:
                return fallback
            raw = ai_analyst._extract_json_text(r.json())

        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, list) or not raw:
            return fallback

        cleaned: list[dict[str, Any]] = []
        for idx, item in enumerate(raw[:3]):
            if not isinstance(item, dict) or not isinstance(item.get("params"), dict):
                continue
            name = str(item.get("name") or f"mut{idx + 1}").strip()[:32]
            rat = ai_analyst.trim_summary(str(item.get("rationale") or "LLM mutation"), 160)
            cleaned.append({
                "name": name,
                "rationale": rat,
                "params": clamp_params(item["params"], bp),
            })
        return cleaned if len(cleaned) == 3 else fallback
    except Exception:
        return fallback


def evaluate_mutation_oos(
    df_or_bars: pd.DataFrame | list[dict[str, Any]] | np.ndarray,
    base_params: dict[str, Any] | None,
    mut_params: dict[str, Any] | None,
    split_ratio: float = 0.7,
) -> dict[str, Any]:
    """
    Fast vectorized/NumPy OOS walk-forward evaluation on the trailing (1 - split_ratio) slice.
    Strictly zero lookahead; applies BingX VIP 0 fees (0.02% maker / 0.05% taker) and
    conservative same-bar SL_HIT tie-breaker.
    """
    if isinstance(df_or_bars, pd.DataFrame):
        df = df_or_bars.copy().reset_index(drop=True)
    elif isinstance(df_or_bars, list):
        df = pd.DataFrame(df_or_bars)
    else:
        return {"oos_net_r": 0.0, "oos_max_dd_pct": 0.0, "oos_profit_factor": 0.0, "oos_trades": 0, "win_rate": 0.0}

    n = len(df)
    if n < 80 or not {"open", "high", "low", "close", "volume"}.issubset(df.columns):
        return {"oos_net_r": 0.0, "oos_max_dd_pct": 0.0, "oos_profit_factor": 0.0, "oos_trades": 0, "win_rate": 0.0}

    p = clamp_params(mut_params, base_params)
    sr = max(0.2, min(0.95, float(split_ratio)))
    oos_start = max(55, int(n * sr))
    if oos_start >= n - 2:
        return {"oos_net_r": 0.0, "oos_max_dd_pct": 0.0, "oos_profit_factor": 0.0, "oos_trades": 0, "win_rate": 0.0}

    X, atr = analog_search.compute_feature_matrix(df, tf="15m")
    adx_arr = X[:, 0]
    atr_rank_arr = X[:, 1]
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy(dtype=np.float64)
    prev_hi = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy(dtype=np.float64)
    prev_lo = pd.Series(l).rolling(20, min_periods=20).min().shift(1).to_numpy(dtype=np.float64)

    adx_min = float(p["adx_min"])
    atr_lo = float(p["atr_rank_lo"])
    rr_fixed = float(p["rr_fixed"])
    ts_bars = int(p["time_stop_bars"])
    max_f2r_pct = float(p["max_fee_to_r_pct"])

    trade_rs: list[float] = []
    i = oos_start
    while i < n - 1:
        a = float(atr[i])
        px = float(c[i])
        if a <= 0.0 or px <= 0.0 or np.isnan(prev_hi[i]) or np.isnan(prev_lo[i]):
            i += 1
            continue
        if float(adx_arr[i]) < adx_min or float(atr_rank_arr[i]) < atr_lo:
            i += 1
            continue

        side = ""
        if h[i] > prev_hi[i] and px > ema50[i]:
            side = "LONG"
        elif l[i] < prev_lo[i] and px < ema50[i]:
            side = "SHORT"
        if not side:
            i += 1
            continue

        sl_dist = 1.5 * a
        sl_pct = sl_dist / px * 100.0
        rt_fee_to_r_pct = ((MAKER_FEE_RATE + MAKER_FEE_RATE) * 100.0) / max(sl_pct, 1e-9) * 100.0
        if rt_fee_to_r_pct > max_f2r_pct:
            i += 1
            continue

        is_long = side == "LONG"
        sgn = 1.0 if is_long else -1.0
        sl = px - sgn * sl_dist
        tp = px + sgn * (rr_fixed * sl_dist)
        end_j = min(n, i + 1 + ts_bars)
        exit_px = float(c[end_j - 1])
        outcome = "TIMEOUT"
        exit_j = end_j - 1

        for j in range(i + 1, end_j):
            sl_hit = (l[j] <= sl) if is_long else (h[j] >= sl)
            tp_hit = (h[j] >= tp) if is_long else (l[j] <= tp)
            if sl_hit and tp_hit:
                outcome = "SL_HIT"
                exit_px = sl
                exit_j = j
                break
            if sl_hit:
                outcome = "SL_HIT"
                exit_px = sl
                exit_j = j
                break
            if tp_hit:
                outcome = "TP_HIT"
                exit_px = tp
                exit_j = j
                break

        gross_r = (sgn * (exit_px - px)) / sl_dist
        ex_fee_rate = MAKER_FEE_RATE if outcome == "TP_HIT" else TAKER_FEE_RATE
        fee_r = ((px * MAKER_FEE_RATE) + (exit_px * ex_fee_rate)) / sl_dist
        trade_rs.append(gross_r - fee_r)
        i = exit_j + 1

    if not trade_rs:
        return {"oos_net_r": 0.0, "oos_max_dd_pct": 0.0, "oos_profit_factor": 0.0, "oos_trades": 0, "win_rate": 0.0}

    rs = np.array(trade_rs, dtype=np.float64)
    wins = rs[rs > 0.0]
    losses = -rs[rs < 0.0]
    gw = float(np.sum(wins))
    gl = float(np.sum(losses))
    pf = (gw / gl) if gl > 0.0 else (99.0 if gw > 0.0 else 0.0)
    # Approximate % equity DD assuming 1% risk per R unit on 100 base equity
    eq_curve = 100.0 + np.cumsum(rs)
    peaks = np.maximum.accumulate(np.maximum(100.0, eq_curve))
    dd_pct = float(np.max((peaks - eq_curve) / peaks * 100.0))
    return {
        "oos_net_r": round(float(np.sum(rs)), 3),
        "oos_max_dd_pct": round(dd_pct, 2),
        "oos_profit_factor": round(pf, 2),
        "oos_trades": int(len(rs)),
        "win_rate": round(float(len(wins)) / float(len(rs)) * 100.0, 1),
    }


def _find_kline_file(symbol: str, klines_dir: str) -> str | None:
    if not os.path.isdir(klines_dir):
        return None
    matches = glob.glob(os.path.join(klines_dir, f"{symbol.upper()}_*.csv"))
    if not matches:
        return None
    matches.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return matches[0]


def format_mutation_brief(report: dict[str, Any]) -> str:
    cluster = report.get("cluster")
    if not cluster:
        return "🧬 Mutation Lab: No losing clusters met min_samples — no mutation needed."
    base = report.get("baseline") or {}
    winner = report.get("winner")
    lines = [
        f"🧬 <b>Mutation Lab: {html.escape(str(cluster['symbol']))}</b> ({html.escape(str(cluster['strategy']))} / {html.escape(str(cluster['regime_4h']))})",
        f"• Baseline OOS: <b>{base.get('oos_net_r', 0):+.2f}R</b> | DD <b>{base.get('oos_max_dd_pct', 0):.1f}%</b> | N={base.get('oos_trades', 0)}",
    ]
    if winner:
        wm = winner["metrics"]
        lines.append(
            f"• ✅ Candidate <code>{html.escape(winner['name'])}</code>: "
            f"<b>{wm['oos_net_r']:+.2f}R</b> | DD <b>{wm['oos_max_dd_pct']:.1f}%</b> | PF <b>{wm['oos_profit_factor']:.2f}</b> | N={wm['oos_trades']}"
        )
        lines.append(f"• Saved: <code>{html.escape(str(report.get('saved_path') or ''))}</code>")
    else:
        lines.append("• <i>No mutation cleared promotion gate (min_oos_trades, higher R, lower DD).</i>")
    return "\n".join(lines)


def run_mutation_lab(
    symbol: str | None = None,
    trades_csv: str = "trades.csv",
    shadow_csv: str = "shadow_signals.csv",
    klines_dir: str = ".cache/klines",
    out_dir: str = ".cache/mutations",
    min_oos_trades: int = 10,
    notify: bool = False,
    llm_client: Callable[[str], Any] | None = None,
    base_params: dict[str, Any] | None = None,
    split_ratio: float = 0.7,
    df_override: pd.DataFrame | None = None,
    send_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """
    Runs full off-VM mutation cycle: autopsy -> propose 3 mutations -> OOS evaluation ->
    save winning candidate JSON to out_dir (NEVER touches live config.json).
    """
    cluster = find_worst_cluster(trades_csv=trades_csv, shadow_csv=shadow_csv, min_samples=3, symbol_filter=symbol)
    if cluster is None:
        rep = {"ok": True, "cluster": None, "baseline": None, "mutations": [], "winner": None, "saved_path": None}
        rep["message"] = format_mutation_brief(rep)
        if notify and send_fn is not None:
            send_fn(rep["message"])
        return rep

    sym_u = str(symbol or cluster["symbol"]).upper().strip()
    bp = clamp_params(base_params)

    if df_override is not None:
        df = df_override.copy()
    else:
        kp = _find_kline_file(sym_u, klines_dir)
        if not kp:
            rep = {"ok": False, "error": f"no_klines_for_{sym_u}", "cluster": cluster, "baseline": None, "mutations": [], "winner": None, "saved_path": None}
            rep["message"] = f"🧬 Mutation Lab: No cached klines found for {html.escape(sym_u)} in {html.escape(klines_dir)}."
            return rep
        df = pd.read_csv(kp)

    baseline_metrics = evaluate_mutation_oos(df, bp, bp, split_ratio=split_ratio)
    proposals = propose_mutations(cluster, bp, llm_client=llm_client)

    evaluated: list[dict[str, Any]] = []
    qualified: list[dict[str, Any]] = []
    for mut in proposals:
        metrics = evaluate_mutation_oos(df, bp, mut["params"], split_ratio=split_ratio)
        passed = (
            metrics["oos_trades"] >= int(min_oos_trades)
            and metrics["oos_net_r"] > baseline_metrics["oos_net_r"]
            and metrics["oos_max_dd_pct"] < baseline_metrics["oos_max_dd_pct"]
        )
        entry = {**mut, "metrics": metrics, "passed_gate": passed}
        evaluated.append(entry)
        if passed:
            qualified.append(entry)

    winner = None
    saved_path = None
    if qualified:
        qualified.sort(key=lambda x: (x["metrics"]["oos_net_r"], -x["metrics"]["oos_max_dd_pct"]), reverse=True)
        winner = qualified[0]
        os.makedirs(out_dir, exist_ok=True)
        ts_str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        saved_path = os.path.join(out_dir, f"{sym_u}_{ts_str}.json")
        state_io.atomic_write_json(saved_path, {
            "symbol": sym_u,
            "generated_at_utc": ts_str,
            "cluster": cluster,
            "baseline_params": bp,
            "baseline_metrics": baseline_metrics,
            "winner": winner,
        })

    rep = {
        "ok": True,
        "cluster": cluster,
        "baseline": baseline_metrics,
        "mutations": evaluated,
        "winner": winner,
        "saved_path": saved_path,
    }
    rep["message"] = format_mutation_brief(rep)

    if notify:
        if send_fn is not None:
            send_fn(rep["message"])
        else:
            try:
                import telegram_bot
                telegram_bot.send_telegram(rep["message"])
            except Exception:
                pass
    return rep


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Off-VM Nightly Mutation Lab (read-only research candidate generator)")
    p.add_argument("--symbol", default=None, help="Optional symbol filter (e.g. SOL-USDT)")
    p.add_argument("--trades", default="trades.csv", help="Path to trades.csv")
    p.add_argument("--shadow", default="shadow_signals.csv", help="Path to shadow_signals.csv")
    p.add_argument("--klines-dir", default=".cache/klines", help="Cached klines directory")
    p.add_argument("--out-dir", default=".cache/mutations", help="Output directory for candidate JSONs")
    p.add_argument("--min-oos-trades", type=int, default=10, help="Minimum OOS trades required for promotion")
    p.add_argument("--notify", action="store_true", help="Send morning brief to Telegram")
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()
    result = run_mutation_lab(
        symbol=args.symbol,
        trades_csv=args.trades,
        shadow_csv=args.shadow,
        klines_dir=args.klines_dir,
        out_dir=args.out_dir,
        min_oos_trades=args.min_oos_trades,
        notify=bool(args.notify),
    )
    print(json.dumps(result, indent=2))

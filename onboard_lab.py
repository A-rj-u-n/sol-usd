"""
Strict Read-Only Fit-to-Microstructure Lab (/onboard pipeline).

HARD ISOLATION INVARIANT:
  - NEVER writes to bot_state.json, trades.csv, shadow_signals.csv, or exchange order endpoints.
  - Uses adapters.get_adapter() + .cache/klines/ strictly for read-only research & blueprint generation.
"""

from __future__ import annotations

import copy
import html
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

import adapters
import backtester
import indicators
import pair_radar
import strategy_registry
import sweep


@dataclass
class OnboardReport:
    symbol: str
    market: str
    days: int
    fingerprint: dict[str, Any]
    pruned_cells: list[dict[str, str]] = field(default_factory=list)
    matrix_rows: list[dict[str, Any]] = field(default_factory=list)
    best_blueprint: dict[str, Any] = field(default_factory=dict)
    verdict: str = "REJECT"  # "PASS" | "SHADOW_WATCH" | "REJECT"
    verdict_reason: str = ""


def _median_atr_pct(df: pd.DataFrame, length: int = 14) -> float:
    if df is None or len(df) < length + 5:
        return 0.0
    atr_s = indicators.atr(df, length)
    c_s = df["close"].replace(0, np.nan)
    pct = (atr_s / c_s * 100.0).dropna()
    if pct.empty:
        return 0.0
    # Use recent 180 bars (or full slice if shorter)
    tail = pct.iloc[-min(len(pct), 240):]
    return float(tail.median())


def _kaufman_er(df: pd.DataFrame, length: int = 12) -> float:
    if df is None or len(df) < length + 2:
        return 0.0
    closes = df["close"].to_numpy(dtype=np.float64)
    er_vals = []
    start = max(length, len(closes) - 120)
    for i in range(start, len(closes)):
        chg = abs(closes[i] - closes[i - length])
        vol = float(np.sum(np.abs(np.diff(closes[i - length : i + 1]))))
        if vol > 0.0:
            er_vals.append(chg / vol)
    return float(np.mean(er_vals)) if er_vals else 0.0


def _classify_regime_profile(
    market: str,
    atr_fee_15m: float,
    atr_fee_1h: float,
    er_4h: float,
    vol_24h_usd: float,
) -> str:
    if market == "perp" and atr_fee_15m >= 8.0:
        return "HIGH_FLOW_SCALP"
    if er_4h >= 0.25 or (atr_fee_1h >= 5.0 and vol_24h_usd >= 100_000_000.0):
        return "INSTITUTIONAL_TREND"
    return "CHOPPY_LOW_EDGE"


def fingerprint_symbol(
    symbol: str,
    market: str = "perp",
    cfg: dict | None = None,
    adapter: adapters.MarketAdapter | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Stage 1: Read-only microstructure fingerprint via MarketAdapter + cached klines."""
    mkt = str(market or "perp").lower().strip()
    adp = adapter or adapters.get_adapter("bingx", mkt, cfg=cfg)
    sym_u = adp.normalize_symbol(symbol)
    base_cfg = cfg or {}
    api_cfg = dict(base_cfg.get("api") or {})

    specs = adp.get_contract_specs(sym_u, refresh=refresh)
    maker_fee = float(specs.get("maker_fee_pct", adp.maker_fee_pct))
    taker_fee = float(specs.get("taker_fee_pct", adp.taker_fee_pct))
    rt_fee_pct = max(0.01, taker_fee + maker_fee)  # perp taker+maker=0.07%, spot=0.20%

    tk = adp.fetch_ticker(sym_u) or {}
    bk = adp.fetch_book_ticker(sym_u) or {}
    vol_24h = float(tk.get("quote_volume_usd") or 0.0)
    spread_bps = float(bk.get("spread_bps")) if bk.get("ok") and bk.get("spread_bps") is not None else -1.0
    funding_rate = 0.0 if mkt == "spot" else float(tk.get("funding_rate") or 0.0)
    price = float(tk.get("price") or 0.0)

    df_15 = sweep._load_or_fetch(sym_u, "15m", 96 * 30 + 60, 30, api_cfg, refresh=refresh)
    df_1h = sweep._load_or_fetch(sym_u, "1h", 24 * 60 + 60, 60, api_cfg, refresh=refresh)
    df_4h = sweep._load_or_fetch(sym_u, "4h", 6 * 90 + 60, 90, api_cfg, refresh=refresh)

    if price <= 0.0 and not df_15.empty:
        price = float(df_15["close"].iloc[-1])

    atr15_pct = _median_atr_pct(df_15)
    atr1h_pct = _median_atr_pct(df_1h)
    atr4h_pct = _median_atr_pct(df_4h)

    atr_fee_15m = round(atr15_pct / rt_fee_pct, 2)
    atr_fee_1h = round(atr1h_pct / rt_fee_pct, 2)
    atr_fee_4h = round(atr4h_pct / rt_fee_pct, 2)
    er_1h = round(_kaufman_er(df_1h, 12), 3)
    er_4h = round(_kaufman_er(df_4h, 12), 3)

    profile = _classify_regime_profile(mkt, atr_fee_15m, atr_fee_1h, er_4h, vol_24h)
    return {
        "symbol": sym_u,
        "market": mkt,
        "price": price,
        "vol_24h_usd": vol_24h,
        "spread_bps": spread_bps,
        "funding_rate": funding_rate,
        "maker_fee_pct": maker_fee,
        "taker_fee_pct": taker_fee,
        "rt_fee_pct": round(rt_fee_pct, 4),
        "atr_pct_15m": round(atr15_pct, 3),
        "atr_pct_1h": round(atr1h_pct, 3),
        "atr_pct_4h": round(atr4h_pct, 3),
        "atr_fee_15m": atr_fee_15m,
        "atr_fee_1h": atr_fee_1h,
        "atr_fee_4h": atr_fee_4h,
        "er_1h": er_1h,
        "er_4h": er_4h,
        "regime_profile": profile,
    }


def _tf_min_trades_label(tf: str, days: int) -> str:
    if tf == "4h":
        return "N>=15 (4h)"
    if tf == "1h":
        return "N>=25 (1h)"
    return "N>=25 (15m/<=90d)" if days <= 90 else "N>=40 (15m)"


def _build_cell_config(base_cfg: dict, symbol: str, market: str, tf: str, meta: dict, fp: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["symbols"] = [symbol]
    cfg["exec_tf"] = tf
    cfg["market"] = market
    if tf == "4h":
        cfg["timeframes"] = {"entry": "4h", "htf_1": "1d", "htf_2": "1d"}
    elif tf == "1h":
        cfg["timeframes"] = {"entry": "1h", "htf_1": "4h", "htf_2": "1d"}
    else:
        cfg["timeframes"] = {"entry": "15m", "htf_1": "1h", "htf_2": "4h"}

    risk = cfg.setdefault("risk", {})
    risk["sizing_mode"] = "percent"
    risk["risk_pct"] = min(float(risk.get("risk_pct", 3.0)), 3.0)
    risk["maker_tp"] = True
    risk["max_open_trades"] = 1
    risk["use_live_commission_rate"] = False
    risk["taker_fee_pct"] = float(fp.get("taker_fee_pct", 0.05))
    risk["fee_pct_side"] = float(fp.get("taker_fee_pct", 0.05))
    risk["maker_fee_pct"] = float(fp.get("maker_fee_pct", 0.02))

    strat_name = meta["name"]
    cfg.setdefault("strategy", {})["name"] = strat_name
    cfg["strategy"]["exec_tf"] = tf
    cfg["strategy"]["btc_mode"] = "Off"
    defaults = dict(meta.get("default_params") or {})

    if strat_name == "v6.1":
        cfg["strategy"]["mem_bars"] = 0
        cfg["strategy"]["min_score"] = int(defaults.get("min_score", 6))
        risk["allow_opp_rb"] = False
        risk["rr_fixed"] = float(defaults.get("rr_fixed", 2.0))
        risk["max_bars"] = int(defaults.get("max_bars", 96))
    else:
        ec = dict(defaults)
        ec["strategy"] = strat_name
        if meta.get("entry_mode") == "maker_retest":
            ec.setdefault("entry_mode", "maker_retest")
            ec.setdefault("maker_fill_penetration_pct", 0.05)
        else:
            ec.setdefault("entry_mode", "taker")
            ec.setdefault("maker_fill_penetration_pct", 0.0)
        cfg["early_catcher"] = ec
        if "time_stop_bars" in ec:
            risk["max_bars"] = int(ec["time_stop_bars"])
        if "rr_fixed" in ec:
            risk["rr_fixed"] = float(ec["rr_fixed"])
    return cfg


def _eval_cell_wf(
    cfg: dict,
    windows: list[dict],
    sym: str,
    tf: str,
    strat_name: str,
    track: str,
    eff_days: int,
    entry_mode: str,
) -> dict[str, Any]:
    tot_n = tot_sig = tot_fill = tot_min_qty = prof_w = 0
    tot_gw = tot_gl = tot_net = tot_fees = 0.0
    tot_r_sum = tot_adv1 = tot_adv3 = 0.0
    worst_eq_dd = 0.0
    min_win_pf = 99.0

    for win in windows:
        oos_d = win["oos"][0]
        r_oos = backtester.run_backtest(oos_d[0], oos_d[1], oos_d[2], cfg, None)
        on = int(r_oos.get("n", 0))
        tot_n += on
        tot_sig += int(r_oos.get("signals_total", on))
        tot_fill += int(r_oos.get("signals_filled", on))
        tot_min_qty += int(r_oos.get("signals_min_qty", 0))
        gw, gl = sweep._extract_gross(r_oos)
        tot_gw += gw
        tot_gl += gl
        net_v = float(r_oos.get("net", 0.0))
        tot_net += net_v
        tot_fees += float(r_oos.get("total_fees", 0.0))
        tot_r_sum += on * float(r_oos.get("exp_r", 0.0))
        tot_adv1 += on * float(r_oos.get("avg_adv_sel_1b_r", 0.0))
        tot_adv3 += on * float(r_oos.get("avg_adv_sel_3b_r", 0.0))
        worst_eq_dd = max(worst_eq_dd, float(r_oos.get("max_eq_dd_pct", r_oos.get("max_dd_pct", 0.0))))
        win_pf = float(r_oos.get("pf", 0.0)) if on > 0 else 0.0
        min_win_pf = min(min_win_pf, win_pf)
        if net_v > 0:
            prof_w += 1

    eligible_sig = max(0, tot_sig - tot_min_qty)
    fill_pct = (tot_fill / eligible_sig * 100.0) if eligible_sig > 0 else (100.0 if tot_n > 0 else 0.0)
    pf = (tot_gw / tot_gl) if tot_gl > 0 else (99.0 if tot_gw > 0 else 0.0)
    exp_r = (tot_r_sum / tot_n) if tot_n > 0 else 0.0
    fee_pct_gr = (tot_fees / tot_gw * 100.0) if tot_gw > 0 else (999.0 if tot_fees > 0 else 0.0)
    adv1 = (tot_adv1 / tot_n) if tot_n > 0 else 0.0
    adv3 = (tot_adv3 / tot_n) if tot_n > 0 else 0.0

    metrics = {
        "symbol": sym,
        "tf": tf,
        "days": eff_days,
        "oos_trades": tot_n,
        "stitched_oos_pf": round(pf, 2),
        "profitable_windows": prof_w,
        "n_windows": len(windows),
        "min_window_pf": round(min_win_pf if windows else 0.0, 2),
        "worst_eq_dd_pct": round(worst_eq_dd, 1),
        "fee_pct_gross": round(fee_pct_gr, 1),
    }
    passed, failed_gates, gate_map = pair_radar.check_promotion_gates(metrics, days=eff_days, exec_tf=tf)
    if passed:
        verdict = "PASS"
    else:
        tags = [
            lbl for gk, lbl in (
                ("pf_gate", "PF"), ("windows_gate", "WIN"), ("eq_dd_gate", "DD"),
                ("trades_gate", "N"), ("fees_gate", "FEE"),
            ) if not gate_map.get(gk, True)
        ]
        verdict = f"FAIL({','.join(tags)})"

    return {
        "symbol": sym,
        "tf": tf,
        "strategy": strat_name,
        "track": track,
        "entry_mode": entry_mode,
        "days": eff_days,
        "oos_n": tot_n,
        "n_gate_label": _tf_min_trades_label(tf, eff_days),
        "fill_pct": round(fill_pct, 1),
        "signals_min_qty": tot_min_qty,
        "oos_pf": round(pf, 2),
        "exp_r": round(exp_r, 3),
        "net": round(tot_net, 2),
        "fees": round(tot_fees, 2),
        "fee_pct_gross": round(fee_pct_gr, 1),
        "win_str": f"{prof_w}/{len(windows)}",
        "min_win_pf": round(min_win_pf if windows else 0.0, 2),
        "eq_dd_pct": round(worst_eq_dd, 1),
        "adv_1b": round(adv1, 2),
        "adv_3b": round(adv3, 2),
        "passed": passed,
        "verdict": verdict,
        "failed_gates": "; ".join(failed_gates),
    }


def run_onboard_matrix(
    symbol: str,
    days: int = 180,
    market: str = "perp",
    cfg: dict | None = None,
    fingerprint: dict[str, Any] | None = None,
    wf_windows: int = 5,
    wf_ratio: float = 3.0,
    wf_type: str = "rolling",
    refresh: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Stage 2: Auto-prune incompatible (tf, strategy) pairs, then run rolling WF matrix."""
    strategy_registry.ensure_initialized()
    mkt = str(market or "perp").lower().strip()
    base_cfg = cfg or {}
    fp = fingerprint or fingerprint_symbol(symbol, market=mkt, cfg=base_cfg, refresh=refresh)
    sym_u = fp["symbol"]

    atr_fee_map = {
        "15m": float(fp.get("atr_fee_15m", 0.0)),
        "1h": float(fp.get("atr_fee_1h", 0.0)),
        "4h": float(fp.get("atr_fee_4h", 0.0)),
    }

    pruned: list[dict[str, str]] = []
    run_plan: dict[str, list[dict[str, Any]]] = {}
    for meta in strategy_registry.list_strategies():
        s_name = meta["name"]
        min_af = float(meta.get("min_atr_fee_ratio", 3.0))
        if mkt == "spot" and not bool(meta.get("allow_spot", True)):
            for tf in meta["supported_tfs"]:
                pruned.append({"tf": tf, "strategy": s_name, "reason": f"Incompatible with spot ({fp['rt_fee_pct']:.2f}% RT fee)"})
            continue
        for tf in meta["supported_tfs"]:
            af = atr_fee_map.get(tf, 0.0)
            if af < min_af:
                pruned.append({
                    "tf": tf,
                    "strategy": s_name,
                    "reason": f"atr_fee_{tf} {af:.2f} < min {min_af:.2f}",
                })
                continue
            run_plan.setdefault(tf, []).append(meta)

    results: list[dict[str, Any]] = []
    for tf, metas in run_plan.items():
        data_cfg = copy.deepcopy(base_cfg)
        data_cfg["symbols"] = [sym_u]
        data_cfg["exec_tf"] = tf
        try:
            df_e, df_h1, df_h2, _ = sweep.load_dataset(data_cfg, days=days, need_btc=False, refresh=refresh, exec_tf=tf)
            bars_per_day = 6.0 if tf == "4h" else (24.0 if tf == "1h" else 96.0)
            eff_days = max(1, int(round(len(df_e) / bars_per_day)))
            windows = sweep._build_wf_windows(df_e, df_h1, df_h2, None, n_windows=wf_windows, is_oos_ratio=wf_ratio, wf_type=wf_type)
        except (Exception, SystemExit) as e:
            for meta in metas:
                pruned.append({"tf": tf, "strategy": meta["name"], "reason": f"data_error: {str(e)[:80]}"})
            continue

        for meta in metas:
            cell_cfg = _build_cell_config(base_cfg, sym_u, mkt, tf, meta, fp)
            row = _eval_cell_wf(
                cell_cfg,
                windows,
                sym_u,
                tf,
                meta["name"],
                meta["track"],
                eff_days,
                str(meta.get("entry_mode", "taker")),
            )
            results.append(row)

    results.sort(key=lambda r: (bool(r["passed"]), float(r["oos_pf"]), float(r["exp_r"]), float(r["net"])), reverse=True)
    return results, pruned


def _build_blueprint(symbol: str, market: str, row: dict[str, Any] | None) -> dict[str, Any]:
    if not row:
        return {}
    meta = strategy_registry.get_strategy_meta(row["strategy"])
    params = dict(meta.get("default_params") or {})
    params.setdefault("risk_pct", 3.0)
    return {
        "mode": "shadow",
        "strategy": row["strategy"],
        "market": market,
        "exec_tf": row["tf"],
        "params": params,
    }


def run_onboard(
    symbol: str,
    days: int = 180,
    market: str = "perp",
    cfg: dict | None = None,
    adapter: adapters.MarketAdapter | None = None,
    wf_windows: int = 5,
    wf_ratio: float = 3.0,
    wf_type: str = "rolling",
    refresh: bool = False,
) -> OnboardReport:
    """Full read-only 3-stage /onboard lab returning structured OnboardReport."""
    mkt = str(market or "perp").lower().strip()
    fp = fingerprint_symbol(symbol, market=mkt, cfg=cfg, adapter=adapter, refresh=refresh)
    rows, pruned = run_onboard_matrix(
        fp["symbol"],
        days=days,
        market=mkt,
        cfg=cfg,
        fingerprint=fp,
        wf_windows=wf_windows,
        wf_ratio=wf_ratio,
        wf_type=wf_type,
        refresh=refresh,
    )

    if not rows:
        return OnboardReport(
            symbol=fp["symbol"],
            market=mkt,
            days=days,
            fingerprint=fp,
            pruned_cells=pruned,
            matrix_rows=[],
            best_blueprint={},
            verdict="REJECT",
            verdict_reason="No compatible strategies survived microstructure pruning.",
        )

    best = rows[0]
    if best["passed"]:
        verdict = "PASS"
        reason = f"{best['strategy']} ({best['tf']}) cleared all 5 promotion gates ({best['n_gate_label']})."
    elif best["oos_pf"] >= 1.10 and best["net"] > 0:
        verdict = "SHADOW_WATCH"
        reason = f"{best['strategy']} ({best['tf']}) shows positive edge (PF {best['oos_pf']:.2f}, ${best['net']:+.2f}) — watch in SHADOW ({best['verdict']})."
    else:
        verdict = "REJECT"
        reason = f"Best cell {best['strategy']} ({best['tf']}) failed edge gates (PF {best['oos_pf']:.2f}, ${best['net']:+.2f})."

    return OnboardReport(
        symbol=fp["symbol"],
        market=mkt,
        days=days,
        fingerprint=fp,
        pruned_cells=pruned,
        matrix_rows=rows,
        best_blueprint=_build_blueprint(fp["symbol"], mkt, best),
        verdict=verdict,
        verdict_reason=reason,
    )


def format_onboard_text(rep: OnboardReport) -> str:
    fp = rep.fingerprint
    spr_s = f"{fp['spread_bps']:.2f} bps" if fp.get("spread_bps", -1) >= 0 else "N/A"
    lines = [
        f"\n=== /ONBOARD LAB: {rep.symbol} ({rep.market.upper()} | {rep.days}d) ===",
        f"Stage 1 Fingerprint:",
        f"  Profile: {fp['regime_profile']} | Vol24h: ${fp['vol_24h_usd']/1e6:.1f}M | Spread: {spr_s} | Funding: {fp['funding_rate']:+.4f}%",
        f"  RT Fee: {fp['rt_fee_pct']:.2f}% | ATR/Fee (15m/1h/4h): {fp['atr_fee_15m']:.2f} / {fp['atr_fee_1h']:.2f} / {fp['atr_fee_4h']:.2f}",
        f"  Efficiency Ratio (1h/4h): {fp['er_1h']:.3f} / {fp['er_4h']:.3f}",
        f"\nStage 2 Pruned Cells ({len(rep.pruned_cells)}):",
    ]
    if not rep.pruned_cells:
        lines.append("  (none)")
    for pc in rep.pruned_cells:
        lines.append(f"  - {pc['tf']:<3} {pc['strategy']:<18} -> {pc['reason']}")

    lines.append(f"\nStage 2 Ranked Archetype Matrix ({len(rep.matrix_rows)} cells):")
    lines.append(
        f"{'Rank':>4} | {'TF':<3} | {'Strategy':<17} | {'Track':<6} | {'OOS N':>5} | {'N-Gate':<10} | {'Fill%':>5} | "
        f"{'OOS PF':>6} | {'ExpR':>6} | {'Net$':>8} | {'Win':>3} | {'EqDD%':>5} | {'Fee%Gr':>6} | Verdict"
    )
    lines.append("-" * 130)
    for i, r in enumerate(rep.matrix_rows, 1):
        mq = int(r.get("signals_min_qty", 0) or 0)
        v_str = f"{r['verdict']} (MinQ:{mq})" if mq > 0 else r["verdict"]
        lines.append(
            f"{i:>4} | {r['tf']:<3} | {r['strategy']:<17} | {r['track']:<6} | {r['oos_n']:>5} | {r['n_gate_label']:<10} | "
            f"{r['fill_pct']:>4.1f}% | {min(r['oos_pf'], 99.0):>6.2f} | {r['exp_r']:>+6.3f} | {r['net']:>+8.2f} | "
            f"{r['win_str']:>3} | {r['eq_dd_pct']:>4.1f}% | {min(r['fee_pct_gross'], 999.0):>5.1f}% | {v_str}"
        )

    lines.append(f"\nStage 3 Verdict: {rep.verdict} — {rep.verdict_reason}")
    if rep.best_blueprint:
        bp = rep.best_blueprint
        lines.append(f"  Best Blueprint (SHADOW): market={bp['market']} | exec_tf={bp['exec_tf']} | strategy={bp['strategy']} | params={bp['params']}")
    return "\n".join(lines)


def format_onboard_html(rep: OnboardReport) -> str:
    fp = rep.fingerprint
    spr_s = f"{fp['spread_bps']:.1f}bp" if fp.get("spread_bps", -1) >= 0 else "N/A"
    badge = "✅ PASS" if rep.verdict == "PASS" else ("👁 SHADOW_WATCH" if rep.verdict == "SHADOW_WATCH" else "❌ REJECT")
    lines = [
        f"🧪 <b>Onboard Lab — {html.escape(rep.symbol)}</b> ({rep.market.upper()} | {rep.days}d)",
        f"<b>Verdict:</b> {badge} — {html.escape(rep.verdict_reason)}",
        "",
        "<b>1. Microstructure Fingerprint:</b>",
        f"• Profile: <code>{html.escape(fp['regime_profile'])}</code> | Vol: <b>${fp['vol_24h_usd']/1e6:.1f}M</b> | Spr: <b>{spr_s}</b>",
        f"• ATR/Fee (15m/1h/4h): <b>{fp['atr_fee_15m']:.1f}</b> / <b>{fp['atr_fee_1h']:.1f}</b> / <b>{fp['atr_fee_4h']:.1f}</b> | RT Fee: <code>{fp['rt_fee_pct']:.2f}%</code>",
        f"• ER (1h/4h): <b>{fp['er_1h']:.2f}</b> / <b>{fp['er_4h']:.2f}</b> | FR: <code>{fp['funding_rate']:+.4f}%</code>",
    ]
    if rep.pruned_cells:
        p_txt = ", ".join(f"{html.escape(p['tf'])}:{html.escape(p['strategy'])}" for p in rep.pruned_cells[:6])
        more = f" (+{len(rep.pruned_cells) - 6})" if len(rep.pruned_cells) > 6 else ""
        lines.append(f"\n<b>2. Pruned ({len(rep.pruned_cells)}):</b> <code>{p_txt}{more}</code>")

    lines.append("\n<b>3. Ranked Archetype Matrix:</b>")
    if not rep.matrix_rows:
        lines.append("• <i>No eligible cells survived pruning.</i>")
    for idx, r in enumerate(rep.matrix_rows[:8], 1):
        lines.append(
            f"{idx}. <code>{html.escape(r['tf'])}</code> <b>{html.escape(r['strategy'])}</b> | "
            f"N={r['oos_n']} (<code>{html.escape(r['n_gate_label'])}</code>) | PF <b>{min(r['oos_pf'], 99.0):.2f}</b> | "
            f"${r['net']:+.2f} | {r['win_str']} | EqDD {r['eq_dd_pct']:.1f}% | <code>{html.escape(r['verdict'])}</code>"
        )
    if rep.best_blueprint:
        bp = rep.best_blueprint
        lines.append(
            f"\n<b>Best Blueprint (SHADOW):</b> <code>{html.escape(bp['strategy'])}</code> "
            f"(<code>{html.escape(bp['exec_tf'])}</code> / <code>{html.escape(bp['market'])}</code>)"
        )
    return "\n".join(lines)

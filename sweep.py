import argparse
import copy
import csv
import itertools
import json
import os
import time
from datetime import datetime, timezone
import pandas as pd

import backtester
import bingx_api
import market_specs
import strategies
import strategy_registry

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
CACHE_DIR = os.path.join(BASE_DIR, "bt_cache")
WARMUP_BARS = 210  # Matches backtester.py start_i = max(210, lb100 + 2)

KEY_SECTION = {
    # strategy
    "enabled_triggers": "strategy",
    "min_score": "strategy",
    "mtf_mode": "strategy",
    "btc_mode": "strategy",
    "mem_bars": "strategy",
    "max_chase_atr": "strategy",
    "atr_rank_lo": "strategy",
    "atr_rank_hi": "strategy",
    "chop_max": "strategy",
    "adx_min": "strategy",
    "htf_rsi_max": "strategy",
    "bo_vol_mult": "strategy",
    "rev_lookback": "strategy",
    "room_atr": "strategy",
    "stop_mode": "strategy",
    "sl_mult": "strategy",
    "swing_len": "strategy",
    "min_stop_atr": "strategy",
    "max_stop_atr": "strategy",
    # risk
    "exit_mode": "risk",
    "rr_fixed": "risk",
    "be_at_r": "risk",
    "rev_size_mult": "risk",
    "max_stop_pct": "risk",
    "max_open_trades": "risk",
    "allow_pyramid": "risk",
    "allow_opp_rb": "risk",
    "anti_tilt": "risk",
    "cd_win": "risk",
    "cd_loss": "risk",
    "cd_loss_opp": "risk",
    "max_bars": "risk",
    "max_cost_pct": "risk",
    "sizing_mode": "risk",
    "risk_pct": "risk",
    "margin_pct": "risk",
    "maker_tp": "risk",
    "maker_fee_pct": "risk",
    "use_live_commission_rate": "risk",
    # shock_and_ai
    "shock_atr_mult": "shock_and_ai",
    "shock_vol_mult": "shock_and_ai",
    "shock_pause_bars": "shock_and_ai",
    # regime
    "chop_mode": "regime",
    "chop_risk_mult": "regime",
    # early_catcher & pluggable strategy
    "name": "strategy",
    "early_brain": "early_catcher",
    "sweep_lookback": "early_catcher",
    "min_fvg_atr": "early_catcher",
    "invert_window": "early_catcher",
    "min_body_ratio": "early_catcher",
    "sl_buffer_atr": "early_catcher",
    "squeeze_min_bars": "early_catcher",
    "squeeze_atr_hi": "early_catcher",
    "vol_mult": "early_catcher",
    "sl_mode": "early_catcher",
    "time_stop_bars": "early_catcher",
    "entry_mode": "early_catcher",
    "retest_ttl_bars": "early_catcher",
    "maker_fill_penetration_pct": "early_catcher",
    "max_fee_to_r_pct": "early_catcher",
    "speed_filter_on": "early_catcher",
    "speed_atr_mult": "early_catcher",
    "rs_btc_mode": "early_catcher",
    "rs_lookback": "early_catcher",
    "regime_filter": "early_catcher",
}

PRESETS: list[tuple[str, dict]] = [
    ("BASELINE (config.json)", {}),
    ("4h Regime: pause in CHOP", {"regime.chop_mode": "pause"}),
    ("4h Regime: half_size in CHOP", {"regime.chop_mode": "half_size"}),
    ("4h Regime: profile switch in CHOP", {"regime.chop_mode": "profile"}),
    ("Maker TP (0.02%)", {"risk.maker_tp": True}),
    ("Compound 3% + Maker TP", {"risk.sizing_mode": "percent", "risk.risk_pct": 3.0, "risk.maker_tp": True}),
    ("Pause + 3% Compound + Maker TP", {"regime.chop_mode": "pause", "risk.sizing_mode": "percent", "risk.risk_pct": 3.0, "risk.maker_tp": True}),
    ("Disable RB only", {"enabled_triggers": ["PB", "BO", "ST", "MC", "SW"]}),
    ("Disable SW only", {"enabled_triggers": ["PB", "BO", "ST", "MC", "RB"]}),
    ("Trend Only (no RB/SW)", {"enabled_triggers": ["PB", "BO", "ST", "MC"]}),
    ("Chop filter 61.8", {"chop_max": 61.8}),
    ("MTF Dynamic", {"mtf_mode": "Dynamic"}),
    ("Min score 7", {"min_score": 7}),
    ("BTC not against", {"btc_mode": "BTC not against"}),
    ("Fixed RR 1.5", {"rr_fixed": 1.5}),
    ("Fixed RR 2.5", {"rr_fixed": 2.5}),
    ("BE at 1.0R", {"be_at_r": 1.0}),
    ("Shock ATR 2.5x", {"shock_atr_mult": 2.5}),
]

DEFAULT_GRID: dict[str, list] = {
    "mtf_mode": ["Strict", "Dynamic", "Moderate"],
    "chop_max": [0.0, 58.0, 61.8],
    "enabled_triggers": [
        ["PB", "BO", "ST", "MC", "RB", "SW"],
        ["PB", "BO", "ST", "MC", "SW"],
        ["PB", "BO", "ST", "MC"],
    ],
    "min_score": [6, 7],
    "rr_fixed": [1.8, 2.0],
}


def apply_overrides(base_cfg: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    for k, v in overrides.items():
        if "." in k:
            parts = k.split(".")
            cur = cfg
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = v
        elif k in KEY_SECTION:
            cfg.setdefault(KEY_SECTION[k], {})[k] = v
        else:
            raise ValueError(f"Unknown override key '{k}'. Use 'section.key' format.")
    return cfg


def _load_or_fetch(symbol: str, interval: str, bars: int, days: int, api_cfg: dict, refresh: bool, ttl_sec: int = 21600) -> pd.DataFrame:
    safe_sym = symbol.replace("/", "-")
    disk_cache_dir = bingx_api.KLINE_DISK_CACHE_DIR
    os.makedirs(disk_cache_dir, exist_ok=True)
    cache_path = os.path.join(disk_cache_dir, f"{safe_sym}_{interval}_{days}d.csv")
    if not refresh and os.path.exists(cache_path):
        if (time.time() - os.path.getmtime(cache_path)) < ttl_sec:
            df = pd.read_csv(cache_path)
            df["ts"] = df["ts"].astype("int64")
            for col in ("open", "high", "low", "close", "volume"):
                if col in df.columns:
                    df[col] = df[col].astype("float64")
            return df

    os.makedirs(CACHE_DIR, exist_ok=True)
    legacy_path = os.path.join(CACHE_DIR, f"{safe_sym}_{interval}_{days}d.csv")
    if not refresh and os.path.exists(legacy_path):
        df = pd.read_csv(legacy_path)
        if len(df) >= min(bars, int(days * (96 if interval == "15m" else (24 if interval == "1h" else (6 if interval == "4h" else 1))) * 0.9)):
            df["ts"] = df["ts"].astype("int64")
            for col in ("open", "high", "low", "close", "volume"):
                if col in df.columns:
                    df[col] = df[col].astype("float64")
            df.to_csv(cache_path, index=False)
            return df

    print(f"[FETCH] {symbol} {interval} (~{bars} bars for {days}d)...")
    df = bingx_api.fetch_klines_paginated(symbol, interval, bars, api_cfg, use_disk_cache=False, refresh=refresh)
    df.to_csv(cache_path, index=False)
    df.to_csv(legacy_path, index=False)
    return df


def load_dataset(config: dict, days: int, need_btc: bool, refresh: bool, exec_tf: str | None = None):
    sym = config.get("symbols", ["SOL-USDT"])[0]
    btc_sym = config.get("btc_symbol", "BTC-USDT")
    api_cfg = config.get("api", {})
    tf = str(exec_tf or config.get("exec_tf") or config.get("strategy", {}).get("exec_tf") or "15m").lower().strip()

    if tf == "4h":
        bars_entry = days * 6 + 250    # 4h warmup for EMA200
        bars_htf = days * 1 + 250      # 1d warmup for EMA200
        df_entry = _load_or_fetch(sym, "4h", bars_entry, days, api_cfg, refresh)
        df_htf = _load_or_fetch(sym, "1d", bars_htf, days, api_cfg, refresh)
        df_btc = _load_or_fetch(btc_sym, "1d", bars_htf, days, api_cfg, refresh) if need_btc else None
        return df_entry, df_htf, df_htf, df_btc

    if tf == "1h":
        bars_entry = days * 24 + 250
        bars_htf1 = days * 6 + 250     # 4h warmup for EMA200
        bars_htf2 = days * 1 + 250     # 1d warmup for EMA200
        df_entry = _load_or_fetch(sym, "1h", bars_entry, days, api_cfg, refresh)
        df_htf1 = _load_or_fetch(sym, "4h", bars_htf1, days, api_cfg, refresh)
        df_htf2 = _load_or_fetch(sym, "1d", bars_htf2, days, api_cfg, refresh)
        df_btc = _load_or_fetch(btc_sym, "4h", bars_htf1, days, api_cfg, refresh) if need_btc else None
        return df_entry, df_htf1, df_htf2, df_btc

    bars_15m = days * 96 + 250
    bars_1h = days * 24 + 250
    bars_4h = days * 6 + 250

    df15 = _load_or_fetch(sym, "15m", bars_15m, days, api_cfg, refresh)
    df1h = _load_or_fetch(sym, "1h", bars_1h, days, api_cfg, refresh)
    df4h = _load_or_fetch(sym, "4h", bars_4h, days, api_cfg, refresh)
    df_btc = _load_or_fetch(btc_sym, "1h", bars_1h, days, api_cfg, refresh) if need_btc else None
    return df15, df1h, df4h, df_btc


def load_btc_15m(config: dict, days: int, refresh: bool) -> pd.DataFrame:
    btc_sym = config.get("btc_symbol", "BTC-USDT")
    api_cfg = config.get("api", {})
    bars_15m = days * 96 + 250
    return _load_or_fetch(btc_sym, "15m", bars_15m, days, api_cfg, refresh)


def _slice_walk_forward(df15, df1h, df4h, df_btc, split_ratio: float):
    if len(df15) < WARMUP_BARS * 2:
        return None, None
    split_idx = int(len(df15) * split_ratio)
    split_ts = int(df15["ts"].iloc[split_idx])

    df15_is = df15.iloc[:split_idx].reset_index(drop=True)
    df1h_is = df1h[df1h["ts"] <= split_ts].reset_index(drop=True)
    df4h_is = df4h[df4h["ts"] <= split_ts].reset_index(drop=True)
    df_btc_is = df_btc[df_btc["ts"] <= split_ts].reset_index(drop=True) if df_btc is not None else None

    oos_start = max(0, split_idx - WARMUP_BARS)
    df15_oos = df15.iloc[oos_start:].reset_index(drop=True)
    return (df15_is, df1h_is, df4h_is, df_btc_is), (df15_oos, df1h, df4h, df_btc)


def _extract_gross(res: dict) -> tuple[float, float]:
    """Recovers (gross_win, gross_loss) from backtest result for exact stitched OOS PF."""
    if "gw" in res and "gl" in res:
        return float(res["gw"]), float(res["gl"])
    n = int(res.get("n", 0))
    net = float(res.get("net", 0.0))
    pf = float(res.get("pf", 0.0))
    if n == 0:
        return 0.0, 0.0
    if pf >= 90.0:
        return max(net, 0.0), 0.0
    if pf <= 0.0:
        return 0.0, abs(min(net, 0.0))
    if abs(pf - 1.0) > 1e-6:
        gl = net / (pf - 1.0)
        gw = pf * gl
        if gw >= 0.0 and gl >= 0.0:
            return gw, gl
    return max(net, 0.0), abs(min(net, 0.0))


def _ts_md(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%m-%d")


def _build_wf_windows(
    df15,
    df1h,
    df4h,
    df_btc,
    n_windows: int,
    is_oos_ratio: float,
    wf_type: str,
    warmup: int = WARMUP_BARS,
    df_btc_15m: pd.DataFrame | None = None,
):
    usable = len(df15) - warmup
    oos_len = int(usable / (is_oos_ratio + n_windows))
    is_len = int(round(is_oos_ratio * oos_len))
    if oos_len < 120 or is_len < 240:
        raise SystemExit(
            f"Not enough bars ({len(df15)}) for {n_windows} windows at {is_oos_ratio}:1 ratio. "
            f"Use larger --days (e.g., --days 120 or --days 180) or fewer --wf-windows."
        )

    def _slice(eval_start: int, eval_end: int):
        raw_start = max(0, eval_start - warmup)
        d15 = df15.iloc[raw_start:eval_end].reset_index(drop=True)
        s_ts = int(df15["ts"].iloc[eval_start])
        e_ts = int(df15["ts"].iloc[eval_end - 1])
        d1h = df1h[df1h["ts"] <= e_ts].reset_index(drop=True)
        d4h = df4h[df4h["ts"] <= e_ts].reset_index(drop=True)
        dbtc = df_btc[df_btc["ts"] <= e_ts].reset_index(drop=True) if df_btc is not None else None
        dbtc15 = df_btc_15m[df_btc_15m["ts"] <= e_ts].reset_index(drop=True) if df_btc_15m is not None else None
        span_days = max((e_ts - s_ts) / 86_400_000.0, 1.0)
        return (d15, d1h, d4h, dbtc, dbtc15), s_ts, e_ts, span_days

    windows = []
    for w in range(n_windows):
        is_eval_start = warmup if wf_type == "anchored" else (warmup + w * oos_len)
        is_end = warmup + is_len + w * oos_len
        oos_eval_start = is_end
        oos_end = min(len(df15), oos_eval_start + oos_len)
        if oos_end - oos_eval_start < 60:
            break
        windows.append({
            "idx": w + 1,
            "is": _slice(is_eval_start, is_end),
            "oos": _slice(oos_eval_start, oos_end),
        })
    return windows


def _wf_fitness(res: dict, metric: str) -> float:
    n = int(res.get("n", 0))
    if n <= 0:
        return -999.0
    pf = min(float(res.get("pf", 0.0)), 4.0)
    exp_r = float(res.get("exp_r", 0.0))
    net = float(res.get("net", 0.0))
    dd = float(res.get("max_dd_pct", 0.0))
    if metric == "pf":
        return pf
    if metric == "exp_r":
        return exp_r
    if metric == "net":
        return net
    return pf * (1.0 + exp_r) - (dd / 40.0)


def run_walkforward(
    jobs: list[tuple[str, dict]],
    full_data,
    n_windows: int,
    is_oos_ratio: float,
    wf_type: str,
    wf_metric: str,
    min_is_trades: int,
    out_path: str,
    df_btc_15m: pd.DataFrame | None = None,
) -> None:
    windows = _build_wf_windows(
        *full_data,
        n_windows=n_windows,
        is_oos_ratio=is_oos_ratio,
        wf_type=wf_type,
        df_btc_15m=df_btc_15m,
    )
    if not windows:
        raise SystemExit("No valid walk-forward windows could be built from the dataset.")

    is_optimizing = len(jobs) > 1
    mode_desc = f"Rolling Optimization ({len(jobs)} candidates)" if is_optimizing else f"Frozen Regime Audit ({jobs[0][0]})"
    print(f"[WF] {mode_desc} | {len(windows)} cycles | {wf_type} | IS:OOS = {is_oos_ratio}:1")

    rows = []
    tot_is_net = tot_is_days = tot_oos_net = tot_oos_days = 0.0
    tot_oos_gw = tot_oos_gl = 0.0
    tot_is_n = tot_oos_n = 0
    tot_is_r_sum = tot_oos_r_sum = 0.0
    tot_oos_fees = 0.0
    tot_oos_sig = tot_oos_fill = 0
    brain_agg: dict[str, dict] = {}
    worst_oos_dd = worst_oos_eq_dd = 0.0
    best_win_streak = worst_loss_streak = 0
    prof_windows = 0

    header = (
        f"{'Win':>3}  {'OOS Dates':>11}  {'IS n/PF/Net$':>18}  {'OOS n/PF/Net$':>19}  "
        f"{'OOS DD':>6}  {'EqDD%':>6}  {'WFE%':>7}  Selected Config"
    )
    print("\n" + header)
    print("-" * len(header))

    for win in windows:
        is_data, is_s, is_e, is_days = win["is"]
        oos_data, oos_s, oos_e, oos_days = win["oos"]

        best_label, best_cfg, best_is = None, None, None
        best_fit = -1e9
        for label, cfg in jobs:
            use_btc = cfg.get("strategy", {}).get("btc_mode", "Off") != "Off"
            r_is = backtester.run_backtest(
                is_data[0], is_data[1], is_data[2], cfg, is_data[3] if use_btc else None, df_btc_15m=is_data[4]
            )
            fit = _wf_fitness(r_is, wf_metric) if int(r_is.get("n", 0)) >= min_is_trades else (-100.0 + float(r_is.get("net", 0.0)))
            if best_is is None or fit > best_fit:
                best_fit = fit
                best_label, best_cfg, best_is = label, cfg, r_is

        use_btc = best_cfg.get("strategy", {}).get("btc_mode", "Off") != "Off"
        r_oos = backtester.run_backtest(
            oos_data[0], oos_data[1], oos_data[2], best_cfg, oos_data[3] if use_btc else None, df_btc_15m=oos_data[4]
        )

        is_n = int(best_is.get("n", 0))
        is_pf = float(best_is.get("pf", 0.0))
        is_net = float(best_is.get("net", 0.0))
        is_exp = float(best_is.get("exp_r", 0.0))
        is_rate = is_net / is_days

        oos_n = int(r_oos.get("n", 0))
        oos_pf = float(r_oos.get("pf", 0.0))
        oos_net = float(r_oos.get("net", 0.0))
        oos_exp = float(r_oos.get("exp_r", 0.0))
        oos_dd = float(r_oos.get("max_dd_pct", 0.0))
        oos_eq_dd = float(r_oos.get("max_eq_dd_pct", oos_dd))
        oos_rate = oos_net / oos_days
        oos_gw, oos_gl = _extract_gross(r_oos)
        tot_oos_fees += float(r_oos.get("total_fees", 0.0))
        tot_oos_sig += int(r_oos.get("signals_total", oos_n))
        tot_oos_fill += int(r_oos.get("signals_filled", oos_n))
        for bk, bd in (r_oos.get("by_brain") or {}).items():
            agg = brain_agg.setdefault(bk, {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0, "r_sum": 0.0})
            agg["n"] += int(bd.get("n", 0))
            agg["wins"] += int(bd.get("wins", 0))
            agg["gw"] += float(bd.get("gw", 0.0))
            agg["gl"] += float(bd.get("gl", 0.0))
            agg["r_sum"] += int(bd.get("n", 0)) * float(bd.get("exp_r", 0.0))
        best_win_streak = max(best_win_streak, int(r_oos.get("max_win_streak", 0)))
        worst_loss_streak = max(worst_loss_streak, int(r_oos.get("max_loss_streak", 0)))

        wfe_pct = (oos_rate / is_rate * 100.0) if is_rate > 0 else (0.0 if oos_rate <= 0 else 999.0)
        wfe_str = f"{wfe_pct:>6.1f}%" if is_rate > 0 else "   N/A "

        tot_is_net += is_net
        tot_is_days += is_days
        tot_oos_net += oos_net
        tot_oos_days += oos_days
        tot_oos_gw += oos_gw
        tot_oos_gl += oos_gl
        tot_is_n += is_n
        tot_oos_n += oos_n
        tot_is_r_sum += is_n * is_exp
        tot_oos_r_sum += oos_n * oos_exp
        worst_oos_dd = max(worst_oos_dd, oos_dd)
        worst_oos_eq_dd = max(worst_oos_eq_dd, oos_eq_dd)
        if oos_net > 0:
            prof_windows += 1

        dates_lbl = f"{_ts_md(oos_s)}..{_ts_md(oos_e)}"
        is_col = f"{is_n:>3}/{min(is_pf, 99.0):>4.2f}/{is_net:>+7.2f}"
        oos_col = f"{oos_n:>3}/{min(oos_pf, 99.0):>4.2f}/{oos_net:>+8.2f}"
        print(f"{win['idx']:>3}  {dates_lbl:>11}  {is_col:>18}  {oos_col:>19}  {oos_dd:>5.1f}%  {oos_eq_dd:>5.1f}%  {wfe_str:>7}  {best_label}")

        rows.append({
            "window": win["idx"],
            "is_start": _ts_md(is_s), "is_end": _ts_md(is_e), "is_days": round(is_days, 1),
            "oos_start": _ts_md(oos_s), "oos_end": _ts_md(oos_e), "oos_days": round(oos_days, 1),
            "is_n": is_n, "is_pf": round(is_pf, 2), "is_net": round(is_net, 2), "is_exp_r": round(is_exp, 3),
            "oos_n": oos_n, "oos_pf": round(oos_pf, 2), "oos_net": round(oos_net, 2), "oos_exp_r": round(oos_exp, 3),
            "oos_dd_pct": round(oos_dd, 1),
            "oos_eq_dd_pct": round(oos_eq_dd, 1),
            "avg_adv_sel_1b_r": float(r_oos.get("avg_adv_sel_1b_r", 0.0)),
            "avg_adv_sel_3b_r": float(r_oos.get("avg_adv_sel_3b_r", 0.0)),
            "oos_win_strk": int(r_oos.get("max_win_streak", 0)),
            "oos_loss_strk": int(r_oos.get("max_loss_streak", 0)),
            "chop_bars_pct": float(r_oos.get("chop_bars_pct", 0.0)),
            "wfe_pct": round(wfe_pct, 1) if is_rate > 0 else "",
            "selected_config": best_label,
        })

    stitched_oos_pf = (tot_oos_gw / tot_oos_gl) if tot_oos_gl > 0 else (99.0 if tot_oos_gw > 0 else 0.0)
    comp_is_rate = tot_is_net / max(tot_is_days, 1.0)
    comp_oos_rate = tot_oos_net / max(tot_oos_days, 1.0)
    comp_wfe = (comp_oos_rate / comp_is_rate * 100.0) if comp_is_rate > 0 else 0.0
    avg_is_exp = tot_is_r_sum / max(tot_is_n, 1)
    avg_oos_exp = tot_oos_r_sum / max(tot_oos_n, 1)
    exp_wfe = (avg_oos_exp / avg_is_exp * 100.0) if avg_is_exp > 0 else 0.0
    win_pct = prof_windows / max(len(windows), 1) * 100.0

    print("-" * len(header))
    print(f"STITCHED OOS COMPOSITE ({len(windows)} windows | {tot_oos_days:.0f} unseen days | {tot_oos_n} OOS trades):")
    print(f"  Stitched OOS PF   : {stitched_oos_pf:.2f}  (target >= 1.20, ideal >= 1.50)")
    print(f"  Total OOS Net     : ${tot_oos_net:+.2f}  (${comp_oos_rate:+.2f}/day vs IS ${comp_is_rate:+.2f}/day)")
    print(f"  Weighted OOS ExpR : {avg_oos_exp:+.3f}R (vs IS {avg_is_exp:+.3f}R | ExpR WFE: {exp_wfe:.1f}%)")
    print(f"  Composite WFE     : {comp_wfe:.1f}%  (pass >= 50%, strong >= 70%)")
    print(f"  Profitable Windows: {prof_windows}/{len(windows)} ({win_pct:.0f}% | target >= 60%)")
    print(f"  Worst Window DD   : Closed {worst_oos_dd:.1f}% | Floating EqDD {worst_oos_eq_dd:.1f}% | Window Streaks: +{best_win_streak}W / -{worst_loss_streak}L")
    fill_pct = (tot_oos_fill / tot_oos_sig * 100.0) if tot_oos_sig > 0 else 100.0
    fee_gross_pct = (tot_oos_fees / tot_oos_gw * 100.0) if tot_oos_gw > 0 else 0.0
    print(f"  OOS Fill / Fees   : {fill_pct:.1f}% ({tot_oos_fill}/{tot_oos_sig}) | Fees ${tot_oos_fees:.2f} ({fee_gross_pct:.1f}% of Gross)")
    if len(brain_agg) > 1:
        print("  Per-Brain OOS Attribution:")
        for bk, bd in brain_agg.items():
            bn = bd["n"]
            bwr = bd["wins"] / bn * 100.0 if bn else 0.0
            bpf = bd["gw"] / bd["gl"] if bd["gl"] > 0 else (99.0 if bd["gw"] > 0 else 0.0)
            bnet = bd["gw"] - bd["gl"]
            bexp = bd["r_sum"] / bn if bn else 0.0
            print(f"    • {bk:16s}: {bn:3d} tr | WR {bwr:5.1f}% | PF {bpf:4.2f} | Exp {bexp:+.3f}R | Net ${bnet:+.2f}")

    passed = (stitched_oos_pf >= 1.20) and (comp_wfe >= 50.0) and (win_pct >= 60.0)
    print(f"  VERDICT           : {'PASS — Robust across rolling regimes' if passed else 'MIXED/FAIL — Review weak OOS windows before scaling'}")

    if rows:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWalk-Forward CSV exported to: {out_path}")


def _format_label(overrides: dict) -> str:
    if not overrides:
        return "BASELINE"
    parts = []
    for k, v in overrides.items():
        if k.endswith("enabled_triggers") and isinstance(v, list):
            parts.append(f"trigs={'+'.join(v)}")
        else:
            parts.append(f"{k}={v}")
    return " | ".join(parts)


def evaluate_config(name: str, cfg: dict, full_data, is_data, oos_data) -> dict:
    df15, df1h, df4h, df_btc = full_data
    use_btc = cfg.get("strategy", {}).get("btc_mode", "Off") != "Off"

    full = backtester.run_backtest(df15, df1h, df4h, cfg, df_btc if use_btc else None)

    is_pf = is_r = oos_pf = oos_r = 0.0
    is_n = oos_n = 0
    if is_data and oos_data:
        r_is = backtester.run_backtest(is_data[0], is_data[1], is_data[2], cfg, is_data[3] if use_btc else None)
        r_oos = backtester.run_backtest(oos_data[0], oos_data[1], oos_data[2], cfg, oos_data[3] if use_btc else None)
        is_n, is_pf, is_r = int(r_is.get("n", 0)), float(r_is.get("pf", 0)), float(r_is.get("exp_r", 0))
        oos_n, oos_pf, oos_r = int(r_oos.get("n", 0)), float(r_oos.get("pf", 0)), float(r_oos.get("exp_r", 0))

    aut = full.get("autopsy", {}) or {}
    top_aut = max(aut.items(), key=lambda x: x[1])[0] if any(aut.values()) else "-"

    n = int(full.get("n", 0))
    pf = float(full.get("pf", 0.0))
    exp_r = float(full.get("exp_r", 0.0))
    dd = float(full.get("max_dd_pct", 0.0))
    eq_dd = float(full.get("max_eq_dd_pct", dd))

    eff_pf = min(pf, 4.0)
    eff_oos_pf = min(oos_pf, 4.0) if (oos_data and oos_n > 0) else (0.0 if oos_data else eff_pf)
    robust_score = round((eff_pf * 0.45 + eff_oos_pf * 0.55) * (1.0 + exp_r) - (dd / 40.0), 3) if n > 0 else -99.0

    return {
        "name": name,
        "n": n,
        "wr": round(float(full.get("wr", 0.0)), 1),
        "pf": round(pf, 2),
        "exp_r": round(exp_r, 3),
        "net": round(float(full.get("net", 0.0)), 2),
        "max_dd_pct": round(dd, 1),
        "max_eq_dd_pct": round(eq_dd, 1),
        "avg_adv_sel_1b_r": float(full.get("avg_adv_sel_1b_r", 0.0)),
        "avg_adv_sel_3b_r": float(full.get("avg_adv_sel_3b_r", 0.0)),
        "max_win_strk": int(full.get("max_win_streak", 0)),
        "max_loss_strk": int(full.get("max_loss_streak", 0)),
        "is_n": is_n,
        "is_pf": round(is_pf, 2),
        "oos_n": oos_n,
        "oos_pf": round(oos_pf, 2),
        "oos_exp_r": round(oos_r, 3),
        "top_autopsy": top_aut,
        "wrong_dir": int(aut.get("WRONG_DIRECTION", 0)),
        "wick_out": int(aut.get("WICK_OUT_STOP_HUNT", 0)),
        "score": robust_score,
    }


def _print_row(prefix: str, r: dict) -> None:
    print(
        f"{prefix:>3}  {r['n']:>3} {r['wr']:>5.1f} {r['pf']:>5.2f} {r['exp_r']:>+6.2f} "
        f"{r['net']:>+7.2f} {r['max_dd_pct']:>5.1f} {r.get('max_eq_dd_pct', r['max_dd_pct']):>5.1f} {r['is_n']:>3}/{r['is_pf']:>4.2f} "
        f"{r['oos_n']:>3}/{min(r['oos_pf'], 99.0):>5.2f} {r['wrong_dir']:>4} {r['wick_out']:>4}  {r['name']}"
    )


def _parse_override_val(raw: str):
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if "," in raw:
        return [x.strip() for x in raw.split(",") if x.strip()]
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_inline_overrides(items: list[str]) -> dict:
    ov = {}
    for item in items:
        k, v = item.split("=", 1)
        ov[k.strip()] = _parse_override_val(v.strip())
    return ov


def build_jobs(base_cfg: dict, args) -> list[tuple[str, dict]]:
    inline_ov = _parse_inline_overrides(args.override) if getattr(args, "override", None) else {}

    def _load_cfg_file(path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            c = json.load(f)
        if args.symbol:
            c["symbols"] = [args.symbol.upper()]
        return apply_overrides(c, inline_ov) if inline_ov else c

    jobs: list[tuple[str, dict]] = []
    if args.mode == "presets":
        run_base = apply_overrides(base_cfg, inline_ov) if inline_ov else base_cfg
        for label, ov in PRESETS:
            jobs.append((label, apply_overrides(run_base, ov)))
    elif args.mode == "grid":
        run_base = apply_overrides(base_cfg, inline_ov) if inline_ov else base_cfg
        grid_spec = DEFAULT_GRID
        if args.grid:
            with open(args.grid, "r", encoding="utf-8") as f:
                grid_spec = json.load(f)
        keys = list(grid_spec.keys())
        combos = list(itertools.product(*(grid_spec[k] for k in keys)))
        if not getattr(args, "no_baseline", False):
            jobs.append(("BASELINE (config.json)", copy.deepcopy(run_base)))
        for vals in combos:
            ov = dict(zip(keys, vals))
            jobs.append((_format_label(ov), apply_overrides(run_base, ov)))
    elif args.mode == "compare":
        if not args.configs:
            raise SystemExit("Pass --configs config_a.json config_b.json for compare mode.")
        for path in args.configs:
            jobs.append((os.path.basename(path), _load_cfg_file(path)))
    elif args.mode == "wf":
        if args.grid:
            run_base = apply_overrides(base_cfg, inline_ov) if inline_ov else base_cfg
            with open(args.grid, "r", encoding="utf-8") as f:
                grid_spec = json.load(f)
            keys = list(grid_spec.keys())
            if not getattr(args, "no_baseline", False):
                jobs.append(("BASELINE", copy.deepcopy(run_base)))
            for vals in itertools.product(*(grid_spec[k] for k in keys)):
                ov = dict(zip(keys, vals))
                jobs.append((_format_label(ov), apply_overrides(run_base, ov)))
        elif args.configs:
            for path in args.configs:
                lbl = os.path.basename(path) + (f" + {_format_label(inline_ov)}" if inline_ov else "")
                jobs.append((lbl, _load_cfg_file(path)))
        elif inline_ov:
            jobs.append((_format_label(inline_ov), apply_overrides(base_cfg, inline_ov)))
        else:
            sym_lbl = base_cfg.get("symbols", ["SOL-USDT"])[0]
            jobs.append((f"BASELINE ({sym_lbl})", copy.deepcopy(base_cfg)))
    return jobs


def build_ablation_jobs(base_cfg: dict, strategy_name: str, filter_entry_mode: str = "maker_retest") -> list[tuple[str, dict]]:
    """Builds the 6 orthogonal ablation variants for early_ifvg or squeeze_ignition."""
    if strategy_name not in ("early_ifvg", "squeeze_ignition"):
        raise ValueError(f"Ablation supports 'early_ifvg' or 'squeeze_ignition', got '{strategy_name}'")

    def _mk(entry_m: str, speed_on: bool, rs_m: str, reg_f: str) -> dict:
        c = copy.deepcopy(base_cfg)
        c.setdefault("strategy", {})["name"] = strategy_name
        c.setdefault("risk", {})["sizing_mode"] = "percent"
        c["risk"]["maker_tp"] = True
        ec = c.setdefault("early_catcher", {})
        ec["entry_mode"] = entry_m
        ec["speed_filter_on"] = speed_on
        ec["rs_btc_mode"] = rs_m
        ec["regime_filter"] = reg_f
        return c

    return [
        ("1. Base (Taker, No Filters)", _mk("taker", False, "off", "all")),
        ("2. Base (Maker Retest, No Filters)", _mk("maker_retest", False, "off", "all")),
        ("3. + Speed Filter Solo", _mk(filter_entry_mode, True, "off", "all")),
        ("4. + ALT/BTC RS Filter Solo", _mk(filter_entry_mode, False, "confirm", "all")),
        ("5. + 4h CHOP Only (Regime Solo)", _mk(filter_entry_mode, False, "off", "chop_only")),
        ("6. Combined (All Filters)", _mk(filter_entry_mode, True, "confirm", "chop_only")),
    ]


def run_ablation(
    base_cfg: dict,
    strategy_name: str,
    full_data,
    df_btc_15m: pd.DataFrame | None,
    n_windows: int,
    is_oos_ratio: float,
    wf_type: str,
    out_path: str,
    filter_entry_mode: str = "maker_retest",
) -> list[dict]:
    jobs = build_ablation_jobs(base_cfg, strategy_name, filter_entry_mode=filter_entry_mode)
    windows = _build_wf_windows(
        *full_data,
        n_windows=n_windows,
        is_oos_ratio=is_oos_ratio,
        wf_type=wf_type,
        df_btc_15m=df_btc_15m,
    )
    sym = base_cfg.get("symbols", ["SOL-USDT"])[0]
    print(f"\n[ABLATION] {sym} | Strategy={strategy_name} | {len(windows)} rolling OOS windows | FilterEntry={filter_entry_mode}")
    header = (
        f"{'Variant':<34} {'OOS_N':>5} {'Fill%':>6} {'PF':>5} {'ExpR':>7} {'Net$':>8} "
        f"{'Fees$':>7} {'Fee%Gr':>7} {'Win':>5} {'EqDD%':>6} {'Adv1b/3b':>13}"
    )
    print(header)
    print("-" * len(header))

    summary_rows = []
    for label, cfg in jobs:
        tot_n = tot_sig = tot_fill = prof_w = 0
        tot_gw = tot_gl = tot_net = tot_fees = tot_r_sum = 0.0
        tot_adv1 = tot_adv3 = 0.0
        worst_eq_dd = 0.0
        for win in windows:
            oos_data = win["oos"][0]
            r = backtester.run_backtest(
                oos_data[0], oos_data[1], oos_data[2], cfg,
                oos_data[3] if cfg.get("strategy", {}).get("btc_mode", "Off") != "Off" else None,
                df_btc_15m=oos_data[4],
            )
            on = int(r.get("n", 0))
            tot_n += on
            tot_sig += int(r.get("signals_total", on))
            tot_fill += int(r.get("signals_filled", on))
            gw, gl = _extract_gross(r)
            tot_gw += gw
            tot_gl += gl
            net_v = float(r.get("net", 0.0))
            tot_net += net_v
            tot_fees += float(r.get("total_fees", 0.0))
            tot_r_sum += on * float(r.get("exp_r", 0.0))
            tot_adv1 += on * float(r.get("avg_adv_sel_1b_r", 0.0))
            tot_adv3 += on * float(r.get("avg_adv_sel_3b_r", 0.0))
            worst_eq_dd = max(worst_eq_dd, float(r.get("max_eq_dd_pct", r.get("max_dd_pct", 0.0))))
            if net_v > 0:
                prof_w += 1

        fill_pct = (tot_fill / tot_sig * 100.0) if tot_sig > 0 else 0.0
        pf = (tot_gw / tot_gl) if tot_gl > 0 else (99.0 if tot_gw > 0 else 0.0)
        exp_r = (tot_r_sum / tot_n) if tot_n > 0 else 0.0
        fee_pct_gr = (tot_fees / tot_gw * 100.0) if tot_gw > 0 else (999.0 if tot_fees > 0 else 0.0)
        adv1 = (tot_adv1 / tot_n) if tot_n > 0 else 0.0
        adv3 = (tot_adv3 / tot_n) if tot_n > 0 else 0.0
        win_str = f"{prof_w}/{len(windows)}"
        adv_str = f"{adv1:+.2f}/{adv3:+.2f}"

        print(
            f"{label:<34} {tot_n:>5} {fill_pct:>5.1f}% {min(pf, 99.0):>5.2f} {exp_r:>+7.3f} "
            f"{tot_net:>+8.2f} {tot_fees:>7.2f} {min(fee_pct_gr, 999.0):>6.1f}% {win_str:>5} "
            f"{worst_eq_dd:>5.1f}% {adv_str:>13}"
        )
        summary_rows.append({
            "symbol": sym,
            "strategy": strategy_name,
            "variant": label,
            "oos_n": tot_n,
            "signals_total": tot_sig,
            "signals_filled": tot_fill,
            "fill_rate_pct": round(fill_pct, 1),
            "oos_pf": round(pf, 2),
            "oos_exp_r": round(exp_r, 4),
            "oos_net": round(tot_net, 2),
            "oos_fees": round(tot_fees, 2),
            "fee_pct_gross": round(fee_pct_gr, 1),
            "prof_windows": win_str,
            "worst_eq_dd_pct": round(worst_eq_dd, 1),
            "adv_sel_1b_r": round(adv1, 4),
            "adv_sel_3b_r": round(adv3, 4),
        })

    if summary_rows:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nAblation CSV exported to: {out_path}")
    return summary_rows


def run_screen_ifvg(
    base_cfg: dict,
    symbols: list[str],
    days: int = 180,
    wf_windows: int = 5,
    wf_ratio: float = 3.0,
    wf_type: str = "rolling",
    out_path: str = "",
    refresh: bool = False,
) -> list[dict]:
    """
    Runs a strict-fill (0.05% queue penetration, same-bar TP disallowed) 5-window
    rolling walk-forward screen of early_ifvg across multiple symbols and evaluates
    each through all 5 mechanical gates in pair_radar.check_promotion_gates.
    """
    import pair_radar

    clean_syms: list[str] = []
    for raw in symbols:
        s = str(raw or "").upper().strip()
        if s and s not in clean_syms:
            clean_syms.append(s)

    print(
        f"\n=== STRICT-FILL EARLY_IFVG SCREENER ({len(clean_syms)} pairs | {days}d | "
        f"{wf_windows}w {wf_type} | pen=0.05% | rr=1.6 | ttl=2 | tstop=6 | fee<=0.10R) ==="
    )

    comm = market_specs.get_live_commission_rates(base_cfg.get("execution", {}).get("mode", "live"), refresh=refresh)
    results: list[dict] = []
    for idx, sym in enumerate(clean_syms, 1):
        cfg = copy.deepcopy(base_cfg)
        cfg["symbols"] = [sym]
        cfg.setdefault("risk", {})["sizing_mode"] = "percent"
        cfg["risk"]["risk_pct"] = 3.0
        cfg["risk"]["maker_tp"] = True
        cfg["risk"]["max_open_trades"] = 1
        cfg["risk"]["fee_pct_side"] = float(comm["taker_pct"])
        cfg["risk"]["maker_fee_pct"] = float(comm["maker_pct"])
        cfg.setdefault("strategy", {})["name"] = "early_ifvg"
        cfg["strategy"]["btc_mode"] = "Off"
        cfg["early_catcher"] = {
            "strategy": "early_ifvg",
            "entry_mode": "maker_retest",
            "retest_ttl_bars": 2,
            "time_stop_bars": 6,
            "rr_fixed": 1.6,
            "max_fee_to_r_pct": 0.10,
            "maker_fill_penetration_pct": 0.05,
            "speed_filter_on": False,
            "rs_btc_mode": "off",
            "regime_filter": "all",
        }
        try:
            spec = market_specs.get_contract_spec(sym, refresh=refresh)
            cfg["risk"]["mintick"] = float(spec["mintick"])
            cfg["risk"]["min_qty"] = float(spec["min_qty"])
            full_data = load_dataset(cfg, days=days, need_btc=False, refresh=refresh)
            df15, df1h, df4h, _ = full_data
            eff_days = max(1, int(round(len(df15) / 96.0)))
            if len(df15) < (WARMUP_BARS + 250):
                raise ValueError(f"Insufficient history ({len(df15)} bars ~{eff_days}d)")

            windows = _build_wf_windows(df15, df1h, df4h, None, n_windows=wf_windows, is_oos_ratio=wf_ratio, wf_type=wf_type)
            tot_n = tot_sig = tot_fill = prof_w = 0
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
                gw, gl = _extract_gross(r_oos)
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

            fill_pct = (tot_fill / tot_sig * 100.0) if tot_sig > 0 else 0.0
            pf = (tot_gw / tot_gl) if tot_gl > 0 else (99.0 if tot_gw > 0 else 0.0)
            exp_r = (tot_r_sum / tot_n) if tot_n > 0 else 0.0
            fee_pct_gr = (tot_fees / tot_gw * 100.0) if tot_gw > 0 else (999.0 if tot_fees > 0 else 0.0)
            adv1 = (tot_adv1 / tot_n) if tot_n > 0 else 0.0
            adv3 = (tot_adv3 / tot_n) if tot_n > 0 else 0.0
            metrics = {
                "symbol": sym,
                "days": eff_days,
                "oos_trades": tot_n,
                "stitched_oos_pf": round(pf, 2),
                "profitable_windows": prof_w,
                "n_windows": len(windows),
                "min_window_pf": round(min_win_pf if windows else 0.0, 2),
                "worst_eq_dd_pct": round(worst_eq_dd, 1),
                "fee_pct_gross": round(fee_pct_gr, 1),
            }
            passed, failed_gates, gate_map = pair_radar.check_promotion_gates(metrics, days=eff_days)
            if passed:
                verdict = "PASS"
            else:
                tags = [
                    lbl for gk, lbl in (
                        ("pf_gate", "PF"),
                        ("windows_gate", "WIN"),
                        ("eq_dd_gate", "DD"),
                        ("trades_gate", "N"),
                        ("fees_gate", "FEE"),
                    )
                    if not gate_map.get(gk, True)
                ]
                verdict = f"FAIL({','.join(tags)})"

            row = {
                "symbol": sym,
                "days": eff_days,
                "oos_n": tot_n,
                "fill_pct": round(fill_pct, 1),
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
            results.append(row)
            print(f"  [{idx:>2}/{len(clean_syms)}] {sym:<12} {eff_days:>3}d | N={tot_n:>3} | PF={min(pf,99):>5.2f} | Net=${tot_net:>+7.2f} | {verdict}")
        except (Exception, SystemExit) as e:
            print(f"  [{idx:>2}/{len(clean_syms)}] {sym:<12} SKIP ({e})")
            results.append({
                "symbol": sym,
                "days": 0,
                "oos_n": 0,
                "fill_pct": 0.0,
                "oos_pf": -1.0,
                "exp_r": 0.0,
                "net": 0.0,
                "fees": 0.0,
                "fee_pct_gross": 0.0,
                "win_str": "0/0",
                "min_win_pf": 0.0,
                "eq_dd_pct": 0.0,
                "adv_1b": 0.0,
                "adv_3b": 0.0,
                "passed": False,
                "verdict": "SKIP",
                "failed_gates": str(e)[:120],
            })

    results.sort(key=lambda r: (r["oos_pf"], r["exp_r"], r["net"]), reverse=True)
    print(
        f"\n{'Rank':>4} | {'Symbol':<11} | {'Days':>4} | {'OOS N':>5} | {'Fill%':>5} | {'OOS PF':>6} | "
        f"{'ExpR':>6} | {'Net$':>8} | {'Win':>3} | {'EqDD%':>5} | {'Fee%Gr':>6} | {'Adv1b/3b':>11} | Verdict"
    )
    print("-" * 114)
    for rank, r in enumerate(results, 1):
        pf_disp = "  N/A " if r["oos_pf"] < 0 else f"{min(r['oos_pf'], 99.0):>6.2f}"
        adv_s = f"{r['adv_1b']:+.2f}/{r['adv_3b']:+.2f}"
        print(
            f"{rank:>4} | {r['symbol']:<11} | {r['days']:>4} | {r['oos_n']:>5} | {r['fill_pct']:>4.1f}% | {pf_disp} | "
            f"{r['exp_r']:>+6.3f} | {r['net']:>+8.2f} | {r['win_str']:>3} | {r['eq_dd_pct']:>4.1f}% | "
            f"{min(r['fee_pct_gross'], 999.0):>5.1f}% | {adv_s:>11} | {r['verdict']}"
        )

    if out_path:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else ["symbol", "verdict"])
            w.writeheader()
            w.writerows(results)
        print(f"\nScreener CSV exported to: {out_path}")
    return results


def run_screen_matrix(
    base_cfg: dict,
    symbols: list[str],
    strategies_list: list[str],
    tfs: list[str],
    days: int = 180,
    wf_windows: int = 5,
    wf_ratio: float = 3.0,
    wf_type: str = "rolling",
    out_path: str = "",
    refresh: bool = False,
) -> list[dict]:
    """
    Universal multi-symbol, multi-TF ('15m' | '1h'), multi-strategy rolling WF screener.
    Uses strict 0.05% queue penetration (same-bar TP disallowed) for maker_retest strategies
    and standard taker entry + maker_tp for squeeze_ignition / v6.1.
    Evaluates every cell through all 5 promotion gates in pair_radar.check_promotion_gates.
    """
    import pair_radar

    clean_syms = [s.strip().upper() for s in symbols if str(s).strip()]
    clean_strats = [s.strip().lower() for s in strategies_list if str(s).strip()]
    clean_tfs = [t.strip().lower() for t in tfs if str(t).strip() in ("15m", "1h", "4h")]

    print(
        f"\n=== MULTI-STRATEGY / MULTI-TF MATRIX ({len(clean_syms)} syms x {clean_tfs} x {clean_strats} | "
        f"{days}d | {wf_windows}w {wf_type} | --no-baseline) ==="
    )
    comm = market_specs.get_live_commission_rates(base_cfg.get("execution", {}).get("mode", "live"), refresh=refresh)
    results: list[dict] = []

    for sym in clean_syms:
        spec = market_specs.get_contract_spec(sym, refresh=refresh)
        for tf in clean_tfs:
            data_cfg = copy.deepcopy(base_cfg)
            data_cfg["symbols"] = [sym]
            data_cfg["exec_tf"] = tf
            try:
                full_data = load_dataset(data_cfg, days=days, need_btc=False, refresh=refresh, exec_tf=tf)
                df_e, df_h1, df_h2, _ = full_data
                bars_per_day = 6.0 if tf == "4h" else (24.0 if tf == "1h" else 96.0)
                eff_days = max(1, int(round(len(df_e) / bars_per_day)))
                windows = _build_wf_windows(df_e, df_h1, df_h2, None, n_windows=wf_windows, is_oos_ratio=wf_ratio, wf_type=wf_type)
            except (Exception, SystemExit) as e:
                for strat_n in clean_strats:
                    results.append({
                        "symbol": sym, "tf": tf, "strategy": strat_n, "days": 0, "oos_n": 0,
                        "fill_pct": 0.0, "oos_pf": -1.0, "exp_r": 0.0, "net": 0.0, "fees": 0.0,
                        "fee_pct_gross": 0.0, "win_str": "0/0", "min_win_pf": 0.0, "eq_dd_pct": 0.0,
                        "adv_1b": 0.0, "adv_3b": 0.0, "passed": False, "verdict": "SKIP", "failed_gates": str(e)[:120],
                    })
                print(f"  [SKIP] {sym:<11} {tf:<3} ({e})")
                continue

            for strat_n in clean_strats:
                cfg = copy.deepcopy(base_cfg)
                cfg["symbols"] = [sym]
                cfg["exec_tf"] = tf
                cfg["timeframes"] = (
                    {"entry": "4h", "htf_1": "1d", "htf_2": "1d"}
                    if tf == "4h"
                    else ({"entry": "1h", "htf_1": "4h", "htf_2": "1d"} if tf == "1h" else {"entry": "15m", "htf_1": "1h", "htf_2": "4h"})
                )
                cfg.setdefault("risk", {})["sizing_mode"] = "percent"
                cfg["risk"]["risk_pct"] = 3.0
                cfg["risk"]["maker_tp"] = True
                cfg["risk"]["max_open_trades"] = 1
                cfg["risk"]["mintick"] = float(spec["mintick"])
                cfg["risk"]["min_qty"] = float(spec["min_qty"])
                cfg["risk"]["fee_pct_side"] = float(comm["taker_pct"])
                cfg["risk"]["maker_fee_pct"] = float(comm["maker_pct"])
                cfg.setdefault("strategy", {})["name"] = strat_n
                cfg["strategy"]["exec_tf"] = tf
                cfg["strategy"]["btc_mode"] = "Off"

                if strat_n == "early_ifvg":
                    cfg["early_catcher"] = {
                        "strategy": "early_ifvg", "entry_mode": "maker_retest", "retest_ttl_bars": 2,
                        "time_stop_bars": 6, "rr_fixed": 1.6, "max_fee_to_r_pct": 0.10,
                        "maker_fill_penetration_pct": 0.05, "speed_filter_on": False, "rs_btc_mode": "off", "regime_filter": "all",
                    }
                elif strat_n == "squeeze_ignition":
                    cfg["early_catcher"] = {
                        "strategy": "squeeze_ignition", "entry_mode": "taker", "retest_ttl_bars": 2,
                        "time_stop_bars": 6, "rr_fixed": 1.8, "max_fee_to_r_pct": 0.10,
                        "maker_fill_penetration_pct": 0.0, "speed_filter_on": False, "rs_btc_mode": "off", "regime_filter": "all",
                    }
                elif strat_n == "two_brain":
                    cfg["strategy"]["mem_bars"] = 0
                    cfg["risk"]["allow_opp_rb"] = False
                    cfg["early_catcher"] = {
                        "strategy": "two_brain", "early_brain": "early_ifvg", "entry_mode": "maker_retest",
                        "retest_ttl_bars": 2, "time_stop_bars": 6, "rr_fixed": 1.6, "max_fee_to_r_pct": 0.10,
                        "maker_fill_penetration_pct": 0.05, "speed_filter_on": False, "rs_btc_mode": "off", "regime_filter": "all",
                    }
                else:
                    cfg["strategy"]["mem_bars"] = 0
                    cfg["strategy"]["min_score"] = 6
                    cfg["risk"]["allow_opp_rb"] = False
                    cfg["risk"]["rr_fixed"] = 2.0

                tot_n = tot_sig = tot_fill = prof_w = 0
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
                    gw, gl = _extract_gross(r_oos)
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

                fill_pct = (tot_fill / tot_sig * 100.0) if tot_sig > 0 else 0.0
                pf = (tot_gw / tot_gl) if tot_gl > 0 else (99.0 if tot_gw > 0 else 0.0)
                exp_r = (tot_r_sum / tot_n) if tot_n > 0 else 0.0
                fee_pct_gr = (tot_fees / tot_gw * 100.0) if tot_gw > 0 else (999.0 if tot_fees > 0 else 0.0)
                adv1 = (tot_adv1 / tot_n) if tot_n > 0 else 0.0
                adv3 = (tot_adv3 / tot_n) if tot_n > 0 else 0.0
                metrics = {
                    "symbol": sym, "days": eff_days, "oos_trades": tot_n,
                    "stitched_oos_pf": round(pf, 2), "profitable_windows": prof_w,
                    "n_windows": len(windows), "min_window_pf": round(min_win_pf if windows else 0.0, 2),
                    "worst_eq_dd_pct": round(worst_eq_dd, 1), "fee_pct_gross": round(fee_pct_gr, 1),
                }
                passed, failed_gates, gate_map = pair_radar.check_promotion_gates(metrics, days=eff_days, exec_tf=tf)
                if passed:
                    verdict = "PASS"
                else:
                    tags = [lbl for gk, lbl in (("pf_gate", "PF"), ("windows_gate", "WIN"), ("eq_dd_gate", "DD"), ("trades_gate", "N"), ("fees_gate", "FEE")) if not gate_map.get(gk, True)]
                    verdict = f"FAIL({','.join(tags)})"

                row = {
                    "symbol": sym, "tf": tf, "strategy": strat_n, "days": eff_days, "oos_n": tot_n,
                    "fill_pct": round(fill_pct, 1), "oos_pf": round(pf, 2), "exp_r": round(exp_r, 3),
                    "net": round(tot_net, 2), "fees": round(tot_fees, 2), "fee_pct_gross": round(fee_pct_gr, 1),
                    "win_str": f"{prof_w}/{len(windows)}", "min_win_pf": round(min_win_pf if windows else 0.0, 2),
                    "eq_dd_pct": round(worst_eq_dd, 1), "adv_1b": round(adv1, 2), "adv_3b": round(adv3, 2),
                    "passed": passed, "verdict": verdict, "failed_gates": "; ".join(failed_gates),
                }
                results.append(row)
                print(f"  {sym:<11} {tf:<3} {strat_n:<16} {eff_days:>3}d | N={tot_n:>3} | PF={min(pf,99):>5.2f} | Net=${tot_net:>+7.2f} | {verdict}")

    results.sort(key=lambda r: (r["oos_pf"], r["exp_r"], r["net"]), reverse=True)
    print(
        f"\n{'Rank':>4} | {'Symbol':<11} | {'TF':<3} | {'Strategy':<16} | {'Days':>4} | {'OOS N':>5} | {'Fill%':>5} | "
        f"{'OOS PF':>6} | {'ExpR':>6} | {'Net$':>8} | {'Win':>3} | {'EqDD%':>5} | {'Fee%Gr':>6} | {'Adv1b/3b':>11} | Verdict"
    )
    print("-" * 138)
    for rank, r in enumerate(results, 1):
        pf_disp = "  N/A " if r["oos_pf"] < 0 else f"{min(r['oos_pf'], 99.0):>6.2f}"
        adv_s = f"{r['adv_1b']:+.2f}/{r['adv_3b']:+.2f}"
        print(
            f"{rank:>4} | {r['symbol']:<11} | {r['tf']:<3} | {r['strategy']:<16} | {r['days']:>4} | {r['oos_n']:>5} | "
            f"{r['fill_pct']:>4.1f}% | {pf_disp} | {r['exp_r']:>+6.3f} | {r['net']:>+8.2f} | {r['win_str']:>3} | "
            f"{r['eq_dd_pct']:>4.1f}% | {min(r['fee_pct_gross'], 999.0):>5.1f}% | {adv_s:>11} | {r['verdict']}"
        )

    if out_path:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else ["symbol", "tf", "strategy", "verdict"])
            w.writeheader()
            w.writerows(results)
        print(f"\nMatrix CSV exported to: {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="SOL-MTF Multi-Config Backtester & Rolling Walk-Forward Engine")
    parser.add_argument("--mode", choices=["presets", "grid", "compare", "wf", "ablation", "screen-ifvg", "screen-matrix", "onboard"], default="presets")
    parser.add_argument("--market", choices=["perp", "spot"], default="perp", help="Market type for --mode onboard")
    parser.add_argument("--symbols", type=str, default="", help="Comma-separated symbols for screen-ifvg / screen-matrix")
    parser.add_argument("--strategies", type=str, default="early_ifvg,squeeze_ignition,v6.1,two_brain,donchian_trend", help="Comma-separated strategies for --mode screen-matrix")
    parser.add_argument("--tfs", type=str, default="15m,1h", help="Comma-separated execution timeframes for --mode screen-matrix")
    parser.add_argument("--from-radar", action="store_true", help="Pull eligible crypto pairs from pair_radar.scan_universe() for --mode screen-ifvg")
    parser.add_argument("--days", type=int, default=90, help="Historical days to fetch/cache (e.g., 60, 90, 150, 365)")
    parser.add_argument("--strategy", type=str, default="")
    parser.add_argument("--early-brain", choices=["early_ifvg", "squeeze_ignition"], default="early_ifvg")
    parser.add_argument("--entry-mode", choices=["", "taker", "maker_retest"], default="")
    parser.add_argument("--split", type=float, default=0.7, help="Single IS split ratio for presets/grid/compare")
    parser.add_argument("--wf-windows", type=int, default=5, help="Sequential OOS windows for --mode wf")
    parser.add_argument("--wf-ratio", type=float, default=3.0, help="IS:OOS length ratio for --mode wf (default 3.0)")
    parser.add_argument("--wf-type", choices=["rolling", "anchored"], default="rolling")
    parser.add_argument("--wf-metric", choices=["score", "pf", "exp_r", "net"], default="score")
    parser.add_argument("--min-is-trades", type=int, default=15, help="Min IS trades when optimizing inside --mode wf")
    parser.add_argument("--min-trades", type=int, default=8, help="Minimum total trades required for ranking")
    parser.add_argument("--min-oos-trades", type=int, default=3, help="Minimum OOS trades required when split is enabled")
    parser.add_argument("--sort", choices=["score", "oos_pf", "oos_exp_r", "pf", "exp_r", "net"], default="score")
    parser.add_argument("--top", type=int, default=20, help="Rows to print in console")
    parser.add_argument("--grid", type=str, default="", help="Optional path to custom JSON parameter grid")
    parser.add_argument("--no-baseline", action="store_true", help="Do not auto-inject BASELINE into --mode grid or --mode wf")
    parser.add_argument("--configs", nargs="*", default=[], help="Config JSON paths for --mode compare or wf")
    parser.add_argument("--symbol", type=str, default="", help="Override trading symbol (e.g., ETH-USDT, BTC-USDT)")
    parser.add_argument("--override", nargs="*", default=[], help="Inline key=val overrides (e.g. regime.chop_mode=pause)")
    parser.add_argument("--refresh", action="store_true", help="Ignore disk cache and re-download BingX candles")
    parser.add_argument("--out", type=str, default="", help="CSV output path (optional; omitted by default for screen-matrix)")
    args = parser.parse_args()

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        base_cfg = json.load(f)
    if args.symbol:
        base_cfg["symbols"] = [args.symbol.upper()]
    if args.strategy:
        base_cfg.setdefault("strategy", {})["name"] = args.strategy
    if args.early_brain:
        base_cfg.setdefault("early_catcher", {})["early_brain"] = args.early_brain
    if args.entry_mode:
        base_cfg.setdefault("early_catcher", {})["entry_mode"] = args.entry_mode

    sym = base_cfg.get("symbols", ["SOL-USDT"])[0]
    spec = market_specs.get_contract_spec(sym, refresh=args.refresh)
    comm = market_specs.get_live_commission_rates(base_cfg.get("execution", {}).get("mode", "live"), refresh=args.refresh)
    print(f"[SPEC] {sym} | mintick={spec['mintick']} | min_qty={spec['min_qty']} | fees ({comm['source']}): taker {comm['taker_pct']:.4f}% / maker {comm['maker_pct']:.4f}%")

    if args.mode == "onboard":
        import onboard_lab
        rep = onboard_lab.run_onboard(
            symbol=sym,
            days=args.days,
            market=args.market,
            cfg=base_cfg,
            wf_windows=args.wf_windows,
            wf_ratio=args.wf_ratio,
            wf_type=args.wf_type,
            refresh=args.refresh,
        )
        print(onboard_lab.format_onboard_text(rep))
        return

    if args.mode == "screen-matrix":
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else [sym]
        strats = [s.strip().lower() for s in args.strategies.split(",") if s.strip()]
        tfs = [t.strip().lower() for t in args.tfs.split(",") if t.strip()]
        matrix_out = os.path.join(BASE_DIR, args.out) if args.out else ""
        run_screen_matrix(
            base_cfg=base_cfg,
            symbols=syms,
            strategies_list=strats,
            tfs=tfs,
            days=args.days,
            wf_windows=args.wf_windows,
            wf_ratio=args.wf_ratio,
            wf_type=args.wf_type,
            out_path=matrix_out,
            refresh=args.refresh,
        )
        return

    out_path = os.path.join(BASE_DIR, args.out or "sweep_results.csv")
    if args.mode == "screen-ifvg":
        if args.from_radar:
            import pair_radar
            scan = pair_radar.scan_universe(config=base_cfg)
            syms = [r["symbol"] for r in (scan.get("hot_now", []) + scan.get("evergreen_core", []))]
        elif args.symbols:
            syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        else:
            syms = [sym]
        csv_out = out_path if args.out else ""
        run_screen_ifvg(
            base_cfg=base_cfg,
            symbols=syms,
            days=args.days,
            wf_windows=args.wf_windows,
            wf_ratio=args.wf_ratio,
            wf_type=args.wf_type,
            out_path=csv_out,
            refresh=args.refresh,
        )
        return

    if args.mode == "ablation":
        strat_target = args.strategy or "early_ifvg"
        inline_ov = _parse_inline_overrides(args.override) if args.override else {}
        if inline_ov:
            base_cfg = apply_overrides(base_cfg, inline_ov)
        t0 = time.time()
        full_data = load_dataset(base_cfg, args.days, need_btc=False, refresh=args.refresh)
        df_btc_15m = load_btc_15m(base_cfg, args.days, refresh=args.refresh) if sym.upper() != base_cfg.get("btc_symbol", "BTC-USDT").upper() else full_data[0]
        print(f"[DATA] Loaded {len(full_data[0])} 15m bars ({args.days}d) in {time.time() - t0:.1f}s")
        run_ablation(
            base_cfg=base_cfg,
            strategy_name=strat_target,
            full_data=full_data,
            df_btc_15m=df_btc_15m,
            n_windows=args.wf_windows,
            is_oos_ratio=args.wf_ratio,
            wf_type=args.wf_type,
            out_path=out_path,
            filter_entry_mode=args.entry_mode or "maker_retest",
        )
        return

    jobs = build_jobs(base_cfg, args)

    need_btc = any(c.get("strategy", {}).get("btc_mode", "Off") != "Off" for _, c in jobs)
    need_btc_15m = any(
        strategies.get_early_cfg(c).get("rs_btc_mode", "off") == "confirm"
        and strategies.resolve_strategy_name(c) != "v6.1"
        for _, c in jobs
    )
    t0 = time.time()
    full_data = load_dataset(base_cfg, args.days, need_btc=need_btc, refresh=args.refresh)
    df_btc_15m = (
        (full_data[0] if sym.upper() == base_cfg.get("btc_symbol", "BTC-USDT").upper() else load_btc_15m(base_cfg, args.days, refresh=args.refresh))
        if need_btc_15m else None
    )
    print(f"[DATA] Loaded {len(full_data[0])} 15m bars ({args.days}d) in {time.time() - t0:.1f}s")

    if args.mode == "wf":
        run_walkforward(
            jobs=jobs,
            full_data=full_data,
            n_windows=args.wf_windows,
            is_oos_ratio=args.wf_ratio,
            wf_type=args.wf_type,
            wf_metric=args.wf_metric,
            min_is_trades=args.min_is_trades,
            out_path=out_path,
            df_btc_15m=df_btc_15m,
        )
        return

    is_data = oos_data = None
    if 0.3 <= args.split <= 0.85:
        is_data, oos_data = _slice_walk_forward(*full_data, args.split)
        if is_data and oos_data:
            print(f"[SPLIT] Walk-Forward: IS {int(args.split * 100)}% ({len(is_data[0])} bars) | OOS {int((1 - args.split) * 100)}% ({len(oos_data[0]) - WARMUP_BARS} eval bars)")

    results = []
    t_run = time.time()
    for idx, (label, cfg) in enumerate(jobs, 1):
        res = evaluate_config(label, cfg, full_data, is_data, oos_data)
        results.append(res)
        if idx % 10 == 0 or idx == len(jobs):
            print(f"[PROGRESS] {idx}/{len(jobs)} configs evaluated ({time.time() - t_run:.1f}s)")

    if not results:
        raise SystemExit("No configurations evaluated.")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    min_oos = args.min_oos_trades if (is_data and oos_data) else 0
    ranked = [r for r in results if r["n"] >= args.min_trades and r["oos_n"] >= min_oos]
    if args.sort == "oos_pf":
        ranked.sort(key=lambda x: (min(x["oos_pf"], 4.0), x["oos_exp_r"], x["score"]), reverse=True)
    else:
        ranked.sort(key=lambda x: (x[args.sort], x["score"]), reverse=True)

    print(f"\n=== TOP {min(args.top, len(ranked))} CONFIGS (sort={args.sort}, min_n={args.min_trades}, min_oos={min_oos}) ===")
    header = f"{'Rnk':>3}  {'N':>3} {'WR%':>5} {'PF':>5} {'ExpR':>6} {'Net$':>7} {'DD%':>5} {'EqDD%':>5} {'IS n/PF':>8} {'OOS n/PF':>9} {'Wrng':>4} {'Wick':>4}  Configuration"
    print(header)
    print("-" * len(header))
    baseline = next((r for r in results if r["name"].startswith("BASELINE")), None)
    if baseline:
        _print_row("REF", baseline)
        print("-" * len(header))
    for i, r in enumerate(ranked[: args.top], 1):
        _print_row(str(i), r)
    print(f"\nFull CSV exported to: {out_path}")


if __name__ == "__main__":
    main()
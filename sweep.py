import argparse
import copy
import csv
import itertools
import json
import os
import time
import pandas as pd

import backtester
import bingx_api

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
CACHE_DIR = os.path.join(BASE_DIR, "bt_cache")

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
    # shock_and_ai
    "shock_atr_mult": "shock_and_ai",
    "shock_vol_mult": "shock_and_ai",
    "shock_pause_bars": "shock_and_ai",
}

PRESETS: list[tuple[str, dict]] = [
    ("BASELINE (config.json)", {}),
    ("Disable RB only", {"enabled_triggers": ["PB", "BO", "ST", "MC", "SW"]}),
    ("Disable SW only", {"enabled_triggers": ["PB", "BO", "ST", "MC", "RB"]}),
    ("Trend Only (no RB/SW)", {"enabled_triggers": ["PB", "BO", "ST", "MC"]}),
    ("Add SQ + AV", {"enabled_triggers": ["PB", "BO", "ST", "MC", "RB", "SW", "SQ", "AV"]}),
    ("Chop filter 61.8", {"chop_max": 61.8}),
    ("Chop filter 55.0", {"chop_max": 55.0}),
    ("MTF Dynamic", {"mtf_mode": "Dynamic"}),
    ("MTF Dynamic + Chop 61.8", {"mtf_mode": "Dynamic", "chop_max": 61.8}),
    ("MTF Moderate", {"mtf_mode": "Moderate"}),
    ("RB lookback 35", {"rev_lookback": 35}),
    ("Min score 7", {"min_score": 7}),
    ("BTC not against", {"btc_mode": "BTC not against"}),
    ("Fixed RR 1.5", {"rr_fixed": 1.5}),
    ("Fixed RR 2.5", {"rr_fixed": 2.5}),
    ("BE at 1.0R", {"be_at_r": 1.0}),
    ("Stop mode ATR 1.8x", {"stop_mode": "ATR", "sl_mult": 1.8}),
    ("Shock ATR 2.5x", {"shock_atr_mult": 2.5}),
]

# 3 * 3 * 3 * 2 * 2 = 108 configs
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
            sec, sub = k.split(".", 1)
            cfg.setdefault(sec, {})[sub] = v
        elif k in KEY_SECTION:
            cfg.setdefault(KEY_SECTION[k], {})[k] = v
        else:
            raise ValueError(f"Unknown override key '{k}'. Use 'section.key' format.")
    return cfg


def _load_or_fetch(symbol: str, interval: str, bars: int, days: int, api_cfg: dict, refresh: bool) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe_sym = symbol.replace("/", "-")
    path = os.path.join(CACHE_DIR, f"{safe_sym}_{interval}_{days}d.csv")
    if not refresh and os.path.exists(path):
        df = pd.read_csv(path)
        df["ts"] = df["ts"].astype("int64")
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = df[col].astype("float64")
        return df

    print(f"[FETCH] {symbol} {interval} (~{bars} bars for {days}d)...")
    df = bingx_api.fetch_klines_paginated(symbol, interval, bars, api_cfg)
    df.to_csv(path, index=False)
    return df


def load_dataset(config: dict, days: int, need_btc: bool, refresh: bool):
    sym = config.get("symbols", ["SOL-USDT"])[0]
    btc_sym = config.get("btc_symbol", "BTC-USDT")
    api_cfg = config.get("api", {})

    bars_15m = days * 96 + 250
    bars_1h = days * 24 + 250
    bars_4h = days * 6 + 250

    df15 = _load_or_fetch(sym, "15m", bars_15m, days, api_cfg, refresh)
    df1h = _load_or_fetch(sym, "1h", bars_1h, days, api_cfg, refresh)
    df4h = _load_or_fetch(sym, "4h", bars_4h, days, api_cfg, refresh)
    df_btc = _load_or_fetch(btc_sym, "1h", bars_1h, days, api_cfg, refresh) if need_btc else None
    return df15, df1h, df4h, df_btc


def _slice_walk_forward(df15, df1h, df4h, df_btc, split_ratio: float):
    if len(df15) < 400:
        return None, None
    split_idx = int(len(df15) * split_ratio)
    split_ts = int(df15["ts"].iloc[split_idx])

    df15_is = df15.iloc[:split_idx].reset_index(drop=True)
    df1h_is = df1h[df1h["ts"] <= split_ts].reset_index(drop=True)
    df4h_is = df4h[df4h["ts"] <= split_ts].reset_index(drop=True)
    df_btc_is = df_btc[df_btc["ts"] <= split_ts].reset_index(drop=True) if df_btc is not None else None

    oos_start = max(0, split_idx - 200)
    df15_oos = df15.iloc[oos_start:].reset_index(drop=True)
    return (df15_is, df1h_is, df4h_is, df_btc_is), (df15_oos, df1h, df4h, df_btc)


def _format_label(overrides: dict) -> str:
    if not overrides:
        return "BASELINE"
    parts = []
    for k, v in overrides.items():
        if k == "enabled_triggers":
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
        f"{r['net']:>+7.2f} {r['max_dd_pct']:>5.1f} {r['is_n']:>3}/{r['is_pf']:>4.2f} "
        f"{r['oos_n']:>3}/{min(r['oos_pf'], 99.0):>5.2f} {r['wrong_dir']:>4} {r['wick_out']:>4}  {r['name']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SOL-MTF Extensive Multi-Config Backtester & Walk-Forward Sweeper")
    parser.add_argument("--mode", choices=["presets", "grid", "compare"], default="presets")
    parser.add_argument("--days", type=int, default=60, help="Historical days to fetch/cache (e.g., 30, 60, 90)")
    parser.add_argument("--split", type=float, default=0.7, help="In-Sample split ratio (0 to disable walk-forward)")
    parser.add_argument("--min-trades", type=int, default=8, help="Minimum total trades required for ranking")
    parser.add_argument("--min-oos-trades", type=int, default=3, help="Minimum OOS trades required when walk-forward is enabled")
    parser.add_argument("--sort", choices=["score", "oos_pf", "oos_exp_r", "pf", "exp_r", "net"], default="score")
    parser.add_argument("--top", type=int, default=20, help="Rows to print in console")
    parser.add_argument("--grid", type=str, default="", help="Optional path to custom JSON parameter grid")
    parser.add_argument("--configs", nargs="*", default=[], help="Config JSON paths for --mode compare")
    parser.add_argument("--refresh", action="store_true", help="Ignore disk cache and re-download BingX candles")
    parser.add_argument("--out", type=str, default="sweep_results.csv", help="CSV output path")
    args = parser.parse_args()

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        base_cfg = json.load(f)

    jobs: list[tuple[str, dict]] = []
    if args.mode == "presets":
        for label, ov in PRESETS:
            jobs.append((label, apply_overrides(base_cfg, ov)))
    elif args.mode == "grid":
        grid_spec = DEFAULT_GRID
        if args.grid:
            with open(args.grid, "r", encoding="utf-8") as f:
                grid_spec = json.load(f)
        keys = list(grid_spec.keys())
        combos = list(itertools.product(*(grid_spec[k] for k in keys)))
        jobs.append(("BASELINE (config.json)", copy.deepcopy(base_cfg)))
        for vals in combos:
            ov = dict(zip(keys, vals))
            jobs.append((_format_label(ov), apply_overrides(base_cfg, ov)))
    elif args.mode == "compare":
        if not args.configs:
            raise SystemExit("Pass --configs config_a.json config_b.json for compare mode.")
        for path in args.configs:
            with open(path, "r", encoding="utf-8") as f:
                jobs.append((os.path.basename(path), json.load(f)))

    need_btc = any(c.get("strategy", {}).get("btc_mode", "Off") != "Off" for _, c in jobs)
    t0 = time.time()
    full_data = load_dataset(base_cfg, args.days, need_btc=need_btc, refresh=args.refresh)
    print(f"[DATA] Loaded {len(full_data[0])} 15m bars ({args.days}d) in {time.time() - t0:.1f}s")

    is_data = oos_data = None
    if 0.3 <= args.split <= 0.85:
        is_data, oos_data = _slice_walk_forward(*full_data, args.split)
        if is_data and oos_data:
            print(f"[SPLIT] Walk-Forward: IS {int(args.split * 100)}% ({len(is_data[0])} bars) | OOS {int((1 - args.split) * 100)}% ({len(oos_data[0]) - 200} eval bars)")

    results = []
    t_run = time.time()
    for idx, (label, cfg) in enumerate(jobs, 1):
        res = evaluate_config(label, cfg, full_data, is_data, oos_data)
        results.append(res)
        if idx % 10 == 0 or idx == len(jobs):
            print(f"[PROGRESS] {idx}/{len(jobs)} configs evaluated ({time.time() - t_run:.1f}s)")

    if not results:
        raise SystemExit("No configurations evaluated.")

    out_path = os.path.join(BASE_DIR, args.out)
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
    header = f"{'Rnk':>3}  {'N':>3} {'WR%':>5} {'PF':>5} {'ExpR':>6} {'Net$':>7} {'DD%':>5} {'IS n/PF':>8} {'OOS n/PF':>9} {'Wrng':>4} {'Wick':>4}  Configuration"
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
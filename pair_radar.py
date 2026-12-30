"""
Two-Tier Pair Discovery Radar & 'AI Proposes, sweep.py Disposes' Research Pipeline.

Components:
  - scan_universe(): Single-pass BingX universe scan ranking Top 5 Hot Now (Tier 1)
    and Top 5 Evergreen Core (Tier 2).
  - compute_pair_fingerprint(): Deterministic microstructure profile over N days.
  - validate_proposed_grid() & propose_pair_grid(): Bounded AI/heuristic grid proposal
    saved to configs/grid_<SYMBOL>.json.
  - evaluate_proposal_gates(): Rolling walk-forward evaluation enforcing all 5 hard
    promotion gates before saving configs/proposed_<SYMBOL>.json.
"""

import argparse
import copy
import itertools
import json
import math
import os
import time
import numpy as np
import pandas as pd

import ai_analyst
import backtester
import bingx_api
import indicators
import intel_feed
import market_specs
import regime
import state_io
import strategies
import sweep

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
CONFIGS_DIR = os.path.join(BASE_DIR, "configs")
RADAR_CACHE_FILE = os.path.join(BASE_DIR, "radar_cache.json")

ALLOWED_PROPOSAL_STRATEGIES = {"v6.1", "early_ifvg", "squeeze_ignition"}
FORBIDDEN_PROPOSAL_KEYS = {"martingale", "double_on_loss", "anti_tilt_mult"}
NON_CRYPTO_PREFIXES = (
    "NCCO", "NCFX", "NCIDX", "NCSI", "NCSK",
    "XAU", "XAG", "EUR", "GBP", "JPY",
    "USDC", "FDUSD", "USDE", "DAI", "TUSD",
)
TIER1_EXCLUDE_MAJORS = {"BTC-USDT", "ETH-USDT"}
MIN_ATR_TO_FEE_RATIO = 4.0


def _safe_float(v, default: float = 0.0) -> float:
    try:
        f = float(v)
        return default if math.isnan(f) or math.isinf(f) else f
    except Exception:
        return default


def _compute_short_metrics(
    symbol: str,
    df15: pd.DataFrame,
    df4h: pd.DataFrame,
    btc_ret_7d: float | None,
    cfg: dict,
) -> dict:
    c15 = df15["close"].to_numpy(dtype=np.float64)
    atr15 = indicators.atr(df15, 14).to_numpy(dtype=np.float64)
    valid_atr = atr15[~np.isnan(atr15)]
    valid_c = c15[~np.isnan(atr15)]
    atr_pct_all = (valid_atr / np.maximum(valid_c, 1e-9)) * 100.0 if len(valid_atr) else np.array([0.0])

    n_7d = min(len(atr_pct_all), 7 * 96)
    n_30d = min(len(atr_pct_all), 30 * 96)
    atr_pct_7d = float(np.median(atr_pct_all[-n_7d:])) if n_7d > 0 else 0.0
    atr_pct_30d = float(np.median(atr_pct_all[-n_30d:])) if n_30d > 0 else 0.0
    atr_to_fee = atr_pct_30d / 0.07

    ret_bars = min(len(c15) - 1, 7 * 96)
    sym_ret_7d = ((c15[-1] / c15[-1 - ret_bars]) - 1.0) * 100.0 if (ret_bars > 0 and c15[-1 - ret_bars] > 0) else 0.0
    alt_btc_rs_7d = (sym_ret_7d - btc_ret_7d) if (btc_ret_7d is not None and symbol != "BTC-USDT") else 0.0

    reg = regime.compute_4h_regime_series(df4h, cfg.get("regime", {}))
    adx_arr = reg["adx"]
    er_arr = reg["er"]
    adx_4h = _safe_float(adx_arr[-1] if len(adx_arr) else 0.0)
    er_4h = _safe_float(er_arr[-1] if len(er_arr) else 0.0)
    chop_pct = float(np.mean(reg["state"] == "CHOP") * 100.0) if len(reg["state"]) else 50.0

    # Stability: consistency of 15m ATR (lower CoV = steadier structure) + non-extreme chop
    atr_std = float(np.std(atr_pct_all[-n_30d:])) if n_30d > 5 else 0.0
    cov = atr_std / max(atr_pct_30d, 1e-6)
    stability = max(0.0, 1.0 - min(cov, 1.0)) * (1.0 - abs(chop_pct - 45.0) / 100.0)
    spike_ratio = (atr_pct_7d / atr_pct_30d) if atr_pct_30d > 1e-6 else 1.0

    return {
        "atr_pct_7d": round(atr_pct_7d, 3),
        "atr_pct_30d": round(atr_pct_30d, 3),
        "atr_to_fee_ratio": round(atr_to_fee, 2),
        "spike_ratio": round(spike_ratio, 3),
        "alt_btc_rs_7d": round(alt_btc_rs_7d, 2),
        "regime_4h": str(reg["state"][-1]) if len(reg["state"]) else "CHOP",
        "adx_4h": round(adx_4h, 1),
        "er_4h": round(er_4h, 3),
        "chop_4h_pct": round(chop_pct, 1),
        "stability_score": round(stability, 3),
        "bars_15m": len(df15),
    }


def _load_radar_klines(symbol: str, api_cfg: dict, lookback_15m_bars: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
    cache_dir = os.path.join(BASE_DIR, "bt_cache")
    p15_180 = os.path.join(cache_dir, f"{symbol}_15m_180d.csv")
    p4h_180 = os.path.join(cache_dir, f"{symbol}_4h_180d.csv")
    try:
        if os.path.exists(p15_180) and os.path.exists(p4h_180):
            df15 = pd.read_csv(p15_180)
            df4h = pd.read_csv(p4h_180)
            for d in (df15, df4h):
                d["ts"] = d["ts"].astype("int64")
                for col in ("open", "high", "low", "close", "volume"):
                    d[col] = d[col].astype("float64")
            return df15, df4h
        if lookback_15m_bars > 1000:
            df15 = bingx_api.fetch_klines_paginated(symbol, "15m", total_bars=lookback_15m_bars, api_cfg=api_cfg)
        else:
            df15 = bingx_api.fetch_klines(symbol, "15m", 1000, api_cfg)
        time.sleep(0.08)
        df4h = bingx_api.fetch_klines(symbol, "4h", 180, api_cfg)
        time.sleep(0.08)
        return df15, df4h
    except Exception:
        return None, None


def _is_non_crypto_symbol(sym: str) -> bool:
    if not sym.endswith("-USDT"):
        return True
    base = sym.split("-")[0].upper()
    return any(base.startswith(pfx) for pfx in NON_CRYPTO_PREFIXES)


def scan_universe(
    config: dict | None = None,
    intel_snapshot: dict | None = None,
    shortlist_n: int = 24,
    cache_path: str = RADAR_CACHE_FILE,
) -> dict:
    """
    Runs a single-pass BingX universe scan (ticker + premiumIndex)
    and ranks Top 5 Tier 1 (Hot Now) and Top 5 Tier 2 (Evergreen Core).
    """
    cfg = config or state_io.load_json_safe(CONFIG_FILE, {})
    api_cfg = cfg.get("api", {})
    # Universe discovery always queries real public BingX market spreads/volumes
    # (VST demo books carry artificial ~28 bps spreads that mask eligible pairs).
    radar_exec = {"mode": "live"}

    t_res = bingx_api.fetch_universe_tickers(exec_cfg=radar_exec)
    p_res = bingx_api.fetch_premium_index(symbol=None, exec_cfg=radar_exec)
    if not t_res.get("ok"):
        return {"ok": False, "msg": f"Universe ticker fetch failed: {t_res.get('msg')}", "hot_now": [], "evergreen_core": []}

    tickers = t_res["tickers"]
    prem_map = p_res.get("items", {}) if p_res.get("ok") else {}

    if intel_snapshot is None:
        intel_snapshot = intel_feed.refresh_intel_cache(
            active_symbols=[s for s in tickers.keys() if not _is_non_crypto_symbol(s)][:25],
            config=cfg,
            force=False,
            ttl_sec=600,
        )

    news_counts: dict[str, int] = {}
    for art in (intel_snapshot.get("articles") or []):
        for bs in (art.get("symbols") or []):
            news_counts[bs.upper()] = news_counts.get(bs.upper(), 0) + 1
    trending_topics = {
        str(t.get("topic") or "").upper(): int(t.get("count") or 1)
        for t in (intel_snapshot.get("trending") or [])
    }

    drops = {
        "non_crypto": 0,
        "low_vol": 0,
        "wide_spread": 0,
        "low_atr_fee": 0,
        "fetch_err": 0,
    }
    tier1_pool: list[dict] = []
    tier2_pool: list[dict] = []
    for sym, tk in tickers.items():
        if _is_non_crypto_symbol(sym):
            drops["non_crypto"] += 1
            continue
        qvol = float(tk.get("quote_volume") or 0.0)
        if qvol < 15_000_000.0:
            drops["low_vol"] += 1
            continue
        spr = tk.get("spread_bps")
        if spr is None or float(spr) >= 8.0:
            drops["wide_spread"] += 1
            continue

        pr = prem_map.get(sym, {})
        base = sym.split("-")[0]
        n_hits = news_counts.get(base, 0) + (1 if base in trending_topics else 0)
        row = {
            "symbol": sym,
            "last_price": float(tk.get("last_price") or 0.0),
            "change_pct": float(tk.get("change_pct") or 0.0),
            "quote_volume_m": round(qvol / 1e6, 1),
            "quote_volume": qvol,
            "spread_bps": float(spr),
            "funding_rate": _safe_float(pr.get("funding_rate"), 0.0),
            "mins_to_funding": pr.get("mins_to_funding"),
            "intel_hits": n_hits,
        }
        if sym not in TIER1_EXCLUDE_MAJORS:
            tier1_pool.append(row)
        if qvol >= 50_000_000.0 and float(spr) < 4.0:
            tier2_pool.append(row)

    # Prioritize liquidity + momentum/intel so kline fetches stay fast
    tier1_pool.sort(key=lambda x: x["quote_volume_m"] * (1.0 + abs(x["change_pct"]) / 15.0 + 0.25 * x["intel_hits"]), reverse=True)
    tier2_pool.sort(key=lambda x: x["quote_volume_m"], reverse=True)

    shortlist: dict[str, dict] = {}
    for r in tier2_pool[:12] + tier1_pool[:shortlist_n]:
        shortlist.setdefault(r["symbol"], r)

    # Compute BTC 7d return baseline for ALT/BTC RS
    btc_ret_7d = None
    df_btc15, df_btc4h = _load_radar_klines("BTC-USDT", api_cfg)
    if df_btc15 is not None and len(df_btc15) > 10:
        c_b = df_btc15["close"].to_numpy(dtype=np.float64)
        rb = min(len(c_b) - 1, 7 * 96)
        if rb > 0 and c_b[-1 - rb] > 0:
            btc_ret_7d = ((c_b[-1] / c_b[-1 - rb]) - 1.0) * 100.0

    enriched: dict[str, dict] = {}
    for sym, r in shortlist.items():
        if sym == "BTC-USDT" and df_btc15 is not None and df_btc4h is not None:
            df15, df4h = df_btc15, df_btc4h
        else:
            # Fetch full ~30d (2880 15m bars) for Tier 2 structural candidates when uncached
            lb_bars = 2880 if (r["quote_volume"] >= 50_000_000.0 and r["spread_bps"] < 4.0) else 1000
            df15, df4h = _load_radar_klines(sym, api_cfg, lookback_15m_bars=lb_bars) if lb_bars != 1000 else _load_radar_klines(sym, api_cfg)
        if df15 is None or df4h is None or len(df15) < 50 or len(df4h) < 30:
            drops["fetch_err"] += 1
            continue
        m = _compute_short_metrics(sym, df15, df4h, btc_ret_7d, cfg)
        if m["atr_to_fee_ratio"] < MIN_ATR_TO_FEE_RATIO:
            drops["low_atr_fee"] += 1
            continue

        item = {**r, **m}
        # Tier 1 Hot Now Score: 7d RS momentum + ATR/Fee + 4h ADX + intel (excl BTC & ETH)
        item["hot_score"] = round(
            abs(item["alt_btc_rs_7d"]) * 0.25
            + min(item["atr_to_fee_ratio"], 20.0) * 0.45
            + (item["adx_4h"] / 15.0) * 1.2
            + item["intel_hits"] * 0.9
            + item["er_4h"] * 1.5
            + abs(item["funding_rate"]) * 15.0
            - item["spread_bps"] * 0.2,
            3,
        )
        # Tier 2 Evergreen Core Score: liquidity-first, tight spread, steady 30d ATR/Fee consistency
        spike_pen = max(0.0, item.get("spike_ratio", 1.0) - 1.20) * 3.0
        item["evergreen_score"] = round(
            math.log10(max(item["quote_volume_m"], 1.0)) * 5.0
            + (4.0 - min(item["spread_bps"], 4.0)) * 1.5
            + min(item["atr_to_fee_ratio"], 7.5) * 0.25
            + item["stability_score"] * 3.0
            - spike_pen,
            3,
        )
        enriched[sym] = item

    hot_now = sorted(
        [
            v for v in enriched.values()
            if v["symbol"] not in TIER1_EXCLUDE_MAJORS
            and v["quote_volume"] >= 15_000_000.0
            and v["spread_bps"] < 8.0
            and v["atr_to_fee_ratio"] >= MIN_ATR_TO_FEE_RATIO
        ],
        key=lambda x: x["hot_score"],
        reverse=True,
    )[:5]
    evergreen_core = sorted(
        [
            v for v in enriched.values()
            if v["quote_volume"] >= 50_000_000.0
            and v["spread_bps"] < 4.0
            and v["atr_to_fee_ratio"] >= MIN_ATR_TO_FEE_RATIO
        ],
        key=lambda x: x["evergreen_score"],
        reverse=True,
    )[:5]

    out = {
        "ok": True,
        "ts": time.time(),
        "universe_count": len(tickers),
        "tier1_eligible": len(tier1_pool),
        "tier2_eligible": len(tier2_pool),
        "drops": drops,
        "hot_now": hot_now,
        "evergreen_core": evergreen_core,
        "fear_greed": intel_snapshot.get("fear_greed", {}),
    }
    state_io.atomic_write_json(cache_path, out)
    return out


def compute_pair_fingerprint(
    symbol: str,
    days: int = 180,
    config: dict | None = None,
    intel_snapshot: dict | None = None,
) -> dict:
    """Deterministic microstructure fingerprint over N days for AI grid proposal."""
    cfg = copy.deepcopy(config or state_io.load_json_safe(CONFIG_FILE, {}))
    sym_u = symbol.upper()
    cfg["symbols"] = [sym_u]
    btc_sym = cfg.get("btc_symbol", "BTC-USDT")

    df15, _, df4h, _ = sweep.load_dataset(cfg, days=days, need_btc=False, refresh=False)
    df_btc15 = df15 if sym_u == btc_sym.upper() else sweep.load_btc_15m(cfg, days=days, refresh=False)

    c = df15["close"].to_numpy(dtype=np.float64)
    h = df15["high"].to_numpy(dtype=np.float64)
    l = df15["low"].to_numpy(dtype=np.float64)
    atr15 = indicators.atr(df15, 14).to_numpy(dtype=np.float64)
    valid = ~np.isnan(atr15) & (c > 0)
    atr_pct = (atr15[valid] / c[valid]) * 100.0

    reg = regime.compute_4h_regime_series(df4h, cfg.get("regime", {}))
    chop_4h_pct = float(np.mean(reg["state"] == "CHOP") * 100.0) if len(reg["state"]) else 50.0
    adx_valid = reg["adx"][~np.isnan(reg["adx"])]
    er_valid = reg["er"][~np.isnan(reg["er"])]

    # Sweep reversal rate (16-bar sweep that reverses >= 0.5*ATR within 6 bars)
    sw_total = sw_rev = 0
    bo_total = bo_cont = 0
    for i in range(25, len(df15) - 7):
        a = atr15[i]
        if np.isnan(a) or a <= 0:
            continue
        prev_lo = float(np.min(l[i - 16 : i]))
        prev_hi = float(np.max(h[i - 16 : i]))
        if l[i] < prev_lo:
            sw_total += 1
            if np.max(c[i + 1 : i + 7]) >= c[i] + 0.5 * a:
                sw_rev += 1
        elif h[i] > prev_hi:
            sw_total += 1
            if np.min(c[i + 1 : i + 7]) <= c[i] - 0.5 * a:
                sw_rev += 1

        hi20 = float(np.max(h[i - 20 : i]))
        lo20 = float(np.min(l[i - 20 : i]))
        if c[i] > hi20:
            bo_total += 1
            if np.max(h[i + 1 : i + 7]) >= c[i] + 0.5 * a:
                bo_cont += 1
        elif c[i] < lo20:
            bo_total += 1
            if np.min(l[i + 1 : i + 7]) <= c[i] - 0.5 * a:
                bo_cont += 1

    atr_med = float(np.median(atr_pct)) if len(atr_pct) else 0.0
    fee_to_1r = 0.07 / max(atr_med * 1.5, 0.01)

    # ALT/BTC correlation & 30d RS
    alt_btc_corr = 1.0
    alt_btc_rs_30d = 0.0
    if sym_u != btc_sym.upper() and df_btc15 is not None and not df_btc15.empty:
        btc_ts = df_btc15["ts"].to_numpy(dtype=np.int64)
        btc_c = df_btc15["close"].to_numpy(dtype=np.float64)
        ts15 = df15["ts"].to_numpy(dtype=np.int64)
        idx = np.searchsorted(btc_ts, ts15, side="right") - 1
        ok_m = idx >= 0
        if np.sum(ok_m) > 50:
            ac = c[ok_m]
            bc = btc_c[idx[ok_m]]
            ar = np.diff(ac) / np.maximum(ac[:-1], 1e-9)
            br = np.diff(bc) / np.maximum(bc[:-1], 1e-9)
            if np.std(ar) > 0 and np.std(br) > 0:
                alt_btc_corr = float(np.corrcoef(ar, br)[0, 1])
            rb = min(len(ac) - 1, 30 * 96)
            if rb > 0 and ac[-1 - rb] > 0 and bc[-1 - rb] > 0:
                alt_btc_rs_30d = ((ac[-1] / ac[-1 - rb]) - (bc[-1] / bc[-1 - rb])) * 100.0

    intel = intel_snapshot if intel_snapshot is not None else intel_feed.load_cached_intel()
    base = sym_u.split("-")[0]
    rel_hl = [
        a.get("title")
        for a in (intel.get("articles") or [])
        if isinstance(a, dict) and base in [str(s).upper() for s in (a.get("symbols") or [])]
    ][:5]

    return {
        "symbol": sym_u,
        "days": days,
        "bars_15m": len(df15),
        "atr_pct_median": round(atr_med, 3),
        "atr_pct_p25": round(float(np.percentile(atr_pct, 25)) if len(atr_pct) else 0.0, 3),
        "atr_pct_p75": round(float(np.percentile(atr_pct, 75)) if len(atr_pct) else 0.0, 3),
        "chop_4h_pct": round(chop_4h_pct, 1),
        "adx_4h_median": round(float(np.median(adx_valid)) if len(adx_valid) else 0.0, 1),
        "er_4h_median": round(float(np.median(er_valid)) if len(er_valid) else 0.0, 3),
        "sweep_reversal_rate": round(sw_rev / max(sw_total, 1), 3),
        "breakout_follow_through": round(bo_cont / max(bo_total, 1), 3),
        "fee_to_1r_ratio": round(fee_to_1r, 3),
        "alt_btc_corr": round(alt_btc_corr, 3),
        "alt_btc_rs_30d_pct": round(alt_btc_rs_30d, 2),
        "recent_headlines": rel_hl,
    }


def validate_proposed_grid(proposal: dict) -> dict:
    """
    Hard schema validator for AI-proposed parameter grids:
      - strategy must be in {v6.1, early_ifvg, squeeze_ignition}
      - total combinations <= 20
      - risk_pct <= 3.0
      - max_fee_to_r_pct <= 0.12
      - no martingale or arbitrary code keys
    """
    if not isinstance(proposal, dict):
        raise ValueError("Proposal must be a JSON object")
    strat = str(proposal.get("strategy") or "").strip().lower()
    if strat not in ALLOWED_PROPOSAL_STRATEGIES:
        raise ValueError(f"Strategy '{strat}' not in {sorted(ALLOWED_PROPOSAL_STRATEGIES)}")

    grid = proposal.get("grid")
    if not isinstance(grid, dict) or not grid:
        raise ValueError("Proposal 'grid' must be a non-empty dict of parameter lists")

    total_combos = 1
    clean_grid: dict[str, list] = {}
    for raw_k, vals in grid.items():
        k = str(raw_k).strip()
        low_k = k.lower()
        if any(fk in low_k for fk in FORBIDDEN_PROPOSAL_KEYS):
            raise ValueError(f"Forbidden key in proposal: '{k}'")
        if not isinstance(vals, list) or not vals:
            raise ValueError(f"Grid entry '{k}' must be a non-empty list")
        if len(vals) > 10:
            raise ValueError(f"Grid entry '{k}' has too many values ({len(vals)})")
        total_combos *= len(vals)

        leaf = low_k.split(".")[-1]
        for v in vals:
            if isinstance(v, (dict, set, tuple)):
                raise ValueError(f"Unsupported nested value in grid '{k}'")
            if leaf == "risk_pct" and not (0.0 < float(v) <= 3.0):
                raise ValueError(f"risk_pct {v} exceeds hard cap 3.0")
            if leaf == "max_fee_to_r_pct" and not (0.0 < float(v) <= 0.12):
                raise ValueError(f"max_fee_to_r_pct {v} exceeds hard cap 0.12")
            if leaf == "anti_tilt_mult" and float(v) > 1.0:
                raise ValueError(f"anti_tilt_mult {v} > 1.0 forbidden")
        clean_grid[k] = list(vals)

    if total_combos > 20:
        raise ValueError(f"Grid exceeds max 20 combinations ({total_combos})")

    return {
        "strategy": strat,
        "grid": clean_grid,
        "total_combos": total_combos,
        "rationale": str(proposal.get("rationale") or "")[:120],
    }


def _heuristic_proposal(fingerprint: dict) -> dict:
    sw_rev = float(fingerprint.get("sweep_reversal_rate", 0.0))
    bo_ft = float(fingerprint.get("breakout_follow_through", 0.0))
    chop_pct = float(fingerprint.get("chop_4h_pct", 50.0))

    if sw_rev >= 0.45 or chop_pct >= 52.0:
        return {
            "strategy": "early_ifvg",
            "grid": {
                "early_catcher.entry_mode": ["maker_retest", "taker"],
                "early_catcher.rs_btc_mode": ["off", "confirm"],
                "risk.risk_pct": [3.0],
                "early_catcher.max_fee_to_r_pct": [0.10],
            },
            "rationale": "High sweep-reversal/chop favors IFVG sprint",
        }
    if bo_ft >= 0.45:
        return {
            "strategy": "squeeze_ignition",
            "grid": {
                "early_catcher.entry_mode": ["taker", "maker_retest"],
                "early_catcher.regime_filter": ["all", "chop_only"],
                "risk.risk_pct": [3.0],
                "early_catcher.max_fee_to_r_pct": [0.10],
            },
            "rationale": "Strong breakout follow-through favors Squeeze Ignition",
        }
    return {
        "strategy": "v6.1",
        "grid": {
            "regime.chop_mode": ["half_size", "pause"],
            "strategy.min_score": [6, 7],
            "risk.risk_pct": [3.0],
        },
        "rationale": "Balanced trend structure favors v6.1 MTF",
    }


def propose_pair_grid(
    symbol: str,
    fingerprint: dict,
    cfg: dict | None = None,
    configs_dir: str = CONFIGS_DIR,
) -> dict:
    """Requests AI proposal, validates schema strictly, falls back to heuristic if needed, and saves grid JSON."""
    base_cfg = cfg or state_io.load_json_safe(CONFIG_FILE, {})
    sym_u = symbol.upper()
    raw_llm = ai_analyst.propose_pair_grid_llm(sym_u, fingerprint, base_cfg)

    source = "llm"
    validated = None
    if raw_llm is not None:
        try:
            validated = validate_proposed_grid(raw_llm)
        except ValueError:
            validated = None

    if validated is None:
        source = "heuristic_fallback"
        validated = validate_proposed_grid(_heuristic_proposal(fingerprint))

    os.makedirs(configs_dir, exist_ok=True)
    grid_path = os.path.join(configs_dir, f"grid_{sym_u}.json")
    payload = {
        "symbol": sym_u,
        "source": source,
        "strategy": validated["strategy"],
        "grid": validated["grid"],
        "total_combos": validated["total_combos"],
        "rationale": validated["rationale"],
    }
    state_io.atomic_write_json(grid_path, payload)
    payload["grid_path"] = grid_path
    return payload


def check_promotion_gates(
    metrics: dict,
    days: int = 180,
    exec_tf: str | None = None,
) -> tuple[bool, list[str], dict]:
    """
    Enforces the 5 mechanical promotion gates:
      1. Stitched OOS PF >= 1.25
      2. Profitable windows >= 4/5 (or 3/5 with min_window_pf >= 0.70)
      3. Worst-window Floating EqDD <= 25.0%
      4. OOS trades >= TF-aware floor:
         - 15m (or default): >= 40 (or >= 25 when days <= 90)
         - 1h: >= 25
         - 4h: >= 15
      5. Total fees < 35.0% of gross pre-fee profit
    """
    oos_pf = float(metrics.get("stitched_oos_pf", 0.0))
    prof_w = int(metrics.get("profitable_windows", 0))
    n_win = int(metrics.get("n_windows", 5))
    min_win_pf = float(metrics.get("min_window_pf", 0.0))
    worst_eq_dd = float(metrics.get("worst_eq_dd_pct", 100.0))
    oos_trades = int(metrics.get("oos_trades", 0))
    fee_pct_gross = float(metrics.get("fee_pct_gross", 999.0))
    tf_l = str(exec_tf or metrics.get("tf") or "").lower().strip()
    if tf_l == "4h":
        min_trades_req = 15
    elif tf_l == "1h":
        min_trades_req = 25
    else:
        min_trades_req = 25 if days <= 90 else 40

    g1 = oos_pf >= 1.25
    g2 = (prof_w >= 4) or (n_win >= 5 and prof_w >= 3 and min_win_pf >= 0.70)
    g3 = worst_eq_dd <= 25.0
    g4 = oos_trades >= min_trades_req
    g5 = fee_pct_gross < 35.0

    failed: list[str] = []
    if not g1:
        failed.append(f"OOS PF {oos_pf:.2f} < 1.25")
    if not g2:
        failed.append(f"Profitable windows {prof_w}/{n_win} (min win PF {min_win_pf:.2f}) failed 4/5 or 3/5+0.70")
    if not g3:
        failed.append(f"Worst EqDD {worst_eq_dd:.1f}% > 25.0%")
    if not g4:
        failed.append(f"OOS trades {oos_trades} < {min_trades_req}")
    if not g5:
        failed.append(f"Fees {fee_pct_gross:.1f}% of gross >= 35.0%")

    gates = {
        "pf_gate": g1,
        "windows_gate": g2,
        "eq_dd_gate": g3,
        "trades_gate": g4,
        "fees_gate": g5,
    }
    return len(failed) == 0, failed, gates


def evaluate_proposal_gates(
    symbol: str,
    proposal: dict,
    cfg: dict | None = None,
    days: int = 180,
    wf_windows: int = 5,
    wf_ratio: float = 3.0,
    wf_type: str = "rolling",
    configs_dir: str = CONFIGS_DIR,
) -> dict:
    """Runs rolling WF (strictly --no-baseline) over proposal grid and enforces all 5 hard promotion gates."""
    base_cfg = copy.deepcopy(cfg or state_io.load_json_safe(CONFIG_FILE, {}))
    sym_u = symbol.upper()
    base_cfg["symbols"] = [sym_u]
    base_cfg.setdefault("risk", {})["sizing_mode"] = "percent"
    base_cfg["risk"]["maker_tp"] = True

    validated = validate_proposed_grid(proposal)
    strat_name = validated["strategy"]
    grid = validated["grid"]
    base_cfg.setdefault("strategy", {})["name"] = strat_name

    keys = list(grid.keys())
    jobs: list[tuple[str, dict]] = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        ov = dict(zip(keys, vals))
        c_job = sweep.apply_overrides(base_cfg, ov)
        jobs.append((sweep._format_label(ov), c_job))

    need_btc_1h = any(c.get("strategy", {}).get("btc_mode", "Off") != "Off" for _, c in jobs)
    full_data = sweep.load_dataset(base_cfg, days=days, need_btc=need_btc_1h, refresh=False)
    need_btc_15m = any(
        strategies.get_early_cfg(c).get("rs_btc_mode", "off") == "confirm" and strat_name != "v6.1"
        for _, c in jobs
    )
    df_btc_15m = (
        (full_data[0] if sym_u == base_cfg.get("btc_symbol", "BTC-USDT").upper() else sweep.load_btc_15m(base_cfg, days=days, refresh=False))
        if need_btc_15m else None
    )

    windows = sweep._build_wf_windows(
        *full_data,
        n_windows=wf_windows,
        is_oos_ratio=wf_ratio,
        wf_type=wf_type,
        df_btc_15m=df_btc_15m,
    )

    tot_gw = tot_gl = tot_net = tot_fees = 0.0
    tot_n = prof_w = 0
    worst_eq_dd = 0.0
    min_win_pf = 99.0
    chosen_cfg = jobs[0][1]
    chosen_lbl = jobs[0][0]

    for win in windows:
        is_d = win["is"][0]
        oos_d = win["oos"][0]
        best_fit = -1e9
        best_lbl, best_c = jobs[0]
        for lbl, c_j in jobs:
            use_b = c_j.get("strategy", {}).get("btc_mode", "Off") != "Off"
            r_is = backtester.run_backtest(is_d[0], is_d[1], is_d[2], c_j, is_d[3] if use_b else None, df_btc_15m=is_d[4])
            fit = sweep._wf_fitness(r_is, "score") if int(r_is.get("n", 0)) >= 8 else (-100.0 + float(r_is.get("net", 0.0)))
            if fit > best_fit:
                best_fit = fit
                best_lbl, best_c = lbl, c_j

        use_b = best_c.get("strategy", {}).get("btc_mode", "Off") != "Off"
        r_oos = backtester.run_backtest(oos_d[0], oos_d[1], oos_d[2], best_c, oos_d[3] if use_b else None, df_btc_15m=oos_d[4])
        chosen_cfg, chosen_lbl = best_c, best_lbl

        on = int(r_oos.get("n", 0))
        gw, gl = sweep._extract_gross(r_oos)
        net_v = float(r_oos.get("net", 0.0))
        tot_n += on
        tot_gw += gw
        tot_gl += gl
        tot_net += net_v
        tot_fees += float(r_oos.get("total_fees", 0.0))
        eq_dd = float(r_oos.get("max_eq_dd_pct", r_oos.get("max_dd_pct", 0.0)))
        worst_eq_dd = max(worst_eq_dd, eq_dd)
        win_pf = float(r_oos.get("pf", 0.0)) if on > 0 else 0.0
        min_win_pf = min(min_win_pf, win_pf)
        if net_v > 0:
            prof_w += 1

    stitched_pf = (tot_gw / tot_gl) if tot_gl > 0 else (99.0 if tot_gw > 0 else 0.0)
    fee_pct_gross = (tot_fees / tot_gw * 100.0) if tot_gw > 0 else (999.0 if tot_fees > 0 else 0.0)
    metrics = {
        "symbol": sym_u,
        "strategy": strat_name,
        "days": days,
        "oos_trades": tot_n,
        "stitched_oos_pf": round(stitched_pf, 2),
        "oos_net": round(tot_net, 2),
        "oos_fees": round(tot_fees, 2),
        "fee_pct_gross": round(fee_pct_gross, 1),
        "profitable_windows": prof_w,
        "n_windows": len(windows),
        "min_window_pf": round(min_win_pf if windows else 0.0, 2),
        "worst_eq_dd_pct": round(worst_eq_dd, 1),
        "selected_label": chosen_lbl,
    }
    passed, failed_gates, gates = check_promotion_gates(metrics, days=days)

    config_path = ""
    if passed:
        os.makedirs(configs_dir, exist_ok=True)
        config_path = os.path.join(configs_dir, f"proposed_{sym_u}.json")
        state_io.atomic_write_json(config_path, chosen_cfg)

    return {
        "ok": True,
        "passed": passed,
        "config_path": config_path,
        "gates": gates,
        "failed_gates": failed_gates,
        "metrics": metrics,
    }


def _print_scan_tables(res: dict) -> None:
    if not res.get("ok"):
        print(f"[RADAR ERR] {res.get('msg')}")
        return
    fg = res.get("fear_greed") or {}
    fg_s = f" | Fear&Greed: {fg.get('value')} ({fg.get('classification')})" if fg.get("value") is not None else ""
    print(f"[RADAR] Universe={res['universe_count']} | Tier1 Eligible={res['tier1_eligible']} | Tier2 Eligible={res['tier2_eligible']}{fg_s}")
    drops = res.get("drops") or {}
    if drops:
        print(
            "[DROPS] "
            f"non_crypto={drops.get('non_crypto', 0)} | "
            f"low_vol(<$15M)={drops.get('low_vol', 0)} | "
            f"wide_spread(>=8bp)={drops.get('wide_spread', 0)} | "
            f"low_atr_fee(<4.0)={drops.get('low_atr_fee', 0)} | "
            f"fetch_err={drops.get('fetch_err', 0)}"
        )

    for title, key in (("=== TIER 1: HOT NOW (Excl. BTC/ETH, >=$15M, <8bps, ATR/Fee>=4) ===", "hot_now"), ("=== TIER 2: EVERGREEN CORE (>=$50M, <4bps, 30d Consistency) ===", "evergreen_core")):
        print(f"\n{title}")
        print(f"{'Rank':>4} {'Symbol':<15} {'Vol24h$M':>9} {'SprdBps':>8} {'ATR7d%':>7} {'ATR30d%':>7} {'ATR/Fee':>8} {'RS7d%':>7} {'4hADX':>6} {'4hER':>6} {'Fund%':>8} {'Intel':>5}")
        for idx, r in enumerate(res.get(key, []), 1):
            print(
                f"{idx:>4} {r['symbol']:<15} {r['quote_volume_m']:>8.1f}M {r['spread_bps']:>8.2f} "
                f"{r['atr_pct_7d']:>7.3f} {r.get('atr_pct_30d', 0.0):>7.3f} {r['atr_to_fee_ratio']:>8.2f} {r['alt_btc_rs_7d']:>+7.2f} "
                f"{r['adx_4h']:>6.1f} {r['er_4h']:>6.3f} {r['funding_rate']:>+8.4f} {r['intel_hits']:>5}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-Tier Pair Discovery Radar & AI Proposal Pipeline")
    parser.add_argument("--scan-only", action="store_true", help="Scan public BingX universe + RSS/intel and print top 5 tables")
    parser.add_argument("--research", type=str, default="", help="Run Fingerprint -> AI Proposal -> Sweep Gates for a symbol")
    parser.add_argument("--days", type=int, default=180)
    args = parser.parse_args()

    cfg = state_io.load_json_safe(CONFIG_FILE, {})
    if args.research:
        sym = args.research.upper()
        fp = compute_pair_fingerprint(sym, days=args.days, config=cfg)
        print("[FINGERPRINT]", json.dumps(fp, indent=2))
        prop = propose_pair_grid(sym, fp, cfg)
        print("[PROPOSAL]", json.dumps(prop, indent=2))
        eval_res = evaluate_proposal_gates(sym, prop, cfg, days=args.days)
        print("[GATES]", json.dumps(eval_res, indent=2))
    else:
        scan_res = scan_universe(cfg)
        _print_scan_tables(scan_res)

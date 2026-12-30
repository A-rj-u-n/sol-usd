"""
Isolated, rate-limit-safe 2-stage Early Ignition Anomaly Radar (alert + analysis only).

HARD EXECUTION BOUNDARY:
  - Strictly read-only public market data + atomic state persistence in anomaly_state.json.
  - NEVER places exchange orders and NEVER reads/modifies trades.csv or execution.py.
"""

import math
import os
import time
import numpy as np
import pandas as pd

import ai_analyst
import bingx_api
import indicators
import intel_feed
import pair_radar
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
ANOMALY_STATE_FILE = os.path.join(BASE_DIR, "anomaly_state.json")

MAX_SNAPSHOTS = 36          # 6h @ 10m cadence
MAX_SNAPSHOT_AGE_SEC = 6 * 3600
MAX_RECENT_ALERTS = 20
MAX_STAGE2_CANDIDATES = 5
FUNDING_ANOMALY_DEC = 0.0005  # 0.05% per funding interval


def _safe_float(v, default: float = 0.0) -> float:
    try:
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def _default_state() -> dict:
    return {
        "last_scan_ts": 0.0,
        "snapshots": [],
        "oi_cache": {},
        "cooldowns": {},
        "muted_until": {},
        "recent_alerts": [],
    }


def load_state(state_path: str | None = None) -> dict:
    path = state_path or ANOMALY_STATE_FILE
    raw = state_io.load_json_safe(path, {})
    st = _default_state()
    if isinstance(raw, dict):
        for k in st:
            if k in raw:
                st[k] = raw[k]
    return st


def save_state(st: dict, state_path: str | None = None) -> None:
    state_io.atomic_write_json(state_path or ANOMALY_STATE_FILE, st)


def get_radar_cfg(config: dict | None = None) -> dict:
    base = (config or {}).get("anomaly_radar", {}) or {}
    return {
        "enabled": bool(base.get("enabled", True)),
        "scan_interval_min": max(1, int(base.get("scan_interval_min", 10))),
        "min_vol_24h_usd": float(base.get("min_vol_24h_usd", 5_000_000)),
        "min_1h_pct": float(base.get("min_1h_pct", 6.0)),
        "min_4h_pct": float(base.get("min_4h_pct", 12.0)),
        "cooldown_hours": float(base.get("cooldown_hours", 6.0)),
        "max_alerts_per_cycle": max(1, int(base.get("max_alerts_per_cycle", 3))),
    }


def mute_symbol(
    symbol: str,
    hours: float = 24.0,
    state_path: str | None = None,
    now_ts: float | None = None,
) -> float:
    path = state_path or ANOMALY_STATE_FILE
    sym_u = str(symbol or "").upper().strip()
    now = float(now_ts if now_ts is not None else time.time())
    until = now + max(0.0, float(hours)) * 3600.0
    st = load_state(path)
    st.setdefault("muted_until", {})[sym_u] = until
    save_state(st, path)
    return until


def unmute_symbol(symbol: str, state_path: str | None = None) -> bool:
    path = state_path or ANOMALY_STATE_FILE
    sym_u = str(symbol or "").upper().strip()
    st = load_state(path)
    mutes = st.setdefault("muted_until", {})
    existed = sym_u in mutes
    mutes.pop(sym_u, None)
    save_state(st, path)
    return existed


def is_muted(symbol: str, st: dict, now_ts: float | None = None) -> bool:
    now = float(now_ts if now_ts is not None else time.time())
    until = _safe_float((st.get("muted_until") or {}).get(str(symbol).upper()), 0.0)
    return until > now


def get_recent_alerts(limit: int = 10, state_path: str | None = None) -> list[dict]:
    st = load_state(state_path or ANOMALY_STATE_FILE)
    alerts = st.get("recent_alerts") or []
    return list(reversed(alerts[-max(1, int(limit)):]))


def _trim_snapshots(snapshots: list[dict], now_ts: float) -> list[dict]:
    cutoff = now_ts - MAX_SNAPSHOT_AGE_SEC
    kept = [s for s in snapshots if isinstance(s, dict) and _safe_float(s.get("ts"), 0.0) >= cutoff]
    if len(kept) > MAX_SNAPSHOTS:
        kept = kept[-MAX_SNAPSHOTS:]
    return kept


def _find_snapshot_at_age(snapshots: list[dict], now_ts: float, target_sec: float, min_sec: float) -> dict | None:
    """Finds snapshot closest to target_sec ago (requiring at least min_sec age)."""
    best = None
    best_diff = 1e18
    for snap in snapshots:
        age = now_ts - _safe_float(snap.get("ts"), 0.0)
        if age < min_sec:
            continue
        diff = abs(age - target_sec)
        if diff < best_diff:
            best_diff = diff
            best = snap
    return best


def _pct_change(cur: float, prev: float) -> float:
    if prev <= 0.0 or cur <= 0.0:
        return 0.0
    return ((cur / prev) - 1.0) * 100.0


def _classify_anomaly(chg_24h_pct: float) -> str:
    return "EXTENDED_SQUEEZE" if abs(float(chg_24h_pct)) >= 50.0 else "EARLY_IGNITION"


def _relevant_headlines(symbol: str, intel_snapshot: dict | None = None) -> list[str]:
    intel = intel_snapshot if intel_snapshot is not None else intel_feed.load_cached_intel()
    base = str(symbol or "").upper().split("-")[0].strip()
    if not base:
        return []
    out: list[str] = []
    for art in (intel.get("articles") or []):
        if not isinstance(art, dict):
            continue
        syms = [str(s).upper() for s in (art.get("symbols") or [])]
        title = str(art.get("title") or "").strip()
        if title and (base in syms or base.lower() in title.lower()):
            out.append(title)
    return out[:6]


def fetch_stage2_tape(
    symbol: str,
    config: dict | None = None,
    oi_cache: dict[str, float] | None = None,
    stage1_row: dict | None = None,
    spacing_sec: float = 0.0,
) -> dict:
    """
    Fetches Stage-2 derivatives tape for one symbol using strictly public read-only endpoints.
    Reusable by both automated scan_anomalies() and on-demand /scan <SYMBOL>.
    """
    cfg = config or state_io.load_json_safe(CONFIG_FILE, {})
    api_cfg = cfg.get("api", {})
    pub_exec = {"mode": "live"}
    sym_u = str(symbol or "").upper().strip()

    df15 = bingx_api.fetch_klines(sym_u, "15m", 120, api_cfg)
    if spacing_sec > 0:
        time.sleep(min(spacing_sec, 0.35))
    book = bingx_api.fetch_book_ticker(sym_u, exec_cfg=pub_exec)
    if spacing_sec > 0:
        time.sleep(min(spacing_sec, 0.35))
    oi_res = bingx_api.fetch_open_interest(sym_u, exec_cfg=pub_exec, oi_cache=oi_cache)
    prem = None
    if stage1_row is None:
        prem = bingx_api.fetch_premium_index(sym_u, exec_cfg=pub_exec)

    c = df15["close"].to_numpy(dtype=np.float64)
    h = df15["high"].to_numpy(dtype=np.float64)
    l = df15["low"].to_numpy(dtype=np.float64)
    v = df15["volume"].to_numpy(dtype=np.float64)
    price = float(c[-1]) if len(c) else _safe_float((stage1_row or {}).get("price"), 0.0)

    # Volume multiples vs causal SMA20
    vol_sma20 = float(np.mean(v[-21:-1])) if len(v) >= 21 else (float(np.mean(v[:-1])) if len(v) > 1 else 1.0)
    vol_mult_15m = float(v[-1] / max(vol_sma20, 1e-9)) if len(v) else 1.0
    if len(v) >= 24:
        v_1h = float(np.sum(v[-4:]))
        prior_blocks = [float(np.sum(v[k - 4:k])) for k in range(len(v) - 4, max(4, len(v) - 84), -4)]
        avg_1h = float(np.mean(prior_blocks)) if prior_blocks else max(v_1h, 1.0)
        vol_mult_1h = v_1h / max(avg_1h, 1e-9)
    else:
        vol_mult_1h = vol_mult_15m

    atr_s = indicators.atr(df15, 14).to_numpy(dtype=np.float64)
    atr_val = float(atr_s[-1]) if (len(atr_s) and not math.isnan(atr_s[-1])) else 0.0
    atr_pct = (atr_val / max(price, 1e-9)) * 100.0
    atr_to_fee = atr_pct / 0.07

    # Price % changes (prefer rolling Stage-1 snapshot metrics if available, else compute from 15m klines)
    def _kline_chg(bars_back: int) -> float:
        if len(c) > bars_back and c[-1 - bars_back] > 0:
            return ((c[-1] / c[-1 - bars_back]) - 1.0) * 100.0
        return 0.0

    s1 = stage1_row or {}
    chg_15m = _safe_float(s1.get("chg_15m_pct"), _kline_chg(1))
    chg_1h = _safe_float(s1.get("chg_1h_pct"), _kline_chg(4))
    chg_4h = _safe_float(s1.get("chg_4h_pct"), _kline_chg(16))
    chg_24h = _safe_float(s1.get("chg_24h_pct"), _kline_chg(min(96, max(1, len(c) - 1))))
    if chg_1h == 0.0 and len(c) > 4:
        chg_1h = _kline_chg(4)
    if chg_4h == 0.0 and len(c) > 16:
        chg_4h = _kline_chg(16)

    # Funding (bingx_api returns percent, e.g. 0.05 == 0.05% == 0.0005 decimal)
    if stage1_row is not None:
        fr_pct = _safe_float(s1.get("funding_rate_pct"), 0.0)
        mins_to_funding = s1.get("mins_to_funding")
    elif prem and prem.get("ok"):
        fr_pct = _safe_float(prem.get("funding_rate"), 0.0)
        mins_to_funding = prem.get("mins_to_funding")
    else:
        fr_pct = 0.0
        mins_to_funding = None
    fr_dec = fr_pct / 100.0

    n_15 = min(len(h), 12)
    n_1h = min(len(h), 32)
    n_4h = min(len(h), 96)
    swings = {
        "high_15m": round(float(np.max(h[-n_15:])), 8) if n_15 else price,
        "low_15m": round(float(np.min(l[-n_15:])), 8) if n_15 else price,
        "high_1h": round(float(np.max(h[-n_1h:])), 8) if n_1h else price,
        "low_1h": round(float(np.min(l[-n_1h:])), 8) if n_1h else price,
        "high_4h": round(float(np.max(h[-n_4h:])), 8) if n_4h else price,
        "low_4h": round(float(np.min(l[-n_4h:])), 8) if n_4h else price,
    }

    classification = _classify_anomaly(chg_24h)
    return {
        "symbol": sym_u,
        "price": price,
        "chg_15m_pct": round(chg_15m, 2),
        "chg_1h_pct": round(chg_1h, 2),
        "chg_4h_pct": round(chg_4h, 2),
        "chg_24h_pct": round(chg_24h, 2),
        "vol_mult_15m": round(vol_mult_15m, 2),
        "vol_mult_1h": round(vol_mult_1h, 2),
        "vol_accel": round(_safe_float(s1.get("vol_accel"), 0.0), 3),
        "quote_volume_usd": _safe_float(s1.get("quote_volume_usd"), 0.0),
        "atr_pct": round(atr_pct, 3),
        "atr_to_fee_ratio": round(atr_to_fee, 2),
        "funding_rate_pct": round(fr_pct, 5),
        "funding_rate_dec": round(fr_dec, 7),
        "mins_to_funding": mins_to_funding,
        "open_interest": oi_res.get("open_interest") if oi_res.get("ok") else None,
        "oi_delta_pct": oi_res.get("oi_delta_pct") if oi_res.get("ok") else None,
        "spread_bps": book.get("spread_bps") if book.get("ok") else None,
        "swings": swings,
        "classification": classification,
        "df_15m": df15,
    }


def scan_anomalies(
    config: dict | None = None,
    state_path: str | None = None,
    now_ts: float | None = None,
    spacing_sec: float = 1.1,
    with_ai: bool = True,
) -> dict:
    """
    Runs the strict 2-stage funnel:
      Stage 1: 2 bulk calls only (ticker + premiumIndex with symbol omitted).
      Stage 2: deep dive on top <= 5 candidates spaced >= spacing_sec apart.
    Never throws on API failure and never touches execution.py / trades.csv.
    """
    path = state_path or ANOMALY_STATE_FILE
    cfg = config or state_io.load_json_safe(CONFIG_FILE, {})
    rcfg = get_radar_cfg(cfg)
    now = float(now_ts if now_ts is not None else time.time())
    st = load_state(path)
    pub_exec = {"mode": "live"}

    # Stage 1: exactly 2 bulk calls
    t_res = bingx_api.fetch_universe_tickers(exec_cfg=pub_exec)
    p_res = bingx_api.fetch_premium_index(symbol=None, exec_cfg=pub_exec)
    if not t_res.get("ok"):
        return {"ok": False, "msg": f"Stage-1 ticker failed: {t_res.get('msg')}", "alerts": [], "candidates": 0}

    tickers = t_res.get("tickers") or {}
    prem_map = p_res.get("items", {}) if p_res.get("ok") else {}

    snap_data: dict[str, list[float]] = {}
    filtered_syms: dict[str, dict] = {}
    for sym, tk in tickers.items():
        if pair_radar._is_non_crypto_symbol(sym):
            continue
        qvol = _safe_float(tk.get("quote_volume"), 0.0)
        if qvol < rcfg["min_vol_24h_usd"]:
            continue
        px = _safe_float(tk.get("last_price"), 0.0)
        if px <= 0.0:
            continue
        pr = prem_map.get(sym, {})
        fr_pct = _safe_float(pr.get("funding_rate"), 0.0)
        fr_dec = fr_pct / 100.0
        chg_24h = _safe_float(tk.get("change_pct"), 0.0)
        snap_data[sym] = [px, round(qvol, 0), round(fr_dec, 7), round(chg_24h, 2)]
        filtered_syms[sym] = {
            "symbol": sym,
            "price": px,
            "quote_volume_usd": qvol,
            "funding_rate_pct": fr_pct,
            "funding_rate_dec": fr_dec,
            "mins_to_funding": pr.get("mins_to_funding"),
            "chg_24h_pct": chg_24h,
            "spread_bps": tk.get("spread_bps"),
        }

    # Append snapshot & trim ring buffer to <= 6h / max 36 entries
    prev_snaps = _trim_snapshots(st.get("snapshots") or [], now)
    snap_15m = _find_snapshot_at_age(prev_snaps, now, 15 * 60, 10 * 60)
    snap_1h = _find_snapshot_at_age(prev_snaps, now, 60 * 60, 45 * 60)
    snap_4h = _find_snapshot_at_age(prev_snaps, now, 4 * 3600, 3 * 3600)

    snaps = _trim_snapshots(prev_snaps + [{"ts": now, "data": snap_data}], now)
    st["snapshots"] = snaps
    st["last_scan_ts"] = now

    cooldowns = st.setdefault("cooldowns", {})
    # Prune expired cooldowns/mutes
    st["cooldowns"] = {k: v for k, v in cooldowns.items() if _safe_float(v, 0.0) > now}
    st["muted_until"] = {k: v for k, v in (st.get("muted_until") or {}).items() if _safe_float(v, 0.0) > now}

    stage1_candidates: list[dict] = []
    for sym, info in filtered_syms.items():
        if is_muted(sym, st, now_ts=now):
            continue
        if _safe_float(st["cooldowns"].get(sym), 0.0) > now:
            continue

        px = info["price"]
        d15 = (snap_15m or {}).get("data", {}).get(sym)
        d1h = (snap_1h or {}).get("data", {}).get(sym)
        d4h = (snap_4h or {}).get("data", {}).get(sym)
        chg_15m = _pct_change(px, _safe_float(d15[0])) if d15 else 0.0
        chg_1h = _pct_change(px, _safe_float(d1h[0])) if d1h else 0.0
        chg_4h = _pct_change(px, _safe_float(d4h[0])) if d4h else 0.0
        vol_accel = _pct_change(info["quote_volume_usd"], _safe_float(d1h[1])) / 100.0 if (d1h and len(d1h) > 1) else 0.0

        fr_dec = info["funding_rate_dec"]
        flagged = (
            abs(chg_1h) >= rcfg["min_1h_pct"]
            or abs(chg_4h) >= rcfg["min_4h_pct"]
            or (abs(fr_dec) >= FUNDING_ANOMALY_DEC and abs(chg_1h) >= 3.0)
        )
        if not flagged:
            continue

        info.update({
            "chg_15m_pct": round(chg_15m, 2),
            "chg_1h_pct": round(chg_1h, 2),
            "chg_4h_pct": round(chg_4h, 2),
            "vol_accel": round(vol_accel, 3),
            "score": abs(chg_1h) * 1.5 + abs(chg_4h) * 0.7 + abs(info["funding_rate_pct"]) * 20.0,
        })
        stage1_candidates.append(info)

    stage1_candidates.sort(key=lambda x: x["score"], reverse=True)
    top_candidates = stage1_candidates[:MAX_STAGE2_CANDIDATES]

    # Stage 2: deep dive on <= 5 candidates spaced >= spacing_sec apart
    oi_cache = st.setdefault("oi_cache", {})
    intel_snap = intel_feed.load_cached_intel()
    alerts: list[dict] = []
    for idx, cand in enumerate(top_candidates):
        if len(alerts) >= rcfg["max_alerts_per_cycle"]:
            break
        if idx > 0 and spacing_sec > 0:
            time.sleep(spacing_sec)
        sym = cand["symbol"]
        try:
            tape = fetch_stage2_tape(sym, config=cfg, oi_cache=oi_cache, stage1_row=cand, spacing_sec=0.0)
        except Exception:
            continue

        confirmed = (
            tape["vol_mult_15m"] >= 3.5
            or abs(tape["chg_1h_pct"]) >= 8.0
            or abs(tape["funding_rate_dec"]) >= FUNDING_ANOMALY_DEC
        )
        if not confirmed:
            continue

        headlines = _relevant_headlines(sym, intel_snap)
        tape_clean = {k: v for k, v in tape.items() if k != "df_15m"}
        dossier = (
            ai_analyst.generate_anomaly_dossier(sym, tape_clean, headlines, cfg)
            if with_ai
            else ai_analyst._fallback_anomaly_dossier(sym, tape_clean, headlines)
        )

        alert = {
            "ts": now,
            "symbol": sym,
            "classification": tape["classification"],
            "tape": tape_clean,
            "headlines": headlines,
            "dossier": dossier,
        }
        alerts.append(alert)
        st["cooldowns"][sym] = now + rcfg["cooldown_hours"] * 3600.0

    if alerts:
        recent = list(st.get("recent_alerts") or [])
        recent.extend(alerts)
        st["recent_alerts"] = recent[-MAX_RECENT_ALERTS:]

    save_state(st, path)
    return {
        "ok": True,
        "ts": now,
        "universe_eligible": len(filtered_syms),
        "snapshots_count": len(snaps),
        "candidates": len(stage1_candidates),
        "stage2_checked": len(top_candidates),
        "alerts": alerts,
    }

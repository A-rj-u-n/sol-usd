"""
Track-3 Ephemeral Playbook Engine & Auto-Expiry Fuses.

HARD SAFETY INVARIANTS:
  - Composable JSON Playbook DSL built STRICTLY from pre-tested deterministic primitives.
  - NEVER uses eval(), exec(), or auto-executed LLM Python.
  - All entry primitives operate strictly zero-lookahead on closed bars.
  - All numeric bounds are enforced client-side by validate_playbook() regardless of AI output.
  - Consecutive regime-invalidation breach count is persisted strictly in state["pair_states"][sym]["ephemeral_breach_bars"].
  - Retirement ALWAYS saves a /undo config snapshot first, updates config.json atomically, and logs a post-mortem to retired_pods.json.
"""

from __future__ import annotations

import copy
import html
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

import indicators
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLAYBOOKS_DIR = os.path.join(BASE_DIR, "playbooks", "ephemeral")
RETIRED_PODS_FILE = os.path.join(BASE_DIR, "retired_pods.json")
DEFAULT_CONFIG_FILE = os.path.join(BASE_DIR, "config.json")

ENTRY_PRIMITIVES = (
    "donchian_breakout",
    "funding_squeeze_continuation",
    "range_edge_fade",
    "volatility_squeeze",
    "vwap_reclaim",
)
GATE_PRIMITIVES = (
    "htf_ema_aligned",
    "adx_above",
    "adx_below",
    "funding_extreme",
    "vol_expansion",
    "none",
)
VALID_EXEC_TFS = ("15m", "1h", "4h")
VALID_ENTRY_MODES = ("taker", "maker_retest")
VALID_DIRECTIONS = ("BOTH", "LONG_ONLY", "SHORT_ONLY")
_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{2,47}$")


def _safe_float(v: Any, field: str) -> float:
    try:
        x = float(v)
    except Exception as e:
        raise ValueError(f"Field '{field}' must be numeric, got {v!r}") from e
    if np.isnan(x) or np.isinf(x):
        raise ValueError(f"Field '{field}' must be finite, got {v!r}")
    return x


def _safe_int(v: Any, field: str) -> int:
    try:
        f = float(v)
    except Exception as e:
        raise ValueError(f"Field '{field}' must be an integer, got {v!r}") from e
    if not f.is_integer():
        raise ValueError(f"Field '{field}' must be an integer, got {v!r}")
    return int(f)


def _check_bounds(val: float | int, lo: float, hi: float, field: str) -> None:
    if val < lo or val > hi:
        raise ValueError(f"Field '{field}'={val} out of allowed bounds [{lo}, {hi}]")


def _norm_symbol(raw: str) -> str:
    s = str(raw or "").upper().strip().replace("/", "-").replace("_", "-")
    if not s:
        return ""
    if "-" in s:
        parts = [p for p in s.split("-") if p]
        return f"{parts[0]}-{parts[1]}" if len(parts) == 2 else s
    if s.endswith("USDT") and len(s) > 4:
        return f"{s[:-4]}-USDT"
    return f"{s}-USDT"


def _parse_utc(ts_str: str | None) -> datetime | None:
    if not ts_str:
        return None
    s = str(ts_str).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _safe_pb_path(playbook_id: str, playbooks_dir: str | None = None) -> str:
    pid = str(playbook_id or "").strip()
    if not _ID_RE.match(pid):
        raise ValueError(f"Invalid playbook_id '{pid}'. Must match {_ID_RE.pattern}")
    root = os.path.abspath(playbooks_dir or PLAYBOOKS_DIR)
    path = os.path.abspath(os.path.join(root, f"{pid}.json"))
    if os.path.dirname(path) != root:
        raise ValueError(f"Unsafe playbook path for id '{pid}'")
    return path


def validate_playbook(pb: dict[str, Any]) -> dict[str, Any]:
    """
    Strictly validates and normalizes a Track-3 JSON playbook.
    Raises ValueError loudly on any unknown primitive, invalid ID, or out-of-bounds parameter.
    """
    if not isinstance(pb, dict):
        raise ValueError("Playbook must be a JSON object")

    pid = str(pb.get("playbook_id") or "").strip()
    if not _ID_RE.match(pid):
        raise ValueError(f"Invalid playbook_id '{pid}'. Allowed: 3-48 chars [a-zA-Z0-9_-].")

    symbol = _norm_symbol(str(pb.get("symbol") or ""))
    if not symbol or not symbol.endswith("-USDT"):
        raise ValueError(f"Invalid symbol '{pb.get('symbol')}'")

    market = str(pb.get("market") or "perp").lower().strip()
    if market not in ("perp", "spot"):
        raise ValueError(f"Invalid market '{market}'. Must be 'perp' or 'spot'.")

    exec_tf = str(pb.get("exec_tf") or "").lower().strip()
    if exec_tf not in VALID_EXEC_TFS:
        raise ValueError(f"Invalid exec_tf '{exec_tf}'. Must be one of {VALID_EXEC_TFS}.")

    direction = str(pb.get("direction") or "BOTH").upper().strip()
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"Invalid direction '{direction}'. Must be one of {VALID_DIRECTIONS}.")

    entry_prim = str(pb.get("entry_primitive") or "").lower().strip()
    if entry_prim not in ENTRY_PRIMITIVES:
        raise ValueError(f"Unknown entry_primitive '{entry_prim}'. Allowed: {ENTRY_PRIMITIVES}.")

    gate_prim = str(pb.get("gate_primitive") or "none").lower().strip()
    if gate_prim not in GATE_PRIMITIVES:
        raise ValueError(f"Unknown gate_primitive '{gate_prim}'. Allowed: {GATE_PRIMITIVES}.")

    ex = pb.get("execution") if isinstance(pb.get("execution"), dict) else {}
    entry_mode = str(ex.get("entry_mode") if "entry_mode" in ex else pb.get("entry_mode", "taker")).lower().strip()
    if entry_mode not in VALID_ENTRY_MODES:
        raise ValueError(f"Invalid entry_mode '{entry_mode}'. Must be one of {VALID_ENTRY_MODES}.")

    risk_pct = _safe_float(ex.get("risk_pct", pb.get("risk_pct", 1.0)), "risk_pct")
    sl_atr_mult = _safe_float(ex.get("sl_atr_mult", pb.get("sl_atr_mult", 2.0)), "sl_atr_mult")
    rr_fixed = _safe_float(ex.get("rr_fixed", pb.get("rr_fixed", 2.0)), "rr_fixed")
    time_stop_bars = _safe_int(ex.get("time_stop_bars", pb.get("time_stop_bars", 24)), "time_stop_bars")
    retest_ttl_bars = _safe_int(ex.get("retest_ttl_bars", pb.get("retest_ttl_bars", 2)), "retest_ttl_bars")
    max_fee_to_r_pct = _safe_float(ex.get("max_fee_to_r_pct", pb.get("max_fee_to_r_pct", 0.12)), "max_fee_to_r_pct")

    _check_bounds(risk_pct, 0.5, 2.0, "risk_pct")
    _check_bounds(sl_atr_mult, 1.0, 3.5, "sl_atr_mult")
    _check_bounds(rr_fixed, 1.2, 4.0, "rr_fixed")
    _check_bounds(time_stop_bars, 4, 72, "time_stop_bars")
    _check_bounds(retest_ttl_bars, 1, 6, "retest_ttl_bars")
    _check_bounds(max_fee_to_r_pct, 0.03, 0.20, "max_fee_to_r_pct")

    fuses = pb.get("expiry_fuses") if isinstance(pb.get("expiry_fuses"), dict) else {}
    reg_inv = fuses.get("regime_invalidation") if isinstance(fuses.get("regime_invalidation"), dict) else {}
    decay = fuses.get("live_decay_kill") if isinstance(fuses.get("live_decay_kill"), dict) else {}

    ttl_days = _safe_int(fuses.get("ttl_days", pb.get("ttl_days", 14)), "ttl_days")
    max_dd_pct = _safe_float(decay.get("max_dd_pct", pb.get("max_dd_pct", 12.0)), "max_dd_pct")
    min_pf_kill = _safe_float(decay.get("min_pf_kill", pb.get("min_pf_kill", 0.90)), "min_pf_kill")
    min_trades = _safe_int(decay.get("min_trades", pb.get("min_trades", 8)), "min_trades")

    _check_bounds(ttl_days, 3, 30, "ttl_days")
    _check_bounds(max_dd_pct, 5.0, 15.0, "max_dd_pct")
    _check_bounds(min_pf_kill, 0.75, 1.05, "min_pf_kill")
    _check_bounds(min_trades, 3, 50, "min_trades")

    adx_4h_min = _safe_float(reg_inv.get("adx_4h_min", 0.0), "adx_4h_min")
    adx_4h_max = _safe_float(reg_inv.get("adx_4h_max", 0.0), "adx_4h_max")
    min_abs_funding = _safe_float(reg_inv.get("min_abs_funding", 0.0), "min_abs_funding")
    inv_min_bars = _safe_int(reg_inv.get("min_bars", 3), "regime_invalidation.min_bars")
    _check_bounds(adx_4h_min, 0.0, 60.0, "adx_4h_min")
    _check_bounds(adx_4h_max, 0.0, 80.0, "adx_4h_max")
    _check_bounds(min_abs_funding, 0.0, 1.0, "min_abs_funding")
    _check_bounds(inv_min_bars, 1, 20, "regime_invalidation.min_bars")

    ep_raw = pb.get("entry_params") if isinstance(pb.get("entry_params"), dict) else {}
    gp_raw = pb.get("gate_params") if isinstance(pb.get("gate_params"), dict) else {}

    entry_params = {
        "donchian_len": max(5, min(60, _safe_int(ep_raw.get("donchian_len", 20), "donchian_len"))),
        "vol_mult": max(0.5, min(5.0, _safe_float(ep_raw.get("vol_mult", 1.3), "vol_mult"))),
        "body_atr_mult": max(0.1, min(3.0, _safe_float(ep_raw.get("body_atr_mult", 0.5), "body_atr_mult"))),
        "bb_len": max(10, min(50, _safe_int(ep_raw.get("bb_len", 20), "bb_len"))),
        "bb_std": max(1.0, min(3.5, _safe_float(ep_raw.get("bb_std", 2.0), "bb_std"))),
        "kc_mult": max(0.8, min(3.0, _safe_float(ep_raw.get("kc_mult", 1.5), "kc_mult"))),
        "sqz_min_bars": max(2, min(24, _safe_int(ep_raw.get("sqz_min_bars", 4), "sqz_min_bars"))),
        "vwap_len": max(8, min(96, _safe_int(ep_raw.get("vwap_len", 24), "vwap_len"))),
        "wick_ratio": max(0.2, min(0.85, _safe_float(ep_raw.get("wick_ratio", 0.35), "wick_ratio"))),
        "adx_max": max(10.0, min(40.0, _safe_float(ep_raw.get("adx_max", 24.0), "adx_max"))),
        "funding_abs_pct": max(0.005, min(1.0, _safe_float(ep_raw.get("funding_abs_pct", 0.03), "funding_abs_pct"))),
    }
    gate_params = {
        "adx_threshold": max(5.0, min(50.0, _safe_float(gp_raw.get("adx_threshold", 20.0), "adx_threshold"))),
        "min_abs_funding_pct": max(0.0, min(1.0, _safe_float(gp_raw.get("min_abs_funding_pct", 0.03), "min_abs_funding_pct"))),
        "vol_mult": max(0.5, min(5.0, _safe_float(gp_raw.get("vol_mult", 1.2), "gate_params.vol_mult"))),
    }

    return {
        "playbook_id": pid,
        "title": str(pb.get("title") or pid).strip()[:80],
        "symbol": symbol,
        "market": market,
        "exec_tf": exec_tf,
        "direction": direction,
        "entry_primitive": entry_prim,
        "entry_params": entry_params,
        "gate_primitive": gate_prim,
        "gate_params": gate_params,
        "execution": {
            "entry_mode": entry_mode,
            "risk_pct": round(risk_pct, 3),
            "sl_atr_mult": round(sl_atr_mult, 3),
            "rr_fixed": round(rr_fixed, 3),
            "time_stop_bars": time_stop_bars,
            "retest_ttl_bars": retest_ttl_bars,
            "max_fee_to_r_pct": round(max_fee_to_r_pct, 4),
        },
        "expiry_fuses": {
            "ttl_days": ttl_days,
            "regime_invalidation": {
                "adx_4h_min": round(adx_4h_min, 2),
                "adx_4h_max": round(adx_4h_max, 2),
                "min_abs_funding": round(min_abs_funding, 5),
                "min_bars": inv_min_bars,
            },
            "live_decay_kill": {
                "min_trades": min_trades,
                "min_pf_kill": round(min_pf_kill, 3),
                "max_dd_pct": round(max_dd_pct, 2),
            },
        },
        "rationale": str(pb.get("rationale") or "").strip()[:280],
        "source": str(pb.get("source") or "tactical").strip()[:40],
    }


def save_playbook(pb: dict[str, Any], playbooks_dir: str | None = None) -> str:
    clean = validate_playbook(pb)
    path = _safe_pb_path(clean["playbook_id"], playbooks_dir=playbooks_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state_io.atomic_write_json(path, clean)
    return path


def load_playbook(playbook_id: str, playbooks_dir: str | None = None) -> dict[str, Any]:
    path = _safe_pb_path(playbook_id, playbooks_dir=playbooks_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Ephemeral playbook not found: {playbook_id}")
    raw = state_io.load_json_safe(path, {})
    return validate_playbook(raw)


def _rolling_vwap(df: pd.DataFrame, length: int) -> np.ndarray:
    hlc3 = ((df["high"] + df["low"] + df["close"]) / 3.0).to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    pv = pd.Series(hlc3 * vol).rolling(length).sum().to_numpy(dtype=np.float64)
    vs = pd.Series(vol).rolling(length).sum().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(vs > 0.0, pv / vs, np.nan)
    return out


def _eval_gate_at(
    gate_prim: str,
    gp: dict[str, Any],
    side: str,
    i: int,
    adx_val: float,
    htf_bias_val: int,
    vol_i: float,
    vol_ma_i: float,
    funding_rate_pct: float | None,
) -> bool:
    if gate_prim == "none":
        return True
    if gate_prim == "htf_ema_aligned":
        return (htf_bias_val == 1) if side == "LONG" else (htf_bias_val == -1)
    if gate_prim == "adx_above":
        return (not np.isnan(adx_val)) and adx_val >= float(gp.get("adx_threshold", 20.0))
    if gate_prim == "adx_below":
        return (not np.isnan(adx_val)) and adx_val <= float(gp.get("adx_threshold", 25.0))
    if gate_prim == "vol_expansion":
        return (not np.isnan(vol_ma_i)) and vol_ma_i > 0.0 and vol_i >= float(gp.get("vol_mult", 1.2)) * vol_ma_i
    if gate_prim == "funding_extreme":
        if funding_rate_pct is None:
            # Offline OHLCV backtests lack historical funding tape — pass neutrally rather than silently zeroing out
            return True
        return abs(float(funding_rate_pct)) >= float(gp.get("min_abs_funding_pct", 0.03))
    raise ValueError(f"Unknown gate_primitive '{gate_prim}'")


def generate_playbook_signals(
    df: pd.DataFrame,
    pb: dict[str, Any],
    htf_bias: np.ndarray | None = None,
    htf_adx: np.ndarray | None = None,
    funding_rate: float | np.ndarray | None = None,
    taker_fee_pct: float = 0.05,
    maker_fee_pct: float = 0.02,
    maker_tp: bool = True,
) -> list[dict[str, Any] | None]:
    """
    Zero-lookahead deterministic signal generator for a validated Track-3 JSON Playbook.
    Every bar i depends STRICTLY on bars <= i and prior shifted HTF state.
    """
    clean = validate_playbook(pb)
    ep = clean["entry_params"]
    gp = clean["gate_params"]
    ex = clean["execution"]
    entry_prim = clean["entry_primitive"]
    gate_prim = clean["gate_primitive"]
    direction = clean["direction"]

    n = len(df)
    out: list[dict[str, Any] | None] = [None] * n
    min_warmup = max(30, int(ep["donchian_len"]) + 5, int(ep["bb_len"]) + 5, int(ep["vwap_len"]) + 5)
    if n <= min_warmup:
        return out

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    atr_arr = indicators.atr(df, 14).to_numpy(dtype=np.float64)
    _, _, adx_s = indicators.dmi_adx(df, 14)
    adx_arr = adx_s.to_numpy(dtype=np.float64)
    vol_ma = pd.Series(v).rolling(20).mean().to_numpy(dtype=np.float64)

    # Precompute primitive series strictly causally
    d_len = int(ep["donchian_len"])
    prev_hi = pd.Series(h).rolling(d_len).max().shift(1).to_numpy(dtype=np.float64)
    prev_lo = pd.Series(l).rolling(d_len).min().shift(1).to_numpy(dtype=np.float64)

    bb_len = int(ep["bb_len"])
    bb_std = float(ep["bb_std"])
    kc_mult = float(ep["kc_mult"])
    bb_mid = pd.Series(c).rolling(bb_len).mean().to_numpy(dtype=np.float64)
    bb_sd = pd.Series(c).rolling(bb_len).std(ddof=0).to_numpy(dtype=np.float64)
    bb_up = bb_mid + bb_std * bb_sd
    bb_lo = bb_mid - bb_std * bb_sd
    kc_mid = indicators.ema(df["close"], bb_len).to_numpy(dtype=np.float64)
    kc_atr = indicators.atr(df, bb_len).to_numpy(dtype=np.float64)
    sqz_on = (bb_lo > (kc_mid - kc_mult * kc_atr)) & (bb_up < (kc_mid + kc_mult * kc_atr))

    vwap_arr = _rolling_vwap(df, int(ep["vwap_len"]))

    sl_atr_mult = float(ex["sl_atr_mult"])
    rr_fixed = float(ex["rr_fixed"])
    time_stop_bars = int(ex["time_stop_bars"])
    retest_ttl_bars = int(ex["retest_ttl_bars"])
    entry_mode = str(ex["entry_mode"])
    max_fee_to_r = float(ex["max_fee_to_r_pct"])
    trig_tag = f"EP_{entry_prim[:4].upper()}"
    brain_tag = f"ephemeral:{clean['playbook_id']}"

    for i in range(min_warmup, n):
        a = atr_arr[i]
        px = c[i]
        if np.isnan(a) or a <= 0.0 or px <= 0.0 or np.isnan(px):
            continue

        vm_i = vol_ma[i]
        side: str | None = None

        if entry_prim == "donchian_breakout":
            hi_b, lo_b = prev_hi[i], prev_lo[i]
            if not np.isnan(hi_b) and not np.isnan(lo_b):
                if h[i] > hi_b:
                    side = "LONG"
                elif l[i] < lo_b:
                    side = "SHORT"

        elif entry_prim == "funding_squeeze_continuation":
            body = c[i] - o[i]
            body_ok = abs(body) >= float(ep["body_atr_mult"]) * a
            vol_ok = (not np.isnan(vm_i)) and vm_i > 0.0 and v[i] >= float(ep["vol_mult"]) * vm_i
            if body_ok and vol_ok:
                fr_i: float | None = None
                if isinstance(funding_rate, np.ndarray) and i < len(funding_rate):
                    fv = float(funding_rate[i])
                    fr_i = None if np.isnan(fv) else fv
                elif funding_rate is not None:
                    fr_i = float(funding_rate)
                f_thr = float(ep["funding_abs_pct"])
                if fr_i is None:
                    # Without historical funding array (offline OHLCV stress test), require breakout of prior 10-bar high/low
                    if not np.isnan(prev_hi[i]) and c[i] > prev_hi[i] and body > 0:
                        side = "LONG"
                    elif not np.isnan(prev_lo[i]) and c[i] < prev_lo[i] and body < 0:
                        side = "SHORT"
                else:
                    if fr_i <= -f_thr and body > 0:
                        side = "LONG"
                    elif fr_i >= f_thr and body < 0:
                        side = "SHORT"

        elif entry_prim == "range_edge_fade":
            adx_i = adx_arr[i]
            rng = max(h[i] - l[i], 1e-12)
            lo_wick = min(o[i], c[i]) - l[i]
            hi_wick = h[i] - max(o[i], c[i])
            w_req = float(ep["wick_ratio"])
            if (not np.isnan(adx_i)) and adx_i <= float(ep["adx_max"]) and (not np.isnan(bb_lo[i])) and (not np.isnan(bb_up[i])):
                if l[i] <= bb_lo[i] and c[i] > bb_lo[i] and (lo_wick / rng) >= w_req:
                    side = "LONG"
                elif h[i] >= bb_up[i] and c[i] < bb_up[i] and (hi_wick / rng) >= w_req:
                    side = "SHORT"

        elif entry_prim == "volatility_squeeze":
            if (not sqz_on[i]) and sqz_on[i - 1] and (not np.isnan(bb_mid[i])):
                run_prev = 0
                for k in range(i - 1, max(i - 40, -1), -1):
                    if sqz_on[k]:
                        run_prev += 1
                    else:
                        break
                if run_prev >= int(ep["sqz_min_bars"]):
                    if c[i] > bb_mid[i] and c[i] > o[i]:
                        side = "LONG"
                    elif c[i] < bb_mid[i] and c[i] < o[i]:
                        side = "SHORT"

        elif entry_prim == "vwap_reclaim":
            vw = vwap_arr[i]
            if not np.isnan(vw) and vw > 0.0:
                if l[i] < vw and c[i] > vw and c[i] > o[i]:
                    side = "LONG"
                elif h[i] > vw and c[i] < vw and c[i] < o[i]:
                    side = "SHORT"

        if side is None:
            continue
        if direction == "LONG_ONLY" and side != "LONG":
            continue
        if direction == "SHORT_ONLY" and side != "SHORT":
            continue

        bias_i = int(htf_bias[i]) if (htf_bias is not None and i < len(htf_bias)) else 0
        adx_gate_val = float(htf_adx[i]) if (htf_adx is not None and i < len(htf_adx) and not np.isnan(htf_adx[i])) else float(adx_arr[i])
        fr_gate: float | None = None
        if isinstance(funding_rate, np.ndarray) and i < len(funding_rate):
            fv = float(funding_rate[i])
            fr_gate = None if np.isnan(fv) else fv
        elif funding_rate is not None:
            fr_gate = float(funding_rate)

        if not _eval_gate_at(gate_prim, gp, side, i, adx_gate_val, bias_i, v[i], vm_i, fr_gate):
            continue

        sl_dist = sl_atr_mult * a
        sl_px = (px - sl_dist) if side == "LONG" else (px + sl_dist)
        out[i] = {
            "brain": brain_tag,
            "side": side,
            "trig": trig_tag,
            "sl": float(sl_px),
            "rr_fixed": rr_fixed,
            "time_stop_bars": time_stop_bars,
            "entry_mode": entry_mode,
            "limit_px": float(px),
            "retest_ttl_bars": retest_ttl_bars,
            "max_fee_to_r_pct": max_fee_to_r,
            "is_rev": (entry_prim == "range_edge_fade"),
        }
    return out


def evaluate_ephemeral_bar(
    playbook_id: str,
    symbol: str,
    df: pd.DataFrame,
    ctx1: dict | None,
    ctx2: dict | None,
    pair_cfg: dict,
    equity: float,
    pair_state: dict | None,
    htf_adx: float | None = None,
    funding_rate: float | None = None,
    playbook_obj: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Causal live/shadow bar evaluator for strategy='ephemeral:<playbook_id>'."""
    pb = validate_playbook(playbook_obj) if playbook_obj is not None else load_playbook(playbook_id)
    ex = pb["execution"]
    risk_cfg = pair_cfg.get("risk", {})
    n = len(df)
    i = n - 1
    c_val = float(df["close"].iloc[i]) if n > 0 else 0.0
    atr_s = indicators.atr(df, 14)
    a_val = float(atr_s.iloc[i]) if (n > 0 and not np.isnan(atr_s.iloc[i])) else 0.0
    context = {
        "price": c_val,
        "high": float(df["high"].iloc[i]) if n > 0 else c_val,
        "low": float(df["low"].iloc[i]) if n > 0 else c_val,
        "open": float(df["open"].iloc[i]) if n > 0 else c_val,
        "atr": a_val,
        "dir1": int((ctx1 or {}).get("dir", 0)),
        "dir2": int((ctx2 or {}).get("dir", 0)),
        "strategy": f"ephemeral:{pb['playbook_id']}",
    }
    if n < 35 or a_val <= 0.0:
        return {"signal": None, "reason": f"ephemeral:{pb['playbook_id']} warming up", "context": context}

    bias_val = int((ctx2 or {}).get("dir") or (ctx1 or {}).get("dir") or 0)
    adx_val = float(htf_adx) if htf_adx is not None else float((ctx2 or {}).get("adx") or (ctx1 or {}).get("adx") or 0.0)
    htf_bias_arr = np.full(n, bias_val, dtype=np.int64)
    htf_adx_arr = np.full(n, adx_val, dtype=np.float64)
    taker_fee = float(risk_cfg.get("fee_pct_side", 0.05))
    maker_fee = float(risk_cfg.get("maker_fee_pct", 0.02))
    maker_tp = bool(risk_cfg.get("maker_tp", True))

    sigs = generate_playbook_signals(
        df,
        pb,
        htf_bias=htf_bias_arr,
        htf_adx=htf_adx_arr,
        funding_rate=funding_rate,
        taker_fee_pct=taker_fee,
        maker_fee_pct=maker_fee,
        maker_tp=maker_tp,
    )
    raw_sig = sigs[i] if sigs else None
    if raw_sig is None:
        return {"signal": None, "reason": f"No ephemeral:{pb['playbook_id']} signal", "context": context}

    e_mode = str(raw_sig["entry_mode"])
    ref_entry = float(raw_sig["limit_px"]) if e_mode == "maker_retest" else c_val
    sl_px = float(raw_sig["sl"])
    dist = abs(ref_entry - sl_px)
    if dist <= 0.0 or ref_entry <= 0.0:
        return {"signal": None, "reason": "ephemeral invalid SL", "context": context}

    e_fee_p = maker_fee if e_mode == "maker_retest" else taker_fee
    x_fee_p = maker_fee if maker_tp else taker_fee
    sl_pct = dist / ref_entry * 100.0
    fee_to_r = (e_fee_p + x_fee_p) / max(sl_pct, 1e-9)
    max_f2r = float(ex["max_fee_to_r_pct"])
    if max_f2r > 0 and fee_to_r > max_f2r + 1e-9:
        return {"signal": None, "reason": f"ephemeral FeeGate ({fee_to_r:.3f} > {max_f2r:.2f})", "context": context}

    # Always respect capped ephemeral risk_pct [0.5, 2.0]
    eff_risk_pct = min(2.0, max(0.5, float(ex["risk_pct"])))
    eff_risk_usd = max(float(equity), 1.0) * (eff_risk_pct / 100.0)
    eff_margin_usd = max(float(equity), 1.0) * (float(risk_cfg.get("margin_pct", 60.0)) / 100.0)
    leverage = float(risk_cfg.get("leverage", 10))
    tilt_mult = 1.0
    if pair_state is not None and risk_cfg.get("anti_tilt", True):
        if int(pair_state.get("consecutive_losses", 0) or 0) >= int(risk_cfg.get("anti_tilt_losses", 2)):
            tilt_mult = float(risk_cfg.get("anti_tilt_mult", 0.5))

    qty = min(eff_risk_usd / dist, eff_margin_usd * leverage / ref_entry) * tilt_mult
    risk_usd = qty * dist
    rr_fixed = float(ex["rr_fixed"])
    side = str(raw_sig["side"])
    sgn = 1 if side == "LONG" else -1
    tp_px = ref_entry + sgn * dist * rr_fixed

    return {
        "signal": {
            "side": side,
            "score": 7,
            "triggers": str(raw_sig["trig"]),
            "brain": str(raw_sig["brain"]),
            "entry": ref_entry,
            "sl": sl_px,
            "tp1": tp_px,
            "tp2": tp_px,
            "sl_pct": sl_pct,
            "tp_pct": abs(tp_px - ref_entry) / ref_entry * 100.0,
            "qty": qty,
            "risk_usd": risk_usd,
            "reward_usd": risk_usd * rr_fixed,
            "cost_pct": fee_to_r * 100.0,
            "exit_mode": "Fixed R:R",
            "atr": a_val,
            "tilt_mult": tilt_mult,
            "regime_risk_mult": 1.0,
            "sizing_mode": "percent",
            "entry_mode": e_mode,
            "limit_px": float(raw_sig["limit_px"]),
            "retest_ttl_bars": int(raw_sig["retest_ttl_bars"]),
            "time_stop_bars": int(raw_sig["time_stop_bars"]),
            "maker_fill_penetration_pct": 0.05 if e_mode == "maker_retest" else 0.0,
        },
        "reason": "SIGNAL",
        "context": context,
    }


def _compute_pod_decay_metrics(pod_trades: list[dict[str, Any]] | None, base_capital: float = 50.0) -> dict[str, Any]:
    closed = [
        r for r in (pod_trades or [])
        if str(r.get("status") or "").upper() not in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED", "")
    ]
    gw = gl = net = cum = peak = max_dd = 0.0
    cap = max(float(base_capital or 50.0), 1.0)
    for r in closed:
        try:
            pnl = float(r.get("pnl_usd") if r.get("pnl_usd") not in (None, "") else r.get("pnl", 0.0))
        except Exception:
            pnl = 0.0
        net += pnl
        if pnl > 0:
            gw += pnl
        elif pnl < 0:
            gl += -pnl
        cum += pnl
        peak = max(peak, cum)
        dd_u = peak - cum
        dd_p = (dd_u / max(cap + peak, 1.0)) * 100.0
        if dd_p > max_dd:
            max_dd = dd_p
    pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)
    return {
        "trade_count": len(closed),
        "rolling_pf": round(pf, 2),
        "dd_pct": round(max_dd, 2),
        "net_pnl": round(net, 2),
    }


def evaluate_expiry_fuses(
    pod_cfg: dict[str, Any],
    pod_state: dict[str, Any],
    htf_metrics: dict[str, Any] | None = None,
    pod_trades: list[dict[str, Any]] | None = None,
    now_utc: datetime | None = None,
    base_capital: float = 50.0,
) -> dict[str, Any]:
    """
    Evaluates the 3 mandatory auto-expiry fuses for an ephemeral pod:
      1) Calendar TTL (`ttl_days` -> now_utc >= expires_at_utc)
      2) Regime Invalidation (persists consecutive breach count strictly in pod_state["ephemeral_breach_bars"])
      3) Live Decay Kill (>= min_trades closed AND rolling PF < min_pf_kill OR peak-to-trough DD > max_dd_pct)
    """
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    fuses = (pod_cfg or {}).get("expiry_fuses") if isinstance((pod_cfg or {}).get("expiry_fuses"), dict) else {}
    # Allow fallback load from playbook file if pod_cfg omits expiry_fuses
    if not fuses and str((pod_cfg or {}).get("strategy", "")).startswith("ephemeral:"):
        try:
            pb_id = str(pod_cfg["strategy"]).split(":", 1)[1].strip()
            fuses = load_playbook(pb_id).get("expiry_fuses") or {}
        except Exception:
            fuses = {}

    reg_inv = fuses.get("regime_invalidation") if isinstance(fuses.get("regime_invalidation"), dict) else {}
    decay_cfg = fuses.get("live_decay_kill") if isinstance(fuses.get("live_decay_kill"), dict) else {}
    inv_min_bars = max(1, int(reg_inv.get("min_bars", 3) or 3))
    min_trades = max(1, int(decay_cfg.get("min_trades", 8) or 8))
    min_pf_kill = float(decay_cfg.get("min_pf_kill", 0.90) or 0.90)
    max_dd_pct = float(decay_cfg.get("max_dd_pct", 12.0) or 12.0)

    # Fuse 1: Calendar TTL
    exp_dt = _parse_utc((pod_cfg or {}).get("expires_at_utc"))
    ttl_days_left: float | None = None
    ttl_tripped = False
    if exp_dt is not None:
        ttl_days_left = round((exp_dt - now_dt).total_seconds() / 86400.0, 2)
        if now_dt >= exp_dt:
            ttl_tripped = True

    # Fuse 2: Regime Invalidation (persisted strictly inside pod_state["ephemeral_breach_bars"])
    htf = htf_metrics or {}
    adx_4h = htf.get("adx_4h")
    fr_val = htf.get("funding_rate")
    adx_min = float(reg_inv.get("adx_4h_min", 0.0) or 0.0)
    adx_max = float(reg_inv.get("adx_4h_max", 0.0) or 0.0)
    min_abs_f = float(reg_inv.get("min_abs_funding", 0.0) or 0.0)

    breached_now = False
    breach_detail = ""
    if adx_4h is not None:
        a4 = float(adx_4h)
        if adx_min > 0.0 and a4 < adx_min:
            breached_now = True
            breach_detail = f"adx_4h {a4:.1f} < {adx_min:.1f}"
        elif adx_max > 0.0 and a4 > adx_max:
            breached_now = True
            breach_detail = f"adx_4h {a4:.1f} > {adx_max:.1f}"
    if (not breached_now) and min_abs_f > 0.0 and fr_val is not None:
        af = abs(float(fr_val))
        if af < min_abs_f:
            breached_now = True
            breach_detail = f"|funding| {af:.4f}% < {min_abs_f:.4f}%"

    cur_breach = int(pod_state.get("ephemeral_breach_bars", 0) or 0)
    if breached_now:
        cur_breach += 1
    else:
        cur_breach = 0
    pod_state["ephemeral_breach_bars"] = cur_breach
    regime_tripped = cur_breach >= inv_min_bars

    # Fuse 3: Live Decay Kill
    dm = _compute_pod_decay_metrics(pod_trades, base_capital=base_capital)
    decay_tripped = False
    decay_fuse = ""
    decay_reason = ""
    if dm["trade_count"] >= min_trades:
        if dm["rolling_pf"] < min_pf_kill:
            decay_tripped = True
            decay_fuse = "live_decay_kill"
            decay_reason = f"LIVE_DECAY_PF ({dm['rolling_pf']:.2f} < {min_pf_kill:.2f} over {dm['trade_count']} tr)"
        elif dm["dd_pct"] > max_dd_pct:
            decay_tripped = True
            decay_fuse = "live_decay_kill"
            decay_reason = f"LIVE_DECAY_DD ({dm['dd_pct']:.1f}% > {max_dd_pct:.1f}% over {dm['trade_count']} tr)"

    base_out = {
        "tripped": False,
        "fuse": "",
        "reason": "OK",
        "ttl_days_left": ttl_days_left,
        "breach_bars": cur_breach,
        "breach_min_bars": inv_min_bars,
        "trade_count": dm["trade_count"],
        "min_trades": min_trades,
        "rolling_pf": dm["rolling_pf"],
        "min_pf_kill": min_pf_kill,
        "dd_pct": dm["dd_pct"],
        "max_dd_pct": max_dd_pct,
        "net_pnl": dm["net_pnl"],
    }
    if ttl_tripped:
        base_out["tripped"] = True
        base_out["fuse"] = "ttl_days"
        base_out["reason"] = f"TTL_EXPIRED (expires_at={pod_cfg.get('expires_at_utc')})"
    elif regime_tripped:
        base_out["tripped"] = True
        base_out["fuse"] = "regime_invalidation"
        base_out["reason"] = f"REGIME_INVALIDATED ({cur_breach}/{inv_min_bars} bars: {breach_detail})"
    elif decay_tripped:
        base_out["tripped"] = True
        base_out["fuse"] = decay_fuse
        base_out["reason"] = decay_reason
    return base_out


def load_retired_pods(retired_path: str | None = None) -> list[dict[str, Any]]:
    path = retired_path or RETIRED_PODS_FILE
    data = state_io.load_json_safe(path, {"retired": []})
    items = data.get("retired")
    return list(items) if isinstance(items, list) else []


def ttl_badge(pod_cfg: dict[str, Any], now_utc: datetime | None = None) -> str:
    if str((pod_cfg or {}).get("lifecycle", "")).lower() != "ephemeral":
        return ""
    exp_dt = _parse_utc(pod_cfg.get("expires_at_utc"))
    if exp_dt is None:
        return "⏳ ?"
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    days_left = (exp_dt - now_dt).total_seconds() / 86400.0
    if days_left <= 0:
        return "⏳ 0d left"
    return f"⏳ {max(1, int(np.ceil(days_left)))}d left"


def list_active_ephemeral_pods(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    pairs = config.get("pairs") if isinstance(config.get("pairs"), dict) else {}
    return {
        sym: info for sym, info in pairs.items()
        if isinstance(info, dict) and str(info.get("lifecycle", "")).lower() == "ephemeral"
    }


def retire_ephemeral_pod(
    symbol: str,
    config: dict[str, Any],
    reason: str,
    pod_trades: list[dict[str, Any]] | None = None,
    playbook: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    cfg_path: str | None = None,
    retired_path: str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """
    Cleanly retires an ephemeral pod:
      1) Saves a /undo config snapshot first
      2) Removes pod from config["pairs"] and writes config.json atomically
      3) Appends structured post-mortem entry to retired_pods.json atomically
      4) Returns clean HTML-escaped Telegram notification message
    """
    sym_u = _norm_symbol(symbol)
    target_cfg_path = cfg_path or DEFAULT_CONFIG_FILE
    target_retired_path = retired_path or RETIRED_PODS_FILE
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    pairs = config.get("pairs") if isinstance(config.get("pairs"), dict) else {}
    pod_cfg = copy.deepcopy(pairs.get(sym_u) or {})
    strat_str = str(pod_cfg.get("strategy") or "")
    pb_id = str(pod_cfg.get("playbook_id") or (strat_str.split(":", 1)[1] if strat_str.startswith("ephemeral:") else ""))

    if playbook is None and pb_id:
        try:
            playbook = load_playbook(pb_id)
        except Exception:
            playbook = None

    # 1. Pre-mutation /undo config snapshot
    state_io.save_config_snapshot(target_cfg_path, data=config, reason=f"retire_{sym_u}")

    # 2. Remove from config["pairs"] atomically
    if sym_u in pairs:
        del pairs[sym_u]
    state_io.atomic_write_json(target_cfg_path, config)

    # Clear pending retirement flag / breach count in state if present
    if state is not None and isinstance(state.get("pair_states"), dict) and sym_u in state["pair_states"]:
        ps = state["pair_states"][sym_u]
        if isinstance(ps, dict):
            ps["ephemeral_breach_bars"] = 0
            ps["ephemeral_pending_retire"] = None

    # 3. Post-mortem entry appended atomically to retired_pods.json
    base_cap = float((config.get("risk") or {}).get("initial_capital", 50.0))
    dm = _compute_pod_decay_metrics(pod_trades, base_capital=base_cap)
    postmortem = {
        "symbol": sym_u,
        "playbook_id": pb_id,
        "mode": str(pod_cfg.get("mode") or "shadow"),
        "exec_tf": str(pod_cfg.get("exec_tf") or "15m"),
        "reason": str(reason)[:160],
        "retired_at_utc": _fmt_utc(now_dt),
        "deployed_at_utc": pod_cfg.get("deployed_at_utc"),
        "expires_at_utc": pod_cfg.get("expires_at_utc"),
        "live_trades": dm["trade_count"],
        "net_pnl": dm["net_pnl"],
        "rolling_pf": dm["rolling_pf"],
        "dd_pct": dm["dd_pct"],
        "playbook": playbook,
    }
    retired_list = load_retired_pods(target_retired_path)
    retired_list.append(postmortem)
    if len(retired_list) > 100:
        retired_list = retired_list[-100:]
    state_io.atomic_write_json(target_retired_path, {"retired": retired_list})

    msg = (
        f"🧹 <b>Ephemeral Pod Retired — {html.escape(sym_u)}</b>\n"
        f"• Playbook: <code>{html.escape(pb_id or strat_str)}</code>\n"
        f"• Reason: <code>{html.escape(str(reason)[:140])}</code>\n"
        f"• Stats: <b>{dm['trade_count']}</b> closed | Net <b>${dm['net_pnl']:+.2f}</b> | PF <b>{dm['rolling_pf']:.2f}</b> | DD <b>{dm['dd_pct']:.1f}%</b>\n"
        f"<i>Config snapshot saved — use /undo to restore or /playbooks retired to review post-mortem.</i>"
    )
    return {"ok": True, "symbol": sym_u, "playbook_id": pb_id, "postmortem": postmortem, "message": msg}


def renew_ephemeral_pod(
    identifier: str,
    days: int = 7,
    config: dict[str, Any] | None = None,
    cfg_path: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[bool, str]:
    """Extends an active ephemeral pod's expires_at_utc by `days` (clamped 1..30) with /undo snapshot."""
    if config is None:
        return False, "❌ Missing config."
    target_cfg_path = cfg_path or DEFAULT_CONFIG_FILE
    add_days = max(1, min(30, int(days)))
    ident_u = str(identifier or "").strip().upper()
    ident_l = str(identifier or "").strip().lower()
    active = list_active_ephemeral_pods(config)
    match_sym = None
    for sym, info in active.items():
        pid = str(info.get("playbook_id") or "").lower()
        if sym.upper() == ident_u or pid == ident_l or str(info.get("strategy", "")).lower() == f"ephemeral:{ident_l}":
            match_sym = sym
            break
    if not match_sym:
        return False, f"❌ Active ephemeral pod <code>{html.escape(str(identifier))}</code> not found."

    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    pod_cfg = config["pairs"][match_sym]
    cur_exp = _parse_utc(pod_cfg.get("expires_at_utc"))
    base_dt = cur_exp if (cur_exp is not None and cur_exp > now_dt) else now_dt
    new_exp = base_dt + timedelta(days=add_days)
    # Hard safety ceiling: never extend past 30d from now
    max_exp = now_dt + timedelta(days=30)
    if new_exp > max_exp:
        new_exp = max_exp

    state_io.save_config_snapshot(target_cfg_path, data=config, reason=f"renew_{match_sym}")
    pod_cfg["expires_at_utc"] = _fmt_utc(new_exp)
    state_io.atomic_write_json(target_cfg_path, config)
    days_left = max(1, int(np.ceil((new_exp - now_dt).total_seconds() / 86400.0)))
    return True, f"🔄 Renewed <b>{html.escape(match_sym)}</b> (<code>{html.escape(str(pod_cfg.get('playbook_id', '')))}</code>) to <code>{pod_cfg['expires_at_utc']}</code> (⏳ {days_left}d left)."

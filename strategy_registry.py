"""
Unified Strategy Registry & Track-2 Custom Sandbox loader.

Track-1 ("core") built-in strategies:
  - "v6.1"
  - "early_ifvg"
  - "squeeze_ignition"
  - "two_brain"
  - "donchian_trend"

Track-2 ("custom") strategies:
  - Auto-discovered from strategies_custom/*.py (ignoring files starting with '_').
  - Import errors inside experimental plugins are logged and isolated so they never crash the bot.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import traceback
from typing import Any, Callable

import numpy as np
import pandas as pd

import indicators
import strategies

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUSTOM_DIR = os.path.join(BASE_DIR, "strategies_custom")

_REGISTRY: dict[str, dict[str, Any]] = {}
_LOADED_CUSTOM_FILES: set[str] = set()
_CUSTOM_LOAD_ERRORS: dict[str, str] = {}
_INITIALIZED = False


def register_strategy(
    name: str,
    track: str = "core",
    supported_tfs: tuple[str, ...] = ("15m", "1h"),
    entry_mode: str = "taker",
    min_atr_fee_ratio: float = 3.0,
    default_params: dict[str, Any] | None = None,
    description: str = "",
    allow_spot: bool = True,
    signal_fn: Callable[..., list[dict | None]] | None = None,
) -> Callable:
    """Decorator registering a Track-1 ('core') or Track-2 ('custom') strategy."""
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Strategy name cannot be empty")

    def _decorator(fn: Callable) -> Callable:
        _REGISTRY[key] = {
            "name": key,
            "track": str(track).strip().lower(),
            "supported_tfs": tuple(str(tf).strip().lower() for tf in supported_tfs),
            "entry_mode": str(entry_mode).strip().lower(),
            "min_atr_fee_ratio": float(min_atr_fee_ratio),
            "default_params": dict(default_params or {}),
            "description": str(description),
            "allow_spot": bool(allow_spot),
            "fn": fn,
            "signal_fn": signal_fn,
        }
        if key not in strategies.STRATEGY_REGISTRY:
            strategies.STRATEGY_REGISTRY = tuple(list(strategies.STRATEGY_REGISTRY) + [key])
        return fn

    return _decorator


def generate_donchian_trend_signals(
    df: pd.DataFrame,
    params: dict[str, Any] | None = None,
    htf_bias: np.ndarray | None = None,
    taker_fee_pct: float = 0.05,
    maker_fee_pct: float = 0.02,
    maker_tp: bool = True,
) -> list[dict | None]:
    """
    Zero-lookahead Track-1 Donchian Channel institutional trend breakout generator.

    Rules (evaluated strictly on closed bar i):
      - LONG:  high[i] > max(high[i - lb : i]) and htf_bias[i] == 1
      - SHORT: low[i]  < min(low[i - lb : i])  and htf_bias[i] == -1
      - Filters: ADX(14)[i] >= adx_min AND (ATR[i] / close[i] * 100) / rt_fee_pct >= min_atr_fee_ratio
      - Exit:    SL = close[i] -/+ sl_atr_mult * ATR[i], TP = rr_fixed R (maker_tp), time_stop_bars = 48
    """
    p = dict(params or {})
    lb = max(5, int(p.get("donchian_len", 20)))
    adx_min = float(p.get("adx_min", 20.0))
    sl_atr_mult = float(p.get("sl_atr_mult", 2.0))
    rr_fixed = float(p.get("rr_fixed", 2.5))
    time_stop_bars = max(2, int(p.get("time_stop_bars", 48)))
    min_atr_fee = float(p.get("min_atr_fee_ratio", 3.0))
    max_fee_to_r = float(p.get("max_fee_to_r_pct", 0.12))
    rt_fee_pct = float(taker_fee_pct) + float(maker_fee_pct if maker_tp else taker_fee_pct)
    entry_mode = str(p.get("entry_mode", "taker")).lower()

    n = len(df)
    out: list[dict | None] = [None] * n
    if n < lb + 20:
        return out

    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr_arr = indicators.atr(df, 14).to_numpy(dtype=np.float64)
    _, _, adx_s = indicators.dmi_adx(df, 14)
    adx_arr = adx_s.to_numpy(dtype=np.float64)

    # Prior-bar Donchian bounds (strictly zero lookahead: shift(1))
    prev_hi = pd.Series(h).rolling(lb).max().shift(1).to_numpy(dtype=np.float64)
    prev_lo = pd.Series(l).rolling(lb).min().shift(1).to_numpy(dtype=np.float64)

    for i in range(lb + 15, n):
        a = atr_arr[i]
        px = c[i]
        adx_v = adx_arr[i]
        hi_b = prev_hi[i]
        lo_b = prev_lo[i]
        if np.isnan(a) or np.isnan(hi_b) or np.isnan(lo_b) or np.isnan(adx_v) or a <= 0.0 or px <= 0.0:
            continue
        if adx_v < adx_min:
            continue
        atr_pct = (a / px) * 100.0
        if rt_fee_pct > 0.0 and (atr_pct / rt_fee_pct) < min_atr_fee:
            continue

        bias = int(htf_bias[i]) if (htf_bias is not None and i < len(htf_bias)) else 0
        side = None
        if h[i] > hi_b and bias == 1:
            side = "LONG"
        elif l[i] < lo_b and bias == -1:
            side = "SHORT"
        if side is None:
            continue

        sl_dist = sl_atr_mult * a
        sl_px = (px - sl_dist) if side == "LONG" else (px + sl_dist)
        out[i] = {
            "brain": "donchian_trend",
            "side": side,
            "trig": "DONCH",
            "sl": float(sl_px),
            "rr_fixed": rr_fixed,
            "time_stop_bars": time_stop_bars,
            "entry_mode": entry_mode,
            "limit_px": float(px),
            "retest_ttl_bars": int(p.get("retest_ttl_bars", 2)),
            "max_fee_to_r_pct": max_fee_to_r,
            "is_rev": False,
        }
    return out


def _register_builtins() -> None:
    if "v6.1" in _REGISTRY:
        return

    @register_strategy(
        name="v6.1",
        track="core",
        supported_tfs=("15m", "1h", "4h"),
        entry_mode="taker",
        min_atr_fee_ratio=4.5,
        default_params={"min_score": 6, "mem_bars": 0, "rr_fixed": 2.0, "max_bars": 96},
        description="SOL-MTF v6.1 multi-trigger trend & reversal engine",
        allow_spot=True,
    )
    def _eval_v61(symbol, df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state, **kwargs):
        return indicators.evaluate_bar(df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state)

    @register_strategy(
        name="early_ifvg",
        track="core",
        supported_tfs=("15m",),
        entry_mode="maker_retest",
        min_atr_fee_ratio=6.0,
        default_params={
            "entry_mode": "maker_retest",
            "retest_ttl_bars": 2,
            "time_stop_bars": 6,
            "rr_fixed": 1.6,
            "max_fee_to_r_pct": 0.10,
            "maker_fill_penetration_pct": 0.05,
        },
        description="Liquidity Sweep + Inversion FVG sprint (maker_retest)",
        allow_spot=False,
        signal_fn=strategies.generate_early_ifvg_signals,
    )
    def _eval_ifvg(symbol, df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state, **kwargs):
        cur_regime = str(kwargs.get("cur_regime") or (pair_state or {}).get("regime_state", "TREND"))
        return strategies.evaluate_early_bar(
            symbol, df, cur_regime, pair_cfg, equity, pair_state, df_btc_15m=kwargs.get("df_btc_15m")
        )

    @register_strategy(
        name="squeeze_ignition",
        track="core",
        supported_tfs=("15m", "1h"),
        entry_mode="taker",
        min_atr_fee_ratio=5.0,
        default_params={
            "entry_mode": "taker",
            "time_stop_bars": 6,
            "rr_fixed": 1.8,
            "max_fee_to_r_pct": 0.10,
        },
        description="Compression Squeeze Ignition breakout sprint (taker)",
        allow_spot=True,
        signal_fn=strategies.generate_squeeze_ignition_signals,
    )
    def _eval_sqz(symbol, df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state, **kwargs):
        cur_regime = str(kwargs.get("cur_regime") or (pair_state or {}).get("regime_state", "TREND"))
        return strategies.evaluate_early_bar(
            symbol, df, cur_regime, pair_cfg, equity, pair_state, df_btc_15m=kwargs.get("df_btc_15m")
        )

    @register_strategy(
        name="two_brain",
        track="core",
        supported_tfs=("15m",),
        entry_mode="maker_retest",
        min_atr_fee_ratio=6.0,
        default_params={
            "early_brain": "early_ifvg",
            "entry_mode": "maker_retest",
            "retest_ttl_bars": 2,
            "time_stop_bars": 6,
            "rr_fixed": 1.6,
            "max_fee_to_r_pct": 0.10,
            "maker_fill_penetration_pct": 0.05,
        },
        description="Regime router: v6.1 in 4h TREND + Early Catcher in 4h CHOP",
        allow_spot=False,
    )
    def _eval_two_brain(symbol, df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state, **kwargs):
        cur_regime = str(kwargs.get("cur_regime") or (pair_state or {}).get("regime_state", "TREND"))
        if cur_regime == "CHOP":
            return strategies.evaluate_early_bar(
                symbol, df, cur_regime, pair_cfg, equity, pair_state, df_btc_15m=kwargs.get("df_btc_15m")
            )
        return indicators.evaluate_bar(df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state)

    @register_strategy(
        name="donchian_trend",
        track="core",
        supported_tfs=("1h", "4h"),
        entry_mode="taker",
        min_atr_fee_ratio=3.0,
        default_params={
            "donchian_len": 20,
            "adx_min": 20.0,
            "sl_atr_mult": 2.0,
            "rr_fixed": 2.5,
            "time_stop_bars": 48,
            "entry_mode": "taker",
            "max_fee_to_r_pct": 0.12,
        },
        description="20-bar Donchian breakout + HTF EMA trend bias (1h/4h institutional)",
        allow_spot=True,
        signal_fn=generate_donchian_trend_signals,
    )
    def _eval_donchian(symbol, df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state, **kwargs):
        return _evaluate_signal_fn_bar(
            "donchian_trend", symbol, df, ctx1, ctx2, pair_cfg, equity, pair_state,
            htf_bias_val=int((ctx2 or {}).get("dir") or (ctx1 or {}).get("dir") or 0),
        )


def _evaluate_signal_fn_bar(
    strat_name: str,
    symbol: str,
    df: pd.DataFrame,
    ctx1: dict | None,
    ctx2: dict | None,
    pair_cfg: dict,
    equity: float,
    pair_state: dict | None,
    htf_bias_val: int = 0,
) -> dict:
    """Causal live/shadow bar wrapper for signal_fn-based strategies (donchian_trend & Track-2 plugins)."""
    meta = get_strategy_meta(strat_name)
    risk_cfg = pair_cfg.get("risk", {})
    strat_cfg = pair_cfg.get("strategy", {})
    ec_cfg = pair_cfg.get("early_catcher", {})
    merged_params = dict(meta.get("default_params") or {})
    merged_params.update({k: v for k, v in strat_cfg.items() if k != "name"})
    merged_params.update(ec_cfg)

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
        "strategy": strat_name,
    }
    if n < 30 or a_val <= 0.0:
        return {"signal": None, "reason": f"{strat_name} warming up", "context": context}

    htf_arr = np.full(n, int(htf_bias_val), dtype=np.int64)
    taker_fee = float(risk_cfg.get("fee_pct_side", 0.05))
    maker_fee = float(risk_cfg.get("maker_fee_pct", 0.02))
    maker_tp = bool(risk_cfg.get("maker_tp", True))
    sig_fn = meta["signal_fn"]
    try:
        sigs = sig_fn(
            df,
            params=merged_params,
            htf_bias=htf_arr,
            taker_fee_pct=taker_fee,
            maker_fee_pct=maker_fee,
            maker_tp=maker_tp,
        )
    except TypeError:
        sigs = sig_fn(df, merged_params)

    raw_sig = sigs[i] if (isinstance(sigs, list) and len(sigs) == n) else None
    if raw_sig is None:
        return {"signal": None, "reason": f"No {strat_name} signal", "context": context}

    e_mode = str(raw_sig.get("entry_mode", meta.get("entry_mode", "taker"))).lower()
    ref_entry = float(raw_sig.get("limit_px") or c_val) if e_mode == "maker_retest" else c_val
    sl_px = float(raw_sig["sl"])
    dist = abs(ref_entry - sl_px)
    if dist <= 0.0 or ref_entry <= 0.0:
        return {"signal": None, "reason": f"{strat_name} invalid SL", "context": context}

    e_fee_p = maker_fee if e_mode == "maker_retest" else taker_fee
    x_fee_p = maker_fee if maker_tp else taker_fee
    sl_pct = dist / ref_entry * 100.0
    fee_to_r = (e_fee_p + x_fee_p) / max(sl_pct, 1e-9)
    max_f2r = float(raw_sig.get("max_fee_to_r_pct", merged_params.get("max_fee_to_r_pct", 0.12)))
    if max_f2r > 0 and fee_to_r > max_f2r + 1e-9:
        return {"signal": None, "reason": f"{strat_name} FeeGate ({fee_to_r:.3f} > {max_f2r:.2f})", "context": context}

    tilt_mult = 1.0
    if pair_state is not None and risk_cfg.get("anti_tilt", True):
        if int(pair_state.get("consecutive_losses", 0) or 0) >= int(risk_cfg.get("anti_tilt_losses", 2)):
            tilt_mult = float(risk_cfg.get("anti_tilt_mult", 0.5))

    leverage = float(risk_cfg.get("leverage", 10))
    sizing_mode = risk_cfg.get("sizing_mode", "percent")
    if sizing_mode == "percent":
        eff_risk_usd = max(float(equity), 1.0) * (float(risk_cfg.get("risk_pct", 3.0)) / 100.0)
        eff_margin_usd = max(float(equity), 1.0) * (float(risk_cfg.get("margin_pct", 60.0)) / 100.0)
    else:
        eff_risk_usd = float(risk_cfg.get("risk_usd", 3.0))
        eff_margin_usd = min(float(risk_cfg.get("margin_usd", 30.0)), max(float(equity), 1.0))

    qty = min(eff_risk_usd / dist, eff_margin_usd * leverage / ref_entry) * tilt_mult
    risk_usd = qty * dist
    rr_fixed = float(raw_sig.get("rr_fixed", merged_params.get("rr_fixed", 2.5)))
    side = str(raw_sig["side"]).upper()
    sgn = 1 if side == "LONG" else -1
    tp_px = ref_entry + sgn * dist * rr_fixed

    return {
        "signal": {
            "side": side,
            "score": 8,
            "triggers": str(raw_sig.get("trig") or strat_name.upper()[:6]),
            "brain": str(raw_sig.get("brain") or strat_name),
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
            "sizing_mode": sizing_mode,
            "entry_mode": e_mode,
            "limit_px": float(raw_sig.get("limit_px") or ref_entry),
            "retest_ttl_bars": int(raw_sig.get("retest_ttl_bars", 2)),
            "time_stop_bars": int(raw_sig.get("time_stop_bars", merged_params.get("time_stop_bars", 48))),
            "maker_fill_penetration_pct": float(merged_params.get("maker_fill_penetration_pct", 0.0)),
        },
        "reason": "SIGNAL",
        "context": context,
    }


def discover_custom_strategies(custom_dir: str | None = None, force: bool = False) -> list[str]:
    """
    Auto-discovers and imports Track-2 plugins in strategies_custom/*.py (ignoring '_*.py').
    Fault-isolated: broken plugins log an error and never raise into the trading runtime.
    """
    target_dir = custom_dir or CUSTOM_DIR
    if not os.path.isdir(target_dir):
        return []
    loaded: list[str] = []
    for fn in sorted(os.listdir(target_dir)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        full_path = os.path.abspath(os.path.join(target_dir, fn))
        if (not force) and full_path in _LOADED_CUSTOM_FILES:
            continue
        mod_name = f"strategies_custom_plugin_{os.path.splitext(fn)[0]}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, full_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not build module spec for {fn}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            _LOADED_CUSTOM_FILES.add(full_path)
            _CUSTOM_LOAD_ERRORS.pop(fn, None)
            loaded.append(fn)
        except Exception as e:
            _CUSTOM_LOAD_ERRORS[fn] = f"{type(e).__name__}: {e}"
            print(f"[CUSTOM STRATEGY ISOLATED ERROR] {fn}: {type(e).__name__}: {e}")
            traceback.print_exc()
    return loaded


def ensure_initialized(custom_dir: str | None = None) -> None:
    global _INITIALIZED
    if not _INITIALIZED:
        _register_builtins()
        _INITIALIZED = True
    discover_custom_strategies(custom_dir=custom_dir)


def get_custom_load_errors() -> dict[str, str]:
    return dict(_CUSTOM_LOAD_ERRORS)


def list_strategies(track: str | None = None, tf: str | None = None) -> list[dict[str, Any]]:
    ensure_initialized()
    tr_f = str(track).strip().lower() if track else None
    tf_f = str(tf).strip().lower() if tf else None
    out = []
    for meta in _REGISTRY.values():
        if tr_f and meta["track"] != tr_f:
            continue
        if tf_f and tf_f not in meta["supported_tfs"]:
            continue
        out.append(dict(meta))
    return out


def list_strategy_names(track: str | None = None, tf: str | None = None) -> tuple[str, ...]:
    return tuple(m["name"] for m in list_strategies(track=track, tf=tf))


def _is_ephemeral_name(name: str) -> bool:
    return str(name or "").strip().lower().startswith("ephemeral:")


def get_strategy_meta(name: str) -> dict[str, Any]:
    ensure_initialized()
    key = str(name or "v6.1").strip().lower()
    if _is_ephemeral_name(key):
        import ephemeral_engine
        pb_id = str(name).split(":", 1)[1].strip()
        pb = ephemeral_engine.load_playbook(pb_id)
        return {
            "name": f"ephemeral:{pb['playbook_id']}",
            "track": "ephemeral",
            "supported_tfs": (pb["exec_tf"],),
            "entry_mode": pb["execution"]["entry_mode"],
            "min_atr_fee_ratio": 2.0,
            "default_params": dict(pb["execution"]),
            "description": pb.get("title") or pb["playbook_id"],
            "allow_spot": pb.get("market") == "spot",
            "fn": None,
            "signal_fn": None,
            "playbook": pb,
        }
    if key not in _REGISTRY:
        raise ValueError(f"Unknown strategy '{key}'. Available: {sorted(_REGISTRY.keys())}")
    return dict(_REGISTRY[key])


def is_registered_strategy(name: str) -> bool:
    ensure_initialized()
    key = str(name or "").strip().lower()
    if _is_ephemeral_name(key):
        import ephemeral_engine
        pb_id = str(name).split(":", 1)[1].strip()
        try:
            ephemeral_engine.load_playbook(pb_id)
            return True
        except Exception:
            return False
    return key in _REGISTRY


def evaluate_registered_strategy(
    name: str,
    symbol: str,
    df: pd.DataFrame,
    ctx1: dict | None,
    ctx2: dict | None,
    btc_dir: int,
    pair_cfg: dict,
    equity: float,
    pair_state: dict | None,
    **kwargs: Any,
) -> dict:
    if _is_ephemeral_name(name):
        import ephemeral_engine
        pb_id = str(name).split(":", 1)[1].strip()
        return ephemeral_engine.evaluate_ephemeral_bar(
            pb_id,
            symbol,
            df,
            ctx1,
            ctx2,
            pair_cfg,
            equity,
            pair_state,
            htf_adx=kwargs.get("htf_adx"),
            funding_rate=kwargs.get("funding_rate"),
            playbook_obj=kwargs.get("playbook_obj"),
        )
    meta = get_strategy_meta(name)
    return meta["fn"](symbol, df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state, **kwargs)


def generate_strategy_signals_for_backtest(
    name: str,
    df: pd.DataFrame,
    params: dict[str, Any],
    htf_bias: np.ndarray | None = None,
    taker_fee_pct: float = 0.05,
    maker_fee_pct: float = 0.02,
    maker_tp: bool = True,
) -> list[dict | None] | None:
    if _is_ephemeral_name(name):
        import ephemeral_engine
        pb_id = str(name).split(":", 1)[1].strip()
        pb = ephemeral_engine.load_playbook(pb_id)
        return ephemeral_engine.generate_playbook_signals(
            df,
            pb,
            htf_bias=htf_bias,
            taker_fee_pct=taker_fee_pct,
            maker_fee_pct=maker_fee_pct,
            maker_tp=maker_tp,
        )
    meta = get_strategy_meta(name)
    sig_fn = meta.get("signal_fn")
    if sig_fn is None:
        return None
    try:
        return sig_fn(
            df,
            params=params,
            htf_bias=htf_bias,
            taker_fee_pct=taker_fee_pct,
            maker_fee_pct=maker_fee_pct,
            maker_tp=maker_tp,
        )
    except TypeError:
        return sig_fn(df, params)


# Auto-register built-ins on import so strategies.STRATEGY_REGISTRY immediately includes donchian_trend
ensure_initialized()

"""
Phase 4D — Lightweight VM ML Meta-Labeler Inference (Pure Python / NumPy, < 10ms CPU).

Zero runtime dependency on lightgbm or scikit-learn:
  - Traverses LightGBM booster.dump_model() trees directly in pure Python.
  - Also supports numpy_logreg fallback artifacts seamlessly.
  - Enforces strict feature_names column alignment & NaN/Inf-safe handling.
  - Strictly fail-open: missing/corrupt model NEVER raises or stalls live execution.
"""

from __future__ import annotations

import csv
import html
import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np

STRATEGY_ID_MAP = {
    "v6.1": 0,
    "early_ifvg": 1,
    "donchian_trend": 2,
    "squeeze_ignition": 3,
}

REGIME_CODE_MAP = {
    "TREND": 1,
    "CHOP": -1,
}

ML_FEATURE_NAMES = (
    "adx_4h",
    "atr_rank",
    "vol_ratio",
    "ema_dist_atr",
    "rsi_14",
    "body_to_range",
    "funding_z",
    "oi_delta",
    "side_flag",
    "regime_4h_code",
    "utc_hour_sin",
    "utc_hour_cos",
    "strategy_id",
)

_MODEL_CACHE: dict[str, dict[str, Any]] = {}


def get_ml_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("ml_brain") or {}
    mode = str(raw.get("mode", "SHADOW")).upper().strip()
    if mode not in ("SHADOW", "ACTIVE"):
        mode = "SHADOW"
    return {
        "enabled": bool(raw.get("enabled", True)),
        "mode": mode,
        "model_path": str(raw.get("model_path") or ".cache/models/meta_lgbm.json"),
        "veto_threshold": float(raw.get("veto_threshold", 0.45) if raw.get("veto_threshold") is not None else 0.45),
        "full_risk_threshold": float(raw.get("full_risk_threshold", 0.60) if raw.get("full_risk_threshold") is not None else 0.60),
        "min_train_samples": int(raw.get("min_train_samples", 100) or 100),
        "embargo_bars": int(raw.get("embargo_bars", 48) or 48),
    }


def strategy_to_id(name: str) -> float:
    key = str(name or "v6.1").strip().lower()
    return float(STRATEGY_ID_MAP.get(key, 3))


def regime_to_code(regime: str) -> float:
    key = str(regime or "").strip().upper()
    return float(REGIME_CODE_MAP.get(key, 0))


def utc_hour_cyclic(ts_ms_or_sec: float | int | None = None) -> tuple[float, float]:
    if ts_ms_or_sec is None:
        dt = datetime.now(timezone.utc)
    else:
        v = float(ts_ms_or_sec)
        sec = (v / 1000.0) if v > 1e11 else v
        dt = datetime.fromtimestamp(sec, tz=timezone.utc)
    frac_hour = dt.hour + dt.minute / 60.0
    ang = 2.0 * math.pi * (frac_hour / 24.0)
    return round(math.sin(ang), 6), round(math.cos(ang), 6)


def _sigmoid(x: float) -> float:
    xc = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def _load_artifact(model_path: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if not model_path:
        return None
    if model_path in cache:
        return cache[model_path]
    if not os.path.exists(model_path):
        return None
    try:
        with open(model_path, "r", encoding="utf-8") as f:
            art = json.load(f)
        if not isinstance(art, dict) or not art.get("feature_names"):
            return None
        cache[model_path] = art
        return art
    except Exception:
        return None


def _align_features(features_dict: dict[str, Any], feature_names: list[str]) -> np.ndarray:
    """Strict feature_names alignment with NaN/Inf-safe coercion to float64."""
    vec = np.zeros(len(feature_names), dtype=np.float64)
    for i, name in enumerate(feature_names):
        raw = features_dict.get(name, 0.0) if isinstance(features_dict, dict) else 0.0
        try:
            v = float(raw)
        except (TypeError, ValueError):
            v = 0.0
        if not math.isfinite(v):
            v = 0.0
        vec[i] = v
    return vec


def _eval_lgbm_tree(node: dict[str, Any], x: np.ndarray) -> float:
    cur = node
    while "leaf_value" not in cur:
        f_idx = int(cur.get("split_feature", 0))
        thr = float(cur.get("threshold", 0.0))
        val = float(x[f_idx]) if 0 <= f_idx < len(x) else 0.0
        if math.isnan(val):
            go_left = bool(cur.get("default_left", True))
        else:
            dec = str(cur.get("decision_type", "<="))
            go_left = (val <= thr) if dec == "<=" else (val < thr)
        cur = cur.get("left_child") if go_left else cur.get("right_child")
        if not isinstance(cur, dict):
            return 0.0
    return float(cur.get("leaf_value", 0.0))


def _predict_raw_logit(art: dict[str, Any], x: np.ndarray) -> float:
    mtype = str(art.get("model_type") or "").lower()
    if mtype == "lightgbm_dump":
        dump = art.get("model_dump") or {}
        trees = dump.get("tree_info") or []
        return sum(_eval_lgbm_tree(t["tree_structure"], x) for t in trees if isinstance(t, dict) and isinstance(t.get("tree_structure"), dict))
    # Pure-NumPy standardized logistic regression artifact
    mean = np.asarray(art.get("mean") or np.zeros_like(x), dtype=np.float64)
    std = np.asarray(art.get("std") or np.ones_like(x), dtype=np.float64)
    weights = np.asarray(art.get("weights") or np.zeros_like(x), dtype=np.float64)
    bias = float(art.get("bias", 0.0) or 0.0)
    z = (x - mean) / (std + 1e-8)
    return float(np.dot(z, weights) + bias)


def score_setup(
    features_dict: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    model_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Scores a candidate trade setup using the cached model artifact + Platt calibration.
    Strictly fail-open: returns UNAVAILABLE (risk_mult=1.0) on missing/corrupt model or error.
    """
    mcfg = get_ml_cfg(cfg)
    unavailable = {"ml_prob": None, "ml_tier": "UNAVAILABLE", "risk_mult": 1.0, "mode": mcfg["mode"]}
    if not mcfg["enabled"]:
        return unavailable

    cache = model_cache if model_cache is not None else _MODEL_CACHE
    try:
        art = _load_artifact(mcfg["model_path"], cache)
        if art is None:
            return unavailable

        f_names = list(art["feature_names"])
        x = _align_features(features_dict, f_names)
        raw_logit = _predict_raw_logit(art, x)
        cal = art.get("calibration") or {}
        cal_a = float(cal.get("a", 1.0))
        cal_b = float(cal.get("b", 0.0))
        prob = max(0.0, min(1.0, _sigmoid(cal_a * raw_logit + cal_b)))

        if prob < mcfg["veto_threshold"]:
            tier = "VETO"
            active_mult = 0.0
        elif prob < mcfg["full_risk_threshold"]:
            tier = "HALF_RISK"
            active_mult = 0.5
        else:
            tier = "FULL_RISK"
            active_mult = 1.0

        risk_mult = 1.0 if mcfg["mode"] == "SHADOW" else active_mult
        return {
            "ml_prob": round(prob, 4),
            "ml_tier": tier,
            "risk_mult": risk_mult,
            "mode": mcfg["mode"],
        }
    except Exception:
        return unavailable


def format_ml_badge(res: dict[str, Any] | None) -> str:
    if not isinstance(res, dict) or res.get("ml_prob") is None or res.get("ml_tier") == "UNAVAILABLE":
        return ""
    pct = int(round(float(res["ml_prob"]) * 100.0))
    return f"🧠 ML Meta: {pct}% ({res['ml_tier']} | {res.get('mode', 'SHADOW')})"


def get_model_status(cfg: dict[str, Any] | None = None, model_cache: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    mcfg = get_ml_cfg(cfg)
    cache = model_cache if model_cache is not None else _MODEL_CACHE
    art = _load_artifact(mcfg["model_path"], cache)
    if art is None:
        return {
            "loaded": False,
            "mode": mcfg["mode"],
            "model_path": mcfg["model_path"],
            "veto_threshold": mcfg["veto_threshold"],
            "full_risk_threshold": mcfg["full_risk_threshold"],
            "oof_metrics": {},
        }
    return {
        "loaded": True,
        "model_type": art.get("model_type"),
        "mode": mcfg["mode"],
        "model_path": mcfg["model_path"],
        "veto_threshold": mcfg["veto_threshold"],
        "full_risk_threshold": mcfg["full_risk_threshold"],
        "oof_metrics": art.get("oof_metrics") or {},
        "trained_ts": art.get("trained_ts"),
    }


def _parse_ts_sec(val: Any) -> float | None:
    if val in (None, ""):
        return None
    try:
        v = float(val)
        return (v / 1000.0) if v > 1e11 else v
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(str(val).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def summarize_ml_audit(
    trades_csv: str = "trades.csv",
    shadow_csv: str = "shadow_signals.csv",
    days: int = 30,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Groups resolved trades/ghosts by ML tier (FULL_RISK, HALF_RISK, VETO) with N, WR, Avg R."""
    now = float(now_ts if now_ts is not None else time.time())
    cutoff = now - max(1, int(days)) * 86_400.0
    tiers = ("FULL_RISK", "HALF_RISK", "VETO")
    acc = {t: {"n": 0, "wins": 0, "r_sum": 0.0} for t in tiers}

    for p in (trades_csv, shadow_csv):
        if not p or not os.path.exists(p):
            continue
        try:
            with open(p, "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    tier = str(r.get("ml_tier") or "").upper().strip()
                    if tier not in acc:
                        continue
                    st = str(r.get("status") or r.get("outcome") or "").upper().strip()
                    if st in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED", ""):
                        continue
                    ts_s = _parse_ts_sec(r.get("closed_ts") or r.get("exit_time_utc") or r.get("timestamp_utc"))
                    if ts_s is not None and ts_s < cutoff:
                        continue
                    raw_r = r.get("net_r") if r.get("net_r") not in (None, "") else r.get("r_multiple")
                    try:
                        rv = float(raw_r)
                    except (TypeError, ValueError):
                        continue
                    acc[tier]["n"] += 1
                    acc[tier]["r_sum"] += rv
                    if rv > 0.0:
                        acc[tier]["wins"] += 1
        except Exception:
            continue

    out_tiers = {}
    total = 0
    for t in tiers:
        n = acc[t]["n"]
        total += n
        out_tiers[t] = {
            "n": n,
            "wins": acc[t]["wins"],
            "win_rate": round((acc[t]["wins"] / n * 100.0), 1) if n > 0 else 0.0,
            "avg_r": round((acc[t]["r_sum"] / n), 2) if n > 0 else 0.0,
        }
    return {"days": int(days), "total": total, "tiers": out_tiers}


def format_ml_audit_html(summary: dict[str, Any]) -> str:
    days = int(summary.get("days", 30))
    total = int(summary.get("total", 0))
    lines = [f"\n\n🧠 <b>ML Meta-Labeler (Last {days}d)</b>"]
    if total == 0:
        lines.append("• <i>No ML-scored resolved trades or ghosts recorded yet.</i>")
        return "\n".join(lines)
    for t in ("FULL_RISK", "HALF_RISK", "VETO"):
        b = (summary.get("tiers") or {}).get(t) or {"n": 0, "win_rate": 0.0, "avg_r": 0.0}
        lines.append(
            f"• <code>{html.escape(t)}</code>: N=<b>{b['n']}</b> | "
            f"WR <b>{b['win_rate']:.1f}%</b> | Avg <b>{b['avg_r']:+.2f}R</b>"
        )
    return "\n".join(lines)

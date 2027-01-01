"""
Mimir Phase 3 (v3.0) — Out-of-Distribution (OOD) Uncertainty & Abstention Gate.

Computes compact per-feature robust statistics strictly on training-fold features
(`median`, `mad`, `iqr`, `p01`, `p99`, `train_nan_rate`) so the VM can detect unseen
black-swan volatility or broken data feeds without shipping raw training data.

Gate actions:
  - `ood_score >= abstain_threshold` (default 5.0) OR `ood_nan_excess >= 0.35` -> `ABSTAIN` (0.0x)
  - `caution_threshold <= ood_score < abstain_threshold` (default 3.5) -> `CAUTION` (0.5x cap)
  - Missing `ood_profile` -> fail-open (`ood_status="NO_PROFILE"`, `ood_score=0.0`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Sequence

import numpy as np

import state_io

OOD_PROFILE_VERSION = 1
DEFAULT_CAUTION_THRESHOLD = 3.5
DEFAULT_ABSTAIN_THRESHOLD = 5.0
DEFAULT_NAN_EXCESS_ABSTAIN = 0.35
_MAD_SCALE = 1.4826
_Z_CLIP = 25.0


def fit_ood_profile(X_train: np.ndarray, feature_names: Sequence[str]) -> dict[str, Any]:
    """
    Fits a compact robust OOD profile strictly on training-fold matrix `X_train`
    (shape [N, D]). Never touches OOT holdout samples.
    """
    arr = np.asarray(X_train, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X_train must be 2D, got shape {arr.shape}")
    f_names = [str(f) for f in feature_names]
    if arr.shape[1] != len(f_names):
        raise ValueError(f"feature_names length ({len(f_names)}) != X_train cols ({arr.shape[1]})")

    n_rows = int(arr.shape[0])
    stats: dict[str, dict[str, float]] = {}
    for j, fn in enumerate(f_names):
        col = arr[:, j]
        finite_mask = np.isfinite(col)
        nan_rate = float(1.0 - (np.sum(finite_mask) / max(1, n_rows)))
        vals = col[finite_mask]
        if len(vals) == 0:
            stats[fn] = {
                "median": 0.0,
                "mad": 1.0,
                "iqr": 1.0,
                "p01": 0.0,
                "p99": 0.0,
                "train_nan_rate": round(nan_rate, 6),
            }
            continue
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        p01, p99 = np.percentile(vals, [1.0, 99.0])
        iqr = float(q75 - q25)
        # Safe scale fallback when feature is nearly constant on training fold
        eff_mad = mad if mad > 1e-9 else (iqr / 1.349 if iqr > 1e-9 else 1.0)
        stats[fn] = {
            "median": round(med, 8),
            "mad": round(float(eff_mad), 8),
            "iqr": round(iqr, 8),
            "p01": round(float(p01), 8),
            "p99": round(float(p99), 8),
            "train_nan_rate": round(nan_rate, 6),
        }

    return {
        "version": OOD_PROFILE_VERSION,
        "n_train": n_rows,
        "features": stats,
    }


def evaluate_ood(
    features: dict[str, Any] | np.ndarray | Sequence[float],
    feature_names: Sequence[str],
    ood_profile: dict[str, Any] | None,
    caution_threshold: float = DEFAULT_CAUTION_THRESHOLD,
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
    nan_excess_abstain: float = DEFAULT_NAN_EXCESS_ABSTAIN,
) -> dict[str, Any]:
    """
    Strictly causal OOD check on a single feature vector/dict aligned to `feature_names`.
    Fails open with `ood_status="NO_PROFILE"` when `ood_profile` is absent or invalid.
    """
    no_prof = {
        "ood_status": "NO_PROFILE",
        "ood_score": 0.0,
        "ood_z_p95": 0.0,
        "ood_extreme_frac": 0.0,
        "ood_nan_excess": 0.0,
        "ood_caution": False,
        "ood_abstain": False,
        "ood_reasons": [],
    }
    if not isinstance(ood_profile, dict):
        return no_prof
    f_stats = ood_profile.get("features")
    if not isinstance(f_stats, dict) or not f_stats:
        return no_prof

    f_names = [str(f) for f in feature_names]
    if not f_names:
        return no_prof

    z_scores: list[float] = []
    obs_nan_cnt = 0
    train_nan_sum = 0.0
    evaluated_cnt = 0
    worst_feats: list[tuple[float, str]] = []

    is_dict = isinstance(features, dict)
    for j, fn in enumerate(f_names):
        st = f_stats.get(fn)
        if not isinstance(st, dict):
            continue
        evaluated_cnt += 1
        train_nan_sum += float(st.get("train_nan_rate", 0.0) or 0.0)

        raw = features.get(fn, float("nan")) if is_dict else (features[j] if j < len(features) else float("nan"))
        try:
            val = float(raw) if raw is not None else float("nan")
        except (TypeError, ValueError):
            val = float("nan")

        if not math.isfinite(val):
            obs_nan_cnt += 1
            continue

        med = float(st.get("median", 0.0) or 0.0)
        mad = float(st.get("mad", 1.0) or 1.0)
        z = min(_Z_CLIP, abs(val - med) / (_MAD_SCALE * max(mad, 1e-9) + 1e-6))
        z_scores.append(z)
        if z > 5.0:
            worst_feats.append((z, fn))

    if evaluated_cnt == 0:
        return no_prof

    obs_nan_frac = float(obs_nan_cnt) / float(evaluated_cnt)
    mean_train_nan = train_nan_sum / float(evaluated_cnt)
    ood_nan_excess = obs_nan_frac - mean_train_nan

    if z_scores:
        z_arr = np.asarray(z_scores, dtype=np.float64)
        ood_z_p95 = float(np.percentile(z_arr, 95.0))
        ood_extreme_frac = float(np.mean(z_arr > 5.0))
    else:
        ood_z_p95 = 0.0
        ood_extreme_frac = 0.0

    ood_score = float(max(ood_z_p95, ood_extreme_frac * 20.0))
    reasons: list[str] = []
    if ood_nan_excess >= float(nan_excess_abstain):
        reasons.append(f"nan_excess={ood_nan_excess:.2f}")
    if ood_z_p95 >= float(abstain_threshold):
        reasons.append(f"z_p95={ood_z_p95:.2f}")
    if ood_extreme_frac * 20.0 >= float(abstain_threshold):
        reasons.append(f"extreme_frac={ood_extreme_frac:.2f}")
    if worst_feats:
        top_bad = ", ".join(f"{name}:{z:.1f}" for z, name in sorted(worst_feats, reverse=True)[:3])
        reasons.append(f"outliers({top_bad})")

    ood_abstain = bool(
        ood_score >= float(abstain_threshold)
        or ood_nan_excess >= float(nan_excess_abstain)
        or len(z_scores) == 0
    )
    ood_caution = bool((not ood_abstain) and ood_score >= float(caution_threshold))
    status = "ABSTAIN" if ood_abstain else ("CAUTION" if ood_caution else "OK")
    if ood_abstain and len(z_scores) == 0 and not reasons:
        reasons.append("all_features_nan")

    return {
        "ood_status": status,
        "ood_score": round(ood_score, 4),
        "ood_z_p95": round(ood_z_p95, 4),
        "ood_extreme_frac": round(ood_extreme_frac, 4),
        "ood_nan_excess": round(ood_nan_excess, 4),
        "ood_caution": ood_caution,
        "ood_abstain": ood_abstain,
        "ood_reasons": reasons,
    }


def enrich_model_with_ood_profile(
    model_path: str,
    klines_dir: str = ".cache/klines",
    funding_dir: str = ".cache/funding",
    derivatives_dir: str = ".cache/derivatives",
    strategies_filter: list[str] | None = None,
    holdout_symbols: list[str] | None = None,
    oot_split_ratio: float = 0.70,
    embargo_bars: int | None = None,
) -> dict[str, Any]:
    """
    Strictly zero-lookahead enrichment of an existing trained model artifact JSON:
      - Reads `unseen_coin_metrics.holdout_symbols`, `unseen_coin_metrics.oot_split_ts`,
        and `barrier_config` directly from the artifact JSON.
      - Fits `ood_profile` strictly on training-only rows (`ts <= oot_split_ts - embargo_span`,
        excluding holdout symbols).
      - Preserves `model_dump`, `calibration`, `feature_names`, and `feature_list_sha256` bit-identical.
    """
    import ml_trainer

    with open(model_path, "r", encoding="utf-8") as f:
        art = json.load(f)
    if not isinstance(art, dict) or not art.get("feature_names"):
        raise ValueError(f"Invalid model artifact: {model_path}")

    f_names = list(art["feature_names"])
    bcfg = art.get("barrier_config") or {}
    ucm = art.get("unseen_coin_metrics") or {}
    m_ver = str(art.get("model_version") or "2.6")
    fv = "v2.6" if m_ver == "2.6" else ("v2.5" if m_ver == "2.5" else "v2.1")

    tf = str(bcfg.get("tf") or "15m").lower().strip()
    sl_r = float(bcfg.get("sl_r", 1.0) or 1.0)
    tp_r = float(bcfg.get("tp_r", 2.0) or 2.0)
    fwd_bars = int(bcfg.get("forward_bars", 48) or 48)
    min_afr = float(bcfg.get("min_atr_fee_ratio", 0.0) or 0.0)
    entry_fee_mode = str(bcfg.get("entry_fee_mode") or "taker")
    eff_embargo = int(embargo_bars if embargo_bars is not None else fwd_bars)
    bar_ms = ml_trainer._tf_to_bar_ms(tf)

    ho_syms = [
        str(s).upper().strip()
        for s in (holdout_symbols if holdout_symbols is not None else (ucm.get("holdout_symbols") or []))
        if str(s).strip()
    ]
    strat_list = [str(s).lower().strip() for s in strategies_filter if str(s).strip()] if strategies_filter else None
    if strat_list is None:
        base_name = os.path.basename(model_path).lower()
        if "donchian" in base_name:
            strat_list = ["donchian_trend"]
        elif "v61" in base_name or "ifvg" in base_name or "pullback" in base_name:
            strat_list = ["v6.1", "early_ifvg"]

    tc_list: list[int] = []
    X_all, y_all, ts_all, full_fnames, _, _ = ml_trainer.build_triple_barrier_dataset_full(
        klines_dir=klines_dir,
        funding_dir=funding_dir,
        derivatives_dir=derivatives_dir,
        tf=tf,
        forward_bars=fwd_bars,
        sl_r=sl_r,
        tp_r=tp_r,
        exclude_symbols=ho_syms,
        feature_version=fv,
        min_atr_fee_ratio=min_afr,
        entry_fee_mode=entry_fee_mode,
        strategies_filter=strat_list,
        ts_close_out=tc_list,
    )
    if len(y_all) == 0:
        raise ValueError(f"No training rows found to fit OOD profile for {model_path}")

    tc_arr = np.array(tc_list, dtype=np.int64)
    oot_split_ts = ucm.get("oot_split_ts")
    if oot_split_ts:
        emb_span = max(0, eff_embargo) * bar_ms
        cutoff_ts = int(oot_split_ts) - emb_span
        tr_mask = (ts_all <= cutoff_ts) & (tc_arr <= cutoff_ts)
    else:
        _, tr_mask, _ = ml_trainer.split_oot_holdout(
            ts_all, ts_all, oot_split_ratio=oot_split_ratio, embargo_bars=eff_embargo, bar_ms=bar_ms, ts_close_train=tc_arr
        )

    if not np.any(tr_mask):
        raise ValueError("Empty training mask after applying OOT embargo for OOD profile")

    col_idx = [full_fnames.index(fn) for fn in f_names]
    X_train_kept = X_all[tr_mask][:, col_idx]
    profile = fit_ood_profile(X_train_kept, f_names)

    art["ood_profile"] = profile
    state_io.atomic_write_json(model_path, art)
    return {
        "model_path": model_path,
        "n_train": profile["n_train"],
        "n_features": len(f_names),
        "strategies": strat_list,
        "holdout_symbols": ho_syms,
        "oot_split_ts": int(oot_split_ts) if oot_split_ts else None,
        "feature_list_sha256": art.get("feature_list_sha256"),
    }


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mimir Phase 3 — OOD Profile Enricher")
    p.add_argument("--enrich-model", required=True, help="Path to existing model JSON artifact")
    p.add_argument("--klines-dir", default=".cache/klines")
    p.add_argument("--funding-dir", default=".cache/funding")
    p.add_argument("--derivatives-dir", default=".cache/derivatives")
    p.add_argument("--strategies", default=None, help="Optional comma-separated strategy filter override")
    p.add_argument("--holdout-symbols", default=None, help="Optional comma-separated holdout symbols override")
    p.add_argument("--oot-split-ratio", type=float, default=0.70)
    p.add_argument("--embargo-bars", type=int, default=None)
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()
    strats = [s.strip() for s in args.strategies.split(",") if s.strip()] if args.strategies else None
    hos = [s.strip().upper() for s in args.holdout_symbols.split(",") if s.strip()] if args.holdout_symbols else None
    res = enrich_model_with_ood_profile(
        model_path=args.enrich_model,
        klines_dir=args.klines_dir,
        funding_dir=args.funding_dir,
        derivatives_dir=args.derivatives_dir,
        strategies_filter=strats,
        holdout_symbols=hos,
        oot_split_ratio=args.oot_split_ratio,
        embargo_bars=args.embargo_bars,
    )
    print(json.dumps(res, indent=2))

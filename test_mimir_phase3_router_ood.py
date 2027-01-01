"""
Mimir Phase 3 (v3.0) — OOD Gate, EV-Priority MoE Router, Edge-Decay Quarantine,
2-Phase Macro Shock Circuit Breaker, Retired Strategy Fix & Multi-Specialist Sync Tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import causal_replay
import mimir_ood
import mimir_router
import mimir_sync
import mimir_telemetry
import ml_scorer


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _make_dummy_model(path: str, f_names: list[str], model_version: str = "2.6", ood_profile: dict | None = None, bias: float = 0.2) -> None:
    art = {
        "model_name": "Mimir",
        "model_version": model_version,
        "model_type": "numpy_logreg",
        "feature_names": list(f_names),
        "feature_list_sha256": mimir_sync.compute_feature_list_sha256(f_names),
        "mean": [0.0] * len(f_names),
        "std": [1.0] * len(f_names),
        "weights": [0.0] * len(f_names),
        "bias": bias,
        "calibration": {"a": 1.0, "b": 0.0},
        "barrier_config": {"tf": "15m", "sl_r": 1.5, "tp_r": 3.0, "roundtrip_fee_bps": 10.0, "est_slippage_bps": 4.0},
        "decision_policy": dict(ml_scorer.DEFAULT_V26_DECISION_POLICY),
        "oof_metrics": {"roc_auc": 0.56},
        "unseen_coin_metrics": {"roc_auc": 0.55},
        "promotion_gate": {"passed": False, "recommended_mode_ceiling": "SHADOW"},
    }
    if ood_profile is not None:
        art["ood_profile"] = ood_profile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(art, f)


def test_ood_abstention_gate_caution_and_missing_profile(tmp_path):
    rng = np.random.default_rng(7)
    f_names = [f"f{i}" for i in range(10)]
    X_train = rng.normal(loc=0.0, scale=1.0, size=(500, 10))
    profile = mimir_ood.fit_ood_profile(X_train, f_names)

    # Normal in-distribution vector passes cleanly
    ok_res = mimir_ood.evaluate_ood({fn: 0.2 for fn in f_names}, f_names, profile)
    assert ok_res["ood_status"] == "OK"
    assert ok_res["ood_abstain"] is False and ok_res["ood_caution"] is False

    # Extreme black-swan vector (|z| > 8) triggers ABSTAIN
    ext_dict = {fn: 9.0 for fn in f_names}
    ab_res = mimir_ood.evaluate_ood(ext_dict, f_names, profile)
    assert ab_res["ood_status"] == "ABSTAIN"
    assert ab_res["ood_abstain"] is True
    assert ab_res["ood_score"] >= 5.0
    assert len(ab_res["ood_reasons"]) > 0

    # Broken feed NaN outage triggers ABSTAIN via nan_excess
    nan_dict = {fn: (float("nan") if i < 6 else 0.1) for i, fn in enumerate(f_names)}
    nan_res = mimir_ood.evaluate_ood(nan_dict, f_names, profile)
    assert nan_res["ood_abstain"] is True
    assert nan_res["ood_nan_excess"] >= 0.35

    # Missing profile fails open
    np_res = mimir_ood.evaluate_ood(ext_dict, f_names, None)
    assert np_res["ood_status"] == "NO_PROFILE"
    assert np_res["ood_abstain"] is False and np_res["ood_score"] == 0.0

    # Wire check inside ml_scorer.score_setup (ACTIVE mode respects ABSTAIN -> 0.0x)
    m_path = str(tmp_path / "m_ood.json")
    _make_dummy_model(m_path, f_names, ood_profile=profile, bias=0.8)
    s_ab = ml_scorer.score_setup(ext_dict, cfg={"ml_brain": {"enabled": True, "mode": "ACTIVE", "model_path": m_path}}, model_cache={})
    assert s_ab["ml_tier"] == "ABSTAIN"
    assert s_ab["risk_mult"] == 0.0
    assert s_ab["ood_abstain"] is True


def test_ev_priority_slot_allocation_and_caps():
    t0 = 1_770_000_000_000
    t_close = t0 + 3_600_000

    low_ev = {
        "symbol": "ETH-USDT", "specialist_id": "pullback_15m", "strategy_id": "v6.1",
        "ts_open_ms": t0, "ts_close_ms": t_close, "side_flag": 1,
        "mimir_prob": 0.42, "expected_net_r": 0.02, "net_r": -0.5, "fee_r": 0.1, "funding_r": 0.0,
        "decision": "HALF_RISK", "size_mult": 0.5,
    }
    high_ev = {
        "symbol": "SOL-USDT", "specialist_id": "donchian_1h", "strategy_id": "donchian_trend",
        "ts_open_ms": t0, "ts_close_ms": t_close, "side_flag": 1,
        "mimir_prob": 0.55, "expected_net_r": 0.35, "net_r": 1.8, "fee_r": 0.1, "funding_r": 0.0,
        "decision": "FULL_RISK", "size_mult": 1.0,
    }
    # Competing for 1 slot: regardless of arrival order, +0.35R ALWAYS beats +0.02R
    for order in ([low_ev, high_ev], [high_ev, low_ev]):
        taken, _, _ = mimir_router.route_candidates(
            order, max_concurrent=1, max_same_side=1, half_risk_min_ev=0.0, full_risk_min_ev=0.15,
            enable_ood=False, enable_edge_decay=False, enable_macro_breaker=False,
        )
        assert len(taken) == 1
        assert taken[0]["symbol"] == "SOL-USDT"
        assert taken[0]["expected_net_r"] == pytest.approx(0.35)

    # Max-1-per-symbol prevents pullback_15m and donchian_1h from double-sizing the same coin
    same_sym = dict(low_ev, symbol="SOL-USDT", expected_net_r=0.22, decision="FULL_RISK", size_mult=1.0)
    taken_ss, _, _ = mimir_router.route_candidates(
        [high_ev, same_sym], max_concurrent=3, max_same_side=3, half_risk_min_ev=0.08, full_risk_min_ev=0.15,
        enable_ood=False, enable_edge_decay=False, enable_macro_breaker=False,
    )
    assert len(taken_ss) == 1 and taken_ss[0]["specialist_id"] == "donchian_1h"

    # Directional exposure cap (`max_same_side=2` out of `max_concurrent=3`)
    three_longs = [
        dict(high_ev, symbol="BTC-USDT", expected_net_r=0.40),
        dict(high_ev, symbol="ETH-USDT", expected_net_r=0.30),
        dict(high_ev, symbol="SOL-USDT", expected_net_r=0.20),
    ]
    taken_dir, _, _ = mimir_router.route_candidates(
        three_longs, max_concurrent=3, max_same_side=2, half_risk_min_ev=0.08, full_risk_min_ev=0.15,
        enable_ood=False, enable_edge_decay=False, enable_macro_breaker=False,
    )
    assert [t["symbol"] for t in taken_dir] == ["BTC-USDT", "ETH-USDT"]


def test_edge_decay_quarantine_and_ghost_recovery_strictly_causal():
    ht = mimir_router.SpecialistHealthTracker()
    base_ts = 1_770_000_000_000

    # Feed 30 losing resolved live trades (-0.5R avg)
    for i in range(30):
        ht.record_outcome("pullback_15m", 1, base_ts + (i + 1) * 900_000, -0.5, is_ghost=0)

    # Strictly causal: BEFORE trade 1 closes, specialist must still be ACTIVE
    assert ht.get_health("pullback_15m", 1, base_ts)["status"] == "ACTIVE"
    # After 20 losses -> DEGRADED (0.5x)
    h20 = ht.get_health("pullback_15m", 1, base_ts + 20 * 900_000)
    assert h20["status"] == "DEGRADED" and h20["health_mult"] == 0.5
    # After 30 losses -> QUARANTINED (0.0x)
    h30 = ht.get_health("pullback_15m", 1, base_ts + 30 * 900_000)
    assert h30["status"] == "QUARANTINED" and h30["health_mult"] == 0.0

    # Feed 15 winning ghost trades (+0.4R avg) -> auto-recovers to DEGRADED (0.5x)
    for j in range(15):
        ht.record_outcome("pullback_15m", 1, base_ts + (31 + j) * 900_000, 0.4, is_ghost=1)
    h_rec = ht.get_health("pullback_15m", 1, base_ts + 50 * 900_000)
    assert h_rec["status"] == "DEGRADED" and h_rec["health_mult"] == 0.5
    assert len(ht.transitions) >= 2


def test_macro_shock_two_phase_circuit_breaker():
    st: dict = {}
    t0 = 1_770_000_000_000
    bar_ms = 900_000

    # Normal regime
    r0 = mimir_router.evaluate_macro_shock(1.2, state=st, bar_ts_ms=t0, bar_ms=bar_ms, cooldown_bars=12)
    assert r0["phase"] == "NORMAL" and r0["shock_mult"] == 1.0 and r0["abstain"] is False

    # Phase 1: extreme vol shock -> SHOCK_ACTIVE (0.0x ABSTAIN)
    r1 = mimir_router.evaluate_macro_shock(3.5, state=st, bar_ts_ms=t0 + bar_ms, bar_ms=bar_ms, cooldown_bars=12)
    assert r1["phase"] == "SHOCK_ACTIVE" and r1["shock_mult"] == 0.0 and r1["abstain"] is True

    # Phase 2: vol compresses inside cooldown -> POST_SHOCK_COOLDOWN (0.5x cap)
    r2 = mimir_router.evaluate_macro_shock(1.1, state=st, bar_ts_ms=t0 + 5 * bar_ms, bar_ms=bar_ms, cooldown_bars=12)
    assert r2["phase"] == "POST_SHOCK_COOLDOWN" and r2["shock_mult"] == 0.5 and r2["abstain"] is False

    # Post-cooldown -> NORMAL (1.0x restored)
    r3 = mimir_router.evaluate_macro_shock(1.1, state=st, bar_ts_ms=t0 + 20 * bar_ms, bar_ms=bar_ms, cooldown_bars=12)
    assert r3["phase"] == "NORMAL" and r3["shock_mult"] == 1.0


def test_retired_strategy_exclusion_multispec_sync_and_telemetry_v3(tmp_path):
    # CLI must refuse running with NO model flags (no silent v2.5 fallback!)
    proc = subprocess.run(
        [sys.executable, os.path.join(BASE_DIR, "causal_replay.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "At least one specialist model flag" in (proc.stderr + proc.stdout)

    # ABSTAIN appears in Ghost Regret Audit
    gr = causal_replay.compute_ghost_regret_audit([
        {"decision": "FULL_RISK", "net_r": 1.2},
        {"decision": "HALF_RISK", "net_r": 0.4},
        {"decision": "ABSTAIN", "net_r": -0.3},
        {"decision": "VETO", "net_r": -0.8},
    ])
    assert gr["ABSTAIN"]["count"] == 1 and gr["ABSTAIN"]["avg_net_r"] == pytest.approx(-0.3)
    assert gr["monotonic_ok"] is True

    # Multi-specialist v3.0 bundle packaging + atomic promotion + rollback
    f1 = list(ml_scorer.ML_V26_FEATURE_NAMES[:14])
    f2 = list(ml_scorer.ML_V26_FEATURE_NAMES[5:22])
    m1 = str(tmp_path / "mimir_v26_donchian_1h.json")
    m2 = str(tmp_path / "mimir_v26_v61_ifvg_15m.json")
    _make_dummy_model(m1, f1, bias=0.3)
    _make_dummy_model(m2, f2, bias=0.1)

    root = str(tmp_path / "artifacts")
    res1 = mimir_sync.package_v3_shadow_bundle(
        bundle_id="mimir_v30_v1",
        specialist_specs={
            "donchian_1h": {"model_path": m1, "strategy_ids": ["donchian_trend"], "tf": "1h"},
            "pullback_15m": {"model_path": m2, "strategy_ids": ["v6.1", "early_ifvg"], "tf": "15m"},
        },
        artifacts_root=root,
        mode_ceiling="SHADOW",
        verify_promote=True,
    )
    assert res1["promotion"]["promoted"] is True
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "mimir_v30_v1"

    # Second bundle -> rollback restores v1
    res2 = mimir_sync.package_v3_shadow_bundle(
        bundle_id="mimir_v30_v2",
        specialist_specs={
            "donchian_1h": {"model_path": m1, "strategy_ids": ["donchian_trend"], "tf": "1h"},
            "pullback_15m": {"model_path": m2, "strategy_ids": ["v6.1", "early_ifvg"], "tf": "15m"},
        },
        artifacts_root=root,
        mode_ceiling="SHADOW",
        verify_promote=True,
    )
    assert res2["promotion"]["promoted"] is True
    rb = mimir_sync.rollback_to_previous(root)
    assert rb["rolled_back"] is True and rb["bundle_id"] == "mimir_v30_v1"

    # Verify telemetry stores `_mimir_v3` cleanly without altering 24-column schema
    db_path = str(tmp_path / "mimir_telemetry.db")
    ev_ts = 1_770_000_000_000
    mimir_telemetry.log_signal_event(db_path, {
        "symbol": "SOL-USDT",
        "strategy_id": "donchian_trend",
        "ts_open_ms": ev_ts,
        "regime_id": "TREND",
        "side_flag": 1,
        "execution_mode": "SHADOW",
        "decision": "ABSTAIN",
        "is_ghost": 1,
        "mimir_score": 0.4,
        "model_version": "2.6",
        "entry_price": 150.0,
        "features_json": {
            "adx_4h": 25.0,
            "_mimir_v3": {
                "ood_score": 6.2,
                "ood_status": "ABSTAIN",
                "expected_net_r": 0.12,
                "specialist_id": "donchian_1h",
                "health_status": "ACTIVE",
                "health_mult": 1.0,
                "macro_shock_phase": "NORMAL",
            },
        },
    })
    p3 = mimir_telemetry.get_phase3_audit_summary(db_path, lookback_days=3650, now_ms=ev_ts + 60_000)
    assert p3["n_events"] == 1
    assert p3["ood_abstain_count"] == 1
    assert p3["avg_ood_score"] == pytest.approx(6.2)
    assert p3["avg_expected_net_r"] == pytest.approx(0.12)
    assert p3["specialists"]["donchian_1h"]["last_health_status"] == "ACTIVE"

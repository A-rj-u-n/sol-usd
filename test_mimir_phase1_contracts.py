"""
Mimir Phase 1 (v2.2) Contract Tests.

Covers:
  1. SQLite WAL mode, exact schema/indexes, live + ghost logging/resolution,
     idempotent upsert, and structured `/audit` breakdown (`veto_edge_positive`).
  2. SHA-256 tamper rejection, `feature_list_sha256` mismatch rejection, and
     `schema_version` rejection (leaving `active/` intact and cleaning `staging/`).
  3. Cross-platform atomic promotion + automatic rollback on bad/NaN inference.
  4. Stale/missing/corrupt `regime_brief.json` fail-open defaults (1.0 multipliers).
  5. Hard `mode_ceiling="SHADOW"` clamp even when `"ACTIVE"` is requested.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time

import pytest

import mimir_sync
import mimir_telemetry
import ml_scorer


EXPECTED_FEATURES = list(ml_scorer.ML_V21_FEATURE_NAMES)

EXPECTED_COLUMNS = [
    "event_id",
    "schema_version",
    "ts_open_ms",
    "ts_close_ms",
    "symbol",
    "strategy_id",
    "regime_id",
    "side_flag",
    "execution_mode",
    "decision",
    "is_ghost",
    "mimir_score",
    "model_version",
    "entry_price",
    "exit_price",
    "mfe_r",
    "mae_r",
    "slippage_bps",
    "funding_z",
    "oi_delta",
    "realized_r",
    "exit_reason",
    "abstention_reason",
    "features_json",
]


def _write_dummy_model(
    path: str,
    feature_names: list[str] | None = None,
    bias: float = 0.5,
    weights: list[float] | None = None,
    model_version: str = "2.2.0",
) -> None:
    feats = list(feature_names if feature_names is not None else EXPECTED_FEATURES)
    n = len(feats)
    art = {
        "model_name": "Mimir",
        "model_version": model_version,
        "model_type": "numpy_logreg",
        "feature_names": feats,
        "mean": [0.0] * n,
        "std": [1.0] * n,
        "weights": list(weights if weights is not None else [0.0] * n),
        "bias": bias,
        "calibration": {"a": 1.0, "b": 0.0},
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(art, f)


def _stage_bundle(
    artifacts_root: str,
    bundle_id: str,
    feature_names: list[str] | None = None,
    mode_ceiling: str = "SHADOW",
    bias: float = 0.5,
    model_version: str = "2.2.0",
    schema_version: int = 1,
    artifact_filename: str = "cohort_v61.json",
) -> str:
    staging_dir = os.path.join(artifacts_root, "staging")
    os.makedirs(staging_dir, exist_ok=True)
    model_path = os.path.join(staging_dir, artifact_filename)
    feats = list(feature_names if feature_names is not None else EXPECTED_FEATURES)
    _write_dummy_model(model_path, feature_names=feats, bias=bias, model_version=model_version)
    mimir_sync.build_bundle_manifest(
        bundle_dir=staging_dir,
        bundle_id=bundle_id,
        feature_names=feats,
        cohorts={
            "v6.1": {
                "file": artifact_filename,
                "oof_auc": 0.61,
                "unseen_oot_auc": 0.58,
            }
        },
        mode_ceiling=mode_ceiling,
        schema_version=schema_version,
    )
    return model_path


def test_telemetry_wal_schema_logging_resolution_and_audit(tmp_path):
    db_path = str(tmp_path / "mimir_telemetry.db")
    mimir_telemetry.init_db(db_path)

    conn = mimir_telemetry._connect(db_path)
    try:
        jmode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(jmode).lower() == "wal"

        sync_val = conn.execute("PRAGMA synchronous;").fetchone()[0]
        assert int(sync_val) == 1  # NORMAL

        busy_val = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert int(busy_val) == 5000

        cols = [r[1] for r in conn.execute("PRAGMA table_info(mimir_events);").fetchall()]
        assert cols == EXPECTED_COLUMNS

        idx_names = {r[1] for r in conn.execute("PRAGMA index_list(mimir_events);").fetchall()}
        assert "idx_mimir_events_ts_open" in idx_names
        assert "idx_mimir_events_strat_dec_close" in idx_names
    finally:
        conn.close()

    now_ms = int(time.time() * 1000)

    # Live FULL_RISK winners & one loss (is_ghost=0)
    ev1 = mimir_telemetry.log_signal_event(db_path, {
        "symbol": "SOL-USDT",
        "strategy_id": "v6.1",
        "ts_open_ms": now_ms - 10_000_000,
        "regime_id": "TREND",
        "side_flag": 1,
        "execution_mode": "SHADOW",
        "decision": "FULL_RISK",
        "is_ghost": 0,
        "mimir_score": 0.72,
        "model_version": "2.2",
        "entry_price": 150.0,
        "funding_z": 0.5,
        "oi_delta": 1.2,
        "features_json": {"adx_4h": 28.5, "nan_test": float("nan")},
    })
    assert ev1 == mimir_telemetry.make_event_id("SOL-USDT", "v6.1", now_ms - 10_000_000)

    assert mimir_telemetry.resolve_event(
        db_path, ev1, now_ms - 9_000_000, 156.0, 2.2, 0.3, 2.0, "TP_HIT", slippage_bps=1.5
    )

    # Idempotent re-log must NOT wipe resolved outcome
    mimir_telemetry.log_signal_event(db_path, {
        "symbol": "SOL-USDT",
        "strategy_id": "v6.1",
        "ts_open_ms": now_ms - 10_000_000,
        "regime_id": "TREND",
        "side_flag": 1,
        "execution_mode": "SHADOW",
        "decision": "FULL_RISK",
        "is_ghost": 0,
        "mimir_score": 0.72,
        "model_version": "2.2",
        "entry_price": 150.0,
        "features_json": {"adx_4h": 28.5},
    })

    ev2 = mimir_telemetry.log_signal_event(db_path, {
        "symbol": "ETH-USDT",
        "strategy_id": "v6.1",
        "ts_open_ms": now_ms - 8_000_000,
        "regime_id": "TREND",
        "side_flag": -1,
        "execution_mode": "SHADOW",
        "decision": "FULL_RISK",
        "is_ghost": 0,
        "mimir_score": 0.65,
        "model_version": "2.2",
        "entry_price": 3000.0,
        "features_json": {"adx_4h": 26.0},
    })
    mimir_telemetry.resolve_event(
        db_path, ev2, now_ms - 7_000_000, 3060.0, 0.4, 1.1, -1.0, "SL_HIT", slippage_bps=3.0
    )

    # Vetoed ghost losers (is_ghost=1)
    ev3 = mimir_telemetry.log_signal_event(db_path, {
        "symbol": "SOL-USDT",
        "strategy_id": "v6.1",
        "ts_open_ms": now_ms - 6_000_000,
        "regime_id": "CHOP",
        "side_flag": 1,
        "execution_mode": "SHADOW",
        "decision": "VETO",
        "is_ghost": 1,
        "mimir_score": 0.31,
        "model_version": "2.2",
        "entry_price": 148.0,
        "features_json": {"adx_4h": 14.0},
    })
    mimir_telemetry.resolve_event(
        db_path, ev3, now_ms - 5_000_000, 145.0, 0.2, 1.2, -1.0, "SL_HIT"
    )

    # Ghost ABSTAIN row (e.g. model unavailable)
    ev4 = mimir_telemetry.log_signal_event(db_path, {
        "symbol": "HYPE-USDT",
        "strategy_id": "early_ifvg",
        "ts_open_ms": now_ms - 4_000_000,
        "regime_id": "CHOP",
        "side_flag": 1,
        "execution_mode": "SHADOW",
        "decision": "ABSTAIN",
        "is_ghost": 1,
        "mimir_score": 0.0,
        "model_version": "none",
        "entry_price": 25.0,
        "abstention_reason": "model_unavailable",
        "features_json": {},
    })
    mimir_telemetry.resolve_event(
        db_path, ev4, now_ms - 3_000_000, 26.0, 1.5, 0.2, 1.0, "TP_HIT"
    )

    # Verify idempotency kept ev1 resolved + valid JSON (NaN sanitized to null)
    raw_conn = sqlite3.connect(db_path)
    try:
        row = raw_conn.execute(
            "SELECT realized_r, exit_reason, features_json FROM mimir_events WHERE event_id = ?",
            (ev1,),
        ).fetchone()
        assert row[0] == pytest.approx(2.0)
        assert row[1] == "TP_HIT"
        assert isinstance(json.loads(row[2]), dict)
    finally:
        raw_conn.close()

    # Audit breakdown across all strategies
    summary = mimir_telemetry.get_audit_summary(db_path, lookback_days=30, now_ms=now_ms)
    assert summary["total"] == 4
    assert summary["veto_edge_positive"] is True  # VETO (-1.0) < FULL_RISK (+0.5)

    full_live = summary["decisions"]["FULL_RISK"]["live"]
    assert full_live["count"] == 2
    assert full_live["win_rate"] == 50.0
    assert full_live["avg_realized_r"] == pytest.approx(0.5)
    assert full_live["avg_mfe_r"] == pytest.approx(1.3)
    assert full_live["avg_mae_r"] == pytest.approx(0.7)
    assert summary["decisions"]["FULL_RISK"]["ghost"]["count"] == 0

    veto_ghost = summary["decisions"]["VETO"]["ghost"]
    assert veto_ghost["count"] == 1
    assert veto_ghost["win_rate"] == 0.0
    assert veto_ghost["avg_realized_r"] == pytest.approx(-1.0)
    assert summary["decisions"]["ABSTAIN"]["ghost"]["count"] == 1

    # Strategy filter isolates v6.1
    v61_sum = mimir_telemetry.get_audit_summary(db_path, strategy_id="v6.1", lookback_days=30, now_ms=now_ms)
    assert v61_sum["total"] == 3
    assert v61_sum["decisions"]["ABSTAIN"]["ghost"]["count"] == 0

    html_block = mimir_telemetry.format_telemetry_audit_html(summary)
    assert "FULL_RISK" in html_block and "VETO" in html_block and "YES" in html_block


def test_sync_rejects_sha256_tamper_and_feature_mismatch(tmp_path):
    root = str(tmp_path / "artifacts")

    # Seed valid active bundle v1
    _stage_bundle(root, bundle_id="b_v1", bias=0.2, model_version="2.2.1")
    res_init = mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, ml_scorer.infer_artifact_prob)
    assert res_init["promoted"] is True
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v1"

    # 1) SHA-256 tamper on staging artifact
    bad_path = _stage_bundle(root, bundle_id="b_tampered", bias=0.9, model_version="2.2.2")
    with open(bad_path, "a", encoding="utf-8") as f:
        f.write(" ")  # single trailing space invalidates SHA-256

    res_tamper = mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, ml_scorer.infer_artifact_prob)
    assert res_tamper["promoted"] is False
    assert "sha256_mismatch" in res_tamper["reason"]
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v1"
    assert os.listdir(os.path.join(root, "staging")) == []

    # 2) feature_list_sha256 mismatch
    _stage_bundle(root, bundle_id="b_feat_mismatch", feature_names=EXPECTED_FEATURES[:-1], bias=0.4)
    res_feat = mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, ml_scorer.infer_artifact_prob)
    assert res_feat["promoted"] is False
    assert res_feat["reason"] == "feature_list_sha256_mismatch"
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v1"
    assert os.listdir(os.path.join(root, "staging")) == []

    # 3) schema_version mismatch
    _stage_bundle(root, bundle_id="b_schema_bad", schema_version=99)
    res_schema = mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, ml_scorer.infer_artifact_prob)
    assert res_schema["promoted"] is False
    assert "schema_version_mismatch" in res_schema["reason"]
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v1"


def test_atomic_promotion_and_rollback_on_bad_nan_inference(tmp_path):
    root = str(tmp_path / "artifacts")

    # Promote v1 then v2
    _stage_bundle(root, bundle_id="b_v1", bias=0.0, model_version="2.2.1")
    r1 = mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, ml_scorer.infer_artifact_prob)
    assert r1["promoted"] is True

    _stage_bundle(root, bundle_id="b_v2", bias=0.5, model_version="2.2.2")
    r2 = mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, ml_scorer.infer_artifact_prob)
    assert r2["promoted"] is True
    assert r2["previous_moved_to_rollback"] is True
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v2"
    assert mimir_sync._load_manifest(os.path.join(root, "rollback"))["bundle_id"] == "b_v1"

    # Bad dummy_infer_fn outputs must reject staging and keep b_v2 active
    for bad_fn in (
        lambda p, f: float("nan"),
        lambda p, f: float("inf"),
        lambda p, f: 1.5,
        lambda p, f: -0.01,
        lambda p, f: True,
        lambda p, f: (_ for _ in ()).throw(RuntimeError("boom")),
    ):
        _stage_bundle(root, bundle_id="b_bad", bias=0.1)
        rb = mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, bad_fn)
        assert rb["promoted"] is False
        assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v2"
        assert os.listdir(os.path.join(root, "staging")) == []

    # Manual rollback restores b_v1
    rev = mimir_sync.rollback_to_previous(root)
    assert rev["rolled_back"] is True
    assert rev["bundle_id"] == "b_v1"
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v1"

    # Live NaN/Inf inference auto-rollback via ml_scorer.score_setup
    _stage_bundle(root, bundle_id="b_v3_good", bias=0.4, model_version="2.2.3")
    assert mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, ml_scorer.infer_artifact_prob)["promoted"]
    # Corrupt active artifact calibration in-place to emit NaN logit/prob
    active_model = os.path.join(root, "active", "cohort_v61.json")
    with open(active_model, "r", encoding="utf-8") as f:
        bad_art = json.load(f)
    bad_art["calibration"] = {"a": "NaN", "b": 0.0}
    with open(active_model, "w", encoding="utf-8") as f:
        json.dump(bad_art, f)

    cache: dict = {}
    out = ml_scorer.score_setup(
        {k: 0.0 for k in EXPECTED_FEATURES},
        cfg={
            "ml_brain": {
                "enabled": True,
                "mode": "SHADOW",
                "model_path": active_model,
                "artifacts_root": root,
            }
        },
        model_cache=cache,
    )
    assert out["ml_tier"] == "UNAVAILABLE"
    assert out["risk_mult"] == 1.0
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v1"
    assert cache == {}


def test_regime_brief_stale_missing_and_invalid_fail_open(tmp_path):
    now_ms = 1_700_000_000_000

    # Missing
    b_miss = mimir_sync.load_regime_brief(str(tmp_path / "missing.json"), now_ms=now_ms)
    assert b_miss["is_stale"] is True
    assert b_miss["global_posture"] == "NORMAL"
    assert b_miss["macro_throttle_windows"] == []
    assert b_miss["strategy_multipliers"] == {}
    assert mimir_sync.get_strategy_multiplier(b_miss, "v6.1") == 1.0

    # Invalid JSON
    bad_path = str(tmp_path / "bad.json")
    with open(bad_path, "w", encoding="utf-8") as f:
        f.write("{not valid json")
    b_bad = mimir_sync.load_regime_brief(bad_path, now_ms=now_ms)
    assert b_bad["is_stale"] is True
    assert mimir_sync.get_strategy_multiplier(b_bad, "early_ifvg") == 1.0

    # Stale TTL
    stale_path = str(tmp_path / "stale.json")
    with open(stale_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_ts_ms": now_ms - 600_001,
            "ttl_sec": 600,
            "global_posture": "DEFENSIVE",
            "macro_throttle_windows": [{"start": 1, "end": 2}],
            "strategy_multipliers": {"v6.1": 0.5},
        }, f)
    b_stale = mimir_sync.load_regime_brief(stale_path, now_ms=now_ms)
    assert b_stale["is_stale"] is True
    assert b_stale["global_posture"] == "NORMAL"
    assert b_stale["macro_throttle_windows"] == []
    assert b_stale["strategy_multipliers"] == {}
    assert mimir_sync.get_strategy_multiplier(b_stale, "v6.1") == 1.0

    # Fresh TTL
    fresh_path = str(tmp_path / "fresh.json")
    with open(fresh_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_ts_ms": now_ms - 120_000,
            "ttl_sec": 600,
            "global_posture": "DEFENSIVE",
            "macro_throttle_windows": [{"label": "FOMC"}],
            "strategy_multipliers": {"v6.1": 0.75},
        }, f)
    b_fresh = mimir_sync.load_regime_brief(fresh_path, now_ms=now_ms)
    assert b_fresh["is_stale"] is False
    assert b_fresh["global_posture"] == "DEFENSIVE"
    assert len(b_fresh["macro_throttle_windows"]) == 1
    assert mimir_sync.get_strategy_multiplier(b_fresh, "v6.1") == pytest.approx(0.75)
    assert mimir_sync.get_strategy_multiplier(b_fresh, "unknown_strat") == 1.0


def test_mode_ceiling_clamps_active_to_shadow(tmp_path):
    assert mimir_sync.resolve_effective_mode("ACTIVE", {"mode_ceiling": "SHADOW"}) == "SHADOW"
    assert mimir_sync.resolve_effective_mode("ACTIVE", None) == "SHADOW"
    assert mimir_sync.resolve_effective_mode("ACTIVE", {}) == "SHADOW"
    assert mimir_sync.resolve_effective_mode("ACTIVE", {"mode_ceiling": "ACTIVE"}) == "ACTIVE"
    assert mimir_sync.resolve_effective_mode("SHADOW", {"mode_ceiling": "ACTIVE"}) == "SHADOW"

    # End-to-end check inside ml_scorer.score_setup
    root = str(tmp_path / "artifacts")
    _stage_bundle(root, bundle_id="b_shadow_cap", mode_ceiling="SHADOW", bias=-2.0)  # prob ~ 0.12 -> VETO
    assert mimir_sync.validate_and_promote_staging(root, EXPECTED_FEATURES, ml_scorer.infer_artifact_prob)["promoted"]

    active_model = os.path.join(root, "active", "cohort_v61.json")
    res = ml_scorer.score_setup(
        {k: 0.0 for k in EXPECTED_FEATURES},
        cfg={
            "ml_brain": {
                "enabled": True,
                "mode": "ACTIVE",
                "model_path": active_model,
                "artifacts_root": root,
                "veto_threshold": 0.45,
                "full_risk_threshold": 0.60,
            }
        },
        model_cache={},
    )
    assert res["ml_tier"] == "VETO"
    assert math.isfinite(res["ml_prob"]) and 0.0 <= res["ml_prob"] <= 1.0
    assert res["mode"] == "SHADOW"
    assert res["risk_mult"] == 1.0

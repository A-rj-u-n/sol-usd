import csv
import json
import os
import time

import numpy as np
import pandas as pd
import pytest

import ml_scorer
import ml_trainer
import ops_tools


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _make_bars(n: int = 400, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = 1_740_000_000_000 + np.arange(n, dtype=np.int64) * 900_000
    steps = rng.normal(0.02, 0.5, size=n)
    closes = 100.0 + np.cumsum(steps)
    opens = closes - rng.normal(0.0, 0.15, size=n)
    highs = np.maximum(opens, closes) + rng.uniform(0.15, 0.7, size=n)
    lows = np.minimum(opens, closes) - rng.uniform(0.15, 0.7, size=n)
    vols = rng.uniform(800.0, 2200.0, size=n)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


# ---------------------------------------------------------------------------
# (a) purged_walk_forward_splits strictly enforces embargo_bars gap
# ---------------------------------------------------------------------------

def test_purged_walk_forward_splits_embargo_gap():
    splits = ml_trainer.purged_walk_forward_splits(n_samples=400, n_splits=5, embargo_bars=48)
    assert len(splits) == 4
    for tr_idx, te_idx in splits:
        assert len(tr_idx) > 0 and len(te_idx) > 0
        # Zero overlap and strictly enforced embargo gap before test_start
        assert len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0
        assert (te_idx.min() - tr_idx.max()) >= 48


# ---------------------------------------------------------------------------
# (b) build_triple_barrier_dataset: setup-only sampling, VIP 0 fees & SL tie
# ---------------------------------------------------------------------------

def test_triple_barrier_dataset_and_vip0_tie_breaker():
    # Same-bar SL + TP -> conservative SL_HIT -> y=0
    c = np.array([100.0, 101.0])
    h = np.array([100.5, 106.0])
    l = np.array([99.5, 97.0])
    y_tie, nr_tie = ml_trainer._triple_barrier_label(0, "LONG", 100.0, 2.0, h, l, c, forward_bars=5, tp_r=2.0)
    assert y_tie == 0 and nr_tie == pytest.approx(-1.0345, abs=1e-4)

    # Clean TP_HIT -> maker entry/TP (0.02% each) -> y=1
    y_tp, nr_tp = ml_trainer._triple_barrier_label(0, "LONG", 100.0, 2.0, np.array([100.5, 105.0]), np.array([99.5, 99.5]), c, forward_bars=5, tp_r=2.0)
    assert y_tp == 1 and nr_tp == pytest.approx(1.9796, abs=1e-4)

    # Dataset only samples actual strategy setup bars (strictly fewer than total bars)
    df = _make_bars(420)
    X, y, ts, f_names = ml_trainer.build_triple_barrier_dataset(df_map={"SOL-USDT": df}, tf="15m", forward_bars=24, feature_version="v1")
    assert list(f_names) == list(ml_scorer.ML_FEATURE_NAMES)
    assert len(f_names) == 13
    assert {"regime_4h_code", "utc_hour_sin", "utc_hour_cos", "strategy_id"}.issubset(set(f_names))
    assert 0 < len(y) < len(df)
    assert X.shape == (len(y), 13)
    assert set(np.unique(y).tolist()).issubset({0, 1})


# ---------------------------------------------------------------------------
# (c) train_and_calibrate exports valid JSON artifact with calibrated probs
# ---------------------------------------------------------------------------

def test_train_and_calibrate_exports_valid_artifact(tmp_path):
    rng = np.random.default_rng(123)
    n = 180
    f_names = list(ml_scorer.ML_FEATURE_NAMES)
    X = rng.normal(0.0, 1.0, size=(n, len(f_names)))
    y = (X[:, 0] + 0.8 * X[:, 3] > 0.2).astype(np.int64)
    out_p = str(tmp_path / "meta_lgbm.json")

    art = ml_trainer.train_and_calibrate(X, y, f_names, embargo_bars=12, out_path=out_p, n_splits=4)
    assert os.path.exists(out_p)
    assert art["feature_names"] == f_names
    assert "a" in art["calibration"] and "b" in art["calibration"]
    for mk in ("roc_auc", "brier_score", "top_decile_win_rate", "baseline_win_rate", "n_samples"):
        assert mk in art["oof_metrics"]

    cfg = _example_cfg()
    cfg["ml_brain"]["model_path"] = out_p
    cfg["ml_brain"]["mode"] = "SHADOW"
    cache = {}
    feats = {k: float(X[0, i]) for i, k in enumerate(f_names)}
    feats["adx_4h"] = float("nan")  # NaN-safe handling check
    scored = ml_scorer.score_setup(feats, cfg, model_cache=cache)
    assert scored["ml_prob"] is not None and 0.0 <= scored["ml_prob"] <= 1.0
    assert scored["ml_tier"] in ("VETO", "HALF_RISK", "FULL_RISK")
    assert scored["risk_mult"] == 1.0  # SHADOW mode invariant


# ---------------------------------------------------------------------------
# (d) Fail-open missing model, LightGBM dump traversal, ACTIVE tiers, /audit & tool
# ---------------------------------------------------------------------------

def test_ml_scorer_lgbm_dump_tiers_failopen_and_audit(tmp_path):
    # Fail-open when model file missing
    cfg_miss = _example_cfg()
    cfg_miss["ml_brain"]["model_path"] = str(tmp_path / "missing.json")
    r_miss = ml_scorer.score_setup({}, cfg_miss, model_cache={})
    assert r_miss["ml_prob"] is None and r_miss["ml_tier"] == "UNAVAILABLE" and r_miss["risk_mult"] == 1.0

    # Pure-Python LightGBM dump_model() tree traversal (zero lightgbm runtime dep)
    lgbm_art = {
        "model_type": "lightgbm_dump",
        "feature_names": list(ml_scorer.ML_FEATURE_NAMES),
        "calibration": {"a": 1.0, "b": 0.0},
        "model_dump": {
            "tree_info": [{
                "tree_structure": {
                    "split_feature": 0,  # adx_4h
                    "threshold": 20.0,
                    "decision_type": "<=",
                    "default_left": True,
                    "left_child": {"leaf_value": -1.2},   # sigmoid(-1.2) ~= 0.23 -> VETO
                    "right_child": {"leaf_value": 1.1},   # sigmoid(+1.1) ~= 0.75 -> FULL_RISK
                }
            }]
        },
        "oof_metrics": {"roc_auc": 0.64, "brier_score": 0.21, "n_samples": 200},
    }
    m_path = str(tmp_path / "lgbm_dump.json")
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(lgbm_art, f)

    cfg = _example_cfg()
    cfg["ml_brain"]["model_path"] = m_path
    cfg["ml_brain"]["mode"] = "ACTIVE"
    cfg["ml_brain"]["veto_threshold"] = 0.45
    cfg["ml_brain"]["full_risk_threshold"] = 0.60
    cache = {}

    r_veto = ml_scorer.score_setup({"adx_4h": 15.0}, cfg, model_cache=cache)
    assert r_veto["ml_tier"] == "VETO" and r_veto["risk_mult"] == 0.0
    r_full = ml_scorer.score_setup({"adx_4h": 28.0}, cfg, model_cache=cache)
    assert r_full["ml_tier"] == "FULL_RISK" and r_full["risk_mult"] == 1.0
    assert "🧠 Mimir v1.0:" in ml_scorer.format_ml_badge(r_full)

    # SHADOW mode forces risk_mult == 1.0 even on VETO
    cfg["ml_brain"]["mode"] = "SHADOW"
    r_sh_veto = ml_scorer.score_setup({"adx_4h": 15.0}, cfg, model_cache=cache)
    assert r_sh_veto["ml_tier"] == "VETO" and r_sh_veto["risk_mult"] == 1.0

    # ops_tools get_ml_status
    assert "get_ml_status" in ops_tools.TOOL_REGISTRY
    st_res = ops_tools.execute_tool_call("get_ml_status", {"cfg": cfg})
    assert st_res["ok"] is True and st_res["data"]["loaded"] is True and st_res["data"]["oof_metrics"]["roc_auc"] == 0.64

    # /audit ML Meta-Labeler summary block
    now = int(time.time())
    t_csv = str(tmp_path / "trades.csv")
    with open(t_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["status", "ml_tier", "r_multiple", "closed_ts"])
        w.writeheader()
        w.writerow({"status": "TP_HIT", "ml_tier": "FULL_RISK", "r_multiple": "2.0", "closed_ts": now - 100})
        w.writerow({"status": "SL_HIT", "ml_tier": "VETO", "r_multiple": "-1.0", "closed_ts": now - 100})
    summ = ml_scorer.summarize_ml_audit(t_csv, str(tmp_path / "none.csv"), days=30, now_ts=float(now))
    assert summ["tiers"]["FULL_RISK"]["n"] == 1 and summ["tiers"]["FULL_RISK"]["win_rate"] == 100.0
    assert summ["tiers"]["VETO"]["n"] == 1 and summ["tiers"]["VETO"]["avg_r"] == -1.0
    assert "Mimir Meta-Labeler (Last 30d)" in ml_scorer.format_ml_audit_html(summ)

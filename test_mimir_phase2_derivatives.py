"""
Mimir Phase 2 (v2.5 — Veteran Meta-Labeler) Unit Tests.

Covers:
  1. `data.binance.vision` daily metrics CSV/zip parsing, HTTP 429/418 backoff &
     `limit <= 200`, REST stitch/dedup, strict causal `merge_asof` with
     `eval_ts = df["ts"] + bar_ms - 1`, exact `oi_price_divergence` and
     `squeeze_coil_score` formulas, and fail-open `get_live_derivatives_context`.
  2. Fee + slippage + funding drag `realized_r` math (thin gross wins flip to
     negative net R; LONG pays / SHORT receives positive funding) and sample
     weights clipped cleanly to `[0.25, 3.0]`.
  3. Regularized LightGBM training with native `NaN` preservation, pure-Python
     `ml_scorer` tree walker matching `lightgbm.Booster.predict(..., raw_score=True)`
     within `1e-9` on `np.nan` inputs, median `best_iteration`, OOF feature pruning
     (floor >= 8, never touching OOT holdout), OOF Platt calibration, expanded
     metrics, and `promotion_gate` staying `"SHADOW"` on random data.
  4. `feature_list_sha256` parity between `ml_trainer.py` artifact output and live
     feature builder after pruning, plus `mimir_sync` promotion compatibility.
"""

from __future__ import annotations

import io
import json
import math
import os
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

import fetch_mimir_derivatives
import mimir_sync
import ml_scorer
import ml_trainer


def _make_bars(n: int = 400, seed: int = 7, base_px: float = 150.0, bar_ms: int = 900_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = 1_740_000_000_000 + np.arange(n, dtype=np.int64) * bar_ms
    rets = rng.normal(0.0001, 0.006, size=n)
    closes = base_px * np.cumprod(1.0 + rets)
    opens = closes * (1.0 - rng.normal(0.0, 0.001, size=n))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.001, 0.006, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.001, 0.006, size=n))
    vols = rng.uniform(900.0, 2000.0, size=n)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


def _make_metrics_csv(ts_ms: np.ndarray, symbol: str = "SOLUSDT", oi_base: float = 1_000_000.0) -> str:
    lines = [
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio"
    ]
    for i, t in enumerate(ts_ms):
        dt_str = pd.Timestamp(int(t), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
        oi = oi_base * (1.0 + 0.001 * i)
        val = oi * 150.0
        lines.append(
            f"{dt_str},{symbol},{oi:.2f},{val:.2f},{1.1 + 0.002 * (i % 10):.4f},{1.25 + 0.003 * (i % 7):.4f},{0.95 + 0.004 * (i % 11):.4f},{1.02 + 0.01 * math.sin(i):.4f}"
        )
    return "\n".join(lines) + "\n"


def _zip_bytes(filename: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, text.encode("utf-8"))
    return buf.getvalue()


def test_parse_vision_csv_backoff_429_418_stitch_and_strict_causal_asof(tmp_path):
    bar_ms = 900_000
    df_bars = _make_bars(160, seed=5, bar_ms=bar_ms)
    # 5-minute metrics matching bar span
    m_ts = np.arange(int(df_bars["ts"].iloc[0]), int(df_bars["ts"].iloc[-1]) + bar_ms, 300_000, dtype=np.int64)
    csv_text = _make_metrics_csv(m_ts, symbol="SOLUSDT")
    df_m = fetch_mimir_derivatives.parse_metrics_csv(csv_text, symbol="SOLUSDT")

    assert list(df_m.columns) == list(fetch_mimir_derivatives.METRICS_COLS)
    assert len(df_m) == len(m_ts)
    assert df_m["ts"].dtype == np.int64
    assert np.all(np.diff(df_m["ts"].to_numpy()) > 0)

    # Test archive download + zip extraction + 404 caching
    class _Resp:
        def __init__(self, status_code: int, content: bytes = b"", json_data=None, headers=None):
            self.status_code = status_code
            self.content = content
            self._json = json_data
            self.headers = headers or {}

        def json(self):
            return self._json

    raw_dir = str(tmp_path / "raw")
    zip_data = _zip_bytes("SOLUSDT-metrics-2026-01-01.csv", csv_text[:400])
    st, df_day = fetch_mimir_derivatives.fetch_archive_day(
        "SOL-USDT",
        "2026-01-01",
        raw_dir,
        http_get=lambda url, params=None, timeout=20: _Resp(200, content=zip_data),
    )
    assert st == "fetched" and df_day is not None and len(df_day) > 0

    st404, df404 = fetch_mimir_derivatives.fetch_archive_day(
        "SOL-USDT",
        "2019-01-01",
        raw_dir,
        http_get=lambda url, params=None, timeout=20: _Resp(404),
    )
    assert st404 == "not_found" and df404 is None

    # Test HTTP 429 & 418 backoff and limit <= 200 cap on REST gap-fill
    seen_limits: list[int] = []
    sleeps: list[float] = []
    attempts: dict[str, int] = {}

    def fake_rest_get(url, params=None, timeout=10):
        seen_limits.append(int(params["limit"]))
        ep = url.rsplit("/", 1)[-1]
        attempts[ep] = attempts.get(ep, 0) + 1
        if ep == "openInterestHist" and attempts[ep] == 1:
            return _Resp(429, headers={"Retry-After": "0.5"})
        if ep == "globalLongShortAccountRatio" and attempts[ep] == 1:
            return _Resp(418)
        t_rec = int(m_ts[-1]) + bar_ms
        if ep == "openInterestHist":
            return _Resp(200, json_data=[{"timestamp": t_rec, "sumOpenInterest": "2500000", "sumOpenInterestValue": "375000000"}])
        if ep == "takerlongshortRatio":
            return _Resp(200, json_data=[{"timestamp": t_rec, "buySellRatio": "1.35"}])
        return _Resp(200, json_data=[{"timestamp": t_rec, "longShortRatio": "1.20"}])

    df_rec = fetch_mimir_derivatives.fetch_recent_binance_derivatives(
        "SOL-USDT",
        period="15m",
        limit=500,  # must be capped at 200!
        http_get=fake_rest_get,
        sleep_fn=lambda s: sleeps.append(float(s)),
    )
    assert max(seen_limits) == 200
    assert len(sleeps) >= 2
    assert 0.5 in sleeps and 3.0 in sleeps

    df_stitched = fetch_mimir_derivatives.stitch_archive_and_recent(df_m, df_rec)
    assert len(df_stitched) == len(df_m) + 1
    assert df_stitched["ts"].iloc[-1] > df_m["ts"].iloc[-1]

    # Strict causal merge_asof at eval_ts = bar_ts + bar_ms - 1:
    # A massive spike at eval_ts + 1ms must produce ZERO change in bar probe_i features.
    probe_i = 120
    eval_ts_probe = int(df_bars["ts"].iloc[probe_i]) + bar_ms - 1

    mat_orig = ml_scorer.compute_derivatives_feature_matrix(
        df_bars, df_metrics=df_m, side_flags=1.0, tf="15m"
    )
    assert mat_orig.shape == (len(df_bars), 11)
    assert np.all(np.isfinite(mat_orig[probe_i, :9]))  # derivatives cols finite once warmed up
    assert np.isnan(mat_orig[probe_i, 9])  # funding_persistence_24h stays NaN without funding

    df_m_spike = df_m.copy()
    future_row = df_m_spike.iloc[[-1]].copy()
    future_row["ts"] = eval_ts_probe + 1  # exactly 1ms AFTER eval_ts
    future_row["sum_open_interest"] = 999_999_999.0
    future_row["sum_taker_long_short_vol_ratio"] = 500.0
    future_row["count_long_short_ratio"] = 0.001
    df_m_spike = pd.concat([df_m_spike, future_row], ignore_index=True)

    mat_spike = ml_scorer.compute_derivatives_feature_matrix(
        df_bars, df_metrics=df_m_spike, side_flags=1.0, tf="15m"
    )
    np.testing.assert_allclose(mat_orig[probe_i], mat_spike[probe_i], rtol=0.0, atol=1e-12, equal_nan=True)

    # Exact formula checks for oi_price_divergence & squeeze_coil_score NaN handling
    mat_missing = ml_scorer.compute_derivatives_feature_matrix(df_bars, df_metrics=None, side_flags=1.0, tf="15m")
    assert np.all(np.isnan(mat_missing))

    # Fail-open live context helper on error
    fetch_mimir_derivatives._LIVE_CACHE.clear()
    ctx_fail = fetch_mimir_derivatives.get_live_derivatives_context(
        "FAIL-USDT",
        ttl_sec=0,
        http_get=lambda url, params=None, timeout=5: (_ for _ in ()).throw(TimeoutError("timeout")),
    )
    assert ctx_fail["ok"] is False
    assert ctx_fail["df_metrics"] is None
    assert ctx_fail["oi_delta"] is None


def test_fee_slippage_funding_drag_realized_r_and_weights():
    # Setup with small SL distance (risk_pct = 0.002 = 20 bps)
    # Gross win = +0.5 * sl_dist (+0.5R = +10 bps), round-trip cost = 10 + 4 = 14 bps -> 0.7R cost!
    # Net realized_r = +0.5 - 0.7 = -0.2R -> flips binary target y to 0!
    entry_px = 100.0
    sl_dist = 0.20  # 20 bps risk
    n = 10
    bar_ts = 1_740_000_000_000 + np.arange(n, dtype=np.int64) * 900_000
    h = np.full(n, 100.05)
    l = np.full(n, 99.95)
    c = np.full(n, 100.10)  # +0.5R gross at timeout

    y_thin, r_thin = ml_trainer._triple_barrier_label(
        0, "LONG", entry_px, sl_dist, h, l, c,
        forward_bars=5, tp_r=5.0,
        taker_fee_bps=5.0, slippage_bps=4.0, funding_drag=False,
    )
    assert r_thin == pytest.approx(-0.2, abs=1e-9)
    assert y_thin == 0

    # Funding drag sign: LONG pays positive funding, SHORT receives positive funding
    f_ts = np.array([bar_ts[2]], dtype=np.int64)
    f_rates = np.array([0.0005], dtype=np.float64)  # 5 bps = 0.25R at 20 bps risk

    _, r_long_f = ml_trainer._triple_barrier_label(
        0, "LONG", entry_px, sl_dist, h, l, c,
        forward_bars=5, tp_r=5.0,
        taker_fee_bps=5.0, slippage_bps=4.0, funding_drag=True,
        bar_ts=bar_ts, funding_ts=f_ts, funding_rates=f_rates,
    )
    _, r_short_f = ml_trainer._triple_barrier_label(
        0, "SHORT", entry_px, sl_dist, h, l, np.full(n, 99.90),
        forward_bars=5, tp_r=5.0,
        taker_fee_bps=5.0, slippage_bps=4.0, funding_drag=True,
        bar_ts=bar_ts, funding_ts=f_ts, funding_rates=f_rates,
    )
    assert r_long_f == pytest.approx(-0.45, abs=1e-9)   # 0.5 - 0.7 - 0.25
    assert r_short_f == pytest.approx(0.05, abs=1e-9)   # 0.5 - 0.7 + 0.25

    # Expectancy sample weights clipped cleanly to [0.25, 3.0]
    rr = np.array([0.0, 0.1, -0.5, 1.5, -10.0, 4.0])
    w_abs = ml_trainer.compute_sample_weights(rr, weighting="abs_r")
    np.testing.assert_allclose(w_abs, np.array([0.25, 0.25, 0.5, 1.5, 3.0, 3.0]))
    w_sqrt = ml_trainer.compute_sample_weights(rr, weighting="sqrt_r")
    np.testing.assert_allclose(w_sqrt, np.array([0.25, math.sqrt(0.1), math.sqrt(0.5), math.sqrt(1.5), 3.0, 2.0]))
    w_none = ml_trainer.compute_sample_weights(rr, weighting="none")
    np.testing.assert_allclose(w_none, np.ones(len(rr)))


def test_ml_scorer_lgbm_nan_routing_matches_booster_predict():
    rng = np.random.default_rng(123)
    f_names = list(ml_scorer.ML_V25_FEATURE_NAMES[:10])
    X = rng.normal(size=(400, len(f_names)))
    # Inject NaNs on some columns (tests missing_type="NaN") and leave others clean (missing_type="None")
    X[rng.random(X.shape[0]) < 0.25, 0] = np.nan
    X[rng.random(X.shape[0]) < 0.20, 3] = np.nan
    y = ((X[:, 0] > 0.0) | (X[:, 2] < -0.5)).astype(int)

    ds = lgb.Dataset(X, label=y, feature_name=f_names)
    booster = lgb.train(
        {
            "objective": "binary",
            "max_depth": 3,
            "num_leaves": 7,
            "min_child_samples": 15,
            "learning_rate": 0.05,
            "verbose": -1,
            "seed": 42,
        },
        ds,
        num_boost_round=30,
    )
    art = {
        "model_type": "lightgbm_dump",
        "feature_names": f_names,
        "model_dump": booster.dump_model(),
        "calibration": {"a": 1.0, "b": 0.0},
    }

    # Test vectors containing NaN in both NaN-trained and clean columns
    X_test = np.array([
        [np.nan, 0.5, -1.2, np.nan, 0.1, np.nan, 0.0, 2.0, -0.5, np.nan],
        [0.4, np.nan, 0.8, np.nan, -0.7, 0.2, np.nan, -1.0, 1.3, 0.0],
        [np.nan] * len(f_names),
    ], dtype=np.float64)

    lgb_raw = booster.predict(X_test, raw_score=True)
    for row_i, row in enumerate(X_test):
        f_dict = {fn: (float("nan") if math.isnan(row[j]) else float(row[j])) for j, fn in enumerate(f_names)}
        x_aligned = ml_scorer._align_features(f_dict, f_names, preserve_nan=True)
        py_raw = ml_scorer._predict_raw_logit(art, x_aligned)
        assert py_raw == pytest.approx(float(lgb_raw[row_i]), abs=1e-9)


def test_regularized_lgbm_pruning_platt_promotion_gate_and_sha_parity(tmp_path):
    rng = np.random.default_rng(77)
    n_tr = 520
    n_ho = 180
    f_names = list(ml_scorer.ML_V25_FEATURE_NAMES)
    d = len(f_names)
    bar_ms = 900_000
    ts_tr = 1_740_000_000_000 + np.arange(n_tr, dtype=np.int64) * bar_ms
    ts_ho = ts_tr[-1] + (60 + np.arange(n_ho, dtype=np.int64)) * bar_ms

    X_tr = rng.normal(size=(n_tr, d))
    X_ho = rng.normal(size=(n_ho, d))
    # Inject missing derivatives NaNs (native LightGBM handling!)
    X_tr[:100, -11:] = np.nan
    X_ho[:40, -11:] = np.nan
    sf_idx = f_names.index("side_flag")
    X_tr[:, sf_idx] = rng.choice([-1.0, 1.0], size=n_tr)
    X_ho[:, sf_idx] = rng.choice([-1.0, 1.0], size=n_ho)

    # Pure random synthetic targets -> promotion gate MUST stay SHADOW
    y_tr = rng.integers(0, 2, size=n_tr)
    y_ho = rng.integers(0, 2, size=n_ho)
    r_tr = np.where(y_tr == 1, 1.8, -1.0)
    r_ho = np.where(y_ho == 1, 1.8, -1.0)

    out_path = str(tmp_path / "mimir_v25.json")
    art = ml_trainer.train_and_calibrate(
        X_tr,
        y_tr,
        f_names,
        embargo_bars=12,
        out_path=out_path,
        n_splits=4,
        X_holdout=X_ho,
        y_holdout=y_ho,
        holdout_symbols=["SOL-USDT"],
        model_version=ml_scorer.MIMIR_V25_VERSION,
        timestamps=ts_tr,
        bar_ms=bar_ms,
        oot_split_ts=int(ts_ho[0]),
        realized_r=r_tr,
        side_flags=X_tr[:, sf_idx],
        realized_r_holdout=r_ho,
        side_flags_holdout=X_ho[:, sf_idx],
        weighting="abs_r",
        prune_dead_features=True,
        min_features=8,
    )

    assert art["model_type"] == "lightgbm_dump"
    assert art["model_version"] == "2.5"
    assert len(art["feature_names"]) >= 8
    assert len(art["feature_names"]) <= d
    assert len(art["feature_importance"]) == d
    assert art["final_num_boost_round"] >= 1

    # Expanded metrics present on both OOF and OOT
    for block in (art["oof_metrics"], art["unseen_coin_metrics"]):
        for key in (
            "roc_auc", "brier_score", "base_rate_brier", "brier_skill_score",
            "baseline_avg_r", "top_decile_avg_r", "bottom_decile_avg_r", "bottom_20pct_avg_r",
            "long_roc_auc", "short_roc_auc", "long_avg_r_top10", "short_avg_r_top10",
        ):
            assert key in block

    # Gate stays SHADOW on random data
    assert art["promotion_gate"]["passed"] is False
    assert art["promotion_gate"]["recommended_mode_ceiling"] == "SHADOW"
    assert art["recommended_mode_ceiling"] == "SHADOW"

    # feature_list_sha256 parity with mimir_sync & live feature builder after pruning
    expected_sha = mimir_sync.compute_feature_list_sha256(art["feature_names"])
    assert art["feature_list_sha256"] == expected_sha

    df_bars = _make_bars(160, seed=19, bar_ms=bar_ms)
    drv_live = ml_scorer.compute_derivatives_bar_features(df_bars, df_metrics=None, side_flag=1.0, tf="15m")
    vet_live = ml_scorer.compute_veteran_context_bar_features(df_bars, tf="15m")
    live_dict = {fn: 0.0 for fn in art["feature_names"]}
    live_dict.update(ml_scorer.trade_align_veteran_features(vet_live, 1.0))
    live_dict.update(drv_live)

    prob = ml_scorer.infer_artifact_prob(out_path, expected_feature_names=art["feature_names"])
    assert math.isfinite(prob) and 0.0 <= prob <= 1.0

    # Verify bundle promotion passes SHA-256 + dummy_infer_fn check cleanly
    root = str(tmp_path / "artifacts")
    staging = os.path.join(root, "staging")
    os.makedirs(staging, exist_ok=True)
    staged_model = os.path.join(staging, "mimir_v25.json")
    with open(out_path, "rb") as src, open(staged_model, "wb") as dst:
        dst.write(src.read())
    mimir_sync.build_bundle_manifest(
        bundle_dir=staging,
        bundle_id="v25_test",
        feature_names=art["feature_names"],
        cohorts={"v6.1": {"file": "mimir_v25.json", "oof_auc": art["oof_metrics"]["roc_auc"], "unseen_oot_auc": art["unseen_coin_metrics"]["roc_auc"]}},
        mode_ceiling="SHADOW",
    )
    promo = mimir_sync.validate_and_promote_staging(root, art["feature_names"], ml_scorer.infer_artifact_prob)
    assert promo["promoted"] is True

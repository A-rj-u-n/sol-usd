"""
Mimir Phase 2B — Mandatory Anti-Leakage, Parity & Chaos Integrity Gates.

Permanent offline pytest suite gating every future Mimir upgrade:
  1. test_future_perturbation_zero_lookahead (15m + 4h + funding + derivatives)
  2. test_offline_vs_live_feature_parity (incremental 0..t vs batch ml_trainer)
  3. test_purged_cv_zero_label_horizon_leakage ([ts_open_ms, ts_close_ms] intervals)
  4. test_null_label_overfit_alarm (random-walk klines + shuffled y)
  5. test_replay_pessimistic_fill_and_empirical_funding (next-bar open, SL tie, 4h/8h funding)
  6. test_runtime_chaos_rollback_and_fail_open (corrupt staging, NaN infer, stale brief,
     derivatives timeout, dual-gate ACTIVE lock in mimir_sync.build_bundle_manifest)
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
import pytest

import analog_search
import causal_replay
import fetch_mimir_derivatives
import mimir_sync
import ml_scorer
import ml_trainer


BAR_MS = 900_000
BAR_4H_MS = 14_400_000


def _make_bars(n: int = 360, seed: int = 31, base_px: float = 120.0, bar_ms: int = BAR_MS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = 1_770_000_000_000 + np.arange(n, dtype=np.int64) * bar_ms
    rets = rng.normal(0.0, 0.006, size=n)
    closes = base_px * np.cumprod(1.0 + rets)
    opens = closes * (1.0 - rng.normal(0.0, 0.001, size=n))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.001, 0.006, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.001, 0.006, size=n))
    vols = rng.uniform(800.0, 2200.0, size=n)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


def _make_funding(ts_start: int, n_bars_15m: int, interval_ms: int = 14_400_000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts_end = ts_start + n_bars_15m * BAR_MS
    f_ts = np.arange(ts_start, ts_end + interval_ms, interval_ms, dtype=np.int64)
    rates = rng.normal(0.0001, 0.00025, size=len(f_ts))
    return pd.DataFrame({"ts": f_ts, "funding_rate": rates})


def _make_metrics(ts_start: int, n_bars_15m: int, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts_end = ts_start + (n_bars_15m + 4) * BAR_MS
    m_ts = np.arange(ts_start, ts_end, 300_000, dtype=np.int64)
    n = len(m_ts)
    oi = 1_000_000.0 * np.cumprod(1.0 + rng.normal(0.0, 0.002, size=n))
    return pd.DataFrame({
        "ts": m_ts,
        "symbol": "SOLUSDT",
        "sum_open_interest": oi,
        "sum_open_interest_value": oi * 120.0,
        "count_toptrader_long_short_ratio": np.clip(1.1 + rng.normal(0.0, 0.1, size=n), 0.3, 4.0),
        "sum_toptrader_long_short_ratio": np.clip(1.2 + rng.normal(0.0, 0.12, size=n), 0.3, 4.0),
        "count_long_short_ratio": np.clip(1.0 + rng.normal(0.0, 0.15, size=n), 0.3, 4.0),
        "sum_taker_long_short_vol_ratio": np.clip(1.0 + rng.normal(0.0, 0.18, size=n), 0.3, 4.0),
    })


def _build_v25_row(
    df_15m: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_btc: pd.DataFrame,
    df_btc_4h: pd.DataFrame,
    df_fund: pd.DataFrame,
    df_metrics: pd.DataFrame,
    idx: int,
    side_flag: float = 1.0,
) -> np.ndarray:
    ts = df_15m["ts"].to_numpy(dtype=np.int64)
    fz = ml_trainer.align_funding_zscore_causal(ts, df_fund, window=90)
    X_base, atr = analog_search.compute_feature_matrix(df_15m, df_4h=df_4h, tf="15m", funding_z=fz)
    vet = ml_scorer.compute_veteran_context_matrix(
        df_15m, df_btc=df_btc, df_btc_4h=df_btc_4h, tf="15m", atr=atr, sl_atr_mult=1.0, entry_mode="taker"
    )
    drv = ml_scorer.compute_derivatives_feature_matrix(
        df_15m,
        df_metrics=df_metrics,
        side_flags=side_flag,
        atr=atr,
        atr_rank=X_base[:, 1],
        funding_z=fz,
        df_funding=df_fund,
        tf="15m",
    )
    reg_code = 1.0 if float(X_base[idx, 0]) >= 20.0 else -1.0
    return np.concatenate([
        X_base[idx],
        np.array([side_flag, reg_code, ml_scorer.strategy_to_id("donchian_trend")], dtype=np.float64),
        ml_scorer.trade_align_veteran_row(vet[idx], side_flag),
        drv[idx],
    ])


def _dummy_lgbm_model(feature_names: list[str], seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    n = len(feature_names)
    return {
        "model_name": "Mimir",
        "model_version": "2.5",
        "model_type": "numpy_logreg",
        "feature_names": list(feature_names),
        "mean": [0.0] * n,
        "std": [1.0] * n,
        "weights": rng.normal(0.0, 0.2, size=n).tolist(),
        "bias": 0.1,
        "calibration": {"a": 1.0, "b": 0.0},
    }


def test_future_perturbation_zero_lookahead():
    n15 = 320
    df_alt = _make_bars(n15, seed=11, base_px=120.0, bar_ms=BAR_MS)
    t0 = int(df_alt["ts"].iloc[0])
    df_btc = _make_bars(n15, seed=21, base_px=80_000.0, bar_ms=BAR_MS)
    df_4h = _make_bars(n15 // 16 + 4, seed=31, base_px=120.0, bar_ms=BAR_4H_MS)
    df_4h["ts"] = t0 + np.arange(len(df_4h), dtype=np.int64) * BAR_4H_MS
    df_btc_4h = _make_bars(len(df_4h), seed=41, base_px=80_000.0, bar_ms=BAR_4H_MS)
    df_btc_4h["ts"] = t0 + np.arange(len(df_btc_4h), dtype=np.int64) * BAR_4H_MS
    df_fund = _make_funding(t0, n15, interval_ms=BAR_4H_MS, seed=51)
    df_metrics = _make_metrics(t0, n15, seed=61)

    art = _dummy_lgbm_model(list(ml_scorer.ML_V25_FEATURE_NAMES))
    probe_indices = [120, 140, 160, 180, 200, 220, 240, 255, 270, 285]

    for idx in probe_indices:
        bar_open_ts = int(df_alt["ts"].iloc[idx])
        eval_ts = bar_open_ts + BAR_MS - 1
        bar_close_ts = bar_open_ts + BAR_MS

        feat_orig = _build_v25_row(df_alt, df_4h, df_btc, df_btc_4h, df_fund, df_metrics, idx, side_flag=1.0)
        fdict_orig = {fn: float(feat_orig[j]) for j, fn in enumerate(ml_scorer.ML_V25_FEATURE_NAMES)}
        score_orig = causal_replay._score_model_artifact(art, fdict_orig)

        # Violently corrupt EVERY row strictly after eval_ts / bar_close_ts
        alt_c = df_alt.copy()
        alt_c.loc[alt_c.index > idx, ["open", "high", "low", "close"]] *= 10.0
        alt_c.loc[alt_c.index > idx, "volume"] *= 100.0

        btc_c = df_btc.copy()
        btc_c.loc[btc_c["ts"] + BAR_MS > bar_close_ts, ["open", "high", "low", "close"]] *= 10.0

        # Strict 4h-bar causality: corrupt any 4h candle whose close ts > bar_close_ts
        h4_c = df_4h.copy()
        h4_c.loc[h4_c["ts"] + BAR_4H_MS > bar_close_ts, ["open", "high", "low", "close"]] *= 10.0
        h4_c.loc[h4_c["ts"] + BAR_4H_MS > bar_close_ts, "volume"] *= 100.0

        bh4_c = df_btc_4h.copy()
        bh4_c.loc[bh4_c["ts"] + BAR_4H_MS > bar_close_ts, ["open", "high", "low", "close"]] *= 10.0

        fund_c = df_fund.copy()
        fund_c.loc[fund_c["ts"] > bar_open_ts, "funding_rate"] = 0.09
        spike_f = pd.DataFrame({"ts": [eval_ts + 1], "funding_rate": [0.99]})
        fund_c = pd.concat([fund_c, spike_f], ignore_index=True)

        met_c = df_metrics.copy()
        met_c.loc[met_c["ts"] > eval_ts, ["sum_open_interest", "sum_taker_long_short_vol_ratio"]] *= 500.0
        spike_m = met_c.iloc[[-1]].copy()
        spike_m["ts"] = eval_ts + 1
        spike_m["sum_open_interest"] = 999_999_999.0
        spike_m["count_long_short_ratio"] = 0.01
        met_c = pd.concat([met_c, spike_m], ignore_index=True)

        feat_corr = _build_v25_row(alt_c, h4_c, btc_c, bh4_c, fund_c, met_c, idx, side_flag=1.0)
        fdict_corr = {fn: float(feat_corr[j]) for j, fn in enumerate(ml_scorer.ML_V25_FEATURE_NAMES)}
        score_corr = causal_replay._score_model_artifact(art, fdict_corr)

        np.testing.assert_array_equal(feat_orig, feat_corr) if not np.any(np.isnan(feat_orig)) else np.testing.assert_allclose(
            feat_orig, feat_corr, rtol=0.0, atol=0.0, equal_nan=True
        )
        assert score_orig == score_corr


def test_offline_vs_live_feature_parity():
    n15 = 480
    df_alt = _make_bars(n15, seed=101, base_px=150.0, bar_ms=BAR_MS)
    t0 = int(df_alt["ts"].iloc[0])
    df_btc = _make_bars(n15, seed=102, base_px=90_000.0, bar_ms=BAR_MS)
    df_4h = _make_bars(n15 // 16 + 4, seed=103, base_px=150.0, bar_ms=BAR_4H_MS)
    df_4h["ts"] = t0 + np.arange(len(df_4h), dtype=np.int64) * BAR_4H_MS
    df_btc_4h = _make_bars(len(df_4h), seed=104, base_px=90_000.0, bar_ms=BAR_4H_MS)
    df_btc_4h["ts"] = t0 + np.arange(len(df_btc_4h), dtype=np.int64) * BAR_4H_MS
    df_fund = _make_funding(t0, n15, interval_ms=BAR_4H_MS, seed=105)
    df_metrics = _make_metrics(t0, n15, seed=106)

    probe_t = 400
    side_flag = -1.0
    batch_vec = _build_v25_row(df_alt, df_4h, df_btc, df_btc_4h, df_fund, df_metrics, probe_t, side_flag=side_flag)

    # Incremental live VM path fed bars strictly 0..probe_t
    df_live = df_alt.iloc[: probe_t + 1].copy()
    bar_open_ts = int(df_live["ts"].iloc[-1])
    eval_ts = bar_open_ts + BAR_MS - 1
    df_4h_live = df_4h[df_4h["ts"] + BAR_4H_MS <= bar_open_ts + BAR_MS].copy()
    df_btc_live = df_btc.iloc[: probe_t + 1].copy()
    df_btc_4h_live = df_btc_4h[df_btc_4h["ts"] + BAR_4H_MS <= bar_open_ts + BAR_MS].copy()
    df_fund_live = df_fund[df_fund["ts"] <= eval_ts].copy()
    df_metrics_live = df_metrics[df_metrics["ts"] <= eval_ts].copy()

    fz_live = ml_trainer.align_funding_zscore_causal(df_live["ts"].to_numpy(dtype=np.int64), df_fund_live, window=90)
    X_base_live, atr_live = analog_search.compute_feature_matrix(df_live, df_4h=df_4h_live, tf="15m", funding_z=fz_live)
    live_dict = {fn: float(X_base_live[-1, j]) for j, fn in enumerate(analog_search.FEATURE_NAMES)}
    live_dict["side_flag"] = side_flag
    live_dict["regime_4h_code"] = 1.0 if float(X_base_live[-1, 0]) >= 20.0 else -1.0
    live_dict["strategy_id"] = ml_scorer.strategy_to_id("donchian_trend")

    vet_live = ml_scorer.compute_veteran_context_bar_features(
        df_live, df_btc=df_btc_live, df_btc_4h=df_btc_4h_live, tf="15m", atr=atr_live, sl_atr_mult=1.0, entry_mode="taker"
    )
    live_dict.update(ml_scorer.trade_align_veteran_features(vet_live, side_flag))

    drv_live = ml_scorer.compute_derivatives_bar_features(
        df_live,
        df_metrics=df_metrics_live,
        side_flag=side_flag,
        atr=atr_live,
        atr_rank=X_base_live[:, 1],
        funding_z=fz_live,
        df_funding=df_fund_live,
        tf="15m",
    )
    live_dict.update(drv_live)

    f_names = list(ml_scorer.ML_V25_FEATURE_NAMES)
    live_vec = np.array([live_dict[fn] for fn in f_names], dtype=np.float64)
    np.testing.assert_allclose(batch_vec, live_vec, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert mimir_sync.compute_feature_list_sha256(f_names) == mimir_sync.compute_feature_list_sha256(list(live_dict.keys()))


def test_purged_cv_zero_label_horizon_leakage():
    rng = np.random.default_rng(7)
    n = 360
    embargo_bars = 48
    embargo_ms = embargo_bars * BAR_MS
    base_ts = 1_770_000_000_000
    ts_open = base_ts + np.sort(rng.integers(0, 600, size=n)) * BAR_MS
    # Variable hold horizons up to 72 bars (longer than embargo_bars!)
    hold_bars = rng.integers(4, 72, size=n)
    ts_close = ts_open + hold_bars * BAR_MS

    splits = ml_trainer.purged_walk_forward_splits(
        n_samples=n,
        n_splits=5,
        embargo_bars=embargo_bars,
        timestamps=ts_open,
        bar_ms=BAR_MS,
        ts_close=ts_close,
    )
    assert len(splits) >= 2
    for tr_idx, te_idx in splits:
        min_te_open = int(ts_open[te_idx].min())
        for i in tr_idx:
            # Strict interval non-overlap + full embargo separation
            assert int(ts_open[i]) < min_te_open - embargo_ms
            assert int(ts_close[i]) < min_te_open - embargo_ms
            for j in te_idx:
                assert int(ts_close[i]) < int(ts_open[j])

    # Also verify split_oot_holdout honors ts_close_train
    split_ts, tr_mask, ho_mask = ml_trainer.split_oot_holdout(
        ts_open, ts_open, oot_split_ratio=0.70, embargo_bars=embargo_bars, bar_ms=BAR_MS, ts_close_train=ts_close
    )
    assert tr_mask.any() and ho_mask.any()
    assert int(ts_close[tr_mask].max()) <= int(ts_open[ho_mask].min()) - embargo_ms
    assert int(ts_open[ho_mask].min()) >= split_ts


def test_null_label_overfit_alarm(tmp_path):
    rng = np.random.default_rng(2026)
    n_tr, n_ho = 420, 140
    f_names = list(ml_scorer.ML_V25_FEATURE_NAMES)
    ts_tr = 1_770_000_000_000 + np.arange(n_tr, dtype=np.int64) * BAR_MS
    ts_ho = ts_tr[-1] + (60 + np.arange(n_ho, dtype=np.int64)) * BAR_MS

    X_tr = rng.normal(size=(n_tr, len(f_names)))
    X_ho = rng.normal(size=(n_ho, len(f_names)))
    y_tr = rng.integers(0, 2, size=n_tr)
    y_ho = rng.integers(0, 2, size=n_ho)

    # 1) Real random data
    art1 = ml_trainer.train_and_calibrate(
        X_tr, y_tr, f_names, embargo_bars=12, out_path=str(tmp_path / "null1.json"),
        n_splits=4, X_holdout=X_ho, y_holdout=y_ho, holdout_symbols=["SOL-USDT"],
        model_version="2.5", timestamps=ts_tr, bar_ms=BAR_MS, oot_split_ts=int(ts_ho[0]),
        prune_dead_features=True,
    )
    assert art1["promotion_gate"]["recommended_mode_ceiling"] == "SHADOW"
    assert 0.35 <= art1["oof_metrics"]["roc_auc"] <= 0.62

    # 2) Shuffled y alarm check
    y_shuf = rng.permutation(y_tr)
    art2 = ml_trainer.train_and_calibrate(
        X_tr, y_shuf, f_names, embargo_bars=12, out_path=str(tmp_path / "null2.json"),
        n_splits=4, X_holdout=X_ho, y_holdout=y_ho, holdout_symbols=["SOL-USDT"],
        model_version="2.5", timestamps=ts_tr, bar_ms=BAR_MS, oot_split_ts=int(ts_ho[0]),
        prune_dead_features=True,
    )
    assert art2["promotion_gate"]["recommended_mode_ceiling"] == "SHADOW"
    assert 0.35 <= art2["oof_metrics"]["roc_auc"] <= 0.62


def test_replay_pessimistic_fill_and_empirical_funding():
    n = 20
    ts = 1_770_000_000_000 + np.arange(n, dtype=np.int64) * BAR_MS
    o = np.full(n, 100.0)
    h = np.full(n, 100.4)
    l = np.full(n, 99.6)
    c = np.full(n, 100.0)

    # Bar 2 signal closes at 100.0, bar 3 OPEN gaps to 101.0 -> MUST fill at bar 3 open (101.0), NOT bar 2 close!
    c[2] = 100.0
    o[3] = 101.0
    h[3] = 101.2
    l[3] = 100.8
    # Bar 4 has simultaneous SL and TP hit -> MUST resolve to SL_INTRABAR_TIE
    h[4] = 106.0
    l[4] = 98.0

    # 4h TAO-USDT style funding tick at ts[3] + 1000ms (strictly inside (ts_open_ms, ts_close_ms])
    f_ts = np.array([int(ts[3]) - 1, int(ts[3]) + 1000, int(ts[4]) + BAR_MS + 1], dtype=np.int64)
    f_rates = np.array([0.05, 0.001, 0.05], dtype=np.float64)  # only middle 0.001 (10 bps) must apply!

    tr_long = causal_replay.simulate_trade(
        sig_bar_idx=2, side="LONG", sl_dist=1.0, tp_r=2.0,
        ts_arr=ts, o_arr=o, h_arr=h, l_arr=l, c_arr=c,
        bar_ms=BAR_MS, forward_bars=10, funding_ts=f_ts, funding_rates=f_rates,
        taker_fee_bps=5.0, base_slip_bps=2.0,
    )
    assert tr_long is not None
    assert tr_long["entry_raw"] == pytest.approx(101.0)
    assert tr_long["ts_open_ms"] == int(ts[3])
    assert tr_long["exit_reason"] == "SL_INTRABAR_TIE"
    # Only the 10 bps settlement inside (ts[3], ts[4]+BAR_MS] applies: 0.001 / (1/101) = 0.101R cost for LONG
    assert tr_long["funding_r"] == pytest.approx(0.101, abs=1e-4)

    tr_short = causal_replay.simulate_trade(
        sig_bar_idx=2, side="SHORT", sl_dist=1.0, tp_r=2.0,
        ts_arr=ts, o_arr=o, h_arr=h, l_arr=l, c_arr=c,
        bar_ms=BAR_MS, forward_bars=10, funding_ts=f_ts, funding_rates=f_rates,
        taker_fee_bps=5.0, base_slip_bps=2.0,
    )
    assert tr_short is not None
    assert tr_short["exit_reason"] == "SL_INTRABAR_TIE"
    # SHORT receives positive funding -> negative funding cost R
    assert tr_short["funding_r"] == pytest.approx(-0.101, abs=1e-4)

    # Volatility-scaled slippage caps at 50 bps per side on extreme crash candle
    assert causal_replay.compute_vol_scaled_slippage_bps(100.0, 200.0, 50.0) == pytest.approx(50.0)


def test_runtime_chaos_rollback_and_fail_open(tmp_path):
    root = str(tmp_path / "artifacts")
    feats = list(ml_scorer.ML_V21_FEATURE_NAMES)

    # Seed valid active bundle v1
    staging = os.path.join(root, "staging")
    os.makedirs(staging, exist_ok=True)
    m_v1 = os.path.join(staging, "m.json")
    with open(m_v1, "w", encoding="utf-8") as f:
        json.dump(_dummy_lgbm_model(feats), f)
    mimir_sync.build_bundle_manifest(
        staging, "b_v1", feats, {"v6.1": {"file": "m.json", "oof_auc": 0.56, "unseen_oot_auc": 0.56}}, mode_ceiling="SHADOW"
    )
    assert mimir_sync.validate_and_promote_staging(root, feats, ml_scorer.infer_artifact_prob)["promoted"]

    # Dual-gate lock: refusing mode_ceiling="ACTIVE" without BOTH Phase 2A and Phase 2B passing
    with pytest.raises(ValueError, match="Refusing mode_ceiling='ACTIVE'"):
        mimir_sync.build_bundle_manifest(
            os.path.join(root, "active"), "b_bad_act", feats,
            {"v6.1": {"file": "m.json", "oof_auc": 0.56, "unseen_oot_auc": 0.56}},
            mode_ceiling="ACTIVE",
            phase2a_gate_passed=True,
            phase2b_replay_gate_passed=False,
        )

    # (a) Corrupted JSON in staging leaves active untouched
    os.makedirs(staging, exist_ok=True)
    with open(os.path.join(staging, "manifest.json"), "w", encoding="utf-8") as f:
        f.write("{corrupt")
    res_corrupt = mimir_sync.validate_and_promote_staging(root, feats, ml_scorer.infer_artifact_prob)
    assert res_corrupt["promoted"] is False
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v1"

    # (b) Promote v2, corrupt active to emit NaN -> auto-rollback restores v1
    os.makedirs(staging, exist_ok=True)
    m_v2 = os.path.join(staging, "m.json")
    with open(m_v2, "w", encoding="utf-8") as f:
        json.dump(_dummy_lgbm_model(feats, seed=2), f)
    mimir_sync.build_bundle_manifest(
        staging, "b_v2", feats, {"v6.1": {"file": "m.json", "oof_auc": 0.57, "unseen_oot_auc": 0.57}}, mode_ceiling="SHADOW"
    )
    assert mimir_sync.validate_and_promote_staging(root, feats, ml_scorer.infer_artifact_prob)["promoted"]
    active_model = os.path.join(root, "active", "m.json")
    with open(active_model, "r", encoding="utf-8") as f:
        bad_obj = json.load(f)
    bad_obj["calibration"] = {"a": "NaN", "b": 0.0}
    with open(active_model, "w", encoding="utf-8") as f:
        json.dump(bad_obj, f)

    out_nan = ml_scorer.score_setup(
        {k: 0.0 for k in feats},
        cfg={"ml_brain": {"enabled": True, "mode": "ACTIVE", "model_path": active_model, "artifacts_root": root}},
        model_cache={},
    )
    assert out_nan["ml_tier"] == "UNAVAILABLE"
    assert out_nan["mode"] == "SHADOW"
    assert out_nan["risk_mult"] == 1.0
    assert mimir_sync.load_active_manifest(root)["bundle_id"] == "b_v1"

    # (c) Expired regime_brief.json -> fail-open 1.0 multiplier
    brief_path = str(tmp_path / "brief.json")
    with open(brief_path, "w", encoding="utf-8") as f:
        json.dump({"generated_ts_ms": 1_000, "ttl_sec": 60, "strategy_multipliers": {"v6.1": 0.2}}, f)
    brief = mimir_sync.load_regime_brief(brief_path, now_ms=100_000)
    assert brief["is_stale"] is True
    assert mimir_sync.get_strategy_multiplier(brief, "v6.1") == 1.0

    # (d) Timeout / 500 in get_live_derivatives_context -> fail-open None/NaN
    fetch_mimir_derivatives._LIVE_CACHE.clear()
    class _ErrResp:
        status_code = 500
    drv_err = fetch_mimir_derivatives.get_live_derivatives_context(
        "CHAOS-USDT", ttl_sec=0, http_get=lambda url, params=None, timeout=5: _ErrResp()
    )
    assert drv_err["ok"] is False and drv_err["oi_delta"] is None and drv_err["df_metrics"] is None
    drv_feats = ml_scorer.compute_derivatives_bar_features(_make_bars(40), df_metrics=drv_err["df_metrics"], side_flag=1.0)
    assert all(math.isnan(v) for v in drv_feats.values())

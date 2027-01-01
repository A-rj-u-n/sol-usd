import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import fetch_mimir_klines
import ml_scorer
import ml_trainer
import ops_tools


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _make_bars(n: int = 420, seed: int = 11, base_px: float = 100.0, bar_ms: int = 900_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = 1_740_000_000_000 + np.arange(n, dtype=np.int64) * bar_ms
    rets = rng.normal(0.0002, 0.005, size=n)
    closes = base_px * np.cumprod(1.0 + rets)
    opens = closes * (1.0 - rng.normal(0.0, 0.0015, size=n))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.001, 0.006, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.001, 0.006, size=n))
    vols = rng.uniform(800.0, 2200.0, size=n)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


def _scale_df(df: pd.DataFrame, factor: float) -> pd.DataFrame:
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col] * factor
    return out


# ---------------------------------------------------------------------------
# (a) 16 new veteran context features: scale-invariant, NaN-safe, zero-lookahead
# ---------------------------------------------------------------------------

def test_v2_features_scale_invariant_causal_and_nan_safe():
    assert len(ml_scorer.ML_FEATURE_NAMES) == 13
    assert len(ml_scorer.ML_V2_EXTRA_FEATURE_NAMES) == 16
    assert len(ml_scorer.ML_V2_FEATURE_NAMES) == 29

    df_alt = _make_bars(400, seed=7, base_px=120.0, bar_ms=900_000)
    df_btc = _make_bars(400, seed=19, base_px=95000.0, bar_ms=900_000)
    df_btc_4h = _make_bars(40, seed=29, base_px=95000.0, bar_ms=14_400_000)

    mat_1x = ml_scorer.compute_veteran_context_matrix(df_alt, df_btc=df_btc, df_btc_4h=df_btc_4h, tf="15m", sl_atr_mult=1.5, entry_mode="maker")
    assert mat_1x.shape == (len(df_alt), 16)

    # Multiplying ALL prices by 1000x leaves every single feature identical
    mat_1000x = ml_scorer.compute_veteran_context_matrix(
        _scale_df(df_alt, 1000.0),
        df_btc=_scale_df(df_btc, 1000.0),
        df_btc_4h=_scale_df(df_btc_4h, 1000.0),
        tf="15m",
        sl_atr_mult=1.5,
        entry_mode="maker",
    )
    np.testing.assert_allclose(mat_1x, mat_1000x, rtol=1e-6, atol=1e-6, equal_nan=True)

    # Strict zero-lookahead: mutating future bars (> probe_i) does NOT alter row probe_i
    probe_i = 220
    probe_close_ts = int(df_alt["ts"].iloc[probe_i]) + 900_000
    df_alt_mut = df_alt.copy()
    df_alt_mut.loc[probe_i + 1 :, ["open", "high", "low", "close"]] *= 3.5
    df_btc_mut = df_btc.copy()
    df_btc_mut.loc[df_btc_mut["ts"] + 900_000 > probe_close_ts, ["open", "high", "low", "close"]] *= 0.2
    df_btc_4h_mut = df_btc_4h.copy()
    df_btc_4h_mut.loc[df_btc_4h_mut["ts"] + 14_400_000 > probe_close_ts, ["open", "high", "low", "close"]] *= 5.0

    mat_mut = ml_scorer.compute_veteran_context_matrix(df_alt_mut, df_btc=df_btc_mut, df_btc_4h=df_btc_4h_mut, tf="15m", sl_atr_mult=1.5, entry_mode="maker")
    np.testing.assert_allclose(mat_1x[probe_i], mat_mut[probe_i], rtol=0.0, atol=1e-12, equal_nan=True)

    # Missing BTC context degrades safely to NaN on BTC columns while non-BTC columns remain finite
    mat_nobtc = ml_scorer.compute_veteran_context_matrix(df_alt, df_btc=None, df_btc_4h=None, tf="15m", sl_atr_mult=1.0, entry_mode="taker")
    assert np.all(np.isnan(mat_nobtc[-1, :4]))  # btc_ret_1h, btc_ret_4h, btc_trend_4h, rel_strength_4h
    assert np.all(np.isfinite(mat_nobtc[-1, 4:]))

    # BTC relative strength vs itself is identically 0.0
    mat_self_btc = ml_scorer.compute_veteran_context_matrix(df_btc, df_btc=None, df_btc_4h=None, tf="15m", is_btc=True)
    assert mat_self_btc[-1, 3] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# (b) --holdout-symbols unseen-coin exclusion & unseen_coin_metrics
# ---------------------------------------------------------------------------

def test_unseen_holdout_symbols_exclusion_and_cli(tmp_path):
    klines_dir = tmp_path / "klines"
    klines_dir.mkdir()
    df_map = {
        "BTC-USDT": _make_bars(800, seed=1, base_px=90000.0),
        "ETH-USDT": _make_bars(800, seed=2, base_px=3000.0),
        "LINK-USDT": _make_bars(800, seed=3, base_px=20.0),
        "SOL-USDT": _make_bars(800, seed=4, base_px=180.0),
        "HYPE-USDT": _make_bars(800, seed=5, base_px=25.0),
    }
    for sym, df in df_map.items():
        df.to_csv(klines_dir / f"{sym}_15m_180d.csv", index=False)
        _make_bars(100, seed=len(sym), base_px=float(df["close"].iloc[0]), bar_ms=14_400_000).to_csv(
            klines_dir / f"{sym}_4h_180d.csv", index=False
        )

    train_only = {k: v for k, v in df_map.items() if k not in ("SOL-USDT", "HYPE-USDT")}
    X_ex, y_ex, _, f_ex = ml_trainer.build_triple_barrier_dataset(
        df_map=df_map,
        tf="15m",
        forward_bars=24,
        exclude_symbols=["SOL-USDT", "HYPE-USDT"],
        feature_version="v2",
    )
    X_tr, y_tr, _, f_tr = ml_trainer.build_triple_barrier_dataset(
        df_map=train_only,
        tf="15m",
        forward_bars=24,
        feature_version="v2",
    )
    assert f_ex == list(ml_scorer.ML_V2_FEATURE_NAMES) and len(f_ex) == 29
    assert f_tr == f_ex
    assert X_ex.shape == X_tr.shape
    np.testing.assert_array_equal(y_ex, y_tr)

    X_ho, y_ho, _, _ = ml_trainer.build_triple_barrier_dataset(
        df_map=df_map,
        symbols=["SOL-USDT", "HYPE-USDT"],
        tf="15m",
        forward_bars=24,
        feature_version="v2",
    )
    assert len(y_ho) > 0

    out_no_ho = str(tmp_path / "mimir_no_ho.json")
    art_no_ho = ml_trainer.train_and_calibrate(X_tr, y_tr, f_tr, embargo_bars=12, out_path=out_no_ho, n_splits=4)
    assert art_no_ho["model_name"] == "Mimir" and art_no_ho["model_version"] == "2.1"
    assert art_no_ho["unseen_coin_metrics"] is None

    out_cli = str(tmp_path / "mimir_v21.json")
    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(BASE_DIR, "ml_trainer.py"),
            "--klines-dir", str(klines_dir),
            "--holdout-symbols", "SOL-USDT,HYPE-USDT",
            "--strategies", "v6.1,early_ifvg",
            "--tf", "15m",
            "--embargo-bars", "12",
            "--out", out_cli,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["model_name"] == "Mimir"
    assert cli_out["model_version"] == "2.1"
    assert cli_out["n_features"] == 27
    assert cli_out["strategies"] == ["v6.1", "early_ifvg"]
    with open(out_cli, "r", encoding="utf-8") as f:
        art_cli = json.load(f)
    assert "utc_hour_sin" not in art_cli["feature_names"]
    assert "utc_hour_cos" not in art_cli["feature_names"]
    ucm = cli_out["unseen_coin_metrics"]
    assert ucm is not None
    assert ucm["holdout_symbols"] == ["SOL-USDT", "HYPE-USDT"]
    for mk in ("roc_auc", "brier_score", "top_decile_win_rate", "baseline_win_rate", "n_samples"):
        assert mk in ucm
    assert ucm["n_samples"] > 0
    assert "oot_split_ts" in ucm
    embargo_ms = 12 * 900_000
    assert cli_out["train_ts_range"][1] <= int(ucm["oot_split_ts"]) - embargo_ms


# ---------------------------------------------------------------------------
# (c) Mimir v2.0 branding + backward compatibility with v1 (13-feature) artifacts
# ---------------------------------------------------------------------------

def test_mimir_branding_and_v1_v2_compatibility(tmp_path):
    # Legacy v1 artifact (13 features, NO model_name / model_version)
    v1_path = str(tmp_path / "v1_legacy.json")
    with open(v1_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_type": "numpy_logreg",
            "feature_names": list(ml_scorer.ML_FEATURE_NAMES),
            "calibration": {"a": 1.0, "b": 0.0},
            "mean": [0.0] * 13,
            "std": [1.0] * 13,
            "weights": [0.1] * 13,
            "bias": 0.8,
            "oof_metrics": {"roc_auc": 0.61, "brier_score": 0.23, "n_samples": 120},
        }, f)

    cfg = _example_cfg()
    cfg["ml_brain"]["model_path"] = v1_path
    cfg["ml_brain"]["mode"] = "SHADOW"
    cache = {}
    r_v1 = ml_scorer.score_setup({"adx_4h": 25.0}, cfg, model_cache=cache)
    assert r_v1["ml_prob"] is not None and 0.0 <= r_v1["ml_prob"] <= 1.0
    assert r_v1["model_name"] == "Mimir" and r_v1["model_version"] == "1.0"
    assert ml_scorer.format_ml_badge(r_v1).startswith("🧠 Mimir v1.0:")

    # Mimir v2 artifact (29 features + unseen_coin_metrics)
    v2_path = str(tmp_path / "mimir_v2.json")
    ucm = {"roc_auc": 0.67, "brier_score": 0.21, "top_decile_win_rate": 62.5, "baseline_win_rate": 38.0, "n_samples": 90, "holdout_symbols": ["SOL-USDT"]}
    with open(v2_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": "Mimir",
            "model_version": "2.0",
            "model_type": "numpy_logreg",
            "feature_names": list(ml_scorer.ML_V2_FEATURE_NAMES),
            "calibration": {"a": 1.0, "b": 0.0},
            "mean": [0.0] * 29,
            "std": [1.0] * 29,
            "weights": [0.05] * 29,
            "bias": 0.9,
            "oof_metrics": {"roc_auc": 0.68, "brier_score": 0.20, "n_samples": 500},
            "unseen_coin_metrics": ucm,
        }, f)

    cfg["ml_brain"]["model_path"] = v2_path
    r_v2 = ml_scorer.score_setup({"adx_4h": 25.0, "btc_ret_1h": float("nan"), "rel_strength_4h": float("inf")}, cfg, model_cache=cache)
    assert r_v2["ml_prob"] is not None and 0.0 <= r_v2["ml_prob"] <= 1.0
    assert r_v2["model_name"] == "Mimir" and r_v2["model_version"] == "2.0"
    assert ml_scorer.format_ml_badge(r_v2).startswith("🧠 Mimir v2.0:")

    st_res = ops_tools.execute_tool_call("get_ml_status", {"cfg": cfg})
    assert st_res["ok"] is True
    assert st_res["data"]["model_name"] == "Mimir"
    assert st_res["data"]["model_version"] == "2.0"
    assert st_res["data"]["unseen_coin_metrics"] == ucm

    audit_html = ml_scorer.format_ml_audit_html({"days": 30, "total": 0, "tiers": {}})
    assert "Mimir Meta-Labeler (Last 30d)" in audit_html


# ---------------------------------------------------------------------------
# (d) fetch_mimir_klines offline pagination & fresh-file skip
# ---------------------------------------------------------------------------

def test_fetch_mimir_klines_offline(tmp_path):
    calls = []

    class _Resp:
        def __init__(self, data):
            self.status_code = 200
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return {"code": 0, "data": self._data}

    def fake_get(url, params=None, timeout=15):
        calls.append(params)
        base_ts = 1_700_000_000_000
        rows = [
            {"time": base_ts + i * 900_000, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0}
            for i in range(10)
        ]
        # Second paginated call returns empty to stop cleanly
        if params and params.get("endTime"):
            return _Resp([])
        return _Resp(rows)

    out_dir = str(tmp_path / "klines")
    s1 = fetch_mimir_klines.fetch_basket(
        symbols=["BTC-USDT"], tfs=["15m"], days=1, out_dir=out_dir, force=False, request_spacing_sec=0.0, http_get=fake_get
    )
    assert len(s1["fetched"]) == 1
    expected_csv = os.path.join(out_dir, "BTC-USDT_15m_1d.csv")
    assert os.path.exists(expected_csv)

    # Fresh file skipped when force=False
    calls.clear()
    s2 = fetch_mimir_klines.fetch_basket(
        symbols=["BTC-USDT"], tfs=["15m"], days=1, out_dir=out_dir, force=False, request_spacing_sec=0.0, http_get=fake_get
    )
    assert len(s2["skipped"]) == 1 and len(calls) == 0

    # Forced re-fetch overwrites file
    s3 = fetch_mimir_klines.fetch_basket(
        symbols=["BTC-USDT"], tfs=["15m"], days=1, out_dir=out_dir, force=True, request_spacing_sec=0.0, http_get=fake_get
    )
    assert len(s3["fetched"]) == 1 and len(calls) >= 1


# ---------------------------------------------------------------------------
# (e) Multi-asset timestamp purging, OOT+OOA holdout, and signal cooldown
# ---------------------------------------------------------------------------

def test_pooled_multi_asset_timestamp_purging():
    bar_ms = 900_000
    embargo_bars = 48
    embargo_ms = embargo_bars * bar_ms
    n_coins = 12
    n_bars = 300
    base_ts = 1_740_000_000_000

    # 12 coins sharing identical calendar timestamps -> pooled & sorted ascending
    ts_grid = base_ts + np.arange(n_bars, dtype=np.int64) * bar_ms
    pooled_ts = np.sort(np.tile(ts_grid, n_coins))
    splits = ml_trainer.purged_walk_forward_splits(
        len(pooled_ts), n_splits=5, embargo_bars=embargo_bars, timestamps=pooled_ts, bar_ms=bar_ms
    )
    assert len(splits) == 4
    for tr_idx, te_idx in splits:
        te_min = int(pooled_ts[te_idx].min())
        te_max = int(pooled_ts[te_idx].max())
        tr_ts = pooled_ts[tr_idx]
        # Zero training rows within embargo_bars * 900s of [te_min, te_max] across ALL symbols
        assert np.all(tr_ts < te_min - embargo_ms)
        assert not np.any((tr_ts >= te_min - embargo_ms) & (tr_ts <= te_max + embargo_ms))
        # No identical timestamp split between train and test
        assert len(set(tr_ts.tolist()) & set(pooled_ts[te_idx].tolist())) == 0


def test_oot_holdout_enforces_time_and_asset_gap():
    bar_ms = 900_000
    embargo_bars = 48
    embargo_ms = embargo_bars * bar_ms
    base_ts = 1_740_000_000_000
    ts_tr = base_ts + np.repeat(np.arange(0, 400, dtype=np.int64) * bar_ms, 3)
    ts_ho = base_ts + np.repeat(np.arange(0, 400, dtype=np.int64) * bar_ms, 2)

    split_ts, tr_mask, ho_mask = ml_trainer.split_oot_holdout(
        ts_tr, ts_ho, oot_split_ratio=0.70, embargo_bars=embargo_bars, bar_ms=bar_ms
    )
    assert tr_mask.any() and ho_mask.any()
    max_tr_ts = int(ts_tr[tr_mask].max())
    min_ho_ts = int(ts_ho[ho_mask].min())
    assert min_ho_ts >= split_ts
    assert max_tr_ts <= min_ho_ts - embargo_ms


def test_signal_cooldown_and_entry_gates_prevent_dense_duplicates():
    # Smoothly rising/falling series that triggers repeated breakout/pullback bars
    df = _make_bars(700, seed=42, base_px=100.0, bar_ms=900_000)
    bar_ms = 900_000
    cd_bars = 12

    X_dense, y_dense, ts_dense, f_names = ml_trainer.build_triple_barrier_dataset(
        df_map={"SOL-USDT": df},
        tf="15m",
        forward_bars=24,
        feature_version="v2",
        cooldown_bars=0,
        min_adx_4h=0.0,
        min_atr_rank=0.0,
    )
    X_cool, y_cool, ts_cool, _ = ml_trainer.build_triple_barrier_dataset(
        df_map={"SOL-USDT": df},
        tf="15m",
        forward_bars=24,
        feature_version="v2",
        cooldown_bars=cd_bars,
        min_adx_4h=18.0,
        min_atr_rank=15.0,
    )
    assert len(y_cool) > 0
    assert len(y_cool) < len(y_dense)

    # Every sampled bar obeys the adx_4h >= 18 and atr_rank >= 15 gates
    adx_idx = f_names.index("adx_4h")
    atr_rank_idx = f_names.index("atr_rank")
    assert np.all(X_cool[:, adx_idx] >= 18.0)
    assert np.all(X_cool[:, atr_rank_idx] >= 15.0)

    # Strictly sorted ascending by timestamp
    assert np.all(np.diff(ts_cool) >= 0)

    # Within each strategy_id on SOL-USDT, consecutive sampled setups are >= cooldown_bars apart
    sid_idx = f_names.index("strategy_id")
    for sid in np.unique(X_cool[:, sid_idx]):
        s_ts = ts_cool[X_cool[:, sid_idx] == sid]
        if len(s_ts) >= 2:
            assert int(np.min(np.diff(s_ts))) >= cd_bars * bar_ms


# ---------------------------------------------------------------------------
# (f) Mimir v2.1: trade-aligned symmetry, no UTC clock, causal funding_z,
#     strategy filtering, and offline funding fetcher
# ---------------------------------------------------------------------------

def test_v21_trade_aligned_symmetry_and_no_utc_clock():
    assert "utc_hour_sin" not in ml_scorer.ML_V21_FEATURE_NAMES
    assert "utc_hour_cos" not in ml_scorer.ML_V21_FEATURE_NAMES
    assert len(ml_scorer.ML_V21_FEATURE_NAMES) == 27

    raw = {
        "btc_ret_1h": 0.012,
        "btc_ret_4h": -0.025,
        "btc_trend_4h": 1.0,
        "rel_strength_4h": 0.018,
        "dist_24h_high_atr": 2.4,
        "dist_24h_low_atr": 0.7,
        "dist_7d_high_atr": 5.1,
        "dist_7d_low_atr": 1.3,
        "upper_wick_ratio": 0.42,
        "lower_wick_ratio": 0.15,
        "ret_4bar_atr": 1.1,
        "ret_16bar_atr": -2.2,
        "ret_48bar_atr": 3.3,
        "atr_14_to_100_ratio": 1.25,
        "fee_to_risk_pct": 6.5,
        "sl_atr_mult": 1.5,
    }
    lng = ml_scorer.trade_align_veteran_features(raw, +1.0)
    sht = ml_scorer.trade_align_veteran_features(raw, -1.0)

    # Exact sign inversion for directional features
    for k in (
        "btc_aligned_ret_1h",
        "btc_aligned_ret_4h",
        "btc_aligned_trend_4h",
        "rel_strength_aligned_4h",
        "aligned_ret_4bar_atr",
        "aligned_ret_16bar_atr",
        "aligned_ret_48bar_atr",
    ):
        assert lng[k] == pytest.approx(-sht[k], abs=1e-12)

    # Wall & wick swapping between LONG and SHORT
    assert lng["dist_target_wall_24h_atr"] == pytest.approx(sht["dist_support_wall_24h_atr"])
    assert lng["dist_support_wall_24h_atr"] == pytest.approx(sht["dist_target_wall_24h_atr"])
    assert lng["dist_target_wall_7d_atr"] == pytest.approx(sht["dist_support_wall_7d_atr"])
    assert lng["dist_support_wall_7d_atr"] == pytest.approx(sht["dist_target_wall_7d_atr"])
    assert lng["adverse_wick_ratio"] == pytest.approx(sht["favorable_wick_ratio"])
    assert lng["favorable_wick_ratio"] == pytest.approx(sht["adverse_wick_ratio"])

    # Dict helper & vectorized row helper agree bit-for-bit
    raw_row = np.array([raw[k] for k in ml_scorer.ML_V2_EXTRA_FEATURE_NAMES], dtype=np.float64)
    np.testing.assert_allclose(
        ml_scorer.trade_align_veteran_row(raw_row, -1.0),
        np.array([sht[k] for k in ml_scorer.ML_V21_EXTRA_FEATURE_NAMES], dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )


def test_causal_funding_zscore_and_offline_fetcher(tmp_path):
    base_ts = 1_740_000_000_000
    f_ts = base_ts + np.arange(30, dtype=np.int64) * 28_800_000  # 8h intervals
    fr = np.linspace(0.0001, 0.0004, 30)
    fr[-1] = 0.0020  # spike at latest row
    df_f = pd.DataFrame({"ts": f_ts, "funding_rate": fr})

    probe_bar_ts = np.array([int(f_ts[10]) + 900_000, int(f_ts[20]) + 900_000], dtype=np.int64)
    z_orig = ml_trainer.align_funding_zscore_causal(probe_bar_ts, df_f, window=90)
    assert np.all(np.isfinite(z_orig))
    assert not np.allclose(z_orig, 0.0)

    # Zero lookahead: mutating future funding rates (> probe_bar_ts) leaves z-scores identical
    df_f_mut = df_f.copy()
    df_f_mut.loc[21:, "funding_rate"] = 0.05
    z_mut = ml_trainer.align_funding_zscore_causal(probe_bar_ts, df_f_mut, window=90)
    np.testing.assert_allclose(z_orig, z_mut, rtol=0.0, atol=1e-12)

    # Constant funding -> zero std guard returns 0.0 (never NaN/Inf)
    df_const = pd.DataFrame({"ts": f_ts, "funding_rate": np.full(30, 0.0001)})
    z_const = ml_trainer.align_funding_zscore_causal(probe_bar_ts, df_const, window=90)
    np.testing.assert_array_equal(z_const, np.zeros(2))

    # Offline funding fetcher pagination & caching
    calls = []

    class _Resp:
        def __init__(self, data):
            self.status_code = 200
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return {"code": 0, "data": self._data}

    def fake_funding_get(url, params=None, timeout=15):
        calls.append((url, params))
        if params and params.get("endTime"):
            return _Resp([])
        now_ms = int(pd.Timestamp.now("UTC").timestamp() * 1000)
        return _Resp([
            {"fundingTime": now_ms - (i + 1) * 28_800_000, "fundingRate": "0.00015"}
            for i in range(5)
        ])

    f_dir = str(tmp_path / "funding")
    res1 = fetch_mimir_klines.fetch_funding_basket(
        symbols=["SOL-USDT"], days=30, funding_dir=f_dir, force=False, request_spacing_sec=0.0, http_get=fake_funding_get
    )
    assert len(res1["fetched"]) == 1 and os.path.exists(os.path.join(f_dir, "SOL-USDT_funding.csv"))
    calls.clear()
    res2 = fetch_mimir_klines.fetch_funding_basket(
        symbols=["SOL-USDT"], days=30, funding_dir=f_dir, force=False, request_spacing_sec=0.0, http_get=fake_funding_get
    )
    assert len(res2["skipped"]) == 1 and len(calls) == 0


def test_strategies_filter_isolates_strategy_family():
    df = _make_bars(700, seed=17, base_px=150.0, bar_ms=900_000)
    f_ts = df["ts"].to_numpy(dtype=np.int64)[::16]
    df_fund = pd.DataFrame({"ts": f_ts, "funding_rate": np.linspace(-0.0002, 0.0005, len(f_ts))})

    X_f, y_f, _, f_names = ml_trainer.build_triple_barrier_dataset(
        df_map={"SOL-USDT": df},
        funding_map={"SOL-USDT": df_fund},
        tf="15m",
        forward_bars=24,
        feature_version="v2.1",
        strategies_filter=["v6.1"],
    )
    assert f_names == list(ml_scorer.ML_V21_FEATURE_NAMES)
    assert "utc_hour_sin" not in f_names and "utc_hour_cos" not in f_names
    assert len(y_f) > 0
    sid_idx = f_names.index("strategy_id")
    fz_idx = f_names.index("funding_z")
    assert np.all(X_f[:, sid_idx] == ml_scorer.strategy_to_id("v6.1"))
    assert np.any(np.abs(X_f[:, fz_idx]) > 0.0)

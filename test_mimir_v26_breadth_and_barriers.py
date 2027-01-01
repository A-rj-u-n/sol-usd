"""
Mimir v2.6 — Structural Barriers, Cross-Sectional Basket Breadth, 1h Resampling,
Expected-Value (E[R]) Tiering & Replay Activity Gate Tests.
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
import mimir_sync
import ml_scorer
import ml_trainer

BAR_15M = 900_000
BAR_1H = 3_600_000
BAR_4H = 14_400_000
BAR_1D = 86_400_000


def _make_bars(n: int, seed: int, base_px: float, bar_ms: int = BAR_15M, start_ts: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = int(start_ts if start_ts is not None else 1_767_225_600_000)  # 2026-01-01T00:00:00Z exact midnight
    ts = t0 + np.arange(n, dtype=np.int64) * bar_ms
    rets = rng.normal(0.0001, 0.004, size=n)
    closes = base_px * np.cumprod(1.0 + rets)
    opens = closes * (1.0 - rng.normal(0.0, 0.0008, size=n))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.0005, 0.004, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.0005, 0.004, size=n))
    vols = rng.uniform(500.0, 1500.0, size=n)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


def _make_funding(start_ts: int, n_15m: int, seed: int, interval_ms: int = 28_800_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f_ts = np.arange(start_ts, start_ts + n_15m * BAR_15M + interval_ms, interval_ms, dtype=np.int64)
    return pd.DataFrame({"ts": f_ts, "funding_rate": rng.normal(0.0001, 0.0002, size=len(f_ts))})


def test_cross_sectional_breadth_zero_lookahead_including_completed_1d():
    # 4 full UTC days = 384 15m bars starting exactly at midnight UTC
    t0 = 1_767_225_600_000
    n15 = 384
    syms = {"BTC-USDT": 90_000.0, "ETH-USDT": 3_000.0, "SOL-USDT": 150.0, "LINK-USDT": 20.0}
    kline_map = {s: _make_bars(n15, seed=i + 10, base_px=px, start_ts=t0) for i, (s, px) in enumerate(syms.items())}
    fund_map = {s: _make_funding(t0, n15, seed=i + 50) for i, s in enumerate(syms)}
    df_4h_map = {s: ml_scorer.resample_ohlcv_causal(df, target_tf="4h", source_tf="15m") for s, df in kline_map.items()}

    # Probe mid-day on day 3 (in-progress UTC daily candle!)
    probe_i = 2 * 96 + 40
    bar_open_ts = int(kline_map["SOL-USDT"]["ts"].iloc[probe_i])
    eval_ts = bar_open_ts + BAR_15M - 1
    cur_day_start = (eval_ts // BAR_1D) * BAR_1D

    base_mat = ml_scorer.compute_basket_breadth_matrix(
        eval_ts=np.array([eval_ts], dtype=np.int64),
        symbol="SOL-USDT",
        kline_map=kline_map,
        funding_map=fund_map,
        df_4h_map=df_4h_map,
        tf="15m",
        side_flags=1.0,
    )[0]
    assert np.all(np.isfinite(base_mat))

    # Corrupt EVERY symbol strictly after eval_ts AND corrupt the in-progress BTC 1d candle's future bars
    k_corr = {}
    f_corr = {}
    h4_corr = {}
    for s in syms:
        d = kline_map[s].copy()
        d.loc[d["ts"] > eval_ts, ["open", "high", "low", "close"]] *= 25.0
        d.loc[d["ts"] > eval_ts, "volume"] *= 500.0
        # Also inject a huge future wick inside the CURRENT UTC day after eval_ts
        assert int(d.loc[d["ts"] > eval_ts, "ts"].min()) >= cur_day_start
        k_corr[s] = d

        df_f = fund_map[s].copy()
        df_f.loc[df_f["ts"] > eval_ts, "funding_rate"] = 0.50
        df_f = pd.concat([df_f, pd.DataFrame({"ts": [eval_ts + 1], "funding_rate": [0.99]})], ignore_index=True)
        f_corr[s] = df_f

        h4_corr[s] = ml_scorer.resample_ohlcv_causal(d, target_tf="4h", source_tf="15m")

    corr_mat = ml_scorer.compute_basket_breadth_matrix(
        eval_ts=np.array([eval_ts], dtype=np.int64),
        symbol="SOL-USDT",
        kline_map=k_corr,
        funding_map=f_corr,
        df_4h_map=h4_corr,
        tf="15m",
        side_flags=1.0,
    )[0]
    np.testing.assert_array_equal(base_mat, corr_mat)

    # Fewer than 3 symbols degrades cleanly to NaN
    few = ml_scorer.compute_live_basket_context(
        {"BTC-USDT": kline_map["BTC-USDT"], "SOL-USDT": kline_map["SOL-USDT"]},
        fund_map,
        eval_ts,
        symbol="SOL-USDT",
    )
    assert all(math.isnan(v) for v in few.values())


def test_v26_offline_vs_live_parity_and_ev_tiering(tmp_path):
    t0 = 1_767_225_600_000
    n15 = 480
    syms = {"BTC-USDT": 90_000.0, "ETH-USDT": 3_000.0, "SOL-USDT": 150.0, "LINK-USDT": 20.0}
    kline_map = {s: _make_bars(n15, seed=i + 1, base_px=px, start_ts=t0) for i, (s, px) in enumerate(syms.items())}
    fund_map = {s: _make_funding(t0, n15, seed=i + 20) for i, s in enumerate(syms)}
    df_4h_map = {s: ml_scorer.resample_ohlcv_causal(df, target_tf="4h", source_tf="15m") for s, df in kline_map.items()}

    probe_t = 400
    side_flag = 1.0
    df_sol = kline_map["SOL-USDT"]
    ts_sol = df_sol["ts"].to_numpy(dtype=np.int64)
    eval_ts = int(ts_sol[probe_t]) + BAR_15M - 1

    # Batch v2.6 vector
    fz = ml_trainer.align_funding_zscore_causal(ts_sol, fund_map["SOL-USDT"], window=90)
    X_base, atr = analog_search.compute_feature_matrix(df_sol, df_4h=df_4h_map["SOL-USDT"], tf="15m", funding_z=fz)
    vet = ml_scorer.compute_veteran_context_matrix(
        df_sol, df_btc=kline_map["BTC-USDT"], df_btc_4h=df_4h_map["BTC-USDT"], tf="15m", atr=atr, sl_atr_mult=1.8, entry_mode="taker"
    )
    drv = ml_scorer.compute_derivatives_feature_matrix(
        df_sol, df_metrics=None, side_flags=side_flag, atr=atr, atr_rank=X_base[:, 1], funding_z=fz, df_funding=fund_map["SOL-USDT"], tf="15m"
    )
    br = ml_scorer.compute_basket_breadth_matrix(
        eval_ts=ts_sol + BAR_15M - 1, symbol="SOL-USDT", kline_map=kline_map, funding_map=fund_map, df_4h_map=df_4h_map, tf="15m", side_flags=side_flag
    )
    batch_vec = np.concatenate([
        X_base[probe_t],
        np.array([side_flag, 1.0 if float(X_base[probe_t, 0]) >= 20.0 else -1.0, ml_scorer.strategy_to_id("donchian_trend")], dtype=np.float64),
        ml_scorer.trade_align_veteran_row(vet[probe_t], side_flag),
        drv[probe_t],
        br[probe_t],
    ])
    assert len(batch_vec) == 44

    # Live incremental path
    df_live = df_sol.iloc[: probe_t + 1].copy()
    k_live = {s: d[d["ts"] <= eval_ts].copy() for s, d in kline_map.items()}
    f_live = {s: d[d["ts"] <= eval_ts].copy() for s, d in fund_map.items()}
    h4_live = {s: d[d["ts"] + BAR_4H <= int(ts_sol[probe_t]) + BAR_15M].copy() for s, d in df_4h_map.items()}

    fz_l = ml_trainer.align_funding_zscore_causal(df_live["ts"].to_numpy(dtype=np.int64), f_live["SOL-USDT"], window=90)
    Xb_l, atr_l = analog_search.compute_feature_matrix(df_live, df_4h=h4_live["SOL-USDT"], tf="15m", funding_z=fz_l)
    live_dict = {fn: float(Xb_l[-1, j]) for j, fn in enumerate(analog_search.FEATURE_NAMES)}
    live_dict["side_flag"] = side_flag
    live_dict["regime_4h_code"] = 1.0 if float(Xb_l[-1, 0]) >= 20.0 else -1.0
    live_dict["strategy_id"] = ml_scorer.strategy_to_id("donchian_trend")
    live_dict.update(ml_scorer.trade_align_veteran_features(
        ml_scorer.compute_veteran_context_bar_features(df_live, df_btc=k_live["BTC-USDT"], df_btc_4h=h4_live["BTC-USDT"], tf="15m", atr=atr_l, sl_atr_mult=1.8, entry_mode="taker"),
        side_flag,
    ))
    live_dict.update(ml_scorer.compute_derivatives_bar_features(
        df_live, df_metrics=None, side_flag=side_flag, atr=atr_l, atr_rank=Xb_l[:, 1], funding_z=fz_l, df_funding=f_live["SOL-USDT"], tf="15m"
    ))
    live_dict.update(ml_scorer.compute_live_basket_context(
        kline_map=k_live, funding_map=f_live, eval_ts=eval_ts, symbol="SOL-USDT", side_flag=side_flag, df_4h_map=h4_live, tf="15m"
    ))
    f_names = list(ml_scorer.ML_V26_FEATURE_NAMES)
    live_vec = np.array([live_dict[fn] for fn in f_names], dtype=np.float64)
    np.testing.assert_allclose(batch_vec, live_vec, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert mimir_sync.compute_feature_list_sha256(f_names) == mimir_sync.compute_feature_list_sha256(list(live_dict.keys()))

    # Verify EV (expected_net_r) tiering in ml_scorer.score_setup + sl_r * atr_pct fallback
    m_path = str(tmp_path / "v26_ev.json")
    for bias, expected_tier in [(-1.5, "VETO"), (-0.45, "HALF_RISK"), (0.50, "FULL_RISK")]:
        with open(m_path, "w", encoding="utf-8") as f:
            json.dump({
                "model_name": "Mimir",
                "model_version": "2.6",
                "model_type": "numpy_logreg",
                "feature_names": f_names,
                "mean": [0.0] * len(f_names),
                "std": [1.0] * len(f_names),
                "weights": [0.0] * len(f_names),
                "bias": bias,
                "calibration": {"a": 1.0, "b": 0.0},
                "barrier_config": {
                    "tf": "15m",
                    "sl_r": 1.8,
                    "tp_r": 3.6,
                    "roundtrip_fee_bps": 10.0,
                    "est_slippage_bps": 4.0,
                },
                "decision_policy": dict(ml_scorer.DEFAULT_V26_DECISION_POLICY),
            }, f)
        res = ml_scorer.score_setup(
            {"atr_pct": 0.01},  # derives risk_pct = 1.8 * 0.01 = 0.018
            cfg={"ml_brain": {"enabled": True, "mode": "SHADOW", "model_path": m_path}},
            model_cache={},
        )
        prob = 1.0 / (1.0 + math.exp(-bias))
        exp_ev = ml_scorer.compute_expected_net_r(prob, 2.0, 1.8 * 0.01, 10.0, 4.0)
        assert res["expected_net_r"] == pytest.approx(round(exp_ev, 4), abs=1e-4)
        assert res["ml_tier"] == expected_tier
        assert res["risk_mult"] == 1.0  # SHADOW clamp preserved


def test_interval_purging_forward_bars_96():
    rng = np.random.default_rng(17)
    n = 400
    embargo_bars = 96
    embargo_ms = embargo_bars * BAR_15M
    ts_open = 1_767_225_600_000 + np.sort(rng.integers(0, 1200, size=n)) * BAR_15M
    ts_close = ts_open + rng.integers(10, 97, size=n) * BAR_15M

    splits = ml_trainer.purged_walk_forward_splits(
        n_samples=n, n_splits=5, embargo_bars=embargo_bars, timestamps=ts_open, bar_ms=BAR_15M, ts_close=ts_close
    )
    assert len(splits) >= 2
    for tr_idx, te_idx in splits:
        assert int(ts_close[tr_idx].max()) < int(ts_open[te_idx].min()) - embargo_ms

    split_ts, tr_mask, ho_mask = ml_trainer.split_oot_holdout(
        ts_open, ts_open, oot_split_ratio=0.70, embargo_bars=embargo_bars, bar_ms=BAR_15M, ts_close_train=ts_close
    )
    assert tr_mask.any() and ho_mask.any()
    assert int(ts_close[tr_mask].max()) <= int(ts_open[ho_mask].min()) - embargo_ms
    assert int(ts_open[ho_mask].min()) >= split_ts


def test_fee_barrier_economics_and_min_atr_fee_ratio():
    entry_px = 100.0
    atr_val = 0.25  # 25 bps ATR
    n = 20
    h = np.full(n, 100.05)
    l = np.full(n, 99.95)
    c = np.full(n, 100.0)
    # Force TP hit on bar 2
    h[2] = 102.0

    # sl_r=1.0 -> risk_pct = 25 bps; cost = 14 bps -> cost_r = 0.56R -> net = 2.0 - 0.56 = 1.44R
    _, r_10 = ml_trainer._triple_barrier_label(
        0, "LONG", entry_px, 1.0 * atr_val, h, l, c,
        forward_bars=10, tp_r=2.0, taker_fee_bps=5.0, slippage_bps=4.0, funding_drag=False,
    )
    # sl_r=1.8, tp_r=3.6 -> rr=2.0, risk_pct=45 bps; cost_r = 14/45 = 0.3111R -> net = 2.0 - 0.3111 = 1.6889R
    _, r_18 = ml_trainer._triple_barrier_label(
        0, "LONG", entry_px, 1.8 * atr_val, h, l, c,
        forward_bars=10, tp_r=2.0, taker_fee_bps=5.0, slippage_bps=4.0, funding_drag=False,
    )
    assert r_18 > r_10
    assert r_10 == pytest.approx(2.0 - 14.0 / 25.0, abs=1e-6)
    assert r_18 == pytest.approx(2.0 - 14.0 / 45.0, abs=1e-6)

    # entry_fee_mode="strategy_default": early_ifvg pays maker on entry+TP (4 bps), donchian pays taker (10 bps)
    _, r_ifvg = ml_trainer._triple_barrier_label(
        0, "LONG", entry_px, 1.0 * atr_val, h, l, c,
        forward_bars=10, tp_r=2.0, taker_fee_bps=5.0, maker_fee_bps=2.0, slippage_bps=4.0,
        entry_fee_mode="strategy_default", strategy_name="early_ifvg", funding_drag=False,
    )
    assert r_ifvg == pytest.approx(2.0 - 8.0 / 25.0, abs=1e-6)

    # min_atr_fee_ratio skips thin noise bars
    df_thin = _make_bars(240, seed=7, base_px=100.0)
    # Compress candle range so ATR is ultra-tiny relative to 14 bps round-trip cost
    mid = 100.0
    df_thin["open"] = mid
    df_thin["high"] = mid + 0.01
    df_thin["low"] = mid - 0.01
    df_thin["close"] = mid
    skip_cnt: list[int] = []
    X_t, y_t, _, _, _, _ = ml_trainer.build_triple_barrier_dataset_full(
        df_map={"SOL-USDT": df_thin},
        tf="15m",
        sl_r=1.0,
        tp_r=2.0,
        min_atr_fee_ratio=10.0,
        skipped_low_atr_out=skip_cnt,
    )
    assert len(y_t) == 0


def test_resample_15m_to_1h_and_replay_activity_gate_and_sl_mae():
    # 10 bars starting at exact UTC hour -> 2 complete 1h buckets + 2 trailing bars dropped
    t0 = 1_767_225_600_000
    df_15 = _make_bars(10, seed=3, base_px=100.0, bar_ms=BAR_15M, start_ts=t0)
    df_1h = ml_scorer.resample_ohlcv_causal(df_15, target_tf="1h", source_tf="15m")
    assert len(df_1h) == 2
    b0 = df_15.iloc[:4]
    assert int(df_1h["ts"].iloc[0]) == int(b0["ts"].iloc[0])
    assert df_1h["open"].iloc[0] == pytest.approx(float(b0["open"].iloc[0]))
    assert df_1h["high"].iloc[0] == pytest.approx(float(b0["high"].max()))
    assert df_1h["low"].iloc[0] == pytest.approx(float(b0["low"].min()))
    assert df_1h["close"].iloc[0] == pytest.approx(float(b0["close"].iloc[-1]))
    assert df_1h["volume"].iloc[0] == pytest.approx(float(b0["volume"].sum()))

    # SL-capped MAE: extreme post-stop candle wick must NOT inflate mae_r past realized SL fill + slippage
    n = 10
    ts = t0 + np.arange(n, dtype=np.int64) * BAR_15M
    o = np.full(n, 100.0)
    h = np.full(n, 100.5)
    l = np.full(n, 99.5)
    c = np.full(n, 100.0)
    l[3] = 80.0  # massive crash wick far past 99.0 SL!
    tr = causal_replay.simulate_trade(
        sig_bar_idx=1, side="LONG", sl_dist=1.0, tp_r=2.0,
        ts_arr=ts, o_arr=o, h_arr=h, l_arr=l, c_arr=c,
        bar_ms=BAR_15M, forward_bars=6, taker_fee_bps=5.0, base_slip_bps=2.0,
    )
    assert tr["exit_reason"] == "SL_HIT"
    assert tr["mae_r"] < 2.1  # capped at realized SL fill + slippage, NOT 20R!

    # Zero-activity loophole closed: 99% veto / < 30 filtered trades MUST fail sufficient_oot_activity
    gate = causal_replay.evaluate_replay_gate(
        oot_baseline={"net_r_total": -5.0, "max_drawdown_r": 10.0, "p95_mae_r": 1.2},
        oot_filtered={"n_trades": 2, "veto_rate_pct": 99.0, "net_r_total": 1.0, "max_drawdown_r": 0.5, "p95_mae_r": 0.8},
        oot_ghost_audit={"FULL_RISK": {"count": 2, "avg_net_r": 0.5}, "VETO": {"count": 198, "avg_net_r": -0.2}, "veto_below_full_risk": True},
        pinned_slice_results={
            "s1": {"status": "evaluated", "baseline": {"net_r_total": -1, "max_drawdown_r": 2}, "filtered": {"net_r_total": 0, "max_drawdown_r": 0}},
            "s2": {"status": "evaluated", "baseline": {"net_r_total": -1, "max_drawdown_r": 2}, "filtered": {"net_r_total": 0, "max_drawdown_r": 0}},
            "s3": {"status": "evaluated", "baseline": {"net_r_total": -1, "max_drawdown_r": 2}, "filtered": {"net_r_total": 0, "max_drawdown_r": 0}},
        },
        min_oot_trades=30,
    )
    assert gate["checks"]["sufficient_oot_activity"] is False
    assert gate["replay_gate_passed"] is False
    assert gate["recommended_mode_ceiling"] == "SHADOW"

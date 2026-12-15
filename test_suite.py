import copy
import glob
import json
import os
import py_compile
import numpy as np
import pandas as pd
import pytest

import backtester
import indicators
import market_specs
import regime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _make_synthetic_ohlcv(n_bars: int, step_ms: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ts = 1_700_000_000_000
    ts = start_ts + np.arange(n_bars, dtype=np.int64) * step_ms
    rets = rng.normal(0.0002, 0.008, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    spread = np.abs(rng.normal(0.004, 0.003, size=n_bars)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    vol = rng.uniform(500.0, 5000.0, size=n_bars)
    return pd.DataFrame({"ts": ts, "open": open_, "high": high, "low": low, "close": close, "volume": vol})


def test_all_python_files_compile():
    py_files = glob.glob(os.path.join(BASE_DIR, "*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        py_compile.compile(path, doraise=True)


def test_config_json_sanity():
    with open(os.path.join(BASE_DIR, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for sec in ("symbols", "timeframes", "risk", "strategy", "execution"):
        assert sec in cfg, f"Missing required config section: {sec}"
    s = cfg["strategy"]
    r = cfg["risk"]
    assert 0.0 <= float(s["atr_rank_lo"]) < float(s["atr_rank_hi"]) <= 100.0
    assert 1.0 <= float(r["leverage"]) <= 50.0
    assert float(r["rr_fixed"]) > 0.0
    assert r.get("sizing_mode", "fixed") in ("fixed", "percent")
    assert cfg.get("regime", {}).get("chop_mode", "off") in ("off", "pause", "half_size", "profile")


def test_regime_zero_lookahead():
    df_4h_full = _make_synthetic_ohlcv(200, 14_400_000, seed=7)
    df_15m_full = _make_synthetic_ohlcv(200 * 16, 900_000, seed=8)
    cut_4h = 140
    cut_15m = cut_4h * 16

    # Append an extreme crash after cut_4h to expose any future leakage
    df_4h_wild = df_4h_full.copy()
    df_4h_wild.loc[cut_4h:, ["open", "high", "low", "close"]] *= 0.25

    st_trunc, adx_trunc, er_trunc = regime.align_regime_to_15m(
        df_15m_full["ts"].iloc[:cut_15m].to_numpy(dtype=np.int64),
        df_4h_full.iloc[:cut_4h].reset_index(drop=True),
    )
    st_wild, adx_wild, er_wild = regime.align_regime_to_15m(
        df_15m_full["ts"].to_numpy(dtype=np.int64),
        df_4h_wild,
    )

    assert np.array_equal(st_trunc, st_wild[:cut_15m]), "Look-ahead bias detected in regime state!"
    np.testing.assert_allclose(adx_trunc, adx_wild[:cut_15m], equal_nan=True)
    np.testing.assert_allclose(er_trunc, er_wild[:cut_15m], equal_nan=True)


def _assert_htf_aligned(actual: list[dict], expected: list[dict]) -> None:
    assert len(actual) == len(expected)
    for idx, (a, b) in enumerate(zip(actual, expected)):
        assert a["dir"] == b["dir"], f"dir mismatch at {idx}: {a['dir']} != {b['dir']}"
        assert a["above_fast"] == b["above_fast"], f"above_fast mismatch at {idx}"
        assert a["below_fast"] == b["below_fast"], f"below_fast mismatch at {idx}"
        assert np.isclose(a["rsi"], b["rsi"], equal_nan=True), f"rsi mismatch at {idx}: {a['rsi']} != {b['rsi']}"
        assert np.isclose(a["adx"], b["adx"], equal_nan=True), f"adx mismatch at {idx}: {a['adx']} != {b['adx']}"


def test_htf_alignment_zero_lookahead():
    df_1h = _make_synthetic_ohlcv(240, 3_600_000, seed=11)
    df_15m = _make_synthetic_ohlcv(240 * 4, 900_000, seed=12)
    cut_1h = 180
    cut_15m = cut_1h * 4

    df_1h_wild = df_1h.copy()
    df_1h_wild.loc[cut_1h:, ["open", "high", "low", "close"]] *= 3.0

    c_trunc = backtester._align_htf(
        df_15m["ts"].iloc[:cut_15m].to_numpy(dtype=np.int64),
        indicators.compute_htf_series(df_1h.iloc[:cut_1h].reset_index(drop=True), 20, 50),
        3_600_000,
    )
    c_wild = backtester._align_htf(
        df_15m["ts"].to_numpy(dtype=np.int64),
        indicators.compute_htf_series(df_1h_wild, 20, 50),
        3_600_000,
    )
    _assert_htf_aligned(c_trunc, c_wild[:cut_15m])

def test_backtester_smoke_and_invariants(monkeypatch):
    monkeypatch.setattr(market_specs, "get_contract_spec", lambda sym, refresh=False: {
        "symbol": sym, "price_prec": 3, "qty_prec": 2, "mintick": 0.001, "min_qty": 0.01, "min_usdt": 2.0
    })
    monkeypatch.setattr(market_specs, "get_live_commission_rates", lambda mode="live", refresh=False: {
        "taker_pct": 0.05, "maker_pct": 0.02, "source": "mock"
    })

    with open(os.path.join(BASE_DIR, "config.json"), "r", encoding="utf-8") as f:
        base_cfg = json.load(f)

    df_15m = _make_synthetic_ohlcv(600, 900_000, seed=99)
    df_1h = _make_synthetic_ohlcv(200, 3_600_000, seed=100)
    df_4h = _make_synthetic_ohlcv(100, 14_400_000, seed=101)

    for mode in ("off", "pause", "half_size", "profile"):
        c = copy.deepcopy(base_cfg)
        c.setdefault("regime", {})["chop_mode"] = mode
        res = backtester.run_backtest(df_15m, df_1h, df_4h, c)
        assert res["max_dd_pct"] >= 0.0
        assert res["max_win_streak"] >= 0
        assert res["max_loss_streak"] >= 0
        assert res["n"] >= res["wins"]
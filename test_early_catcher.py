import copy
import json
import os
import numpy as np
import pandas as pd
import pytest

import backtester
import market_specs
import regime
import strategies


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _base_config() -> dict:
    with open(os.path.join(BASE_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _mock_specs(monkeypatch):
    monkeypatch.setattr(
        market_specs,
        "get_contract_spec",
        lambda sym, refresh=False: {
            "symbol": sym, "price_prec": 3, "qty_prec": 2, "mintick": 0.001, "min_qty": 0.01, "min_usdt": 2.0
        },
    )
    monkeypatch.setattr(
        market_specs,
        "get_live_commission_rates",
        lambda mode="live", refresh=False: {"taker_pct": 0.05, "maker_pct": 0.02, "source": "mock"},
    )


def _make_htf(start_ts: int, n_1h: int = 80, n_4h: int = 30, trend: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    ts_1h = start_ts + np.arange(n_1h, dtype=np.int64) * 3_600_000
    c_1h = np.linspace(90.0, 110.0, n_1h) if trend else (100.0 + np.sin(np.arange(n_1h) * 0.9) * 1.5)
    df_1h = pd.DataFrame({
        "ts": ts_1h, "open": c_1h - 0.1, "high": c_1h + 0.5, "low": c_1h - 0.5,
        "close": c_1h, "volume": np.full(n_1h, 5000.0),
    })
    ts_4h = start_ts + np.arange(n_4h, dtype=np.int64) * 14_400_000
    c_4h = np.linspace(90.0, 110.0, n_4h) if trend else (100.0 + np.sin(np.arange(n_4h) * 1.3) * 1.5)
    df_4h = pd.DataFrame({
        "ts": ts_4h, "open": c_4h - 0.1, "high": c_4h + 0.6, "low": c_4h - 0.6,
        "close": c_4h, "volume": np.full(n_4h, 10000.0),
    })
    return df_1h, df_4h


def _make_base_15m(n_bars: int = 260, base_px: float = 100.0, step_px: float = 0.5, start_ts: int = 1_700_000_000_000) -> pd.DataFrame:
    ts = start_ts + np.arange(n_bars, dtype=np.int64) * 900_000
    c = base_px + np.sin(np.arange(n_bars) * 0.3) * step_px
    o = np.roll(c, 1)
    o[0] = c[0]
    h = np.maximum(o, c) + 0.4
    l = np.minimum(o, c) - 0.4
    v = np.full(n_bars, 1000.0)
    return pd.DataFrame({"ts": ts, "open": o, "high": h, "low": l, "close": c, "volume": v})


def test_ifvg_bullish_bearish_and_zero_lookahead():
    cfg = _base_config()
    cfg["early_catcher"] = {
        "sweep_lookback": 16,
        "min_fvg_atr": 0.20,
        "invert_window": 3,
        "min_body_ratio": 0.45,
        "sl_buffer_atr": 0.15,
    }

    # Bullish IFVG: sweep below 16-bar swing low + bearish FVG + decisive close above fvg_hi
    df_bull = _make_base_15m(80, base_px=100.0, step_px=0.2)
    df_bull.loc[20:39, ["open", "high", "low", "close"]] = 100.0
    df_bull.loc[20:39, "high"] = 100.3
    df_bull.loc[20:39, "low"] = 99.7
    # Bar 40: candle i-2 of bearish FVG (low = 99.6)
    df_bull.loc[40] = [df_bull.loc[40, "ts"], 99.8, 100.0, 99.6, 99.7, 1000.0]
    # Bar 41: sweeps below 99.7 (low = 97.5) and displaces down
    df_bull.loc[41] = [df_bull.loc[41, "ts"], 99.7, 99.8, 97.5, 97.8, 2000.0]
    # Bar 42: completes bearish FVG [h[42]=98.5, l[40]=99.6] (gap = 1.1 > 0.20*ATR)
    df_bull.loc[42] = [df_bull.loc[42, "ts"], 97.8, 98.5, 97.6, 98.2, 1500.0]
    # Bar 43: decisive bullish inversion close above 99.6 with body/range >= 0.45
    df_bull.loc[43] = [df_bull.loc[43, "ts"], 98.3, 100.4, 98.2, 100.2, 2200.0]

    sigs_bull = strategies.generate_early_ifvg_signals(df_bull, cfg, start_i=25)
    assert sigs_bull[43] is not None
    assert sigs_bull[43]["side"] == "LONG"
    assert sigs_bull[43]["trig"] == "IFVG"
    assert sigs_bull[43]["sl"] < 97.5
    assert sigs_bull[43]["limit_px"] == pytest.approx(99.6)

    # Zero lookahead check: crashing bars after 43 must not affect signals <= 43
    df_wild = df_bull.copy()
    df_wild.loc[44:, ["open", "high", "low", "close"]] *= 0.3
    sigs_wild = strategies.generate_early_ifvg_signals(df_wild, cfg, start_i=25)
    assert sigs_wild[:44] == sigs_bull[:44]

    # Bearish IFVG: sweep above 16-bar swing high + bullish FVG + decisive close below fvg_lo
    df_bear = _make_base_15m(80, base_px=100.0, step_px=0.2)
    df_bear.loc[20:39, ["open", "high", "low", "close"]] = 100.0
    df_bear.loc[20:39, "high"] = 100.3
    df_bear.loc[20:39, "low"] = 99.7
    # Bar 40: high = 100.4
    df_bear.loc[40] = [df_bear.loc[40, "ts"], 100.1, 100.4, 100.0, 100.3, 1000.0]
    # Bar 41: sweeps above 100.3 (high = 102.5)
    df_bear.loc[41] = [df_bear.loc[41, "ts"], 100.3, 102.5, 100.2, 102.2, 2000.0]
    # Bar 42: completes bullish FVG [h[40]=100.4, l[42]=101.5]
    df_bear.loc[42] = [df_bear.loc[42, "ts"], 102.2, 102.4, 101.5, 101.8, 1500.0]
    # Bar 43: decisive bearish inversion close below 100.4
    df_bear.loc[43] = [df_bear.loc[43, "ts"], 101.7, 101.8, 99.6, 99.8, 2200.0]

    sigs_bear = strategies.generate_early_ifvg_signals(df_bear, cfg, start_i=25)
    assert sigs_bear[43] is not None
    assert sigs_bear[43]["side"] == "SHORT"
    assert sigs_bear[43]["sl"] > 102.5
    assert sigs_bear[43]["limit_px"] == pytest.approx(100.4)


def test_squeeze_ignition_detection():
    cfg = _base_config()
    cfg["early_catcher"] = {
        "squeeze_min_bars": 6,
        "squeeze_atr_hi": 25.0,
        "vol_mult": 1.8,
        "sqz_min_body_ratio": 0.50,
        "sl_mode": "mid",
        "sqz_sl_buffer_atr": 0.10,
    }
    df = _make_base_15m(240, base_px=100.0, step_px=8.0)
    # Wide trending swings on bars 0..199 with small bar ranges so bbDev > 1.5*kcAtr (not squeezed)
    df.loc[:199, "high"] = np.maximum(df.loc[:199, "open"], df.loc[:199, "close"]) + 0.1
    df.loc[:199, "low"] = np.minimum(df.loc[:199, "open"], df.loc[:199, "close"]) - 0.1
    # Bars 200..215: tight compression box [99.8, 100.2]
    df.loc[200:215, ["open", "close"]] = 100.0
    df.loc[200:215, "high"] = 100.2
    df.loc[200:215, "low"] = 99.8
    df.loc[200:215, "volume"] = 800.0
    # Bar 216: high-volume ignition breakout above 100.2 with strong body
    df.loc[216] = [df.loc[216, "ts"], 100.1, 102.2, 100.0, 102.0, 2500.0]

    sigs = strategies.generate_squeeze_ignition_signals(df, cfg, start_i=210)
    assert sigs[216] is not None
    assert sigs[216]["side"] == "LONG"
    assert sigs[216]["trig"] == "SQZ_IG"
    assert sigs[216]["limit_px"] == pytest.approx(100.2)
    assert sigs[216]["sl"] < 100.0


def test_maker_retest_fill_ttl_expiry_and_fee_calculation(monkeypatch):
    _mock_specs(monkeypatch)
    df = _make_base_15m(235, base_px=100.0, step_px=0.05)
    df_1h, df_4h = _make_htf(int(df["ts"].iloc[0]), trend=True)

    cfg = _base_config()
    cfg["strategy"]["name"] = "early_ifvg"
    cfg["risk"]["initial_capital"] = 100.0
    cfg["risk"]["sizing_mode"] = "fixed"
    cfg["risk"]["risk_usd"] = 10.0
    cfg["risk"]["margin_usd"] = 100.0
    cfg["risk"]["maker_tp"] = True
    cfg["risk"]["slip_ticks"] = 5
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["risk"]["fee_pct_side"] = 0.05
    cfg["risk"]["maker_fee_pct"] = 0.02
    cfg["risk"]["max_open_trades"] = 1
    cfg["early_catcher"] = {
        "entry_mode": "maker_retest",
        "retest_ttl_bars": 2,
        "max_fee_to_r_pct": 0.25,
        "time_stop_bars": 6,
    }

    # Case A: Retest fills at limit_px=100.0 on bar 216 (low=99.8 > SL=98.0), hits TP=103.2 on bar 217
    sig_stub = {
        "brain": "early_ifvg", "side": "LONG", "trig": "IFVG",
        "sl": 98.0, "rr_fixed": 1.6, "time_stop_bars": 6,
        "entry_mode": "maker_retest", "limit_px": 100.0,
        "retest_ttl_bars": 2, "max_fee_to_r_pct": 0.25, "is_rev": False,
    }
    sigs_a = [None] * len(df)
    sigs_a[215] = dict(sig_stub)
    monkeypatch.setattr(strategies, "generate_early_ifvg_signals", lambda *a, **kw: sigs_a)

    df_a = df.copy()
    df_a.loc[216, ["open", "high", "low", "close"]] = [100.5, 100.8, 99.8, 100.4]
    df_a.loc[217, ["open", "high", "low", "close"]] = [100.4, 103.5, 100.3, 103.4]
    res_a = backtester.run_backtest(df_a, df_1h, df_4h, cfg)
    assert res_a["n"] == 1
    assert res_a["signals_total"] == 1
    assert res_a["signals_filled"] == 1
    assert res_a["signal_fill_rate"] == 100.0
    # qty = 10 / 2 = 5.0; maker entry fee = 5*100*0.0002 = 0.10; maker TP fee = 5*103.2*0.0002 = 0.1032
    assert res_a["total_fees"] == pytest.approx(0.2032, abs=1e-4)

    # Case B: TTL expires when price stays above limit_px=100.0 for bars 216 and 217
    df_b = df.copy()
    df_b.loc[216:225, ["open", "high", "low", "close"]] = [101.0, 101.5, 100.5, 101.2]
    res_b = backtester.run_backtest(df_b, df_1h, df_4h, cfg)
    assert res_b["n"] == 0
    assert res_b["signals_total"] == 1
    assert res_b["signals_filled"] == 0
    assert res_b["signal_fill_rate"] == 0.0
    assert res_b["blocked"]["TTL Expired"] == 1

    # Case C: Fill bar itself also hits SL -> conservatively counts SL hit immediately
    df_c = df.copy()
    df_c.loc[216, ["open", "high", "low", "close"]] = [100.5, 103.8, 97.5, 98.5]
    res_c = backtester.run_backtest(df_c, df_1h, df_4h, cfg)
    assert res_c["n"] == 1
    assert res_c["wins"] == 0
    assert res_c["net"] < 0

    # Case D: Fill bar reaches TP (103.5 >= 103.2) without hitting SL, then next bar hits SL (98.0) -> same-bar TP MUST be disallowed
    df_d = df.copy()
    df_d.loc[216, ["open", "high", "low", "close"]] = [100.5, 103.5, 99.8, 100.2]
    df_d.loc[217, ["open", "high", "low", "close"]] = [100.2, 100.3, 97.8, 98.0]
    res_d = backtester.run_backtest(df_d, df_1h, df_4h, cfg)
    assert res_d["n"] == 1
    assert res_d["wins"] == 0
    assert res_d["net"] < 0

    # Case E: maker_fill_penetration_pct=0.10 requires trading 0.10% through limit (<= 99.90)
    cfg_pen = copy.deepcopy(cfg)
    cfg_pen["early_catcher"]["maker_fill_penetration_pct"] = 0.10
    df_e_miss = df.copy()
    df_e_miss.loc[216:220, ["open", "high", "low", "close"]] = [100.3, 100.8, 99.95, 100.4]
    res_e_miss = backtester.run_backtest(df_e_miss, df_1h, df_4h, cfg_pen)
    assert res_e_miss["signals_filled"] == 0
    df_e_hit = df.copy()
    df_e_hit.loc[216, ["open", "high", "low", "close"]] = [100.3, 100.6, 99.85, 100.4]
    df_e_hit.loc[217, ["open", "high", "low", "close"]] = [100.4, 103.5, 100.3, 103.4]
    res_e_hit = backtester.run_backtest(df_e_hit, df_1h, df_4h, cfg_pen)
    assert res_e_hit["signals_filled"] == 1
    assert res_e_hit["wins"] == 1


def test_fee_gate_and_hard_6_bar_time_stop(monkeypatch):
    _mock_specs(monkeypatch)
    df = _make_base_15m(235, base_px=100.0, step_px=0.05)
    df_1h, df_4h = _make_htf(int(df["ts"].iloc[0]), trend=True)

    cfg = _base_config()
    cfg["strategy"]["name"] = "early_ifvg"
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["risk"]["fee_pct_side"] = 0.05
    cfg["risk"]["maker_fee_pct"] = 0.02
    cfg["risk"]["maker_tp"] = True
    cfg["risk"]["slip_ticks"] = 0
    cfg["early_catcher"] = {
        "entry_mode": "taker",
        "max_fee_to_r_pct": 0.10,
        "time_stop_bars": 6,
    }

    # 1. Ultra-tight stop (0.30% -> 0.07% / 0.30% = 0.233 > 0.10) rejected by FeeGate
    sigs_tight = [None] * len(df)
    sigs_tight[215] = {
        "brain": "early_ifvg", "side": "LONG", "trig": "IFVG",
        "sl": float(df.loc[215, "close"]) * 0.997, "rr_fixed": 1.6, "time_stop_bars": 6,
        "entry_mode": "taker", "limit_px": float(df.loc[215, "close"]),
        "retest_ttl_bars": 2, "max_fee_to_r_pct": 0.10, "is_rev": False,
    }
    monkeypatch.setattr(strategies, "generate_early_ifvg_signals", lambda *a, **kw: sigs_tight)
    res_tight = backtester.run_backtest(df, df_1h, df_4h, cfg)
    assert res_tight["n"] == 0
    assert res_tight["blocked"]["FeeGate"] == 1

    # 2. Wide enough stop (2.0% -> 0.07% / 2.0% = 0.035 <= 0.10) enters at bar 216 open and exits at bar 221 close (6 bars)
    sigs_ok = [None] * len(df)
    sigs_ok[215] = {
        "brain": "early_ifvg", "side": "LONG", "trig": "IFVG",
        "sl": 98.0, "rr_fixed": 2.0, "time_stop_bars": 6,
        "entry_mode": "taker", "limit_px": 100.0,
        "retest_ttl_bars": 2, "max_fee_to_r_pct": 0.10, "is_rev": False,
    }
    monkeypatch.setattr(strategies, "generate_early_ifvg_signals", lambda *a, **kw: sigs_ok)
    df_flat = df.copy()
    df_flat.loc[216:220, ["open", "high", "low", "close"]] = [100.0, 100.5, 99.5, 100.2]
    df_flat.loc[221, ["open", "high", "low", "close"]] = [100.2, 100.5, 99.5, 101.0]
    res_ts = backtester.run_backtest(df_flat, df_1h, df_4h, cfg)
    assert res_ts["n"] == 1
    assert res_ts["wins"] == 1
    assert res_ts["autopsy"]["CLEAN_TP"] == 0  # closed via TIME stop, not TP


def test_alt_btc_rs_alignment_zero_lookahead_and_btc_bypass():
    ts = 1_700_000_000_000 + np.arange(40, dtype=np.int64) * 900_000
    alt_c = np.linspace(100.0, 120.0, 40)
    btc_c = np.full(40, 50000.0)
    df_btc = pd.DataFrame({"ts": ts, "close": btc_c})

    l_ok, s_ok = strategies.align_btc_15m_rs(ts, alt_c, df_btc, rs_lookback=8, symbol="SOL-USDT")
    assert bool(l_ok[-1]) is True
    assert bool(s_ok[-1]) is False

    # Mutate BTC prices after cut=25 -> outputs [:25] must remain identical (zero lookahead)
    df_btc_wild = df_btc.copy()
    df_btc_wild.loc[25:, "close"] *= 0.2
    l_wild, s_wild = strategies.align_btc_15m_rs(ts, alt_c, df_btc_wild, rs_lookback=8, symbol="SOL-USDT")
    assert np.array_equal(l_ok[:25], l_wild[:25])
    assert np.array_equal(s_ok[:25], s_wild[:25])

    # Auto-bypass when testing BTC-USDT itself
    l_btc, s_btc = strategies.align_btc_15m_rs(ts, btc_c, df_btc, rs_lookback=8, symbol="BTC-USDT")
    assert bool(np.all(l_btc)) and bool(np.all(s_btc))


def test_two_brain_routing_and_unified_positions(monkeypatch):
    _mock_specs(monkeypatch)
    df = _make_base_15m(260, base_px=100.0, step_px=0.2)
    df_1h, df_4h = _make_htf(int(df["ts"].iloc[0]), trend=True)

    # Mock regime sequence: first half TREND, second half CHOP
    reg_arr = np.array(["TREND"] * 230 + ["CHOP"] * 30, dtype=object)
    monkeypatch.setattr(
        regime,
        "align_regime_to_15m",
        lambda ts_15m, df4, rcfg=None: (reg_arr, np.full(len(ts_15m), 25.0), np.full(len(ts_15m), 0.3)),
    )

    # Inject one Early Catcher signal during TREND (bar 220 -> must be IGNORED by two_brain)
    # and one during CHOP (bar 235 -> must EXECUTE via early_ifvg)
    ec_sigs = [None] * len(df)
    ec_sigs[220] = {
        "brain": "early_ifvg", "side": "LONG", "trig": "IFVG",
        "sl": 98.0, "rr_fixed": 1.6, "time_stop_bars": 6,
        "entry_mode": "taker", "limit_px": 100.0,
        "retest_ttl_bars": 2, "max_fee_to_r_pct": 0.25, "is_rev": False,
    }
    ec_sigs[235] = dict(ec_sigs[220])
    monkeypatch.setattr(strategies, "generate_early_ifvg_signals", lambda *a, **kw: ec_sigs)

    cfg = _base_config()
    cfg["strategy"]["name"] = "two_brain"
    cfg["strategy"]["min_score"] = 9  # suppress v6.1 noise except if desired, verify routing
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["risk"]["max_open_trades"] = 1
    cfg["early_catcher"] = {"early_brain": "early_ifvg", "entry_mode": "taker", "max_fee_to_r_pct": 0.25, "time_stop_bars": 6}

    df.loc[236:241, ["open", "high", "low", "close"]] = [100.0, 100.5, 99.5, 100.4]
    res = backtester.run_backtest(df, df_1h, df_4h, cfg)
    assert res["strategy_name"] == "two_brain"
    assert "early_ifvg" in res["by_brain"]
    assert res["by_brain"]["early_ifvg"]["n"] == 1
    assert res["n"] == sum(b["n"] for b in res["by_brain"].values())

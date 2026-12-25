import copy
import csv
import json
import os
import threading
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

import backtester
import bingx_api
import execution
import market_specs
import sweep
import telegram_bot
import tracker


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _base_config() -> dict:
    with open(os.path.join(BASE_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _patch_tracker_files(monkeypatch, tmp_path):
    trades_path = tmp_path / "trades.csv"
    shadow_path = tmp_path / "shadow_signals.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(trades_path))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(shadow_path))
    tracker._MISSING_POS_CONFIRM.clear()
    return trades_path, shadow_path


def _sample_sig(side: str = "LONG", risk_usd: float = 3.0) -> dict:
    return {
        "side": side,
        "score": 7,
        "triggers": "PB",
        "entry": 100.0,
        "sl": 98.0 if side == "LONG" else 102.0,
        "tp1": 104.0 if side == "LONG" else 96.0,
        "tp2": 104.0 if side == "LONG" else 96.0,
        "sl_pct": 2.0,
        "tp_pct": 4.0,
        "qty": risk_usd / 2.0,
        "risk_usd": risk_usd,
        "reward_usd": risk_usd * 2.0,
        "cost_pct": 5.0,
        "exit_mode": "Fixed R:R",
        "atr": 1.0,
    }


def test_paginated_klines_stitching_dedup_and_forming_bar(monkeypatch):
    bar_ms = 900_000
    now_ms = int(time.time() * 1000)
    forming_ts = (now_ms // bar_ms) * bar_ms
    closed_latest = forming_ts - bar_ms

    total_closed = 11_500  # >100d (9,600 bars)
    all_ts = [closed_latest - (total_closed - 1 - i) * bar_ms for i in range(total_closed)] + [forming_ts]

    seen_params = []
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    def fake_get(url, params=None, timeout=15):
        seen_params.append((url, dict(params or {})))
        end_t = params.get("endTime")
        limit = int(params.get("limit", 1000))
        eligible = [t for t in all_ts if (end_t is None or t <= int(end_t))]
        chunk_ts = eligible[-limit:]
        # Inject an overlapping duplicate timestamp across chunk boundary
        if chunk_ts and end_t is not None and len(chunk_ts) > 2:
            chunk_ts = [chunk_ts[0]] + chunk_ts
        data = [
            {
                "time": t,
                "open": "100.0",
                "high": "101.0",
                "low": "99.0",
                "close": "100.5",
                "volume": "500.0",
            }
            for t in chunk_ts
        ]

        class Resp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"code": 0, "data": data}

        return Resp()

    monkeypatch.setattr(bingx_api.requests, "get", fake_get)
    df = bingx_api.fetch_klines_paginated(
        "SOL-USDT",
        "15m",
        total_bars=11_500,
        api_cfg={"request_spacing_sec": 0.1, "backfill_binance": False},
    )

    assert len(df) == 11_500
    assert df["ts"].is_monotonic_increasing
    assert df["ts"].is_unique
    assert int(df["ts"].iloc[-1]) == closed_latest
    assert forming_ts not in set(df["ts"])
    assert len(seen_params) >= 12
    assert all("/openApi/swap/v3/quote/klines" in u for u, _ in seen_params)
    assert len(sleeps) >= 11


def test_sweep_no_baseline_isolation():
    cfg = _base_config()
    v61_path = os.path.join(BASE_DIR, "v61_fixed.json")

    args_with = SimpleNamespace(
        mode="wf", grid=v61_path, configs=[], override=[], symbol="", no_baseline=False
    )
    jobs_with = sweep.build_jobs(cfg, args_with)
    assert len(jobs_with) == 2
    assert jobs_with[0][0] == "BASELINE"

    args_no = SimpleNamespace(
        mode="wf", grid=v61_path, configs=[], override=[], symbol="", no_baseline=True
    )
    jobs_no = sweep.build_jobs(cfg, args_no)
    assert len(jobs_no) == 1
    assert "BASELINE" not in jobs_no[0][0]
    assert jobs_no[0][1]["regime"]["chop_mode"] == "half_size"
    assert jobs_no[0][1]["strategy"]["mem_bars"] == 0

    args_grid_no = SimpleNamespace(
        mode="grid", grid=v61_path, configs=[], override=[], symbol="", no_baseline=True
    )
    jobs_grid_no = sweep.build_jobs(cfg, args_grid_no)
    assert len(jobs_grid_no) == 1
    assert not jobs_grid_no[0][0].startswith("BASELINE")


def test_floating_equity_dd_vs_closed_balance_dd(monkeypatch):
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
        lambda mode="live", refresh=False: {"taker_pct": 0.0, "maker_pct": 0.0, "source": "mock"},
    )

    cfg = _base_config()
    cfg["risk"]["initial_capital"] = 100.0
    cfg["risk"]["sizing_mode"] = "fixed"
    cfg["risk"]["risk_usd"] = 10.0
    cfg["risk"]["margin_usd"] = 100.0
    cfg["risk"]["leverage"] = 10
    cfg["risk"]["rr_fixed"] = 2.0
    cfg["risk"]["slip_ticks"] = 0
    cfg["risk"]["fee_pct_side"] = 0.0
    cfg["risk"]["maker_fee_pct"] = 0.0
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["risk"]["use_cost_filter"] = False
    cfg["risk"]["max_stop_pct"] = 10.0
    cfg["risk"]["liq_safety"] = 0.9
    cfg["risk"]["max_open_trades"] = 1
    cfg["regime"]["chop_mode"] = "off"
    cfg["shock_and_ai"]["enabled"] = False
    cfg["strategy"]["enabled_triggers"] = ["PB"]
    cfg["strategy"]["min_score"] = 1
    cfg["strategy"]["mtf_mode"] = "Off"
    cfg["strategy"]["htf_rsi_max"] = 101.0
    cfg["strategy"]["atr_rank_lo"] = 0.0
    cfg["strategy"]["atr_rank_hi"] = 100.0
    cfg["strategy"]["stop_mode"] = "ATR"
    cfg["strategy"]["sl_mult"] = 1.0

    # Construct 230 15m bars: steady uptrend so PB fires on bar 215, dips intrabar on bar 216
    # to -0.8R floating (without hitting SL), then hits TP (+2R) on bar 218.
    n_15m = 230
    start_ts = 1_700_000_000_000
    ts_15m = start_ts + np.arange(n_15m, dtype=np.int64) * 900_000
    close = np.linspace(80.0, 100.0, n_15m)
    # Bar 214 closes below ema21, bar 215 rebounds above ema21 to trigger PB
    close[214] = 95.0
    close[215] = 100.0
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    open_[215] = 98.0
    high = np.maximum(open_, close) + 0.3
    low = np.minimum(open_, close) - 0.3
    vol = np.full(n_15m, 1000.0)

    # Bar 216: deep intrabar low without hitting SL (SL ~ 99.0 for ATR~1.0; set open/close=100, low=entry-0.8*dist)
    # Wait until we check exact ATR at 215, or ensure low[216] stays above SL while dipping sharply
    close[216] = 100.2
    open_[216] = 100.0
    high[216] = 100.4
    low[216] = 99.35  # safely above SL ~99.0, well below entry 100.0
    # Bar 217: move higher
    open_[217] = 100.2
    close[217] = 100.8
    high[217] = 101.0
    low[217] = 100.1
    # Bar 218: hits TP (+2R+)
    open_[218] = 100.8
    close[218] = 103.5
    high[218] = 104.5
    low[218] = 100.7
    # Keep flat after 218 so no second trade triggers
    close[219:] = 103.5
    open_[219:] = 103.5
    high[219:] = 103.6
    low[219:] = 103.4

    df_15m = pd.DataFrame({"ts": ts_15m, "open": open_, "high": high, "low": low, "close": close, "volume": vol})
    ts_1h = start_ts + np.arange(80, dtype=np.int64) * 3_600_000
    c_1h = np.linspace(80.2, 104.2, 80) + ((-1.0) ** np.arange(80)) * 0.25
    df_1h = pd.DataFrame({
        "ts": ts_1h,
        "open": c_1h - 0.1,
        "high": c_1h + 0.5,
        "low": c_1h - 0.5,
        "close": c_1h,
        "volume": np.full(80, 5000.0),
    })
    ts_4h = start_ts + np.arange(30, dtype=np.int64) * 14_400_000
    df_4h = pd.DataFrame({
        "ts": ts_4h,
        "open": np.linspace(80.0, 104.0, 30),
        "high": np.linspace(80.5, 104.5, 30),
        "low": np.linspace(79.5, 103.5, 30),
        "close": np.linspace(80.2, 104.2, 30),
        "volume": np.full(30, 10000.0),
    })

    res = backtester.run_backtest(df_15m, df_1h, df_4h, cfg)
    assert res["n"] >= 1
    assert res["net"] > 0
    assert res["max_dd_pct"] == 0.0
    assert res["max_eq_dd_pct"] > res["max_dd_pct"]
    assert "avg_adv_sel_1b_r" in res
    assert "avg_adv_sel_3b_r" in res


def test_adverse_selection_slippage_and_autopsy_formatting(monkeypatch, tmp_path):
    trades_path, _ = _patch_tracker_files(monkeypatch, tmp_path)

    # 1. Backward compatibility: seed legacy CSV without the 7 new columns
    legacy_cols = [c for c in tracker.COLUMNS if c not in (
        "regime_4h", "adx_4h", "er_4h", "adv_sel_1b_r", "adv_sel_3b_r", "planned_exit", "slip_r"
    )]
    with open(trades_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=legacy_cols)
        w.writeheader()
        w.writerow({
            "signal_id": "LEG_1", "timestamp_utc": "2026-12-20T00:00:00Z", "symbol": "SOL-USDT",
            "side": "LONG", "trigger": "PB", "score": "7", "entry": "100.0000", "init_sl": "98.0000",
            "sl": "98.0000", "tp1": "104.0000", "tp2": "104.0000", "qty": "1.5000", "risk_usd": "3.00",
            "exit_mode": "Fixed R:R", "status": "TP_HIT", "exit_price": "104.0000",
            "exit_time_utc": "2026-12-20T01:00:00Z", "pnl_usd": "6.00", "r_multiple": "2.00",
            "exec_mode": "vst", "setup_verdict": "SETUP_CLEAN_WIN", "exit_verdict": "BOT_TP_CLEAN",
        })

    # 2. Log a new trade in CHOP 4h regime and grade 1b/3b adverse selection + SL overshoot
    t0_ms = 1_766_200_000_000
    t0_ms = (t0_ms // 900_000) * 900_000
    sig_chop = _sample_sig("LONG", risk_usd=4.0)
    sig_chop["signal_id"] = "CHOP_SL_1"
    tracker.log_signal(
        sig_chop,
        "SOL-USDT",
        t0_ms,
        exec_mode="paper",
        ctx={"regime_state": "CHOP", "adx4": 14.2, "er4": 0.16, "adx15": 22.0, "rsi15": 55.0, "chop": 55.0, "atr_rank": 50.0},
    )

    # Bar +1 closes at 99.0 (-0.50R), Bar +2 at 99.5, Bar +3 closes at 98.4 (-0.80R), Bar +4 hits SL (98.0)
    bars = pd.DataFrame([
        {"ts": t0_ms,               "open": 100.0, "high": 100.2, "low": 99.8, "close": 100.0, "volume": 1000.0},
        {"ts": t0_ms + 900_000,     "open": 100.0, "high": 100.1, "low": 98.9, "close": 99.0,  "volume": 1000.0},
        {"ts": t0_ms + 2 * 900_000, "open": 99.0,  "high": 99.7,  "low": 98.8, "close": 99.5,  "volume": 1000.0},
        {"ts": t0_ms + 3 * 900_000, "open": 99.5,  "high": 99.6,  "low": 98.3, "close": 98.4,  "volume": 1000.0},
        {"ts": t0_ms + 4 * 900_000, "open": 98.4,  "high": 98.5,  "low": 97.5, "close": 97.8,  "volume": 1000.0},
    ])
    risk_cfg = {"fee_pct_side": 0.0, "fee_usd_side": 0.0, "slip_ticks": 0, "mintick": 0.001, "max_bars": 96}
    closed, _ = tracker.grade_open_trades("SOL-USDT", bars, risk_cfg)
    assert len(closed) == 1
    c_row = closed[0]
    assert c_row["regime_4h"] == "CHOP"
    assert float(c_row["adv_sel_1b_r"]) == pytest.approx(-0.5, abs=1e-3)
    assert float(c_row["adv_sel_3b_r"]) == pytest.approx(-0.8, abs=1e-3)
    assert float(c_row["planned_exit"]) == pytest.approx(98.0, abs=1e-4)
    assert float(c_row["slip_r"]) == pytest.approx(0.0, abs=1e-4)

    # 3. Log an exchange trade in TREND 4h regime and reconcile SL fill with -0.40R slippage overshoot
    t1_ms = t0_ms + 10 * 900_000
    sig_trend = _sample_sig("SHORT", risk_usd=4.0)
    sig_trend["signal_id"] = "TREND_SL_OV"
    tracker.log_signal(
        sig_trend,
        "BTC-USDT",
        t1_ms,
        exec_mode="vst",
        order_id="ENT_B1",
        sl_order_id="SL_B1",
        tp_order_id="TP_B1",
        entry_wall_ts_ms=t1_ms - 60_000,
        ctx={"regime_state": "TREND", "adx4": 31.5, "er4": 0.52},
    )
    # Also populate 1b/3b favorable adv_sel for SHORT (+0.50R, +1.00R)
    bars_btc = pd.DataFrame([
        {"ts": t1_ms,               "open": 100.0, "high": 100.1, "low": 99.8, "close": 100.0, "volume": 1000.0},
        {"ts": t1_ms + 900_000,     "open": 100.0, "high": 100.1, "low": 98.9, "close": 99.0,  "volume": 1000.0},
        {"ts": t1_ms + 2 * 900_000, "open": 99.0,  "high": 99.2,  "low": 98.4, "close": 98.5,  "volume": 1000.0},
        {"ts": t1_ms + 3 * 900_000, "open": 98.5,  "high": 98.6,  "low": 97.9, "close": 98.0,  "volume": 1000.0},
    ])
    tracker.grade_open_trades("BTC-USDT", bars_btc, risk_cfg)

    close_ms = int(time.time() * 1000)
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution, "get_position_history", lambda *a, **kw: {
        "ok": True, "code": 0, "data": [{
            "positionSide": "SHORT", "avgClosePrice": "102.8000", "realisedProfit": "-5.60", "closeTime": close_ms,
        }]
    })
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {
        "ok": True, "code": 0, "data": {"orders": [
            {"orderId": "SL_B1", "positionSide": "SHORT", "side": "BUY", "type": "STOP_MARKET", "status": "FILLED", "avgPrice": "102.8000", "updateTime": close_ms},
        ]}
    })
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda *a, **kw: [])
    monkeypatch.setattr(market_specs, "fetch_trade_realized_fees", lambda *a, **kw: {"ok": False})

    ex_closed = tracker.reconcile_exchange_trades("BTC-USDT", _base_config())
    assert len(ex_closed) == 1
    assert ex_closed[0]["regime_4h"] == "TREND"
    assert float(ex_closed[0]["planned_exit"]) == pytest.approx(102.0, abs=1e-4)
    # SHORT SL=102.0, fill=102.8, dist=2.0 -> -1*(102.8-102.0)/2.0 = -0.40R
    assert float(ex_closed[0]["slip_r"]) == pytest.approx(-0.4, abs=1e-4)

    # 4. Verify /autopsy report contains all 3 new compact sections
    report = tracker.compute_autopsy_report()
    assert "5. By 4h Regime:" in report
    assert "TREND" in report and "CHOP" in report
    assert "6. Slippage Audit:" in report
    assert "Overshoots (&gt;0.25R): <b>1</b>" in report
    assert "7. Post-Fill Adverse Selection (1b/3b R):" in report
    assert "PB" in report


def test_portfolio_risk_caps_and_pair_config_overrides(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    cfg = _base_config()
    cfg["pairs"] = {
        "SOL-USDT": {"mode": "vst", "strategy": "v6.1"},
        "BTC-USDT": {"mode": "vst", "strategy": "v6.1", "risk_pct": 2.0, "rr_fixed": 2.5},
        "ETH-USDT": {"mode": "shadow", "strategy": "v6.1", "min_score": 7},
    }
    cfg["risk"]["max_portfolio_risk_pct"] = 6.0
    cfg["risk"]["max_total_open_positions"] = 2

    btc_cfg = tracker.get_pair_config(cfg, "BTC-USDT")
    assert btc_cfg["execution"]["enabled"] is True
    assert btc_cfg["execution"]["mode"] == "vst"
    assert btc_cfg["risk"]["risk_pct"] == 2.0
    assert btc_cfg["risk"]["rr_fixed"] == 2.5

    eth_cfg = tracker.get_pair_config(cfg, "ETH-USDT")
    assert eth_cfg["execution"]["enabled"] is False
    assert eth_cfg["strategy"]["min_score"] == 7

    # Log open trade on SOL-USDT risking $3.50 on $100 equity (3.5%)
    now_ms = int(time.time() * 1000)
    tracker.log_signal(_sample_sig("LONG", risk_usd=3.5), "SOL-USDT", now_ms, exec_mode="vst", order_id="S1")

    # BTC-USDT wanting $3.00 risk (3.5 + 3.0 = 6.5% > 6.0%) -> blocked!
    ok1, r1 = tracker.check_portfolio_risk_caps(_sample_sig("LONG", risk_usd=3.0), "BTC-USDT", cfg, equity=100.0)
    assert ok1 is False
    assert "Portfolio risk cap" in r1

    # BTC-USDT wanting $2.00 risk (3.5 + 2.0 = 5.5% <= 6.0%) -> allowed!
    ok2, _ = tracker.check_portfolio_risk_caps(_sample_sig("LONG", risk_usd=2.0), "BTC-USDT", cfg, equity=100.0)
    assert ok2 is True

    # Add BTC-USDT open position -> now 2 total open positions across 2 pairs
    tracker.log_signal(_sample_sig("SHORT", risk_usd=2.0), "BTC-USDT", now_ms + 1000, exec_mode="vst", order_id="B1")

    # ETH-USDT wanting $0.50 risk (total 6.0% ok, but 2/2 max_total_open_positions) -> blocked!
    ok3, r3 = tracker.check_portfolio_risk_caps(_sample_sig("LONG", risk_usd=0.5), "ETH-USDT", cfg, equity=100.0)
    assert ok3 is False
    assert "max open positions" in r3


def test_telegram_pair_add_mode_guards_and_nonblocking_worker(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    monkeypatch.setattr(market_specs, "CACHE_DIR", str(tmp_path / "bt_cache"))
    monkeypatch.setattr(telegram_bot, "TELEGRAM_TOKEN", "tok")
    monkeypatch.setattr(telegram_bot, "TELEGRAM_CHAT_ID", "123")
    monkeypatch.setattr(telegram_bot, "edit_telegram", lambda *a, **kw: None)
    monkeypatch.setattr(telegram_bot, "answer_callback", lambda *a, **kw: None)

    sent_msgs = []
    monkeypatch.setattr(
        telegram_bot,
        "send_telegram",
        lambda msg, reply_markup=None, state=None: sent_msgs.append((msg, reply_markup)) or 1,
    )

    cfg = _base_config()
    cfg.get("pairs", {}).pop("HYPE-USDT", None)
    state = {"last_update_id": 0, "tracked_msg_ids": [], "pending_ai_signals": {}, "paused": False, "equity": 100.0}

    # Route requests.get by URL (since market_specs and telegram_bot share the requests module)
    pending_updates = []

    class FakeUpdResp:
        def __init__(self, result):
            self._r = result

        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": True, "result": self._r}

    def fake_requests_get(url, params=None, timeout=12, **kwargs):
        if "contracts" in url:
            class Resp:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {
                        "code": 0,
                        "data": [
                            {
                                "symbol": "HYPE-USDT",
                                "pricePrecision": 3,
                                "quantityPrecision": 4,
                                "tradeMinQuantity": 0.0288,
                                "tradeMinUSDT": 2.0,
                                "status": 1,
                                "apiStateOpen": "true",
                            },
                            {
                                "symbol": "DEAD-USDT",
                                "pricePrecision": 3,
                                "quantityPrecision": 2,
                                "tradeMinQuantity": 0.1,
                                "tradeMinUSDT": 2.0,
                                "status": 0,
                                "apiStateOpen": "false",
                            },
                        ],
                    }

            return Resp()
        return FakeUpdResp(list(pending_updates))

    monkeypatch.setattr(telegram_bot.requests, "get", fake_requests_get)

    # 1. /pair add HYPE-USDT -> succeeds in SHADOW mode
    pending_updates[:] = [{
        "update_id": 1,
        "message": {"message_id": 10, "chat": {"id": 123}, "text": "/pair add HYPE-USDT"},
    }]
    cfg_chg, _ = telegram_bot.process_commands(cfg, state)
    assert cfg_chg is True
    assert cfg["pairs"]["HYPE-USDT"]["mode"] == "shadow"
    assert "SHADOW" in sent_msgs[-1][0]

    # 2. /pair add FAKE-USDT (unlisted) and DEAD-USDT (offline) -> rejected cleanly
    pending_updates[:] = [
        {"update_id": 2, "message": {"message_id": 11, "chat": {"id": 123}, "text": "/pair add FAKE-USDT"}},
        {"update_id": 3, "message": {"message_id": 12, "chat": {"id": 123}, "text": "/pair add DEAD-USDT"}},
    ]
    cfg_chg2, _ = telegram_bot.process_commands(cfg, state)
    assert cfg_chg2 is False
    assert "FAKE-USDT" not in cfg["pairs"]
    assert "DEAD-USDT" not in cfg["pairs"]
    assert "109418" in sent_msgs[-2][0]
    assert "109419" in sent_msgs[-1][0]

    # 3. /pair mode SOL-USDT off refused when open exchange trade exists
    now_ms = int(time.time() * 1000)
    tracker.log_signal(_sample_sig("LONG", risk_usd=3.0), "SOL-USDT", now_ms, exec_mode="vst", order_id="OPEN_SOL")
    pending_updates[:] = [{
        "update_id": 4,
        "message": {"message_id": 13, "chat": {"id": 123}, "text": "/pair mode SOL-USDT off"},
    }]
    cfg_chg3, _ = telegram_bot.process_commands(cfg, state)
    assert cfg_chg3 is False
    assert cfg["pairs"]["SOL-USDT"]["mode"] == "vst"
    assert "Refused" in sent_msgs[-1][0]

    # 4. Non-blocking /pair test worker + concurrency lock
    gate = threading.Event()
    df_stub = pd.DataFrame({
        "ts": 1_700_000_000_000 + np.arange(300, dtype=np.int64) * 900_000,
        "open": np.full(300, 10.0), "high": np.full(300, 10.2),
        "low": np.full(300, 9.8), "close": np.full(300, 10.1), "volume": np.full(300, 1000.0),
    })

    def slow_load(*a, **kw):
        gate.wait(timeout=2.0)
        return (df_stub, df_stub, df_stub, None)

    monkeypatch.setattr(sweep, "load_dataset", slow_load)
    monkeypatch.setattr(sweep, "_slice_walk_forward", lambda *a, **kw: ((df_stub, df_stub, df_stub, None), (df_stub, df_stub, df_stub, None)))
    monkeypatch.setattr(backtester, "run_backtest", lambda *a, **kw: {
        "n": 12, "wins": 8, "wr": 66.7, "pf": 2.15, "exp_r": 0.55, "net": 18.4,
        "max_dd_pct": 4.2, "max_eq_dd_pct": 6.8,
        "avg_adv_sel_1b_r": 0.12, "avg_adv_sel_3b_r": 0.28, "total_fees": 1.75,
    })

    pending_updates[:] = [
        {"update_id": 5, "message": {"message_id": 14, "chat": {"id": 123}, "text": "/pair test HYPE-USDT days=150 risk=3.0 rr=2.0 mem=0"}},
        {"update_id": 6, "message": {"message_id": 15, "chat": {"id": 123}, "text": "/pair test SOL-USDT days=150"}},
    ]
    t0 = time.time()
    telegram_bot.process_commands(cfg, state)
    elapsed = time.time() - t0
    assert elapsed < 0.5  # Returned immediately without blocking!
    assert "Started 150d backtest" in sent_msgs[-2][0]
    assert "already running" in sent_msgs[-1][0]

    gate.set()
    worker_thread = telegram_bot._PAIR_TEST_STATE.get("thread")
    if worker_thread is not None:
        worker_thread.join(timeout=3.0)
    assert telegram_bot._PAIR_TEST_STATE["running"] is False
    assert "Backtest Scorecard — HYPE-USDT" in sent_msgs[-1][0]
    assert "Floating Eq DD" in sent_msgs[-1][0]
    assert "Avg Adv Sel" in sent_msgs[-1][0]

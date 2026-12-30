import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import requests

import backtester
import bingx_api
import main
import market_specs
import sweep
import telegram_bot
import tracker


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _base_config() -> dict:
    with open(os.path.join(BASE_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _make_bars(n: int, bar_ms: int, start_ms: int = 1_750_000_000_000, px0: float = 100.0, step: float = 0.05) -> pd.DataFrame:
    ts = start_ms + np.arange(n, dtype=np.int64) * bar_ms
    closes = px0 + np.arange(n, dtype=float) * step
    opens = closes - step * 0.5
    highs = closes + 0.6
    lows = opens - 0.6
    vols = np.full(n, 2000.0)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


class _FakeResp:
    def __init__(self, payload, status_code=200):
        self._p = payload
        self.status_code = status_code
        self.ok = 200 <= status_code < 300

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._p


# ---------------------------------------------------------------------------
# 1. 180-day Binance backfill stitching (<9000 bars cap!) + .cache/klines/
# ---------------------------------------------------------------------------

def test_180d_binance_backfill_stitch_and_disk_cache(monkeypatch, tmp_path):
    cache_dir = tmp_path / ".cache" / "klines"
    monkeypatch.setattr(bingx_api, "KLINE_DISK_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(bingx_api.time, "sleep", lambda _: None)

    bar_ms = 900_000
    now_ms = int(time.time() * 1000)
    # Simulate BingX stopping short at 150 bars (e.g. ~8,900 bars / 93d in live!)
    bingx_start = now_ms - 151 * bar_ms
    bingx_rows = [
        {"time": bingx_start + k * bar_ms, "open": "100.0", "high": "101.0", "low": "99.0", "close": "100.2", "volume": "500"}
        for k in range(150)
    ]
    # Simulate Binance supplying 160 strictly older bars + 5 overlapping bars (must dedupe!)
    bin_start = bingx_start - 155 * bar_ms
    bin_rows = [
        [bin_start + k * bar_ms, "99.8", "100.8", "98.8", "100.0", "600"]
        for k in range(160)
    ]

    calls = {"bingx": 0, "binance": 0, "bingx_limits": [], "bin_limit": None}

    def fake_get(url, params=None, timeout=15):
        if "bingx.com" in url:
            calls["bingx"] += 1
            calls["bingx_limits"].append(params.get("limit"))
            if params.get("endTime") is not None:
                return _FakeResp({"code": 0, "data": []})  # hit BingX history wall
            return _FakeResp({"code": 0, "data": bingx_rows})
        if "fapi.binance.com" in url:
            calls["binance"] += 1
            calls["bin_limit"] = params.get("limit")
            assert params.get("symbol") == "HYPEUSDT"
            return _FakeResp(bin_rows)
        return _FakeResp({}, status_code=404)

    monkeypatch.setattr(requests, "get", fake_get)

    df = bingx_api.fetch_klines_paginated(
        "HYPE-USDT", "15m", total_bars=300,
        api_cfg={"request_spacing_sec": 0.0, "backfill_binance": True},
        use_disk_cache=True, cache_ttl_sec=21600,
    )
    assert calls["bingx_limits"][0] == 301  # up to 1440 allowed
    assert calls["binance"] >= 1
    assert len(df) == 300
    assert df["ts"].is_monotonic_increasing
    assert df["ts"].is_unique

    # Second call hits .cache/klines/ with zero network calls!
    b_before, n_before = calls["bingx"], calls["binance"]
    df_cached = bingx_api.fetch_klines_paginated(
        "HYPE-USDT", "15m", total_bars=300,
        api_cfg={"request_spacing_sec": 0.0, "backfill_binance": True},
        use_disk_cache=True, cache_ttl_sec=21600,
    )
    assert calls["bingx"] == b_before and calls["binance"] == n_before
    assert len(df_cached) == 300
    assert bingx_api._to_binance_symbol("1000PEPE-USDT") == "1000PEPEUSDT"
    assert bingx_api._to_binance_symbol("HYPE-USDT") == "HYPEUSDT"


# ---------------------------------------------------------------------------
# 2. exec_tf="1h" zero-lookahead 4h / 1d alignment in backtester.py
# ---------------------------------------------------------------------------

def test_backtester_1h_exec_tf_zero_lookahead(monkeypatch):
    monkeypatch.setattr(market_specs, "get_contract_spec", lambda sym, refresh=False: {"mintick": 0.01, "min_qty": 0.01, "price_prec": 2, "qty_prec": 2})
    cfg = _base_config()
    cfg["exec_tf"] = "1h"
    cfg["strategy"]["name"] = "v6.1"
    cfg["strategy"]["exec_tf"] = "1h"
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["timeframes"] = {"entry": "1h", "htf_1": "4h", "htf_2": "1d"}

    start = 1_750_000_000_000
    df_1h = _make_bars(400, 3_600_000, start_ms=start)
    df_4h = _make_bars(120, 14_400_000, start_ms=start)
    df_1d = _make_bars(40, 86_400_000, start_ms=start)

    res_a = backtester.run_backtest(df_1h, df_4h, df_1d, cfg)
    # Mutate strictly future 4h/1d bars (> bar 300) and verify truncated run is identical
    cutoff_ts = int(df_1h["ts"].iloc[300]) + 3_600_000
    df_4h_mut = df_4h.copy()
    df_1d_mut = df_1d.copy()
    df_4h_mut.loc[df_4h_mut["ts"] + 14_400_000 > cutoff_ts, ["open", "high", "low", "close"]] *= 5.0
    df_1d_mut.loc[df_1d_mut["ts"] + 86_400_000 > cutoff_ts, ["open", "high", "low", "close"]] *= 5.0

    r_orig = backtester.run_backtest(df_1h.iloc[:301].reset_index(drop=True), df_4h, df_1d, cfg)
    r_mut = backtester.run_backtest(df_1h.iloc[:301].reset_index(drop=True), df_4h_mut, df_1d_mut, cfg)
    assert r_orig["n"] == r_mut["n"]
    assert r_orig["net"] == pytest.approx(r_mut["net"])
    assert res_a["n"] >= 0


# ---------------------------------------------------------------------------
# 3. main.py scheduling: 1h pairs only on hour close; 15m pairs every 15m
# ---------------------------------------------------------------------------

def test_main_scheduling_1h_only_on_hour_close(monkeypatch, tmp_path):
    cfg = _base_config()
    cfg["execution"]["enabled"] = False
    cfg["shock_and_ai"]["enabled"] = False
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["pairs"] = {
        "SOL-USDT": {"mode": "shadow", "strategy": "v6.1", "exec_tf": "15m"},
        "BTC-USDT": {"mode": "shadow", "strategy": "v6.1", "exec_tf": "1h"},
    }
    cfg_path = tmp_path / "config.json"
    st_path = tmp_path / "bot_state.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setattr(tracker, "TRADES_FILE", str(tmp_path / "trades.csv"))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(tmp_path / "shadow.csv"))
    monkeypatch.setattr(main, "CONFIG_FILE", str(cfg_path))
    monkeypatch.setattr(main, "STATE_FILE", str(st_path))
    monkeypatch.setattr(main.telegram_bot, "process_commands", lambda c, s: (False, False))
    monkeypatch.setattr(main.telegram_bot, "send_telegram", lambda *a, **k: None)
    monkeypatch.setattr(main.ai_analyst, "check_macro_defense", lambda c: {"warning": False, "active": False, "event": "", "mins_to_event": None})
    monkeypatch.setattr(main.intel_feed, "maybe_refresh_intel_async", lambda *a, **k: None)
    monkeypatch.setattr(main.time, "sleep", lambda _: None)

    fetched = []
    df_15 = _make_bars(240, 900_000)
    df_1h = _make_bars(240, 3_600_000)
    df_4h = _make_bars(120, 14_400_000)
    df_1d = _make_bars(80, 86_400_000)

    def fake_fetch(sym, tf, lim=300, api_cfg=None):
        fetched.append((sym, tf))
        return {"15m": df_15, "1h": df_1h, "4h": df_4h, "1d": df_1d}[tf]

    monkeypatch.setattr(main.bingx_api, "fetch_klines", fake_fetch)
    monkeypatch.setattr(main.indicators, "evaluate_bar", lambda *a, **k: {"signal": None, "reason": "no sig", "context": {"price": 100.0, "atr_rank": 50.0}})

    # At 12:15 UTC -> ONLY 15m SOL-USDT scanned; 1h BTC-USDT skipped!
    main.run_once(now_utc=datetime(2026, 12, 30, 12, 15, 3, tzinfo=timezone.utc))
    assert any(s == "SOL-USDT" for s, _ in fetched)
    assert not any(s == "BTC-USDT" for s, _ in fetched)

    # At 13:00 UTC -> BOTH 15m SOL-USDT and 1h BTC-USDT (with 4h/1d HTFs) scanned!
    fetched.clear()
    main.run_once(now_utc=datetime(2026, 12, 30, 13, 0, 3, tzinfo=timezone.utc))
    assert ("BTC-USDT", "1h") in fetched
    assert ("BTC-USDT", "4h") in fetched
    assert ("BTC-USDT", "1d") in fetched


# ---------------------------------------------------------------------------
# 4. tracker.py exec_tf time_stop_bars / retest_ttl_bars scaling (1h vs 15m)
# ---------------------------------------------------------------------------

def test_tracker_exec_tf_time_stop_and_ttl_scaling(monkeypatch, tmp_path):
    tr_path = tmp_path / "trades.csv"
    sh_path = tmp_path / "shadow.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(tr_path))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(sh_path))

    cfg = _base_config()
    cfg["pairs"]["BTC-USDT"] = {"mode": "shadow", "strategy": "squeeze_ignition", "exec_tf": "1h", "params": {"time_stop_bars": 6}}
    btc_cfg = tracker.get_pair_config(cfg, "BTC-USDT")
    assert btc_cfg["exec_tf"] == "1h"
    assert btc_cfg["timeframes"] == {"entry": "1h", "htf_1": "4h", "htf_2": "1d"}
    assert btc_cfg["risk"]["exec_tf"] == "1h"

    t0 = 1_760_000_000_000
    sig_1h = {
        "signal_id": "BTC_1H_TS", "side": "LONG", "score": 8, "triggers": "SQZ_IG",
        "entry": 100.0, "sl": 95.0, "tp1": 109.0, "tp2": 109.0,
        "sl_pct": 5.0, "tp_pct": 9.0, "qty": 0.6, "risk_usd": 3.0,
        "exit_mode": "Fixed R:R", "atr": 1.2, "time_stop_bars": 6, "exec_tf": "1h",
    }
    tracker.log_signal(sig_1h, "BTC-USDT", t0, exec_mode="paper", ctx={"exec_tf": "1h"})
    row0 = tracker._read_rows(str(tr_path))[0]
    assert row0["exec_tf"] == "1h"

    # 6 hourly bars (6h total!) trigger TIME_STOP cleanly and populate adv_sel_1b_r / 3b_r
    bars_1h = [
        {"ts": t0 + k * 3_600_000, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 5000.0}
        for k in range(1, 7)
    ]
    closed, _ = tracker.grade_open_trades("BTC-USDT", pd.DataFrame(bars_1h), btc_cfg["risk"])
    assert len(closed) == 1
    assert closed[0]["status"] == "TIME_STOP"
    assert closed[0]["bars_held"] == "6"
    assert closed[0]["adv_sel_1b_r"] != ""
    assert closed[0]["adv_sel_3b_r"] != ""

    # PENDING_LIMIT TTL on 1h order must NOT expire after 2 x 15m (30m) — needs 2 x 1h!
    tr_p = tmp_path / "trades_pending.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(tr_p))
    now_ms = int(time.time() * 1000)
    tracker.log_signal(
        dict(sig_1h, signal_id="BTC_1H_PEND", entry_mode="maker_retest", retest_ttl_bars=2),
        "BTC-USDT", now_ms - 45 * 60_000,  # 45m old -> 3 x 15m bars, but < 2 x 1h bars!
        exec_mode="vst", order_id="ORD_1H", status_override="PENDING_LIMIT",
    )
    cancelled = []
    monkeypatch.setattr(tracker.execution, "get_order", lambda *a, **kw: {"ok": True, "data": {"order": {"status": "NEW", "executedQty": "0"}}})
    monkeypatch.setattr(tracker.execution, "cancel_order_by_id", lambda sym, oid, ex=None: (cancelled.append(oid), {"ok": True})[1])
    monkeypatch.setattr(tracker.execution, "get_open_positions", lambda *a, **kw: {"ok": True, "data": []})
    tracker.reconcile_exchange_trades("BTC-USDT", dict(btc_cfg, execution={"enabled": True, "mode": "vst"}))
    assert cancelled == []


# ---------------------------------------------------------------------------
# 5. /pair set exec_tf & sweep.py --mode screen-matrix ranking
# ---------------------------------------------------------------------------

def test_pair_set_exec_tf_and_screen_matrix_ranking(monkeypatch, tmp_path):
    cfg = _base_config()
    ok, chg, msg = telegram_bot._apply_pair_param_set("hype", "exec_tf", "1h", cfg)
    assert ok is True and chg is True
    assert cfg["pairs"]["HYPE-USDT"]["exec_tf"] == "1h"

    ok_bad, chg_bad, _ = telegram_bot._apply_pair_param_set("hype", "exec_tf", "5m", cfg)
    assert ok_bad is False and chg_bad is False

    # screen-matrix ranks descending by OOS PF and writes CSV only when out_path given
    df_15 = _make_bars(2000, 900_000)
    df_1h = _make_bars(2000, 3_600_000)
    df_4h = _make_bars(500, 14_400_000)
    df_1d = _make_bars(260, 86_400_000)
    monkeypatch.setattr(market_specs, "get_live_commission_rates", lambda *a, **kw: {"taker_pct": 0.05, "maker_pct": 0.02, "source": "mock"})
    monkeypatch.setattr(market_specs, "get_contract_spec", lambda sym, refresh=False: {"mintick": 0.001, "min_qty": 0.1})
    monkeypatch.setattr(
        sweep,
        "load_dataset",
        lambda c, days=180, need_btc=False, refresh=False, exec_tf="15m": (
            (df_1h, df_4h, df_1d, None) if exec_tf == "1h" else (df_15, df_1h, df_4h, None)
        ),
    )
    monkeypatch.setattr(
        sweep.backtester,
        "run_backtest",
        lambda d_e, d_h1, d_h2, c, *a, **kw: (
            {"n": 10, "signals_total": 12, "signals_filled": 10, "gross_win": 36.0, "gross_loss": 20.0, "net": 14.0, "total_fees": 2.0, "pf": 1.8, "exp_r": 0.4, "max_eq_dd_pct": 10.0, "avg_adv_sel_1b_r": 0.1, "avg_adv_sel_3b_r": 0.2}
            if c.get("exec_tf") == "1h"
            else {"n": 10, "signals_total": 12, "signals_filled": 10, "gross_win": 18.0, "gross_loss": 20.0, "net": -4.0, "total_fees": 2.0, "pf": 0.9, "exp_r": -0.1, "max_eq_dd_pct": 18.0, "avg_adv_sel_1b_r": -0.1, "avg_adv_sel_3b_r": -0.2}
        ),
    )
    rows = sweep.run_screen_matrix(cfg, ["BTC-USDT"], ["squeeze_ignition"], ["15m", "1h"], days=180, wf_windows=5, out_path="")
    assert [r["tf"] for r in rows] == ["1h", "15m"]
    assert rows[0]["verdict"] == "PASS"
    assert rows[1]["verdict"].startswith("FAIL(")

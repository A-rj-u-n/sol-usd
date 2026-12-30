import copy
import json
import os
import re
import time
import numpy as np
import pandas as pd
import pytest

import bingx_api
import execution
import indicators
import main
import market_specs
import state_io
import telegram_bot
import tracker


def _base_config() -> dict:
    with open(os.path.join(os.path.dirname(__file__), "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["execution"]["enabled"] = True
    cfg["execution"]["mode"] = "vst"
    cfg["execution"]["test_only"] = False
    cfg["execution"]["sl_working_type"] = "CONTRACT_PRICE"
    cfg["execution"]["tp_working_type"] = "CONTRACT_PRICE"
    cfg["execution"]["verify_bracket_retries"] = 2
    cfg["execution"]["emergency_close_on_unprotected"] = True
    return cfg


def _sample_sig(side: str = "LONG") -> dict:
    return {
        "side": side,
        "score": 7,
        "triggers": "PB",
        "entry": 61.873,
        "sl": 61.205,
        "tp1": 63.209,
        "tp2": 63.209,
        "sl_pct": 1.08,
        "tp_pct": 2.16,
        "qty": 4.0,
        "risk_usd": 2.67,
        "reward_usd": 5.34,
        "cost_pct": 8.0,
        "exit_mode": "Fixed R:R",
        "atr": 0.45,
    }


def _patch_tracker_files(monkeypatch, tmp_path):
    trades_path = tmp_path / "trades.csv"
    shadow_path = tmp_path / "shadow_signals.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(trades_path))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(shadow_path))
    tracker._MISSING_POS_CONFIRM.clear()
    return trades_path, shadow_path


def _mock_precision(monkeypatch):
    monkeypatch.setattr(
        execution,
        "get_contract_precision",
        lambda symbol="SOL-USDT", exec_cfg=None, ttl_sec=3600: {
            "price_prec": 3, "qty_prec": 2, "min_qty": 0.04, "min_usdt": 2.0, "ts": time.time()
        },
    )


def test_inline_sl_missing_standalone_fallback_succeeds(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    _mock_precision(monkeypatch)
    cfg = _base_config()
    bar_ts = 1_760_000_000_000

    monkeypatch.setattr(execution, "place_bracket_order", lambda sym, sig, config, test_only=False, client_order_id=None: {
        "ok": True, "code": 0, "msg": "",
        "data": {"order": {"orderId": "ENT100", "avgPrice": "61.873", "executedQty": "4.0"}},
        "submitted": {"symbol": sym, "side": "BUY", "positionSide": "LONG", "qty": 4.0, "sl": 61.205, "tp": 63.209},
    })
    monkeypatch.setattr(execution, "get_order", lambda sym, oid, exec_cfg=None: {
        "ok": True, "code": 0, "data": {"order": {"orderId": oid, "avgPrice": "61.873", "executedQty": "4.0"}}
    })

    # First two openOrders checks: TP exists, SL missing. Third (after fallback): both exist.
    calls = {"open": 0}
    def fake_open_orders(sym, exec_cfg=None):
        calls["open"] += 1
        if calls["open"] <= 2:
            return {"ok": True, "code": 0, "data": {"orders": [
                {"orderId": "TP200", "positionSide": "LONG", "type": "TAKE_PROFIT", "status": "NEW", "origQty": "4.0"}
            ]}}
        return {"ok": True, "code": 0, "data": {"orders": [
            {"orderId": "TP200", "positionSide": "LONG", "type": "TAKE_PROFIT", "status": "NEW", "origQty": "4.0"},
            {"orderId": "SL_FB_300", "positionSide": "LONG", "type": "STOP_MARKET", "status": "NEW", "origQty": "4.0", "stopPrice": "61.205"},
        ]}}

    monkeypatch.setattr(execution, "get_open_orders", fake_open_orders)

    sl_req = {}
    def fake_signed(method, path, params=None, exec_cfg=None, **kw):
        sl_req["params"] = dict(params or {})
        return {"ok": True, "code": 0, "msg": "", "data": {"order": {"orderId": "SL_FB_300"}}}

    monkeypatch.setattr(execution, "_signed_request", fake_signed)
    monkeypatch.setattr(time, "sleep", lambda _: None)

    out = tracker.open_trade_with_execution(_sample_sig("LONG"), "SOL-USDT", bar_ts, cfg)
    assert out["ok"] is True
    assert out["fallback_used"] is True
    assert out["sl_verified"] is True
    assert out["sl_order_id"] == "SL_FB_300"
    assert out["tp_order_id"] == "TP200"

    # Standalone Hedge Mode STOP_MARKET invariants: NO reduceOnly, NO price, CONTRACT_PRICE
    p = sl_req["params"]
    assert p["type"] == "STOP_MARKET"
    assert p["positionSide"] == "LONG"
    assert p["side"] == "SELL"
    assert p["workingType"] == "CONTRACT_PRICE"
    assert "reduceOnly" not in p
    assert "price" not in p
    assert re.fullmatch(r"[A-Za-z0-9_]{1,32}", p["clientOrderID"])

    rows = tracker._read_rows(tracker.TRADES_FILE)
    assert len(rows) == 1
    assert rows[0]["status"] == "OPEN"
    assert rows[0]["sl_order_id"] == "SL_FB_300"
    assert rows[0]["tp_order_id"] == "TP200"
    assert int(rows[0]["entry_wall_ts_ms"]) > 0


def test_inline_sl_and_fallback_fail_emergency_closes(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    _mock_precision(monkeypatch)
    cfg = _base_config()
    bar_ts = 1_760_000_000_000

    monkeypatch.setattr(execution, "place_bracket_order", lambda sym, sig, config, test_only=False, client_order_id=None: {
        "ok": True, "code": 0, "msg": "",
        "data": {"order": {"orderId": "ENT101", "avgPrice": "61.873", "executedQty": "4.0"}},
        "submitted": {"symbol": sym, "side": "BUY", "positionSide": "LONG", "qty": 4.0, "sl": 61.205, "tp": 63.209},
    })
    monkeypatch.setattr(execution, "get_order", lambda sym, oid, exec_cfg=None: {
        "ok": True, "code": 0, "data": {"order": {"orderId": oid, "avgPrice": "61.873", "executedQty": "4.0"}}
    })
    monkeypatch.setattr(execution, "get_open_orders", lambda sym, exec_cfg=None: {
        "ok": True, "code": 0, "data": {"orders": []}
    })
    monkeypatch.setattr(execution, "place_standalone_tp", lambda *a, **kw: {"ok": False, "code": 100001, "msg": "TP rejected"})
    monkeypatch.setattr(execution, "place_standalone_sl", lambda *a, **kw: {"ok": False, "code": 102202, "msg": "SL rejected"})

    close_called = {"n": 0}
    def fake_close(sym, side, qty, exec_cfg=None, tracked_order_ids=None, client_order_id=None):
        close_called["n"] += 1
        return {"ok": True, "code": 0, "data": {"order": {"orderId": "EM999", "avgPrice": "61.850"}}}

    monkeypatch.setattr(execution, "close_position_side", fake_close)
    monkeypatch.setattr(time, "sleep", lambda _: None)

    out = tracker.open_trade_with_execution(_sample_sig("LONG"), "SOL-USDT", bar_ts, cfg)
    assert out["ok"] is False
    assert out["emergency_closed"] is True
    assert close_called["n"] == 1

    rows = tracker._read_rows(tracker.TRADES_FILE)
    assert len(rows) == 1
    assert rows[0]["status"] == "EMERGENCY_UNPROTECTED_CLOSE"
    assert rows[0]["exit_verdict"] == "BOT_EMERGENCY_UNPROTECTED"


def test_transient_empty_positions_and_109500_never_cancel_or_close(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    cfg = _base_config()
    now_ms = int(time.time() * 1000)
    tracker.log_signal(
        _sample_sig("LONG"), "SOL-USDT", now_ms - 900_000,
        exec_mode="vst", order_id="ENT1", sl_order_id="SL1", tp_order_id="TP1",
        entry_wall_ts_ms=now_ms - 60_000,
    )

    cancel_calls = {"side": 0, "tracked": 0}
    monkeypatch.setattr(execution, "cancel_side_orders", lambda *a, **kw: cancel_calls.__setitem__("side", cancel_calls["side"] + 1) or [])
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda *a, **kw: cancel_calls.__setitem__("tracked", cancel_calls["tracked"] + 1) or [])
    monkeypatch.setattr(execution, "get_position_history", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {"ok": True, "code": 0, "data": {"orders": []}})

    # Case 1: code 109500 error on /positions
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": False, "code": 109500, "msg": "System error", "data": None})
    assert tracker.reconcile_exchange_trades("SOL-USDT", cfg) == []

    # Case 2: single transient empty ok=True /positions response
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "msg": "", "data": []})
    assert tracker.reconcile_exchange_trades("SOL-USDT", cfg) == []

    assert cancel_calls["side"] == 0
    assert cancel_calls["tracked"] == 0
    assert tracker.get_open_trades("SOL-USDT")[0]["status"] == "OPEN"


def test_history_and_all_orders_failure_aborts_reconciliation(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    cfg = _base_config()
    now_ms = int(time.time() * 1000)
    tracker.log_signal(
        _sample_sig("LONG"), "SOL-USDT", now_ms - 900_000,
        exec_mode="vst", order_id="ENT1", sl_order_id="SL1", tp_order_id="TP1",
        entry_wall_ts_ms=now_ms - 60_000,
    )

    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution, "get_position_history", lambda *a, **kw: {"ok": False, "code": 109500, "msg": "System error", "data": None})
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {"ok": False, "code": 109421, "msg": "Order query failed", "data": None})
    monkeypatch.setattr(execution, "cancel_side_orders", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("cancel_side_orders must not be called")))
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("cancel_tracked_orders must not be called")))

    # Call twice to ensure confirmation count alone cannot force closing without history/orders
    assert tracker.reconcile_exchange_trades("SOL-USDT", cfg) == []
    assert tracker.reconcile_exchange_trades("SOL-USDT", cfg) == []

    rows = tracker._read_rows(tracker.TRADES_FILE)
    assert rows[0]["status"] == "OPEN"
    assert rows[0]["exit_price"] == ""


def test_manual_close_far_below_sl_logged_as_manual_not_sl_good(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    cfg = _base_config()
    entry_wall = int(time.time() * 1000) - 120_000
    bar_ts = entry_wall - 900_000
    sig = _sample_sig("LONG")
    tracker.log_signal(
        sig, "SOL-USDT", bar_ts,
        exec_mode="vst", order_id="ENT_INC", sl_order_id="SL_INC", tp_order_id="TP_INC",
        entry_wall_ts_ms=entry_wall,
    )

    close_ms = entry_wall + 60_000
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution, "get_position_history", lambda *a, **kw: {
        "ok": True, "code": 0, "data": [{
            "positionSide": "LONG",
            "avgClosePrice": "60.7860",
            "realisedProfit": "-4.348",
            "closeTime": close_ms,
        }]
    })
    # Manual close on BingX shows up as MARKET with a different orderId (SL_INC never filled)
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {
        "ok": True, "code": 0, "data": {"orders": [
            {"orderId": "SL_INC", "positionSide": "LONG", "side": "SELL", "type": "STOP_MARKET", "status": "CANCELED", "updateTime": close_ms},
            {"orderId": "MAN_777", "positionSide": "LONG", "side": "SELL", "type": "MARKET", "status": "FILLED", "avgPrice": "60.7860", "updateTime": close_ms},
        ]}
    })
    cancelled = []
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda sym, ids, exec_cfg=None: cancelled.extend(ids) or [])
    monkeypatch.setattr(market_specs, "fetch_trade_realized_fees", lambda *a, **kw: {"ok": False})

    closed = tracker.reconcile_exchange_trades("SOL-USDT", cfg)
    assert len(closed) == 1
    row = closed[0]
    assert row["status"] == "MANUAL_EXCHANGE"
    assert row["exit_verdict"] != "BOT_SL_GOOD"
    assert "SL" not in row["exit_verdict"]
    assert float(row["exit_price"]) == pytest.approx(60.786, abs=1e-4)
    assert set(cancelled) == {"SL_INC", "TP_INC"}


def test_real_sl_hit_with_heavy_slippage_labeled_bot_sl_slippage(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    cfg = _base_config()
    entry_wall = int(time.time() * 1000) - 120_000
    tracker.log_signal(
        _sample_sig("LONG"), "SOL-USDT", entry_wall - 900_000,
        exec_mode="vst", order_id="ENT_S", sl_order_id="SL_S", tp_order_id="TP_S",
        entry_wall_ts_ms=entry_wall,
    )
    close_ms = entry_wall + 60_000
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution, "get_position_history", lambda *a, **kw: {
        "ok": True, "code": 0, "data": [{
            "positionSide": "LONG", "avgClosePrice": "60.7860", "realisedProfit": "-4.348", "closeTime": close_ms,
        }]
    })
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {
        "ok": True, "code": 0, "data": {"orders": [
            {"orderId": "SL_S", "positionSide": "LONG", "side": "SELL", "type": "STOP_MARKET", "status": "FILLED", "avgPrice": "60.7860", "updateTime": close_ms},
        ]}
    })
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda *a, **kw: [])
    monkeypatch.setattr(market_specs, "fetch_trade_realized_fees", lambda *a, **kw: {"ok": False})

    closed = tracker.reconcile_exchange_trades("SOL-USDT", cfg)
    assert len(closed) == 1
    assert closed[0]["status"] == "SL_HIT"
    assert closed[0]["exit_verdict"] == "BOT_SL_SLIPPAGE"


def test_watchdog_never_repairs_on_api_error_and_requires_two_confirmations(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    _mock_precision(monkeypatch)
    cfg = _base_config()
    now_ms = int(time.time() * 1000)
    tracker.log_signal(
        _sample_sig("LONG"), "SOL-USDT", now_ms - 900_000,
        exec_mode="vst", order_id="ENT_W", sl_order_id="SL_W", tp_order_id="TP_W",
        entry_wall_ts_ms=now_ms - 60_000,
    )
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {
        "ok": True, "code": 0, "data": [{"symbol": "SOL-USDT", "positionSide": "LONG", "positionAmt": "4.0", "avgPrice": "61.873"}]
    })

    repair_calls = {"n": 0}
    monkeypatch.setattr(execution, "place_standalone_sl", lambda *a, **kw: repair_calls.__setitem__("n", repair_calls["n"] + 1) or {"ok": True, "data": {"order": {"orderId": "SL_NEW"}}})

    # 1. openOrders error (ok=False) -> NEVER repairs or closes
    monkeypatch.setattr(execution, "get_open_orders", lambda *a, **kw: {"ok": False, "code": 109500, "msg": "fail", "data": None})
    assert tracker.watchdog_check_exchange_protection("SOL-USDT", cfg, confirm_sleep_sec=0) == []
    assert repair_calls["n"] == 0

    # 2. Missing on check #1, present on check #2 -> NO repair
    seq = iter([
        {"ok": True, "code": 0, "data": {"orders": []}},
        {"ok": True, "code": 0, "data": {"orders": [{"orderId": "SL_W", "positionSide": "LONG", "type": "STOP_MARKET", "status": "NEW", "origQty": "4.0"}]}},
    ])
    monkeypatch.setattr(execution, "get_open_orders", lambda *a, **kw: next(seq))
    assert tracker.watchdog_check_exchange_protection("SOL-USDT", cfg, confirm_sleep_sec=0) == []
    assert repair_calls["n"] == 0

    # 3. Missing on BOTH ok=True checks & price above SL -> repairs SL
    monkeypatch.setattr(execution, "get_open_orders", lambda *a, **kw: {"ok": True, "code": 0, "data": {"orders": []}})
    monkeypatch.setattr(bingx_api, "fetch_live_ticker", lambda *a, **kw: {"price": 62.0})
    evs = tracker.watchdog_check_exchange_protection("SOL-USDT", cfg, confirm_sleep_sec=0)
    assert repair_calls["n"] == 1
    assert any(e["type"] == "WATCHDOG_SL_REPAIRED" for e in evs)


def test_place_bracket_order_exact_config_payload_and_client_order_id(monkeypatch):
    _mock_precision(monkeypatch)
    cfg = _base_config()
    captured = {}

    def fake_signed(method, path, params=None, exec_cfg=None, **kw):
        captured["path"] = path
        captured["params"] = dict(params or {})
        return {"ok": True, "code": 0, "msg": "", "data": {"order": {"orderId": "T1"}}}

    monkeypatch.setattr(execution, "_signed_request", fake_signed)
    sig = _sample_sig("LONG")
    sig["signal_id"] = "SOL-USDT_1760000000000_PB_VERY_LONG_TRIGGER_NAME"
    res = execution.place_bracket_order("SOL-USDT", sig, cfg, test_only=True)
    assert res["ok"] is True
    assert captured["path"] == "/openApi/swap/v2/trade/order/test"

    p = captured["params"]
    sl_obj = json.loads(p["stopLoss"])
    tp_obj = json.loads(p["takeProfit"])
    assert sl_obj == {"type": "STOP_MARKET", "stopPrice": 61.205, "workingType": "CONTRACT_PRICE"}
    assert "price" not in sl_obj
    # config.json has maker_tp: true
    assert tp_obj == {"type": "TAKE_PROFIT", "stopPrice": 63.209, "workingType": "CONTRACT_PRICE", "price": 63.209}
    assert re.fullmatch(r"[A-Za-z0-9_]{1,32}", p["clientOrderID"])


def test_close_position_side_keeps_sl_when_close_fails(monkeypatch):
    _mock_precision(monkeypatch)
    cancelled = []
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda sym, ids, exec_cfg=None: cancelled.extend(ids) or [])
    monkeypatch.setattr(execution, "_signed_request", lambda *a, **kw: {"ok": False, "code": 109500, "msg": "Close failed"})

    res = execution.close_position_side("SOL-USDT", "LONG", 4.0, {"mode": "vst"}, tracked_order_ids=["SL1", "TP1"])
    assert res["ok"] is False
    assert cancelled == []


def test_live_sizing_parity_percent_and_regime_risk_mult():
    cfg = _base_config()
    cfg["risk"]["sizing_mode"] = "percent"
    cfg["risk"]["risk_pct"] = 3.0
    cfg["risk"]["margin_pct"] = 60.0
    cfg["risk"]["leverage"] = 10
    cfg["risk"]["rev_size_mult"] = 0.5
    cfg["risk"]["anti_tilt"] = False
    cfg["risk"]["max_stop_pct"] = 5.0
    cfg["risk"]["liq_safety"] = 0.9
    cfg["regime"]["chop_mode"] = "half_size"
    cfg["regime"]["chop_risk_mult"] = 0.75

    equity = 100.0
    ctx = {"price": 60.0, "high": 60.4, "low": 59.5, "atr": 0.4}
    state = {"regime_state": "CHOP", "regime_risk_mult": 0.75, "consecutive_losses": 0}

    sig = main._build_ai_event_signal("SOL-USDT", "SW_LONG", ctx, cfg["risk"], equity, state=state, config=cfg)
    assert sig is not None
    dist = sig["entry"] - sig["sl"]
    expected_eff_risk = equity * 0.03
    expected_eff_margin = equity * 0.60
    expected_qty = min(expected_eff_risk / dist, expected_eff_margin * 10 / 60.0) * 0.5 * 0.75
    assert sig["qty"] == pytest.approx(expected_qty, rel=1e-6)
    assert sig["sizing_mode"] == "percent"
    assert sig["regime_risk_mult"] == pytest.approx(0.75)

    # Also verify indicators.evaluate_bar honors percent sizing & regime_risk_mult identically
    n = 260
    ts = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * 900_000
    close = np.linspace(50.0, 62.0, n)
    # Create clean pullback candle on last bar (bar -2 <= ema21, bar -1 > ema21, green)
    close[-2] = close[-3] - 1.5
    close[-1] = close[-3] + 0.5
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    open_[-1] = close[-2]
    high = np.maximum(open_, close) + 0.15
    low = np.minimum(open_, close) - 0.15
    vol = np.full(n, 1000.0)
    vol[-1] = 2000.0
    df = pd.DataFrame({"ts": ts, "open": open_, "high": high, "low": low, "close": close, "volume": vol})

    cfg_ind = copy.deepcopy(cfg)
    cfg_ind["strategy"]["min_score"] = 1
    cfg_ind["strategy"]["mtf_mode"] = "Off"
    cfg_ind["strategy"]["atr_rank_lo"] = 0.0
    cfg_ind["strategy"]["atr_rank_hi"] = 100.0
    cfg_ind["strategy"]["enabled_triggers"] = ["PB", "BO", "ST", "MC", "RB", "SW"]
    cfg_ind["risk"]["use_cost_filter"] = False

    ctx1 = {"dir": 1, "rsi": 55.0, "adx": 30.0, "above_fast": True, "below_fast": False}
    ctx2 = {"dir": 1, "rsi": 55.0, "adx": 30.0, "above_fast": True, "below_fast": False}
    out_trend = indicators.evaluate_bar(df, ctx1, ctx2, 0, cfg_ind, equity, state={"regime_state": "TREND", "regime_risk_mult": 1.0, "consecutive_losses": 0})
    out_chop = indicators.evaluate_bar(df, ctx1, ctx2, 0, cfg_ind, equity, state={"regime_state": "CHOP", "regime_risk_mult": 0.75, "consecutive_losses": 0})
    assert out_trend["signal"] is not None and out_chop["signal"] is not None
    assert out_chop["signal"]["qty"] == pytest.approx(out_trend["signal"]["qty"] * 0.75, rel=1e-6)
    assert out_trend["signal"]["sizing_mode"] == "percent"
    # Verify risk_usd matches equity * risk_pct% (3.0%) when risk-bound
    expected_dist = out_trend["signal"]["entry"] - out_trend["signal"]["sl"]
    expected_trend_qty = min(3.0 / expected_dist, 60.0 * 10 / out_trend["signal"]["entry"])
    assert out_trend["signal"]["qty"] == pytest.approx(expected_trend_qty, rel=1e-6)


def test_state_io_atomic_corrupt_recovery_and_lock(tmp_path):
    jp = tmp_path / "state.json"
    state_io.atomic_write_json(str(jp), {"equity": 123.45, "paused": False})
    assert state_io.load_json_safe(str(jp), {}) == {"equity": 123.45, "paused": False}

    jp.write_text("{corrupt", encoding="utf-8")
    loaded = state_io.load_json_safe(str(jp), {"equity": 50.0})
    assert loaded == {"equity": 50.0}
    assert any(p.name.startswith("state.json.corrupt.") for p in tmp_path.iterdir())

    cp = tmp_path / "t.csv"
    state_io.atomic_write_csv(str(cp), ["a", "b"], [{"a": "1", "b": "2"}])
    assert "a,b" in cp.read_text(encoding="utf-8")

    lp = tmp_path / ".bot.lock"
    l1 = state_io.ProcessLock(str(lp))
    l2 = state_io.ProcessLock(str(lp))
    assert l1.acquire() is True
    assert l2.acquire() is False
    l1.release()
    assert l2.acquire() is True
    l2.release()


def test_fetch_klines_forming_bar_timestamp_check(monkeypatch):
    bar_ms = 900_000
    now_ms = int(time.time() * 1000)
    closed_ts = (now_ms // bar_ms - 1) * bar_ms
    older_ts = closed_ts - bar_ms

    class FakeResp:
        def __init__(self, data):
            self._data = data
        def raise_for_status(self):
            pass
        def json(self):
            return {"code": 0, "data": self._data}

    # Case 1: Only closed bars present -> do NOT drop the just-closed bar!
    closed_only = [
        {"time": older_ts, "open": "60", "high": "61", "low": "59", "close": "60.5", "volume": "100"},
        {"time": closed_ts, "open": "60.5", "high": "62", "low": "60", "close": "61.5", "volume": "120"},
    ]
    monkeypatch.setattr(bingx_api.requests, "get", lambda *a, **kw: FakeResp(closed_only))
    df1 = bingx_api.fetch_klines("SOL-USDT", "15m", 10)
    assert len(df1) == 2
    assert int(df1["ts"].iloc[-1]) == closed_ts

    # Case 2: Forming bar present -> drop ONLY the forming bar
    forming_ts = (now_ms // bar_ms) * bar_ms
    with_forming = closed_only + [
        {"time": forming_ts, "open": "61.5", "high": "62", "low": "61", "close": "61.8", "volume": "10"},
    ]
    monkeypatch.setattr(bingx_api.requests, "get", lambda *a, **kw: FakeResp(with_forming))
    df2 = bingx_api.fetch_klines("SOL-USDT", "15m", 10)
    assert len(df2) == 2
    assert int(df2["ts"].iloc[-1]) == closed_ts


def test_telegram_safety_guards_panic_live_and_ai_take(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    monkeypatch.setattr(telegram_bot, "TELEGRAM_TOKEN", "tok")
    monkeypatch.setattr(telegram_bot, "TELEGRAM_CHAT_ID", "123")
    monkeypatch.setattr(telegram_bot, "edit_telegram", lambda *a, **kw: None)
    monkeypatch.setattr(telegram_bot, "answer_callback", lambda *a, **kw: None)

    now_ms = int(time.time() * 1000)
    tracker.log_signal(
        _sample_sig("LONG"), "SOL-USDT", now_ms - 900_000,
        exec_mode="vst", order_id="ENT1", entry_wall_ts_ms=now_ms - 60_000,
    )

    cfg = _base_config()
    state = {"last_update_id": 0, "tracked_msg_ids": [], "pending_ai_signals": {}, "paused": False}

    class FakeUpdResp:
        def __init__(self, result):
            self._r = result
        def raise_for_status(self):
            pass
        def json(self):
            return {"ok": True, "result": self._r}

    # 1. exec:confirm_live blocked when open VST rows exist
    monkeypatch.setattr(telegram_bot.requests, "get", lambda *a, **kw: FakeUpdResp([{
        "update_id": 1,
        "callback_query": {"id": "c1", "data": "exec:confirm_live", "message": {"message_id": 10, "chat": {"id": 123}, "text": ""}},
    }]))
    cfg_chg, _ = telegram_bot.process_commands(cfg, state)
    assert cfg_chg is False
    assert cfg["execution"]["mode"] == "vst"

    # 2. act:panic_confirm MUST keep CSV OPEN when exchange close fails
    monkeypatch.setattr(execution, "panic_close_all", lambda *a, **kw: {
        "cancel": {"ok": True, "msg": ""}, "close": {"ok": False, "msg": "109500 error"}
    })
    monkeypatch.setattr(bingx_api, "fetch_live_ticker", lambda *a, **kw: {"price": 61.0})
    monkeypatch.setattr(telegram_bot.requests, "get", lambda *a, **kw: FakeUpdResp([{
        "update_id": 2,
        "callback_query": {"id": "c2", "data": "act:panic_confirm", "message": {"message_id": 11, "chat": {"id": 123}, "text": ""}},
    }]))
    telegram_bot.process_commands(cfg, state)
    assert tracker.get_open_trades("SOL-USDT")[0]["status"] == "OPEN"

    # 3. ai_take: blocked when live BingX position already open on same side
    opened_ai = {"n": 0}
    monkeypatch.setattr(tracker, "open_trade_with_execution", lambda *a, **kw: opened_ai.__setitem__("n", opened_ai["n"] + 1) or {"ok": True})
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {
        "ok": True, "code": 0, "data": [{"symbol": "SOL-USDT", "positionSide": "LONG", "positionAmt": "4.0"}]
    })
    state["pending_ai_signals"]["abc123"] = {
        "symbol": "SOL-USDT", "bar_ts": now_ms, "sig": _sample_sig("LONG"), "ctx": {}, "ts": time.time(),
    }
    monkeypatch.setattr(telegram_bot.requests, "get", lambda *a, **kw: FakeUpdResp([{
        "update_id": 3,
        "callback_query": {"id": "c3", "data": "ai_take:abc123", "message": {"message_id": 12, "chat": {"id": 123}, "text": "AI"}},
    }]))
    telegram_bot.process_commands(cfg, state)
    assert opened_ai["n"] == 0


def test_load_state_populates_all_defaults_from_minimal_file(monkeypatch, tmp_path):
    st_path = tmp_path / "bot_state.json"
    st_path.write_text(json.dumps({
        "day": time.strftime("%Y-%m-%d", time.gmtime()),
        "alerts_today": 0,
        "last_alert_ts": 0,
        "paused": False,
        "last_update_id": 123,
    }), encoding="utf-8")
    monkeypatch.setattr(main, "STATE_FILE", str(st_path))
    st = main.load_state(initial_capital=50.0, notify_heartbeat=False)
    for key in (
        "losses_today", "equity", "day_start_equity", "week_start_equity",
        "week", "last_exit_ts", "last_exit_side", "last_was_loss",
        "last_context", "trigger_mem", "last_scanned_bar_ts", "regime_risk_mult",
    ):
        assert key in st, f"Missing default key: {key}"


def test_get_position_history_always_sends_start_and_end_ms(monkeypatch):
    seen = []

    def fake_signed(method, path, params=None, exec_cfg=None, retry_safe=False):
        seen.append((method, path, dict(params or {})))
        return {"ok": True, "code": 0, "data": []}

    monkeypatch.setattr(execution, "_signed_request", fake_signed)
    res = execution.get_position_history("SOL-USDT", limit=20, exec_cfg={"mode": "vst"})
    assert res["ok"] is True
    _, path, p = seen[-1]
    assert path == "/openApi/swap/v2/trade/positionHistory"
    assert isinstance(p["startTime"], int) and isinstance(p["endTime"], int)
    assert p["endTime"] - p["startTime"] == 7 * 86_400_000

    res2 = execution.get_position_history(
        "SOL-USDT", limit=15, exec_cfg={"mode": "vst"},
        start_time_ms=1_760_000_000_000, end_time_ms=1_760_100_000_000,
    )
    assert res2["ok"] is True
    p2 = seen[-1][2]
    assert p2["startTime"] == 1_760_000_000_000
    assert p2["endTime"] == 1_760_100_000_000


def test_reconcile_closes_vst_tp_hit_with_history_and_with_history_failure(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    monkeypatch.setattr(market_specs, "fetch_trade_realized_fees", lambda *a, **kw: {"ok": False})
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda *a, **kw: [])
    cfg = _base_config()
    now_ms = int(time.time() * 1000)

    # Part A: positionHistory succeeds and receives startTime <= entry_wall_ts_ms
    tracker.log_signal(
        _sample_sig("LONG"), "SOL-USDT", now_ms - 900_000,
        exec_mode="vst", order_id="ENT_A", sl_order_id="SL_A", tp_order_id="TP_A",
        entry_wall_ts_ms=now_ms - 120_000,
    )
    hist_calls = []
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "data": []})

    def fake_hist(sym, limit=20, exec_cfg=None, start_time_ms=None, end_time_ms=None):
        hist_calls.append((sym, start_time_ms, end_time_ms))
        return {"ok": True, "code": 0, "data": [{
            "symbol": "SOL-USDT", "positionSide": "LONG",
            "avgClosePrice": "63.209", "realisedProfit": "5.344",
            "closeTime": now_ms - 10_000,
        }]}

    monkeypatch.setattr(execution, "get_position_history", fake_hist)
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {
        "ok": True, "code": 0, "data": {"orders": [
            {"orderId": "TP_A", "positionSide": "LONG", "side": "SELL", "type": "TAKE_PROFIT", "status": "FILLED", "avgPrice": "63.209", "updateTime": now_ms - 10_000},
        ]}
    })
    closed_a = tracker.reconcile_exchange_trades("SOL-USDT", cfg)
    assert len(closed_a) == 1
    assert closed_a[0]["status"] == "TP_HIT"
    assert hist_calls[-1][1] == (now_ms - 120_000) - 60_000

    # Part B: positionHistory fails (code 109400) AND then returns empty -> allOrders fallback still closes as TP_HIT
    for tag, h_resp in (
        ("ERR", {"ok": False, "code": 109400, "msg": "startTime required", "data": None}),
        ("EMPTY", {"ok": True, "code": 0, "data": []}),
    ):
        tr_b = tmp_path / f"trades_{tag}.csv"
        monkeypatch.setattr(tracker, "TRADES_FILE", str(tr_b))
        tracker._MISSING_POS_CONFIRM.clear()
        tracker.log_signal(
            dict(_sample_sig("LONG"), signal_id=f"SIG_{tag}"), "SOL-USDT", now_ms - 900_000,
            exec_mode="vst", order_id=f"ENT_{tag}", sl_order_id=f"SL_{tag}", tp_order_id=f"TP_{tag}",
            entry_wall_ts_ms=now_ms - 120_000,
        )
        monkeypatch.setattr(execution, "get_position_history", lambda *a, _r=h_resp, **kw: _r)
        monkeypatch.setattr(execution, "get_all_orders", lambda *a, _t=tag, **kw: {
            "ok": True, "code": 0, "data": {"orders": [
                {"orderId": f"TP_{_t}", "positionSide": "LONG", "side": "SELL", "type": "TAKE_PROFIT", "status": "FILLED", "avgPrice": "63.209", "updateTime": now_ms - 10_000},
            ]}
        })
        closed_b = tracker.reconcile_exchange_trades(None, cfg)
        assert len(closed_b) == 1
        assert closed_b[0]["status"] == "TP_HIT"
        assert float(closed_b[0]["exit_price"]) == pytest.approx(63.209, abs=1e-3)


def test_time_stop_no_position_to_close_reconciles_to_tp_hit(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    monkeypatch.setattr(market_specs, "fetch_trade_realized_fees", lambda *a, **kw: {"ok": False})
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda *a, **kw: [])
    cfg = _base_config()
    now_ms = int(time.time() * 1000)
    tracker.log_signal(
        dict(_sample_sig("LONG"), signal_id="SIG_TS_FLAT"), "SOL-USDT", now_ms - 10 * 900_000,
        exec_mode="vst", order_id="ENT_TS", sl_order_id="SL_TS", tp_order_id="TP_TS",
        entry_wall_ts_ms=now_ms - 8 * 900_000,
    )

    monkeypatch.setattr(execution, "close_position_side", lambda *a, **kw: {
        "ok": False, "code": 101209, "msg": "No position to close", "data": None
    })
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution, "get_position_history", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {
        "ok": True, "code": 0, "data": {"orders": [
            {"orderId": "TP_TS", "positionSide": "LONG", "side": "SELL", "type": "TAKE_PROFIT", "status": "FILLED", "avgPrice": "63.209", "updateTime": now_ms - 30_000},
        ]}
    })

    sent = []
    monkeypatch.setattr(telegram_bot, "send_telegram", lambda msg, reply_markup=None, state=None: sent.append(msg))
    monkeypatch.setattr(telegram_bot, "send_photo", lambda *a, **kw: None)
    monkeypatch.setattr(main.charting, "render_chart_png", lambda *a, **kw: b"")
    monkeypatch.setattr(main, "STATE_FILE", str(tmp_path / "bot_state.json"))

    state = main.load_state(initial_capital=50.0, notify_heartbeat=False)
    ev = {
        "type": "TIME_STOP_REQ",
        "signal_id": "SIG_TS_FLAT",
        "symbol": "SOL-USDT",
        "side": "LONG",
        "qty": 4.0,
        "tracked_order_ids": ["SL_TS", "TP_TS"],
    }
    main._handle_time_stop_request(ev, cfg, state, now_ms)

    assert not any("TIME STOP CLOSE FAILED" in m for m in sent)
    assert any("TP_HIT" in m or "TP" in m for m in sent)
    rows = tracker._read_rows(tracker.TRADES_FILE)
    assert rows[0]["status"] == "TP_HIT"


def test_fetch_klines_rejects_malformed_rows_missing_close_and_retries(monkeypatch):
    monkeypatch.setattr(bingx_api.time, "sleep", lambda _: None)
    base_ts = int(time.time() * 1000) - 5 * 900_000
    valid_rows = [
        {"time": base_ts + k * 900_000, "open": "10.0", "high": "10.5", "low": "9.8", "close": "10.2", "volume": "500"}
        for k in range(3)
    ]

    responses = iter([
        {"code": 0, "data": [{"open": "10.0", "high": "10.5"}]},          # dict missing close/time
        {"code": 0, "data": [[base_ts, "10.0", "10.5", "9.8"]]},          # short list missing close/volume
        {"code": 0, "data": valid_rows},                                   # valid on 3rd attempt
    ])

    class FakeResp:
        def __init__(self, payload):
            self._p = payload
        def raise_for_status(self):
            pass
        def json(self):
            return self._p

    monkeypatch.setattr(bingx_api.requests, "get", lambda *a, **kw: FakeResp(next(responses)))
    df = bingx_api.fetch_klines("SOL-USDT", "15m", limit=10, api_cfg={"max_retries": 4})
    assert list(df.columns) == ["ts", "open", "high", "low", "close", "volume"]
    assert len(df) == 3

    # Persistent malformed payload raises ValueError cleanly (never raw KeyError: 'close')
    monkeypatch.setattr(bingx_api.requests, "get", lambda *a, **kw: FakeResp({"code": 0, "data": [{"open": "10.0"}]}))
    with pytest.raises(ValueError, match="Empty or malformed klines"):
        bingx_api.fetch_klines("SOL-USDT", "15m", limit=10, api_cfg={"max_retries": 2})

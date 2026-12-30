import copy
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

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
    monkeypatch.setattr(tracker, "TRADES_FILE", str(tmp_path / "trades.csv"))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(tmp_path / "shadow_signals.csv"))
    tracker._MISSING_POS_CONFIRM.clear()


def _sample_early_sig(signal_id: str = "HYPE_1760000000000_IFVG") -> dict:
    return {
        "signal_id": signal_id,
        "side": "LONG",
        "score": 8,
        "triggers": "IFVG",
        "brain": "early_ifvg",
        "entry": 25.0,
        "limit_px": 25.0,
        "sl": 24.5,
        "tp1": 25.8,
        "tp2": 25.8,
        "sl_pct": 2.0,
        "tp_pct": 3.2,
        "qty": 6.0,
        "risk_usd": 3.0,
        "exit_mode": "Fixed R:R",
        "atr": 0.4,
        "entry_mode": "maker_retest",
        "retest_ttl_bars": 2,
        "time_stop_bars": 6,
    }


# ---------------------------------------------------------------------------
# 1. Execution: PostOnly, lowercase clientOrderID, postonly_rejected handling
# ---------------------------------------------------------------------------

def test_postonly_lowercase_cid_and_reject_handling(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    cfg = _base_config()
    hype_cfg = tracker.get_pair_config(cfg, "HYPE-USDT")
    hype_cfg["execution"]["enabled"] = True
    hype_cfg["execution"]["mode"] = "vst"

    # Lowercase deterministic clientOrderID (short & long > 32 chars)
    cid_short = execution.make_client_order_id("HYPE-USDT_12345_IFVG", "SL")
    assert cid_short == cid_short.lower()
    assert len(cid_short) <= 32
    cid_long = execution.make_client_order_id("HYPE-USDT_1760000000000_LONG_IFVG_VERY_LONG", "EM")
    assert cid_long == cid_long.lower()
    assert len(cid_long) <= 32

    monkeypatch.setattr(
        execution,
        "get_contract_precision",
        lambda sym, ex=None: {"price_prec": 3, "qty_prec": 2, "min_qty": 0.1, "min_usdt": 2.0},
    )
    monkeypatch.setattr(execution, "ensure_margin_and_leverage", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution.bingx_api, "fetch_live_ticker", lambda *a, **kw: {"price": 25.1})

    seen_params = []

    def fake_signed_test(method, path, params=None, ex=None, retry_safe=False):
        seen_params.append((path, dict(params or {})))
        return {"ok": True, "code": 0, "data": {"order": {"orderId": "TEST_PO_1"}}}

    monkeypatch.setattr(execution, "_signed_request", fake_signed_test)
    sig = _sample_early_sig()
    res_test = execution.place_bracket_order("HYPE-USDT", sig, hype_cfg, test_only=True)
    assert res_test["ok"] is True
    assert res_test["postonly_rejected"] is False
    assert seen_params[-1][0] == "/openApi/swap/v2/trade/order/test"
    assert seen_params[-1][1]["type"] == "LIMIT"
    assert seen_params[-1][1]["timeInForce"] == "PostOnly"
    assert seen_params[-1][1]["clientOrderID"] == seen_params[-1][1]["clientOrderID"].lower()
    assert res_test["submitted"]["limit_tif"] == "PostOnly"

    # Immediate PostOnly rejection (server cancels because price crossed limit_px)
    monkeypatch.setattr(
        execution,
        "_signed_request",
        lambda *a, **kw: {
            "ok": True, "code": 0, "msg": "",
            "data": {"order": {"orderId": "PO_CANCEL", "status": "CANCELED", "executedQty": "0"}},
        },
    )
    out = tracker.open_trade_with_execution(sig, "HYPE-USDT", 1_760_000_000_000, hype_cfg, ctx={})
    assert out["ok"] is False
    assert out["postonly_rejected"] is True
    assert not os.path.exists(tracker.TRADES_FILE) or tracker._read_rows(tracker.TRADES_FILE) == []
    sh_rows = tracker._read_rows(tracker.SHADOW_FILE)
    assert len(sh_rows) == 1
    assert sh_rows[0]["status"] == "POSTONLY_REJECTED"


# ---------------------------------------------------------------------------
# 2. Tracker: netProfit/realizedProfit priority & live 6-bar TIME_STOP_REQ
# ---------------------------------------------------------------------------

def test_reconcile_pnl_key_priority_and_live_6bar_time_stop(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    monkeypatch.setattr(market_specs, "fetch_trade_realized_fees", lambda *a, **kw: {"ok": False})
    monkeypatch.setattr(execution, "cancel_tracked_orders", lambda *a, **kw: [])
    cfg = _base_config()
    now_ms = int(time.time() * 1000)

    # 1. netProfit takes top priority WITHOUT double-subtracting est_fees
    tracker.log_signal(
        dict(_sample_early_sig("SIG_NET"), entry=25.0, sl=24.5, tp1=25.8, tp2=25.8, qty=6.0, risk_usd=3.0),
        "HYPE-USDT", now_ms - 900_000,
        exec_mode="vst", order_id="E1", sl_order_id="S1", tp_order_id="T1",
        entry_wall_ts_ms=now_ms - 60_000,
    )
    monkeypatch.setattr(execution, "get_open_positions", lambda *a, **kw: {"ok": True, "code": 0, "data": []})
    monkeypatch.setattr(execution, "get_position_history", lambda *a, **kw: {
        "ok": True, "code": 0,
        "data": [{
            "symbol": "HYPE-USDT", "positionSide": "LONG", "avgClosePrice": "25.8",
            "netProfit": "4.72", "realizedProfit": "4.80", "realisedProfit": "4.99",
            "closeTime": now_ms - 5_000,
        }],
    })
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {
        "ok": True, "code": 0,
        "data": {"orders": [{"orderId": "T1", "positionSide": "LONG", "side": "SELL", "type": "TAKE_PROFIT", "status": "FILLED", "avgPrice": "25.8", "updateTime": now_ms - 5_000}]},
    })
    c1 = tracker.reconcile_exchange_trades("HYPE-USDT", cfg)
    assert len(c1) == 1
    assert c1[0]["status"] == "TP_HIT"
    assert float(c1[0]["pnl_usd"]) == pytest.approx(4.72, abs=0.01)

    # 2. realizedProfit (US spelling) takes priority over realisedProfit (legacy) when netProfit absent
    tr2 = tmp_path / "trades2.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(tr2))
    tracker.log_signal(
        dict(_sample_early_sig("SIG_US"), entry=25.0, sl=24.5, tp1=25.8, tp2=25.8, qty=6.0, risk_usd=3.0),
        "HYPE-USDT", now_ms - 900_000,
        exec_mode="vst", order_id="E2", sl_order_id="S2", tp_order_id="T2",
        entry_wall_ts_ms=now_ms - 60_000,
    )
    monkeypatch.setattr(execution, "get_position_history", lambda *a, **kw: {
        "ok": True, "code": 0,
        "data": [{
            "symbol": "HYPE-USDT", "positionSide": "LONG", "avgClosePrice": "25.8",
            "realizedProfit": "4.80", "realisedProfit": "1.11",
            "closeTime": now_ms - 5_000,
        }],
    })
    monkeypatch.setattr(execution, "get_all_orders", lambda *a, **kw: {
        "ok": True, "code": 0,
        "data": {"orders": [{"orderId": "T2", "positionSide": "LONG", "side": "SELL", "type": "TAKE_PROFIT", "status": "FILLED", "avgPrice": "25.8", "updateTime": now_ms - 5_000}]},
    })
    c2 = tracker.reconcile_exchange_trades("HYPE-USDT", cfg)
    assert len(c2) == 1
    # realizedProfit 4.80 minus maker_retest entry + maker_tp fees (~$0.06) -> ~4.74 (NOT ~1.05!)
    assert 4.50 < float(c2[0]["pnl_usd"]) < 4.80

    # 3. Per-row time_stop_bars=6 fires TIME_STOP_REQ on live/VST exchange trade even when global max_bars=96
    tr3 = tmp_path / "trades3.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(tr3))
    t0 = 1_760_000_000_000
    tracker.log_signal(
        _sample_early_sig("SIG_EX_TS"), "HYPE-USDT", t0,
        exec_mode="vst", order_id="E3", sl_order_id="S3", tp_order_id="T3",
    )
    bars = [
        {"ts": t0 + k * 900_000, "open": 25.0, "high": 25.3, "low": 24.8, "close": 25.1, "volume": 1000.0}
        for k in range(1, 7)
    ]
    _, events = tracker.grade_open_trades("HYPE-USDT", pd.DataFrame(bars), {"max_bars": 96})
    ts_evs = [e for e in events if e["type"] == "TIME_STOP_REQ"]
    assert len(ts_evs) == 1
    assert ts_evs[0]["signal_id"] == "SIG_EX_TS"


# ---------------------------------------------------------------------------
# 3. Telegram: normalize_symbol, /config v7 tab, /set guards, /pair set & test
# ---------------------------------------------------------------------------

def test_telegram_normalize_config_v7_set_guards_and_pair_cmds(monkeypatch, tmp_path):
    _patch_tracker_files(monkeypatch, tmp_path)
    monkeypatch.setattr(telegram_bot, "TELEGRAM_TOKEN", "tok")
    monkeypatch.setattr(telegram_bot, "TELEGRAM_CHAT_ID", "123")
    monkeypatch.setattr(telegram_bot, "edit_telegram", lambda *a, **kw: None)
    monkeypatch.setattr(telegram_bot, "answer_callback", lambda *a, **kw: None)
    monkeypatch.setattr(telegram_bot, "_run_config_diff", lambda *a, **kw: "")

    sent = []
    monkeypatch.setattr(telegram_bot, "send_telegram", lambda msg, reply_markup=None, state=None: sent.append((msg, reply_markup)))

    assert telegram_bot.normalize_symbol("hype") == "HYPE-USDT"
    assert telegram_bot.normalize_symbol("HYPE") == "HYPE-USDT"
    assert telegram_bot.normalize_symbol("HYPEUSDT") == "HYPE-USDT"
    assert telegram_bot.normalize_symbol("hype/usdt") == "HYPE-USDT"

    cfg = _base_config()
    txt, mk = telegram_bot._config_view(cfg, "v7")
    assert "AI Risk Governor" in txt
    assert "max_portfolio_risk_pct" in txt
    assert "view:pairs" in json.dumps(mk)

    pending_updates = []

    class FakeResp:
        def raise_for_status(self):
            pass
        def json(self):
            return {"ok": True, "result": list(pending_updates)}

    monkeypatch.setattr(telegram_bot.requests, "get", lambda *a, **kw: FakeResp())
    state = {"last_update_id": 0, "tracked_msg_ids": [], "pending_ai_signals": {}, "paused": False, "equity": 100.0}

    # 1. Valid /set updates + out-of-range rejection + ai_gov_mode=live guard when N < 30
    pending_updates[:] = [
        {"update_id": 1, "message": {"message_id": 1, "chat": {"id": 123}, "text": "/set max_portfolio_risk_pct 8.5"}},
        {"update_id": 2, "message": {"message_id": 2, "chat": {"id": 123}, "text": "/set max_portfolio_risk_pct 25.0"}},
        {"update_id": 3, "message": {"message_id": 3, "chat": {"id": 123}, "text": "/set max_total_open_positions 3"}},
        {"update_id": 4, "message": {"message_id": 4, "chat": {"id": 123}, "text": "/set ai_gov_min_trades 40"}},
        {"update_id": 5, "message": {"message_id": 5, "chat": {"id": 123}, "text": "/set ai_gov_mode live"}},
    ]
    chg, _ = telegram_bot.process_commands(cfg, state)
    assert chg is True
    assert cfg["risk"]["max_portfolio_risk_pct"] == 8.5
    assert cfg["risk"]["max_total_open_positions"] == 3
    assert cfg["ai_governor"]["min_shadow_trades"] == 40
    assert cfg["ai_governor"]["mode"] == "shadow"  # blocked!
    assert any("Blocked: cannot switch AI Governor to LIVE veto" in m for m, _ in sent)

    # Once N >= min_shadow_trades AND AI PF > Raw PF, ai_gov_mode=live succeeds
    rows = []
    for i in range(42):
        r = {c: "" for c in tracker.COLUMNS}
        r["signal_id"] = f"G{i}"
        r["timestamp_utc"] = (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)).isoformat()
        r["exit_time_utc"] = (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i + 1)).isoformat()
        r["symbol"] = "SOL-USDT"
        r["side"] = "LONG"
        r["status"] = "TP_HIT" if i < 25 else "SL_HIT"
        r["pnl_usd"] = "3.0" if i < 25 else "-2.0"
        r["ai_mult"] = "1.0" if i < 25 else "0.0"
        rows.append(r)
    pd.DataFrame(rows, columns=tracker.COLUMNS).to_csv(tracker.TRADES_FILE, index=False)

    pending_updates[:] = [
        {"update_id": 6, "message": {"message_id": 6, "chat": {"id": 123}, "text": "/set ai_gov_mode live"}},
    ]
    telegram_bot.process_commands(cfg, state)
    assert cfg["ai_governor"]["mode"] == "live"

    # 2. /pair set shorthand normalization + range checks
    pending_updates[:] = [
        {"update_id": 7, "message": {"message_id": 7, "chat": {"id": 123}, "text": "/pair set hype rr_fixed 1.9"}},
        {"update_id": 8, "message": {"message_id": 8, "chat": {"id": 123}, "text": "/pair set HYPEUSDT time_stop_bars 8"}},
        {"update_id": 9, "message": {"message_id": 9, "chat": {"id": 123}, "text": "/pair set hype risk_pct 9.0"}},  # out of range
    ]
    telegram_bot.process_commands(cfg, state)
    assert cfg["pairs"]["HYPE-USDT"]["params"]["rr_fixed"] == 1.9
    assert cfg["pairs"]["HYPE-USDT"]["params"]["time_stop_bars"] == 8
    assert cfg["pairs"]["HYPE-USDT"]["params"]["risk_pct"] == 3.0  # rejected 9.0

    # 3. /pair test strategy=early_ifvg passes strategy to worker thread
    df_stub = pd.DataFrame({
        "ts": 1_760_000_000_000 + np.arange(300, dtype=np.int64) * 900_000,
        "open": np.full(300, 25.0), "high": np.full(300, 25.2),
        "low": np.full(300, 24.8), "close": np.full(300, 25.1), "volume": np.full(300, 1000.0),
    })
    seen_bt_strat = []
    monkeypatch.setattr(sweep, "load_dataset", lambda *a, **kw: (df_stub, df_stub, df_stub, None))
    monkeypatch.setattr(sweep, "_slice_walk_forward", lambda *a, **kw: ((df_stub, df_stub, df_stub, None), (df_stub, df_stub, df_stub, None)))
    monkeypatch.setattr(
        telegram_bot.backtester,
        "run_backtest",
        lambda d15, d1h, d4h, c, *a, **kw: (
            seen_bt_strat.append(c["strategy"]["name"]),
            {"n": 10, "wr": 60.0, "pf": 1.7, "exp_r": 0.4, "net": 12.0, "max_dd_pct": 5.0, "max_eq_dd_pct": 7.0, "avg_adv_sel_1b_r": 0.1, "avg_adv_sel_3b_r": 0.2, "total_fees": 1.2},
        )[1],
    )
    pending_updates[:] = [
        {"update_id": 10, "message": {"message_id": 10, "chat": {"id": 123}, "text": "/pair test hype strategy=early_ifvg days=90"}},
    ]
    telegram_bot.process_commands(cfg, state)
    telegram_bot._PAIR_TEST_STATE["thread"].join(timeout=3.0)
    assert "early_ifvg" in seen_bt_strat
    assert any("early_ifvg" in m for m, _ in sent)


# ---------------------------------------------------------------------------
# 4. Sweep: --mode screen-ifvg ranking and 5-gate evaluation
# ---------------------------------------------------------------------------

def test_sweep_screen_ifvg_ranking_and_gates(monkeypatch, tmp_path):
    cfg = _base_config()
    df_stub = pd.DataFrame({
        "ts": 1_760_000_000_000 + np.arange(2000, dtype=np.int64) * 900_000,
        "open": np.full(2000, 10.0), "high": np.full(2000, 10.2),
        "low": np.full(2000, 9.8), "close": np.full(2000, 10.1), "volume": np.full(2000, 1000.0),
    })
    monkeypatch.setattr(market_specs, "get_live_commission_rates", lambda *a, **kw: {"taker_pct": 0.05, "maker_pct": 0.02, "source": "mock"})
    monkeypatch.setattr(market_specs, "get_contract_spec", lambda sym, refresh=False: {"mintick": 0.001, "min_qty": 0.1, "price_prec": 3, "qty_prec": 2})

    def fake_load(c, days=180, need_btc=False, refresh=False):
        sym = c["symbols"][0]
        if sym == "SHORT-USDT":
            return df_stub.iloc[:100].reset_index(drop=True), df_stub.iloc[:30], df_stub.iloc[:10], None
        return df_stub, df_stub, df_stub, None

    monkeypatch.setattr(sweep, "load_dataset", fake_load)

    def fake_bt(d15, d1h, d4h, c, *a, **kw):
        assert c["early_catcher"]["maker_fill_penetration_pct"] == 0.05
        assert c["early_catcher"]["entry_mode"] == "maker_retest"
        sym = c["symbols"][0]
        if sym == "WIN-USDT":
            return {"n": 10, "signals_total": 15, "signals_filled": 10, "gross_win": 32.0, "gross_loss": 20.0, "net": 10.0, "total_fees": 2.0, "pf": 1.6, "exp_r": 0.3, "max_eq_dd_pct": 12.0, "avg_adv_sel_1b_r": 0.1, "avg_adv_sel_3b_r": 0.25}
        return {"n": 10, "signals_total": 15, "signals_filled": 10, "gross_win": 18.0, "gross_loss": 20.0, "net": -4.0, "total_fees": 2.0, "pf": 0.9, "exp_r": -0.1, "max_eq_dd_pct": 18.0, "avg_adv_sel_1b_r": -0.1, "avg_adv_sel_3b_r": -0.2}

    monkeypatch.setattr(sweep.backtester, "run_backtest", fake_bt)
    out_csv = tmp_path / "screen.csv"
    rows = sweep.run_screen_ifvg(cfg, ["LOSE-USDT", "WIN-USDT", "SHORT-USDT"], days=180, wf_windows=5, out_path=str(out_csv))

    assert [r["symbol"] for r in rows] == ["WIN-USDT", "LOSE-USDT", "SHORT-USDT"]
    assert rows[0]["verdict"] == "PASS"
    assert rows[1]["verdict"].startswith("FAIL(")
    assert rows[2]["verdict"] == "SKIP"
    assert out_csv.exists()

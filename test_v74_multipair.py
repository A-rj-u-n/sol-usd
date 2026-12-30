import io
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import bingx_api
import charting
import main
import market_specs
import state_io
import telegram_bot
import tracker


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _make_bars(n: int, bar_ms: int = 900_000, start_ms: int = 1_750_000_000_000, px0: float = 100.0) -> pd.DataFrame:
    ts = start_ms + np.arange(n, dtype=np.int64) * bar_ms
    closes = px0 + np.sin(np.arange(n) / 8.0) * 1.5
    opens = np.roll(closes, 1)
    opens[0] = px0
    highs = np.maximum(opens, closes) + 0.5
    lows = np.minimum(opens, closes) - 0.5
    vols = np.full(n, 1500.0)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


# ---------------------------------------------------------------------------
# 1. load_and_merge_config + /undo snapshots (capped at 5)
# ---------------------------------------------------------------------------

def test_load_and_merge_config_and_undo_snapshots(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.json"
    ex_path = tmp_path / "config.example.json"

    ex_cfg = _example_cfg()
    ex_cfg["risk"]["new_v8_flag"] = True
    ex_path.write_text(json.dumps(ex_cfg, indent=2), encoding="utf-8")

    # Bootstrap when config.json missing
    boot, added_boot = state_io.load_and_merge_config(str(cfg_path), str(ex_path))
    assert added_boot == ["<bootstrapped>"]
    assert cfg_path.exists()
    assert boot["pairs"]["SOL-USDT"]["market"] == "perp"
    assert boot["pairs"]["SOL-USDT"]["exec_tf"] == "15m"
    assert boot["shock_and_ai"]["ai_shock_entries"] is False

    # Existing live config with custom pair/mode MUST NOT be overwritten
    live = {
        "pairs": {
            "DOGE-USDT": {"mode": "live", "strategy": "v6.1"},
        },
        "risk": {"risk_pct": 1.25},
        "shock_and_ai": {},
    }
    cfg_path.write_text(json.dumps(live, indent=2), encoding="utf-8")
    merged, added = state_io.load_and_merge_config(str(cfg_path), str(ex_path))
    assert "DOGE-USDT" in merged["pairs"]
    assert merged["pairs"]["DOGE-USDT"]["mode"] == "live"
    assert merged["pairs"]["DOGE-USDT"]["market"] == "perp"
    assert merged["pairs"]["DOGE-USDT"]["exec_tf"] == "15m"
    assert "SOL-USDT" not in merged["pairs"]  # never auto-inject template pairs
    assert merged["risk"]["risk_pct"] == 1.25  # preserve live override
    assert merged["risk"]["new_v8_flag"] is True
    assert merged["shock_and_ai"]["ai_shock_entries"] is False
    assert "risk.new_v8_flag" in added

    # Snapshot cap strictly <= 5 and /undo restores latest snapshot with diff
    for i in range(7):
        snap_data = {"pairs": {"DOGE-USDT": {"mode": "shadow", "strategy": "v6.1"}}, "risk": {"risk_pct": float(i + 1)}}
        state_io.save_config_snapshot(str(cfg_path), data=snap_data, reason=f"step_{i}")
    snaps = state_io.list_config_snapshots(str(cfg_path))
    assert len(snaps) == 5

    cur = {"pairs": {"DOGE-USDT": {"mode": "shadow", "strategy": "v6.1"}}, "risk": {"risk_pct": 9.9}}
    ok, restored, diffs, fname = state_io.restore_latest_config_snapshot(str(cfg_path), current_cfg=cur)
    assert ok is True
    assert restored["risk"]["risk_pct"] == 7.0
    assert any("risk.risk_pct" in d for d in diffs)
    assert fname.startswith("config_")
    assert len(state_io.list_config_snapshots(str(cfg_path))) == 4


# ---------------------------------------------------------------------------
# 2. Strict per-pair anti-tilt & cooldown isolation
# ---------------------------------------------------------------------------

def test_strict_per_pair_state_isolation(tmp_path, monkeypatch):
    cfg = _example_cfg()
    cfg["notifications"]["notify_on_close"] = False
    cfg["risk"]["anti_tilt"] = True
    cfg["risk"]["anti_tilt_losses"] = 2
    st_path = tmp_path / "bot_state.json"
    monkeypatch.setattr(main, "STATE_FILE", str(st_path))
    monkeypatch.setattr(main.telegram_bot, "send_telegram", lambda *a, **k: None)

    st = main.load_state(50.0, notify_heartbeat=False, primary_symbol="SOL-USDT", configured_symbols=["SOL-USDT", "HYPE-USDT"])
    # Seed 2 consecutive losses on SOL-USDT
    closed_sol = [
        {"signal_id": "s1", "symbol": "SOL-USDT", "side": "LONG", "trigger": "PB", "pnl_usd": -2.0, "r_multiple": -1.0, "status": "SL_HIT", "exec_mode": "vst"},
        {"signal_id": "s2", "symbol": "SOL-USDT", "side": "LONG", "trigger": "BO", "pnl_usd": -2.0, "r_multiple": -1.0, "status": "SL_HIT", "exec_mode": "vst"},
    ]
    main._handle_closed_trades(closed_sol, cfg, st, exit_bar_ts=1_750_000_900_000)

    sol_ps = main._get_pair_state(st, "SOL-USDT", "SOL-USDT")
    hype_ps = main._get_pair_state(st, "HYPE-USDT", "SOL-USDT")

    assert sol_ps["consecutive_losses"] == 2
    assert sol_ps["anti_tilt_active"] is True
    assert sol_ps["losses_today"] == 2
    assert sol_ps["last_exit_ts"] == 1_750_000_900_000
    assert sol_ps["last_exit_side"] == "LONG"
    assert sol_ps["last_was_loss"] is True

    # HYPE-USDT MUST be completely untouched!
    assert hype_ps["consecutive_losses"] == 0
    assert hype_ps["anti_tilt_active"] is False
    assert hype_ps["losses_today"] == 0
    assert hype_ps["last_exit_ts"] == 0
    assert hype_ps["last_exit_side"] is None
    assert hype_ps["last_was_loss"] is False


# ---------------------------------------------------------------------------
# 3. Multi-pair /status overview, /status HYPE deep dive, & IFVG/SQZ filters
# ---------------------------------------------------------------------------

def test_multipair_status_and_perf_autopsy_filters(tmp_path, monkeypatch):
    t_csv = tmp_path / "trades.csv"
    s_csv = tmp_path / "shadow_signals.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(t_csv))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(s_csv))
    monkeypatch.setattr(telegram_bot.bingx_api, "fetch_live_ticker", lambda sym, **kw: {"price": 100.0 if "SOL" in sym else 25.0, "change_pct": 1.2, "funding_rate": 0.01})
    monkeypatch.setattr(telegram_bot.ai_analyst, "check_macro_defense", lambda cfg: {"active": False, "warning": False, "event": "", "mins_to_event": None})

    cfg = _example_cfg()
    state = {
        "equity": 52.0,
        "day_start_equity": 50.0,
        "alerts_today": 1,
        "paused": False,
        "pair_regimes": {
            "SOL-USDT": {"state": "TREND", "adx4": 28.0, "er4": 0.4},
            "HYPE-USDT": {"state": "CHOP", "adx4": 12.0, "er4": 0.1},
        },
        "pair_states": {
            "SOL-USDT": {"consecutive_losses": 2, "anti_tilt_active": True, "losses_today": 2, "last_context": {"price": 100.0, "scoreL": 8, "scoreS": 2, "rsi15": 55, "rsi1": 60, "rsi2": 58, "adx15": 24, "adx1": 26, "adx2": 28, "chop": 42, "atr_rank": 50, "ema21": 99.0, "ema50": 98.0, "ema200": 95.0}},
            "HYPE-USDT": {"consecutive_losses": 0, "anti_tilt_active": False, "losses_today": 0, "last_context": {"price": 25.0, "scoreL": 0, "scoreS": 0, "rsi15": 48, "rsi1": 49, "rsi2": 50, "adx15": 15, "adx1": 14, "adx2": 12, "chop": 61, "atr_rank": 35, "ema21": 25.1, "ema50": 25.2, "ema200": 24.8}},
        },
    }

    txt_ov, mk_ov = telegram_bot._status_view(cfg, state)
    assert "SOL-MTF v7.4" in txt_ov
    assert "SOL-USDT" in txt_ov and "HYPE-USDT" in txt_ov
    assert "L:8/9 S:2/9" in txt_ov
    assert "IFVG / FeeGate" in txt_ov
    assert "2L" in txt_ov and "0L" in txt_ov
    all_cbs = [btn["callback_data"] for row in mk_ov["inline_keyboard"] for btn in row]
    assert "view:status:SOL-USDT" in all_cbs
    assert "view:status:HYPE-USDT" in all_cbs

    txt_hype, _ = telegram_bot._status_view(cfg, state, symbol="hype")
    assert "HYPE-USDT Deep Dive" in txt_hype
    assert "Pair Anti-Tilt:" in txt_hype
    assert "OFF" in txt_hype and "0L streak" in txt_hype

    # Write mixed closed rows across SOL (PB) and HYPE (IFVG) and ETH (SQZ)
    rows = [
        {"signal_id": "sol1", "symbol": "SOL-USDT", "side": "LONG", "trigger": "PB", "exec_mode": "vst", "status": "TP_HIT", "pnl_usd": "3.00", "r_multiple": "2.00", "timestamp_utc": "2026-12-29T10:00:00Z", "exit_time_utc": "2026-12-29T12:00:00Z", "entry": "100", "sl": "98", "tp2": "104", "exit_price": "104", "setup_verdict": "SETUP_CLEAN_WIN", "exit_verdict": "BOT_TP_HIT"},
        {"signal_id": "hype1", "symbol": "HYPE-USDT", "side": "SHORT", "trigger": "IFVG", "exec_mode": "vst", "status": "TP_HIT", "pnl_usd": "2.40", "r_multiple": "1.60", "timestamp_utc": "2026-12-29T11:00:00Z", "exit_time_utc": "2026-12-29T12:15:00Z", "entry": "25", "sl": "25.5", "tp2": "24.2", "exit_price": "24.2", "setup_verdict": "SETUP_CLEAN_WIN", "exit_verdict": "BOT_TP_HIT"},
        {"signal_id": "eth1", "symbol": "ETH-USDT", "side": "LONG", "trigger": "SQZ", "exec_mode": "paper", "status": "SL_HIT", "pnl_usd": "-1.50", "r_multiple": "-1.00", "timestamp_utc": "2026-12-29T13:00:00Z", "exit_time_utc": "2026-12-29T14:00:00Z", "entry": "3000", "sl": "2970", "tp2": "3054", "exit_price": "2970", "setup_verdict": "SETUP_WRONG_CALL", "exit_verdict": "BOT_SL_GOOD"},
    ]
    state_io.atomic_write_csv(str(t_csv), tracker.COLUMNS, rows)

    ov_hype, _ = tracker.compute_stats(50.0, mode_filter="all", symbol_filter="HYPE-USDT")
    assert ov_hype["n"] == 1 and ov_hype["net"] == pytest.approx(2.40)

    perf_txt, perf_mk = telegram_bot._perf_view(cfg, "all", symbol_filter="HYPE-USDT")
    assert "HYPE-USDT" in perf_txt and "1W" in perf_txt
    perf_cbs = [b["callback_data"] for row in perf_mk["inline_keyboard"] for b in row]
    assert "view:perf:all:HYPE-USDT" in perf_cbs

    aut_ifvg, aut_mk = telegram_bot._autopsy_view("IFVG", "all", symbol_filter="HYPE-USDT", config=cfg)
    assert "IFVG" in aut_ifvg and "1 trades" in aut_ifvg
    aut_cbs = [b["callback_data"] for row in aut_mk["inline_keyboard"] for b in row]
    assert any(":IFVG:" in c for c in aut_cbs)
    assert any(":SQZ:" in c for c in aut_cbs)

    aut_sqz = tracker.compute_autopsy_report("SQZ", "all", symbol_filter="ETH-USDT")
    assert "SQZ" in aut_sqz and "1 trades" in aut_sqz


# ---------------------------------------------------------------------------
# 4. BingX code=109500 retry + main.py fail-safe skip on HTF fetch error
# ---------------------------------------------------------------------------

def test_bingx_109500_retry_and_main_failsafe_htf_skip(monkeypatch, tmp_path):
    sleeps = []
    monkeypatch.setattr(bingx_api.time, "sleep", lambda s: sleeps.append(s))
    now_ms = int(time.time() * 1000)
    bar_ms = 900_000
    closed_ts = (now_ms // bar_ms - 1) * bar_ms
    calls = {"n": 0}

    class FakeResp:
        def __init__(self, payload):
            self._p = payload
        def raise_for_status(self):
            pass
        def json(self):
            return self._p

    def fake_get(url, params=None, timeout=15):
        calls["n"] += 1
        if calls["n"] <= 2:
            return FakeResp({"code": 109500, "msg": "quote service unavailable", "data": None})
        return FakeResp({"code": 0, "data": [
            {"time": closed_ts - bar_ms, "open": "100", "high": "101", "low": "99", "close": "100.5", "volume": "500"},
            {"time": closed_ts, "open": "100.5", "high": "101.2", "low": "100", "close": "101.0", "volume": "600"},
        ]})

    monkeypatch.setattr(bingx_api.requests, "get", fake_get)
    df = bingx_api.fetch_klines("SOL-USDT", "15m", 10, {"max_retries": 4})
    assert len(df) == 2
    assert calls["n"] == 3
    assert sleeps[:2] == [1.5, 3.0]

    # main.py must skip evaluating AND must NOT mark last_scanned_bar_ts if HTF fetch fails
    cfg = _example_cfg()
    cfg["execution"]["enabled"] = False
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["pairs"] = {"SOL-USDT": {"mode": "shadow", "strategy": "v6.1", "market": "perp", "exec_tf": "15m"}}
    cfg_path = tmp_path / "config.json"
    ex_path = tmp_path / "config.example.json"
    st_path = tmp_path / "bot_state.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    ex_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setattr(main, "CONFIG_FILE", str(cfg_path))
    monkeypatch.setattr(main, "CONFIG_EXAMPLE_FILE", str(ex_path))
    monkeypatch.setattr(main, "STATE_FILE", str(st_path))
    monkeypatch.setattr(tracker, "TRADES_FILE", str(tmp_path / "trades.csv"))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(tmp_path / "shadow.csv"))
    monkeypatch.setattr(main.telegram_bot, "process_commands", lambda c, s: (False, False))
    monkeypatch.setattr(main.telegram_bot, "send_telegram", lambda *a, **k: None)
    monkeypatch.setattr(main.ai_analyst, "check_macro_defense", lambda c: {"warning": False, "active": False, "event": "", "mins_to_event": None})
    monkeypatch.setattr(main.intel_feed, "maybe_refresh_intel_async", lambda *a, **k: None)
    monkeypatch.setattr(main.time, "sleep", lambda _: None)

    eval_called = {"n": 0}
    monkeypatch.setattr(main.indicators, "evaluate_bar", lambda *a, **k: eval_called.__setitem__("n", eval_called["n"] + 1) or {"signal": None, "reason": "ok", "context": {}})

    df_15 = _make_bars(100, 900_000, start_ms=closed_ts - 99 * 900_000)

    def fake_fetch_htf_fail(sym, tf, lim=300, api_cfg=None):
        if tf == "15m":
            return df_15
        raise ValueError(f"109500 HTF unavailable for {tf}")

    monkeypatch.setattr(main.bingx_api, "fetch_klines", fake_fetch_htf_fail)
    main.run_once(now_utc=datetime(2026, 12, 30, 12, 15, 3, tzinfo=timezone.utc))

    assert eval_called["n"] == 0
    saved_st = json.loads(st_path.read_text(encoding="utf-8"))
    assert saved_st["pair_states"]["SOL-USDT"]["last_scanned_bar_ts"] == {}


# ---------------------------------------------------------------------------
# 5. /replay chart rendering + ai_shock_entries=False gating
# ---------------------------------------------------------------------------

def test_replay_chart_worker_and_ai_shock_entries_gate(tmp_path, monkeypatch):
    t_csv = tmp_path / "trades.csv"
    s_csv = tmp_path / "shadow_signals.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(t_csv))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(s_csv))

    ent_ms = int(pd.Timestamp("2026-12-29T10:00:00Z").timestamp() * 1000)
    rows = [{
        "signal_id": "SOL_REPLAY_1", "symbol": "SOL-USDT", "side": "LONG", "trigger": "IFVG",
        "exec_mode": "vst", "exec_tf": "15m", "status": "TP_HIT",
        "timestamp_utc": "2026-12-29T10:00:00Z", "exit_time_utc": "2026-12-29T11:30:00Z",
        "entry": "100.0", "sl": "98.5", "tp2": "102.4", "exit_price": "102.4",
        "pnl_usd": "2.40", "r_multiple": "1.60",
        "setup_verdict": "SETUP_CLEAN_WIN", "exit_verdict": "BOT_TP_HIT",
    }]
    state_io.atomic_write_csv(str(t_csv), tracker.COLUMNS, rows)

    df = _make_bars(80, 900_000, start_ms=ent_ms - 40 * 900_000)
    monkeypatch.setattr(telegram_bot.bingx_api, "fetch_klines", lambda *a, **k: df)
    sent = {}

    def fake_send_photo(buf, caption="", state=None):
        sent["bytes"] = buf.getvalue()
        sent["caption"] = caption
        return 123

    monkeypatch.setattr(telegram_bot, "send_photo", fake_send_photo)
    monkeypatch.setattr(telegram_bot, "send_telegram", lambda msg, **k: sent.setdefault("err", msg))

    ok, msg = telegram_bot._start_replay_worker("SOL_REPLAY_1", _example_cfg(), state={})
    assert ok is True
    telegram_bot._CHART_STATE["thread"].join(timeout=10)
    assert sent.get("bytes", b"").startswith(b"\x89PNG")
    assert "SOL_REPLAY_1" in sent.get("caption", "")
    assert "1.60R" in sent.get("caption", "")

    # Verify ai_shock_entries=False suppresses legacy NC_LONG / SW_LONG entry proposals
    cfg = _example_cfg()
    cfg["execution"]["enabled"] = False
    cfg["shock_and_ai"]["enabled"] = True
    cfg["shock_and_ai"]["ai_shock_entries"] = False
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["pairs"] = {"SOL-USDT": {"mode": "vst", "strategy": "v6.1", "market": "perp", "exec_tf": "15m"}}
    cfg_path = tmp_path / "config.json"
    ex_path = tmp_path / "config.example.json"
    st_path = tmp_path / "bot_state.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    ex_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setattr(main, "CONFIG_FILE", str(cfg_path))
    monkeypatch.setattr(main, "CONFIG_EXAMPLE_FILE", str(ex_path))
    monkeypatch.setattr(main, "STATE_FILE", str(st_path))
    monkeypatch.setattr(main.telegram_bot, "process_commands", lambda c, s: (False, False))
    monkeypatch.setattr(main.telegram_bot, "send_telegram", lambda *a, **k: None)
    monkeypatch.setattr(main.ai_analyst, "check_macro_defense", lambda c: {"warning": False, "active": False, "event": "", "mins_to_event": None})
    monkeypatch.setattr(main.intel_feed, "maybe_refresh_intel_async", lambda *a, **k: None)
    monkeypatch.setattr(main.bingx_api, "fetch_klines", lambda *a, **k: df)
    monkeypatch.setattr(main.bingx_api, "fetch_live_ticker", lambda *a, **k: {"price": 100.0, "funding_rate": 0.0})
    monkeypatch.setattr(main.indicators, "compute_htf_context", lambda *a, **k: {"dir": 1})
    monkeypatch.setattr(main.indicators, "evaluate_bar", lambda *a, **k: {
        "signal": None,
        "reason": "shock",
        "context": {"price": 100.0, "high": 103.0, "low": 97.0, "atr": 1.0, "range_atr": 6.0, "vol_mult": 4.0, "shock_detected": True},
    })
    monkeypatch.setattr(main.ai_analyst, "analyze_market_with_gemini", lambda *a, **k: {
        "classification": "LIQUIDATION_SWEEP", "trigger": "SW_LONG", "confidence": 85, "summary": "shock", "headlines": []
    })
    monkeypatch.setattr(main.time, "sleep", lambda _: None)
    built = {"n": 0}
    monkeypatch.setattr(main, "_build_ai_event_signal", lambda *a, **k: built.__setitem__("n", built["n"] + 1) or {"side": "LONG"})

    main.run_once(now_utc=datetime(2026, 12, 30, 12, 15, 3, tzinfo=timezone.utc))
    assert built["n"] == 0
    saved_st = json.loads(st_path.read_text(encoding="utf-8"))
    assert saved_st.get("pending_ai_signals") == {}

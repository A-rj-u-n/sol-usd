import json
import os
import threading
import time

import numpy as np
import pandas as pd
import pytest
import requests

import ai_analyst
import anomaly_radar
import bingx_api
import charting
import market_specs
import telegram_bot


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _base_config() -> dict:
    with open(os.path.join(BASE_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _make_15m_df(n: int = 120, base_px: float = 1.0, spike_vol: float = 10.0) -> pd.DataFrame:
    end_ms = 1_760_000_000_000
    ts = [end_ms - (n - 1 - i) * 900_000 for i in range(n)]
    closes = np.linspace(base_px * 0.92, base_px, n)
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) * 1.01
    lows = np.minimum(opens, closes) * 0.99
    vols = np.full(n, 1000.0)
    vols[-1] = 1000.0 * spike_vol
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
# 1. Isolated 2-Stage Anomaly Radar
# ---------------------------------------------------------------------------

def test_anomaly_radar_hard_boundary_no_execution_imports():
    import ast
    with open(os.path.join(BASE_DIR, "anomaly_radar.py"), "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "execution" not in imported
    assert "tracker" not in imported


def test_anomaly_radar_two_stage_funnel_ring_buffer_cooldown_mute(monkeypatch, tmp_path):
    st_path = tmp_path / "anomaly_state.json"
    cfg = _base_config()
    now = 1_760_000_000.0

    # Pre-seed 40 old/fresh snapshots to verify ring buffer trims to <= 36 entries and <= 6h
    snaps = []
    for k in range(40):
        ts_k = now - (42 - k) * 600.0  # oldest > 6h ago
        snaps.append({
            "ts": ts_k,
            "data": {
                "EARLY-USDT": [10.0, 8_000_000.0, 0.0001, 12.0],
                "EXT-USDT": [20.0, 15_000_000.0, 0.0008, 65.0],
                "MUTED-USDT": [5.0, 10_000_000.0, 0.0001, 20.0],
                "FUND-USDT": [1.0, 9_000_000.0, -0.0006, 5.0],
            },
        })
    anomaly_radar.save_state({"last_scan_ts": now - 600, "snapshots": snaps, "oi_cache": {}, "cooldowns": {}, "muted_until": {}, "recent_alerts": []}, str(st_path))
    anomaly_radar.mute_symbol("MUTED-USDT", hours=24.0, state_path=str(st_path), now_ts=now)

    stage1_calls = []

    def fake_tickers(timeout=10, exec_cfg=None):
        stage1_calls.append("ticker")
        return {
            "ok": True,
            "tickers": {
                "EARLY-USDT": {"symbol": "EARLY-USDT", "last_price": 10.9, "quote_volume": 9_500_000.0, "change_pct": 18.0, "spread_bps": 3.0},      # +9% 1h, <50% 24h -> EARLY_IGNITION
                "EXT-USDT": {"symbol": "EXT-USDT", "last_price": 23.0, "quote_volume": 19_000_000.0, "change_pct": 68.0, "spread_bps": 6.5},         # +15% 1h, >=50% 24h -> EXTENDED_SQUEEZE
                "MUTED-USDT": {"symbol": "MUTED-USDT", "last_price": 6.0, "quote_volume": 12_000_000.0, "change_pct": 25.0, "spread_bps": 2.5},      # muted 24h
                "FUND-USDT": {"symbol": "FUND-USDT", "last_price": 1.04, "quote_volume": 11_000_000.0, "change_pct": 8.0, "spread_bps": 3.2},        # +4% 1h + |fr|=0.06% >= 0.05%
                "TINY-USDT": {"symbol": "TINY-USDT", "last_price": 2.0, "quote_volume": 1_000_000.0, "change_pct": 90.0, "spread_bps": 5.0},         # < $5M dropped
                "NCCOGOLD2USD-USDT": {"symbol": "NCCOGOLD2USD-USDT", "last_price": 3600.0, "quote_volume": 900_000_000.0, "change_pct": 20.0, "spread_bps": 0.2},  # non-crypto
                "USDC-USDT": {"symbol": "USDC-USDT", "last_price": 1.0, "quote_volume": 500_000_000.0, "change_pct": 10.0, "spread_bps": 0.1},       # stablecoin
            },
        }

    def fake_prem(symbol=None, timeout=8, exec_cfg=None):
        stage1_calls.append(("prem", symbol))
        return {
            "ok": True,
            "items": {
                "EARLY-USDT": {"funding_rate": 0.01, "mins_to_funding": 60.0},
                "EXT-USDT": {"funding_rate": 0.08, "mins_to_funding": 30.0},
                "MUTED-USDT": {"funding_rate": 0.01, "mins_to_funding": 60.0},
                "FUND-USDT": {"funding_rate": -0.06, "mins_to_funding": 25.0},
            },
        }

    monkeypatch.setattr(bingx_api, "fetch_universe_tickers", fake_tickers)
    monkeypatch.setattr(bingx_api, "fetch_premium_index", fake_prem)
    monkeypatch.setattr(bingx_api, "fetch_klines", lambda sym, tf, lim=120, api_cfg=None: _make_15m_df(120, 10.0, spike_vol=4.2))
    monkeypatch.setattr(bingx_api, "fetch_book_ticker", lambda sym, exec_cfg=None: {"ok": True, "spread_bps": 3.1})
    monkeypatch.setattr(bingx_api, "fetch_open_interest", lambda sym, exec_cfg=None, oi_cache=None: {"ok": True, "open_interest": 1000.0, "oi_delta_pct": 5.2})
    monkeypatch.setattr(anomaly_radar.intel_feed, "load_cached_intel", lambda: {"articles": []})

    res = anomaly_radar.scan_anomalies(config=cfg, state_path=str(st_path), now_ts=now, spacing_sec=0.0, with_ai=False)
    assert res["ok"] is True
    assert stage1_calls == ["ticker", ("prem", None)]  # strictly 2 bulk Stage-1 calls
    assert res["snapshots_count"] <= 36

    by_sym = {a["symbol"]: a for a in res["alerts"]}
    assert set(by_sym.keys()) == {"EARLY-USDT", "EXT-USDT", "FUND-USDT"}
    assert by_sym["EARLY-USDT"]["classification"] == "EARLY_IGNITION"
    assert by_sym["EXT-USDT"]["classification"] == "EXTENDED_SQUEEZE"
    assert by_sym["FUND-USDT"]["classification"] == "EARLY_IGNITION"
    assert "MUTED-USDT" not in by_sym
    assert "TINY-USDT" not in by_sym
    assert "NCCOGOLD2USD-USDT" not in by_sym
    assert "USDC-USDT" not in by_sym

    # Second immediate sweep: cooldowns suppress duplicate alerts
    res2 = anomaly_radar.scan_anomalies(config=cfg, state_path=str(st_path), now_ts=now + 600, spacing_sec=0.0, with_ai=False)
    assert res2["ok"] is True
    assert res2["alerts"] == []

    # Unmute removes mute cleanly
    assert anomaly_radar.unmute_symbol("MUTED-USDT", state_path=str(st_path)) is True
    assert anomaly_radar.is_muted("MUTED-USDT", anomaly_radar.load_state(str(st_path)), now_ts=now) is False

    # API failure resilience: preserves persisted snapshots & alerts
    monkeypatch.setattr(bingx_api, "fetch_universe_tickers", lambda *a, **kw: {"ok": False, "msg": "109500"})
    res_err = anomaly_radar.scan_anomalies(config=cfg, state_path=str(st_path), now_ts=now + 1200, spacing_sec=0.0, with_ai=False)
    assert res_err["ok"] is False
    assert len(anomaly_radar.get_recent_alerts(limit=10, state_path=str(st_path))) == 3


# ---------------------------------------------------------------------------
# 2. AI Trade Dossier (strict JSON, empty-headline honesty, fail-open)
# ---------------------------------------------------------------------------

def test_generate_anomaly_dossier_json_honesty_and_fallback(monkeypatch):
    cfg = _base_config()
    tape = {
        "symbol": "MAGMA-USDT",
        "chg_1h_pct": 11.4,
        "chg_4h_pct": 19.0,
        "chg_24h_pct": 28.0,
        "vol_mult_15m": 4.8,
        "funding_rate_pct": -0.07,
        "funding_rate_dec": -0.0007,
        "spread_bps": 4.5,
        "quote_volume_usd": 14_000_000.0,
        "swings": {"low_15m": 0.041, "high_15m": 0.048, "low_1h": 0.037, "high_1h": 0.049},
    }

    # 1. Valid Gemini JSON with empty headlines -> code injects honest no-news note
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **kw: _FakeResp({
            "candidates": [{"content": {"parts": [{"text": json.dumps({
                "driver": "SHORT_SQUEEZE",
                "chase_verdict": "PULLBACK_ONLY",
                "strategy_fit": "early_ifvg",
                "summary": "Aggressive squeeze off negative funding.",
                "catalysts_or_risks": ["Negative funding -0.07%"],
                "key_levels": {"pullback_zone": "0.041-0.044", "invalidation": "0.037"},
            })}]}}]
        }),
    )
    d_ok = ai_analyst.generate_anomaly_dossier("MAGMA-USDT", tape, [], cfg)
    assert d_ok["ai_status"] == "ok"
    assert d_ok["driver"] == "SHORT_SQUEEZE"
    assert d_ok["chase_verdict"] == "PULLBACK_ONLY"
    assert d_ok["strategy_fit"] == "early_ifvg"
    assert ai_analyst.NO_NEWS_TEXT.lower() in d_ok["summary"].lower()

    # 2. Invalid enum falls back deterministically
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **kw: _FakeResp({
            "candidates": [{"content": {"parts": [{"text": '{"driver":"ALIENS","chase_verdict":"YOLO","strategy_fit":"magic","summary":"x"}'}]}}]
        }),
    )
    d_bad = ai_analyst.generate_anomaly_dossier("MAGMA-USDT", tape, [], cfg)
    assert d_bad["ai_status"] == "fallback"
    assert d_bad["driver"] == "SHORT_SQUEEZE"
    assert ai_analyst.NO_NEWS_TEXT in d_bad["catalysts_or_risks"]

    # 3. Timeout fails open deterministically
    def boom(*a, **kw):
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests, "post", boom)
    d_to = ai_analyst.generate_anomaly_dossier("MAGMA-USDT", dict(tape, chg_24h_pct=62.0), [], cfg)
    assert d_to["ai_status"] == "fallback"
    assert d_to["chase_verdict"] == "TOO_EXTENDED_AVOID"
    assert d_to["strategy_fit"] == "avoid"


# ---------------------------------------------------------------------------
# 3. Telegram QoL: /scan, /anomalies, universal /chart, callbacks, /set bounds
# ---------------------------------------------------------------------------

def test_telegram_scan_anomalies_chart_callbacks_and_escaping(monkeypatch, tmp_path):
    st_path = tmp_path / "anomaly_state.json"
    monkeypatch.setattr(anomaly_radar, "ANOMALY_STATE_FILE", str(st_path))
    monkeypatch.setattr(telegram_bot, "TELEGRAM_TOKEN", "tok")
    monkeypatch.setattr(telegram_bot, "TELEGRAM_CHAT_ID", "123")
    monkeypatch.setattr(telegram_bot, "edit_telegram", lambda *a, **kw: None)
    monkeypatch.setattr(telegram_bot, "answer_callback", lambda *a, **kw: None)

    sent_msgs = []
    sent_photos = []
    monkeypatch.setattr(telegram_bot, "send_telegram", lambda msg, reply_markup=None, state=None: sent_msgs.append((msg, reply_markup)))
    monkeypatch.setattr(telegram_bot, "send_photo", lambda png, caption="", state=None: sent_photos.append((png, caption)))

    # Menu registers /scan and /anomalies via setup_bot_menu alias
    cmds = {c["command"] for c in telegram_bot.BOT_COMMANDS}
    assert {"scan", "anomalies", "chart"}.issubset(cmds)
    assert telegram_bot.setup_bot_menu is telegram_bot.register_commands

    # Sub-dollar charting formatting
    assert charting._fmt_px(0.0004215) == "0.0004215"
    assert charting._fmt_px(0.04215) == "0.04215"
    assert charting._fmt_px(61.234) == "61.234"
    df_micro = _make_15m_df(100, base_px=0.00042)
    buf = charting.render_chart_png(df_micro, "MICRO-USDT", _base_config())
    assert buf.getvalue()[:8] == b"\x89PNG\r\n\x1a\n"

    # Mock contract validation, klines, intel (with HTML injection test!), dossier
    monkeypatch.setattr(
        market_specs,
        "validate_bingx_contract",
        lambda sym, base_url=None: (
            {"ok": True, "spec": {"symbol": sym, "mintick": 0.0001, "min_qty": 1.0, "min_usdt": 2.0}}
            if sym in ("MAGMA-USDT", "HYPE-USDT")
            else {"ok": False, "code": 109418, "msg": "Not listed"}
        ),
    )
    monkeypatch.setattr(bingx_api, "fetch_klines", lambda *a, **kw: _make_15m_df(120, base_px=0.045, spike_vol=5.0))
    monkeypatch.setattr(bingx_api, "fetch_book_ticker", lambda *a, **kw: {"ok": True, "spread_bps": 4.0})
    monkeypatch.setattr(bingx_api, "fetch_open_interest", lambda *a, **kw: {"ok": True, "open_interest": 5000.0, "oi_delta_pct": 8.0})
    monkeypatch.setattr(bingx_api, "fetch_premium_index", lambda *a, **kw: {"ok": True, "funding_rate": -0.06, "mins_to_funding": 20.0})
    monkeypatch.setattr(telegram_bot.intel_feed, "load_cached_intel", lambda: {"articles": [{"symbols": ["MAGMA"], "title": "MAGMA <script>alert(1)</script> listing"}]})
    monkeypatch.setattr(
        ai_analyst,
        "generate_anomaly_dossier",
        lambda sym, tape, hl, cfg: {
            "ai_status": "ok", "driver": "NEWS_CATALYST", "chase_verdict": "EARLY_WATCH", "strategy_fit": "early_ifvg",
            "summary": "Breakout <b>test</b>", "catalysts_or_risks": ["Risk <1>"],
            "key_levels": {"pullback_zone": "0.041-0.043", "invalidation": "0.039"},
        },
    )

    cfg = _base_config()
    state = {"last_update_id": 0, "tracked_msg_ids": [], "pending_ai_signals": {}, "paused": False, "equity": 100.0}
    updates = []
    monkeypatch.setattr(requests, "get", lambda *a, **kw: _FakeResp({"ok": True, "result": list(updates)}))

    # 1. /scan magma -> normalized, HTML escaped, 4 inline action buttons
    updates[:] = [{"update_id": 1, "message": {"message_id": 1, "chat": {"id": 123}, "text": "/scan magma"}}]
    telegram_bot.process_commands(cfg, state)
    telegram_bot._SCAN_STATE["thread"].join(timeout=3.0)
    dossier_msgs = [(m, mk) for m, mk in sent_msgs if "MAGMA-USDT" in m and "Driver:" in m]
    assert len(dossier_msgs) == 1
    d_txt, d_mk = dossier_msgs[0]
    assert "&lt;script&gt;" in d_txt and "<script>" not in d_txt
    mk_json = json.dumps(d_mk)
    for cb in ("anom:chart:MAGMA-USDT", "anom:test_ifvg:MAGMA-USDT", "anom:add_shadow:MAGMA-USDT", "anom:mute:MAGMA-USDT"):
        assert cb in mk_json

    # 2. /chart MAGMA renders PNG; /chart FAKE rejects cleanly
    updates[:] = [
        {"update_id": 2, "message": {"message_id": 2, "chat": {"id": 123}, "text": "/chart magma"}},
        {"update_id": 3, "message": {"message_id": 3, "chat": {"id": 123}, "text": "/chart fake"}},
    ]
    telegram_bot.process_commands(cfg, state)
    assert len(sent_photos) == 1 and "MAGMA-USDT" in sent_photos[0][1]
    assert any("FAKE-USDT" in m and "not an active" in m for m, _ in sent_msgs)

    # 3. Inline actions: Add Shadow & Mute 24h & Test IFVG
    started_tests = []
    monkeypatch.setattr(telegram_bot, "_start_pair_test_worker", lambda sym, c, **kw: (started_tests.append((sym, kw.get("strategy"))), (True, "started"))[1])
    updates[:] = [
        {"update_id": 4, "callback_query": {"id": "cb1", "data": "anom:add_shadow:MAGMA-USDT", "message": {"message_id": 10, "chat": {"id": 123}, "text": ""}}},
        {"update_id": 5, "callback_query": {"id": "cb2", "data": "anom:mute:MAGMA-USDT", "message": {"message_id": 11, "chat": {"id": 123}, "text": ""}}},
        {"update_id": 6, "callback_query": {"id": "cb3", "data": "anom:test_ifvg:MAGMA-USDT", "message": {"message_id": 12, "chat": {"id": 123}, "text": ""}}},
    ]
    chg, _ = telegram_bot.process_commands(cfg, state)
    assert chg is True
    assert cfg["pairs"]["MAGMA-USDT"]["mode"] == "shadow"
    assert cfg["pairs"]["MAGMA-USDT"]["strategy"] == "early_ifvg"
    assert anomaly_radar.is_muted("MAGMA-USDT", anomaly_radar.load_state(str(st_path))) is True
    assert started_tests == [("MAGMA-USDT", "early_ifvg")]

    # 4. /anomalies off / unmute / config v7 tab / /set bounds
    v7_txt, v7_mk = telegram_bot._config_view(cfg, "v7")
    assert "Anomaly Radar" in v7_txt
    assert "view:anomalies" in json.dumps(v7_mk)

    updates[:] = [
        {"update_id": 7, "message": {"message_id": 7, "chat": {"id": 123}, "text": "/anomalies off"}},
        {"update_id": 8, "message": {"message_id": 8, "chat": {"id": 123}, "text": "/anomalies unmute magma"}},
        {"update_id": 9, "message": {"message_id": 9, "chat": {"id": 123}, "text": "/set anomaly_enabled true"}},
        {"update_id": 10, "message": {"message_id": 10, "chat": {"id": 123}, "text": "/set anomaly_min_1h_pct 9.5"}},
        {"update_id": 11, "message": {"message_id": 11, "chat": {"id": 123}, "text": "/set anomaly_min_1h_pct 50.0"}},  # out of range
        {"update_id": 12, "message": {"message_id": 12, "chat": {"id": 123}, "text": "/set anomaly_min_vol_usd 8000000"}},
        {"update_id": 13, "message": {"message_id": 13, "chat": {"id": 123}, "text": "/set anomaly_min_vol_usd 500"}},  # out of range
    ]
    telegram_bot.process_commands(cfg, state)
    assert anomaly_radar.is_muted("MAGMA-USDT", anomaly_radar.load_state(str(st_path))) is False
    assert cfg["anomaly_radar"]["enabled"] is True
    assert cfg["anomaly_radar"]["min_1h_pct"] == 9.5
    assert cfg["anomaly_radar"]["min_vol_24h_usd"] == 8_000_000.0

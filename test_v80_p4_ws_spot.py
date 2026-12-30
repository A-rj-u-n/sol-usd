import gzip
import json
import os
import time
from datetime import datetime, timezone

import pytest

import adapters
import state_io
import telegram_bot
import tracker
import vm_hygiene
import ws_bus


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1. BingX WebSocket Bus: GZIP, Ping/Pong, ListenKey, Kline Cache & Callbacks
# ---------------------------------------------------------------------------

def test_ws_bus_gzip_ping_pong_cache_and_fill_callback(monkeypatch):
    cfg = _example_cfg()
    cfg["ws_bus"]["enabled"] = True
    cfg["ws_bus"]["listen_key_renew_min"] = 30
    bus = ws_bus.BingXWebSocketBus(cfg)

    # Ping -> Pong (GZIP binary frame, case-insensitive)
    replies: list[str] = []
    ping_gz = gzip.compress(b"ping")
    res_p = bus.handle_ws_message(ping_gz, send_fn=replies.append)
    assert res_p["type"] == "ping" and replies == ["Pong"]

    ping_json = gzip.compress(json.dumps({"ping": 123456}).encode("utf-8"))
    bus.handle_ws_message(ping_json, send_fn=replies.append)
    assert replies == ["Pong", "Pong"]

    # Backoff schedule bounded 2 -> 5 -> 15 -> 30
    assert [bus.next_backoff_sec() for _ in range(5)] == [2.0, 5.0, 15.0, 30.0, 30.0]
    bus.reset_backoff()
    assert bus.next_backoff_sec() == 2.0

    # Kline GZIP frame -> cache hit when fresh, None (REST fallback) when stale
    kline_msg = {
        "dataType": "SOL-USDT@kline_15m",
        "data": [{"T": 1740000000000, "o": "100", "h": "102", "l": "99", "c": "101.5", "v": "500"}],
    }
    res_k = bus.handle_ws_message(gzip.compress(json.dumps(kline_msg).encode("utf-8")), now_ts=1000.0)
    assert res_k["type"] == "kline" and res_k["bars_updated"] == 1
    df_hit = bus.get_cached_klines("SOL-USDT", "15m", min_bars=1, max_age_sec=60.0, now_ts=1030.0)
    assert df_hit is not None and len(df_hit) == 1 and float(df_hit["close"].iloc[0]) == 101.5
    assert bus.get_cached_klines("SOL-USDT", "15m", min_bars=1, max_age_sec=60.0, now_ts=1200.0) is None

    # ORDER_TRADE_UPDATE dispatches to callback + queue
    seen_cb: list[dict] = []
    bus.register_fill_callback(seen_cb.append)
    fill_ev = {"e": "ORDER_TRADE_UPDATE", "o": {"s": "SOL-USDT", "X": "FILLED"}}
    bus.handle_ws_message(gzip.compress(json.dumps(fill_ev).encode("utf-8")))
    assert len(seen_cb) == 1
    drained = bus.pop_fill_events()
    assert len(drained) == 1 and drained[0]["e"] == "ORDER_TRADE_UPDATE"
    assert bus.pop_fill_events() == []

    # ListenKey lifecycle: POST create -> renew scheduling -> PUT extend -> DELETE close
    monkeypatch.setenv("BINGX_VST_API_KEY", "test-key")
    seen_methods: list[str] = []

    class FakeResp:
        ok = True

        def json(self):
            return {"listenKey": "lk_test_123"}

    def fake_req(url, **kw):
        seen_methods.append("POST")
        return FakeResp()

    monkeypatch.setattr(ws_bus.requests, "post", fake_req)
    monkeypatch.setattr(ws_bus.requests, "put", lambda url, **kw: (seen_methods.append("PUT"), FakeResp())[1])
    monkeypatch.setattr(ws_bus.requests, "delete", lambda url, **kw: (seen_methods.append("DELETE"), FakeResp())[1])

    lk = bus.create_listen_key(now_ts=1000.0)
    assert lk == "lk_test_123"
    assert "listenKey=lk_test_123" in bus.private_ws_url()
    assert not bus.should_renew_listen_key(now_ts=1000.0 + 10 * 60)
    assert bus.should_renew_listen_key(now_ts=1000.0 + 31 * 60)
    assert bus.maybe_renew_listen_key(now_ts=1000.0 + 31 * 60) is True
    assert bus.delete_listen_key() is True
    assert seen_methods == ["POST", "PUT", "DELETE"]


# ---------------------------------------------------------------------------
# 2. Correlation Buckets: blocks 2nd position in same bucket (BUCKET_CAP)
# ---------------------------------------------------------------------------

def test_correlation_buckets_enforce_cap(monkeypatch):
    cfg = _example_cfg()
    cfg["execution"]["enabled"] = True
    cfg["risk"]["max_total_open_positions"] = 5
    cfg["risk"]["max_portfolio_risk_pct"] = 20.0
    cfg["correlation_buckets"] = {"max_positions_per_bucket": 1}
    cfg["pairs"] = {
        "SOL-USDT": {"mode": "vst", "strategy": "v6.1", "correlation_bucket": "high_flow_l1"},
        "HYPE-USDT": {"mode": "vst", "strategy": "early_ifvg", "correlation_bucket": "high_flow_l1"},
        "BTC-USDT": {"mode": "vst", "strategy": "donchian_trend", "correlation_bucket": "btc_major"},
    }
    monkeypatch.setattr(
        tracker, "get_open_trades",
        lambda *a, **kw: [{"symbol": "SOL-USDT", "side": "LONG", "exec_mode": "vst", "risk_usd": 1.5}],
    )
    ok_same, reason_same = tracker.check_portfolio_risk_caps({"risk_usd": 1.0}, "HYPE-USDT", cfg, equity=100.0)
    assert not ok_same and "BUCKET_CAP" in reason_same and "high_flow_l1" in reason_same

    ok_diff, reason_diff = tracker.check_portfolio_risk_caps({"risk_usd": 1.0}, "BTC-USDT", cfg, equity=100.0)
    assert ok_diff and reason_diff == "OK"


# ---------------------------------------------------------------------------
# 3. VM Hygiene: trims stale/oversized kline cache, buffers & config_backups
# ---------------------------------------------------------------------------

def test_vm_hygiene_trims_cache_buffers_and_backups(tmp_path):
    cache_dir = tmp_path / ".cache" / "klines"
    cache_dir.mkdir(parents=True)
    now = 1_750_000_000.0

    # Stale file (>48h old) must be deleted
    stale = cache_dir / "OLD.csv"
    stale.write_bytes(b"x" * 100)
    os.utime(stale, (now - 60 * 3600, now - 60 * 3600))

    # Two fresh files totaling 2.5MB; cap at 1.5MB should delete oldest fresh file
    f1 = cache_dir / "MID.csv"
    f2 = cache_dir / "NEW.csv"
    f1.write_bytes(b"a" * int(1.3 * 1024 * 1024))
    f2.write_bytes(b"b" * int(1.2 * 1024 * 1024))
    os.utime(f1, (now - 100, now - 100))
    os.utime(f2, (now - 10, now - 10))

    # Oversized JSON buffer
    state_io.atomic_write_json(str(tmp_path / "tactical_proposals.json"), {"proposals": list(range(18))})

    # 8 config backups -> trim to latest 5
    bak_dir = tmp_path / "config_backups"
    bak_dir.mkdir()
    for i in range(8):
        (bak_dir / f"cfg_20261230T00000{i}Z.json").write_text("{}", encoding="utf-8")

    cfg = {"vm_hygiene": {"cache_max_age_hours": 48, "cache_max_mb": 1.5, "max_config_backups": 5}}
    stats = vm_hygiene.run_nightly_hygiene(str(tmp_path), cfg, now_ts=now)
    assert not stale.exists() and not f1.exists() and f2.exists()
    assert stats["cache_trimmed"] == 2
    assert stats["backups_trimmed"] == 3
    assert stats["buffers_trimmed"] == 8
    assert stats["files_trimmed"] == 5
    assert stats["cache_mb"] <= 1.5
    assert len(state_io.load_json_safe(str(tmp_path / "tactical_proposals.json"), {})["proposals"]) == 10
    assert len(os.listdir(bak_dir)) == 5

    # Schedule triggers once per UTC day after 00:05 UTC
    h_state = str(tmp_path / "vm_hygiene_state.json")
    assert not vm_hygiene.should_run_nightly_hygiene(datetime(2026, 12, 30, 0, 2, tzinfo=timezone.utc), h_state)
    assert vm_hygiene.should_run_nightly_hygiene(datetime(2026, 12, 30, 0, 6, tzinfo=timezone.utc), h_state)
    assert not vm_hygiene.should_run_nightly_hygiene(datetime(2026, 12, 30, 1, 0, tzinfo=timezone.utc), h_state)


# ---------------------------------------------------------------------------
# 4. Full BingX Spot OCO Adapter: VST block, net-base qty, OCO & reconcile
# ---------------------------------------------------------------------------

def test_bingx_spot_vst_guard_net_base_oco_and_reconcile(monkeypatch):
    spot = adapters.get_adapter("bingx", "spot", cfg=_example_cfg())

    # Strict safety guard: Spot has no VST mode
    with pytest.raises(ValueError, match="no VST mode"):
        spot.place_bracket("BTC-USDT", {"entry": 100000, "qty": 0.001, "sl": 98000, "tp2": 105000}, {"execution": {"mode": "vst"}})
    with pytest.raises(ValueError, match="no VST mode"):
        spot.reconcile_fills("BTC-USDT", {"execution": {"mode": "vst"}})

    monkeypatch.setenv("BINGX_LIVE_API_KEY", "live-k")
    monkeypatch.setenv("BINGX_LIVE_SECRET_KEY", "live-s")
    monkeypatch.setattr(
        spot, "get_contract_specs",
        lambda sym, refresh=False: {"symbol": sym, "mintick": 0.01, "min_qty": 0.001, "min_usdt": 5.0},
    )

    calls: list[tuple[str, str]] = []

    class FakeResp:
        def __init__(self, payload):
            self._p = payload

        def json(self):
            return self._p

    def fake_request(method, url, headers=None, timeout=12):
        calls.append((method, url))
        if "/spot/v1/trade/order" in url:
            return FakeResp({"code": 0, "data": {"orderId": "ent_1", "executedQty": "1.000"}})
        if "/spot/v1/oco/order" in url:
            return FakeResp({"code": 0, "data": {"orderListId": "oco_1"}})
        if "/spot/v1/trade/openOrders" in url:
            return FakeResp({"code": 0, "data": [{"orderId": "open_1"}]})
        if "/spot/v1/trade/historyOrders" in url:
            return FakeResp({"code": 0, "data": [{"orderId": "hist_1", "status": "FILLED"}]})
        return FakeResp({"code": 0, "data": {}})

    monkeypatch.setattr("adapters.bingx_spot.requests.request", fake_request)

    # Min notional check (< $5.0)
    rej = spot.place_bracket("SOL-USDT", {"entry": 100.0, "qty": 0.01, "sl": 95.0, "tp2": 110.0}, {"execution": {"mode": "live"}})
    assert not rej["ok"] and "below minimum" in rej["msg"]

    # Full entry + net-base fee deduction (1.0 * (1 - 0.001) = 0.999) + OCO exit bracket
    ok_res = spot.place_bracket(
        "SOL-USDT",
        {"entry": 100.0, "qty": 1.0, "sl": 95.0, "tp2": 110.0, "entry_mode": "taker"},
        {"execution": {"mode": "live"}},
    )
    assert ok_res["ok"] is True
    assert ok_res["executed_qty"] == 1.0
    assert ok_res["net_qty"] == 0.999
    oco = ok_res["oco_submitted"]
    assert oco["side"] == "SELL" and oco["quantity"] == 0.999
    assert oco["limitPrice"] == 110.0 and oco["triggerPrice"] == 95.0
    assert oco["orderPrice"] < oco["triggerPrice"]
    assert any("/openApi/spot/v1/oco/order" in u for _, u in calls)

    rec = spot.reconcile_fills("SOL-USDT", {"execution": {"mode": "live"}})
    assert rec["ok"] is True and len(rec["open_orders"]) == 1 and len(rec["history_orders"]) == 1


# ---------------------------------------------------------------------------
# 5. Telegram /hygiene, /set ws_enabled, /pair set correlation_bucket & /status
# ---------------------------------------------------------------------------

def test_telegram_hygiene_bucket_and_ws_toggle(monkeypatch):
    cmds = {c["command"] for c in telegram_bot.BOT_COMMANDS}
    assert "hygiene" in cmds
    assert "ws_enabled" in telegram_bot.SETTINGS_SCHEMA
    assert "correlation_bucket" in telegram_bot._PAIR_PARAM_SCHEMA

    cfg = _example_cfg()
    st = {"equity": 50.0, "day_start_equity": 50.0, "alerts_today": 0, "paused": False, "pair_states": {}}
    monkeypatch.setattr("bingx_api.fetch_live_ticker", lambda sym, **kw: {"price": 100.0})
    monkeypatch.setattr("tracker.get_open_trades", lambda *a, **kw: [])
    monkeypatch.setattr("tracker.get_open_shadow_trades", lambda *a, **kw: [])
    monkeypatch.setattr(telegram_bot.ai_analyst, "check_macro_defense", lambda c: {"active": False, "warning": False, "event": "", "mins_to_event": None})

    ov, _ = telegram_bot._status_view(cfg, st)
    assert "bkt:high_flow_l1" in ov

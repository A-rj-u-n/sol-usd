import json
import os

import hive_mind
import ops_tools
import state_io
import telegram_bot
import whale_whisperer


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# (a) Whale Whisperer: COILED_SPRING, FUNDING_CROWDED, evader, cooldown & fail-open
# ---------------------------------------------------------------------------

def test_whale_whisperer_signals_cooldown_and_fail_open(tmp_path, monkeypatch):
    bs = str(tmp_path / "bot_state.json")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs)
    cfg = _example_cfg()

    # Fail-open on HTTP timeout / bad JSON
    assert whale_whisperer.fetch_bingx_microstructure("SOL-USDT", http_client=lambda *a, **k: (_ for _ in ()).throw(TimeoutError("to"))) is None

    class BadResp:
        ok = True

        def json(self):
            return {"code": 109500, "msg": "err"}

    assert whale_whisperer.fetch_bingx_microstructure("SOL-USDT", http_client=lambda *a, **k: BadResp()) is None

    # Valid public mock
    class GoodResp:
        ok = True

        def __init__(self, payload):
            self._p = payload

        def json(self):
            return self._p

    def fake_get(url, params=None, timeout=5):
        if "openInterest" in url:
            return GoodResp({"code": 0, "data": {"openInterest": "1000"}})
        return GoodResp({"code": 0, "data": {"lastFundingRate": "0.0008", "nextFundingTime": 1_750_000_600_000}})

    micro = whale_whisperer.fetch_bingx_microstructure("SOL-USDT", http_client=fake_get)
    assert micro is not None and micro["open_interest"] == 1000.0 and micro["funding_rate"] == 0.0008

    st = {"whale_telemetry": {}, "whale_cooldowns": {}}
    now = 1_750_000_000.0  # 10 min before nextFundingTime (1_750_000_600)

    # Seed baseline sample
    whale_whisperer.evaluate_whale_signals(st, "SOL-USDT", bar_range=1.0, atr=1.0, micro_data={"open_interest": 1000.0, "funding_rate": 0.0001, "next_funding_ts": int((now + 3600) * 1000)}, cfg=cfg, now_ts=now - 900)

    # COILED_SPRING (bar_range=0.5 <= 0.8*1.0 AND OI +6% >= 4%) + FUNDING_CROWDED + funding_evader_warn (10m <= 15m)
    res1 = whale_whisperer.evaluate_whale_signals(
        st, "SOL-USDT", bar_range=0.5, atr=1.0,
        micro_data={"open_interest": 1060.0, "funding_rate": 0.0008, "next_funding_ts": int((now + 600) * 1000)},
        cfg=cfg, now_ts=now, side_hint="LONG",
    )
    assert "COILED_SPRING" in res1["flags"]
    assert "FUNDING_CROWDED" in res1["flags"]
    assert res1["funding_evader_warn"] is True
    assert res1["should_alert_p1"] is True
    assert "SQUEEZE_WATCH" in res1["message"]

    # Cooldown suppresses repeat P1 within 180 min
    res2 = whale_whisperer.evaluate_whale_signals(
        st, "SOL-USDT", bar_range=0.4, atr=1.0,
        micro_data={"open_interest": 1120.0, "funding_rate": 0.0009, "next_funding_ts": int((now + 500) * 1000)},
        cfg=cfg, now_ts=now + 600,
    )
    assert res2["should_alert_p1"] is False

    # Rolling buffer capped at 24 samples
    for i in range(30):
        whale_whisperer.evaluate_whale_signals(st, "SOL-USDT", bar_range=1.0, atr=1.0, micro_data={"open_interest": 1000 + i, "funding_rate": 0.0001}, cfg=cfg, now_ts=now + 1200 + i)
    assert len(st["whale_telemetry"]["SOL-USDT"]) == 24

    # Webhook payload parser graceful no-op when empty
    assert whale_whisperer.parse_whale_webhook_payload(None) is None
    wp = whale_whisperer.parse_whale_webhook_payload({"type": "LIQ_SPIKE", "symbol": "BTC-USDT", "amount_usd": 5_000_000})
    assert wp is not None and wp["type"] == "LIQ_SPIKE"


# ---------------------------------------------------------------------------
# (b) Hive Mind consensus, stale exclusion, min_active_pods & SHADOW/HALF_RISK
# ---------------------------------------------------------------------------

def test_hive_mind_consensus_stale_and_modes(tmp_path, monkeypatch):
    bs = str(tmp_path / "bot_state.json")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs)
    cfg = _example_cfg()
    now = 1_750_000_000.0
    st = {"hive_matrix": {}}

    # Fewer than min_active_pods=3 -> NORMAL
    hive_mind.update_pod_vote(st, "SOL-USDT", "DOWN", "TREND", -0.0004, now_ts=now)
    hive_mind.update_pod_vote(st, "HYPE-USDT", "DOWN", "TREND", -0.0003, now_ts=now)
    r_low = hive_mind.compute_hive_regime(st, cfg, now_ts=now)
    assert r_low["regime"] == "NORMAL" and r_low["active_pods"] == 2

    # 3/4 bearish + negative funding = 75% >= 0.75 -> DEFENSIVE_SHORT
    hive_mind.update_pod_vote(st, "BTC-USDT", "DOWN", "TREND", -0.0002, now_ts=now)
    hive_mind.update_pod_vote(st, "ETH-USDT", "UP", "TREND", 0.0001, now_ts=now)
    r_sh = hive_mind.compute_hive_regime(st, cfg, now_ts=now)
    assert r_sh["regime"] == "DEFENSIVE_SHORT" and r_sh["risk_mult"] == 1.0  # SHADOW mode

    cfg_hr = _example_cfg()
    cfg_hr["hive_mind"]["mode"] = "HALF_RISK"
    r_hr = hive_mind.compute_hive_regime(st, cfg_hr, now_ts=now)
    assert r_hr["regime"] == "DEFENSIVE_SHORT" and r_hr["risk_mult"] == 0.5

    # Stale pod exclusion (>90m old)
    hive_mind.update_pod_vote(st, "OLD-USDT", "UP", "CHOP", 0.0001, now_ts=now - 120 * 60)
    r_stale = hive_mind.compute_hive_regime(st, cfg, now_ts=now)
    assert r_stale["active_pods"] == 4 and "OLD-USDT" not in r_stale["votes"]

    # GLOBAL_CHOP consensus (3/3 CHOP)
    st_ch = {"hive_matrix": {}}
    for sym in ("SOL-USDT", "BTC-USDT", "ETH-USDT"):
        hive_mind.update_pod_vote(st_ch, sym, "FLAT", "CHOP", 0.0, now_ts=now)
    r_ch = hive_mind.compute_hive_regime(st_ch, cfg_hr, now_ts=now)
    assert r_ch["regime"] == "GLOBAL_CHOP" and r_ch["risk_mult"] == 0.5


# ---------------------------------------------------------------------------
# (c) /hive command formatting, /status Hive badge & ops_tools read-only tools
# ---------------------------------------------------------------------------

def test_hive_command_and_ops_tools(tmp_path, monkeypatch):
    bs = str(tmp_path / "bot_state.json")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs)
    assert {"hive"}.issubset({c["command"] for c in telegram_bot.BOT_COMMANDS})
    assert {"get_hive_regime", "get_whale_signals"}.issubset(ops_tools.TOOL_REGISTRY.keys())

    cfg = _example_cfg()
    st = {
        "equity": 50.0, "day_start_equity": 50.0, "paused": False,
        "hive_matrix": {}, "whale_latest": {
            "SOL-USDT": {"flags": ["COILED_SPRING"], "oi_delta_pct": 5.2, "funding_rate": 0.0007, "funding_z": 1.8}
        },
        "pair_states": {},
    }
    now = 1_750_000_000.0
    for sym in ("SOL-USDT", "BTC-USDT", "ETH-USDT"):
        hive_mind.update_pod_vote(st, sym, "DOWN", "TREND", -0.0003, now_ts=now)

    html_hive = hive_mind.format_hive_html(st, cfg, now_ts=now)
    assert "Cross-Pod Hive Mind Regime Matrix" in html_hive
    assert "DEFENSIVE_SHORT" in html_hive
    assert "COILED_SPRING" in html_hive

    # ops_tools read-only execution against fresh disk state
    res_h = ops_tools.execute_tool_call("get_hive_regime")
    assert res_h["ok"] is True and "regime" in res_h["data"]
    res_w = ops_tools.execute_tool_call("get_whale_signals", {"symbol": "SOL-USDT"})
    assert res_w["ok"] is True and res_w["data"]["data"]["flags"] == ["COILED_SPRING"]

    # /status header surfaces Hive badge
    monkeypatch.setattr("bingx_api.fetch_live_ticker", lambda sym, **kw: {"price": 100.0})
    monkeypatch.setattr("tracker.get_open_trades", lambda *a, **kw: [])
    monkeypatch.setattr("tracker.get_open_shadow_trades", lambda *a, **kw: [])
    monkeypatch.setattr(telegram_bot.ai_analyst, "check_macro_defense", lambda c: {"active": False, "warning": False, "event": "", "mins_to_event": None})
    ov, _ = telegram_bot._status_view(cfg, st)
    assert "<b>Hive:</b>" in ov

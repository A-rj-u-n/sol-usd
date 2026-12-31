import json
import os
import time
from datetime import datetime, timedelta, timezone

import ai_analyst
import alert_router
import news_sentinel
import state_io
import telegram_bot


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# (a) Shield disk persistence + visibility across /shield, /status & /digest
# ---------------------------------------------------------------------------

def test_shield_persistence_and_cross_command_sync(tmp_path, monkeypatch):
    bs_path = str(tmp_path / "bot_state.json")
    r_path = str(tmp_path / "alert_router_state.json")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs_path)
    monkeypatch.setattr(alert_router, "ROUTER_STATE_FILE", r_path)
    monkeypatch.setattr("bingx_api.fetch_live_ticker", lambda sym, **kw: {"price": 100.0, "change_pct": 0.5, "funding_rate": 0.01})
    monkeypatch.setattr("tracker.get_open_trades", lambda *a, **kw: [])
    monkeypatch.setattr("tracker.get_open_shadow_trades", lambda *a, **kw: [])
    monkeypatch.setattr(telegram_bot.ai_analyst, "check_macro_defense", lambda c: {"active": False, "warning": False, "event": "", "mins_to_event": None})
    monkeypatch.setattr(telegram_bot, "send_photo", lambda *a, **kw: None)

    cfg = _example_cfg()
    writer_state = {"equity": 55.0, "day_start_equity": 50.0, "paused": False, "pair_states": {"SOL-USDT": {}, "HYPE-USDT": {}}}
    news_sentinel.set_pod_shield(writer_state, "HYPE-USDT", 60, reason="UNLOCK_DILUTION: cliff unlock")

    # Confirm flushed atomically to disk
    disk = state_io.load_state(path=bs_path)
    assert int(disk["pair_states"]["HYPE-USDT"]["shield_until_ts"]) > int(time.time())

    # Pass a STALE in-memory state — all 3 commands must reload from disk and stay 100% synced
    stale_state = {"equity": 55.0, "day_start_equity": 50.0, "paused": False, "pair_states": {}}
    sh_txt = telegram_bot._shield_status_view(stale_state)
    ov_txt, _ = telegram_bot._status_view(cfg, stale_state)
    dg_txt, _ = telegram_bot._send_digest_with_sparkline(cfg, stale_state, clear_p2=False)

    assert "HYPE-USDT" in sh_txt and "m left" in sh_txt
    assert "HYPE-USDT" in ov_txt and "SHIELD" in ov_txt
    assert "Active Shields: <b>1</b>" in dg_txt and "HYPE-USDT" in dg_txt

    # /shield clear (no arg) prints usage hint; /shield clear ALL clears & persists
    sent: list[str] = []
    monkeypatch.setattr(telegram_bot, "send_telegram", lambda msg, *a, **kw: sent.append(msg))
    monkeypatch.setattr(telegram_bot, "TELEGRAM_TOKEN", "fake-token")
    monkeypatch.setattr(telegram_bot, "TELEGRAM_CHAT_ID", "12345")

    class FakeUpdResp:
        ok = True
        status_code = 200

        def __init__(self, msgs):
            self._m = msgs

        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": True, "result": self._m}

    monkeypatch.setattr(telegram_bot.requests, "get", lambda *a, **kw: FakeUpdResp([
        {"update_id": 1, "message": {"chat": {"id": 12345}, "message_id": 10, "text": "/shield clear"}},
        {"update_id": 2, "message": {"chat": {"id": 12345}, "message_id": 11, "text": "/shield clear ALL"}},
    ]))
    telegram_bot.process_commands(cfg, stale_state)
    assert any("Usage:" in m and "ALL" in m for m in sent)
    assert news_sentinel.get_active_shields(state_io.load_state(path=bs_path)) == []


# ---------------------------------------------------------------------------
# (b) Word-boundary trim_summary never slices mid-word
# ---------------------------------------------------------------------------

def test_trim_summary_word_boundary():
    sample = "Bitcoin surges sharply after unexpected macroeconomic announcement; traders reassess leverage across perpetual markets worldwide"
    trimmed = ai_analyst.trim_summary(sample, max_len=65)
    assert trimmed.endswith("...")
    assert len(trimmed) <= 65
    # Verify body before '...' ends on a complete word from the original text
    body = trimmed[:-3]
    assert body.strip() == body
    assert not body.endswith((".", ",", ";", ":", "-", "("))
    orig_words = sample.split()
    body_words = [w.rstrip(".,;:-(") for w in body.split()]
    for bw, ow in zip(body_words, [w.rstrip(".,;:-(") for w in orig_words]):
        assert bw == ow
    # Short & whitespace-collapsed text returned untouched
    assert ai_analyst.trim_summary("  hello   world  ", 50) == "hello world"
    # Trailing punctuation before truncation is stripped cleanly
    punct_txt = "Major exchange update: liquidity halted, withdrawing funds now please"
    pt = ai_analyst.trim_summary(punct_txt, max_len=42)
    assert pt.endswith("...") and not pt[:-3].endswith((",", ":", ";", "-", "("))


# ---------------------------------------------------------------------------
# (c) RSS recency filter drops stale articles & safely handles malformed dates
# ---------------------------------------------------------------------------

def test_rss_recency_filter_and_malformed_dates():
    now_dt = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
    now_ts = now_dt.timestamp()
    fresh_rfc = (now_dt - timedelta(hours=2)).strftime("%a, %d %b %Y %H:%M:%S +0000")
    stale_rfc = (now_dt - timedelta(hours=12)).strftime("%a, %d %b %Y %H:%M:%S +0000")
    naive_stale = (now_dt - timedelta(hours=10)).strftime("%a, %d %b %Y %H:%M:%S")

    items = [
        {"title": "Fresh article", "pubDate": fresh_rfc},
        {"title": "Stale article", "pubDate": stale_rfc},
        {"title": "Naive stale article", "pubDate": naive_stale},
        {"title": "Malformed date article", "pubDate": "NOT_A_VALID_DATE_999"},
        {"title": "Missing date article", "pubDate": ""},
    ]
    kept = news_sentinel.filter_recent_items(items, max_age_hours=8.0, now_ts=now_ts)
    assert "Fresh article" in kept
    assert "Stale article" not in kept
    assert "Naive stale article" not in kept
    assert "Malformed date article" in kept
    assert "Missing date article" in kept


# ---------------------------------------------------------------------------
# (d) Topic cooldown demotes repeat P0 alerts to P2
# ---------------------------------------------------------------------------

def test_topic_cooldown_demotes_repeat_p0_to_p2(tmp_path, monkeypatch):
    bs_path = str(tmp_path / "bot_state.json")
    ns_path = str(tmp_path / "news_sentinel_state.json")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    cfg = _example_cfg()
    cfg["news_sentinel"]["topic_cooldown_minutes"] = 180
    st = {"pair_states": {"SOL-USDT": {}, "HYPE-USDT": {}}, "sentinel_cooldowns": {}}

    r1 = news_sentinel.poll_news_sentinel(
        cfg, st, tracked_symbols=["SOL-USDT", "HYPE-USDT"],
        headlines_override=["SOL exploit report #1"],
        state_path=ns_path, bot_state_path=bs_path, now_ts=10_000.0,
    )
    assert len(r1["alerts"]) == 1 and r1["alerts"][0]["priority"] == "P0"
    assert int(st["pair_states"]["SOL-USDT"]["shield_until_ts"]) > 10_000

    # Same (EXPLOIT_DELIST, SOL-USDT) 30 min later -> suppressed from P0/shield, demoted to P2
    prev_until = st["pair_states"]["SOL-USDT"]["shield_until_ts"]
    r2 = news_sentinel.poll_news_sentinel(
        cfg, st, tracked_symbols=["SOL-USDT", "HYPE-USDT"],
        headlines_override=["SOL exploit report #2 follow-up"],
        state_path=ns_path, bot_state_path=bs_path, now_ts=10_000.0 + 1800.0,
    )
    assert len(r2["alerts"]) == 1 and r2["alerts"][0]["priority"] == "P2"
    assert r2["alerts"][0].get("demoted") is True
    assert st["pair_states"]["SOL-USDT"]["shield_until_ts"] == prev_until  # no re-shield


# ---------------------------------------------------------------------------
# (e) MACRO_SHOCK HIGH routes to P1 without shielding when shield_on_macro_high=false
# ---------------------------------------------------------------------------

def test_macro_high_routes_to_p1_without_shielding(tmp_path, monkeypatch):
    bs_path = str(tmp_path / "bot_state.json")
    ns_path = str(tmp_path / "news_sentinel_state.json")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    cfg = _example_cfg()
    assert cfg["news_sentinel"]["shield_on_macro_high"] is False
    st = {"pair_states": {"SOL-USDT": {}, "HYPE-USDT": {}}, "sentinel_cooldowns": {}}

    res = news_sentinel.poll_news_sentinel(
        cfg, st, tracked_symbols=["SOL-USDT", "HYPE-USDT"],
        headlines_override=["FOMC Powell signals watchful stance ahead of CPI release"],
        state_path=ns_path, bot_state_path=bs_path, now_ts=20_000.0,
    )
    assert res["event"]["category"] == "MACRO_SHOCK" and res["event"]["severity"] == "HIGH"
    assert len(res["alerts"]) == 1 and res["alerts"][0]["priority"] == "P1"
    assert res["alerts"][0]["shielded"] is False
    assert news_sentinel.get_active_shields(st, now_ts=20_000.0) == []

    # When shield_on_macro_high is explicitly True, MACRO_SHOCK HIGH DOES shield all pods as P0
    cfg_on = _example_cfg()
    cfg_on["news_sentinel"]["shield_on_macro_high"] = True
    st_on = {"pair_states": {"SOL-USDT": {}, "HYPE-USDT": {}}, "sentinel_cooldowns": {}}
    res_on = news_sentinel.poll_news_sentinel(
        cfg_on, st_on, tracked_symbols=["SOL-USDT", "HYPE-USDT"],
        headlines_override=["Emergency CPI print rattles global markets"],
        state_path=ns_path, bot_state_path=bs_path, now_ts=30_000.0,
    )
    assert res_on["alerts"][0]["priority"] == "P0" and res_on["alerts"][0]["shielded"] is True
    assert len(news_sentinel.get_active_shields(st_on, now_ts=30_000.0)) == 2

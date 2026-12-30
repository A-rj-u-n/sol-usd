import json
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import adapters
import ai_analyst
import backtester
import bingx_api
import ephemeral_engine
import state_io
import strategy_registry
import tactical_strategist
import telegram_bot
import tracker


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _make_bars(
    n: int,
    bar_ms: int = 3_600_000,
    start_ms: int = 1_740_000_000_000,
    px0: float = 100.0,
    amp: float = 0.4,
    slope: float = 0.0,
    vol: float = 1000.0,
) -> pd.DataFrame:
    ts = start_ms + np.arange(n, dtype=np.int64) * bar_ms
    closes = px0 + np.arange(n, dtype=float) * slope
    opens = closes - (slope * 0.5 if slope else 0.0)
    highs = np.maximum(opens, closes) + amp
    lows = np.minimum(opens, closes) - amp
    vols = np.full(n, vol)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


def _valid_pb(pid: str = "test_pb_btc_4h", entry_prim: str = "donchian_breakout", gate_prim: str = "htf_ema_aligned", **overrides) -> dict:
    pb = {
        "playbook_id": pid,
        "title": "Test Playbook <XSS>",
        "symbol": "BTC-USDT",
        "market": "perp",
        "exec_tf": "4h",
        "direction": "BOTH",
        "entry_primitive": entry_prim,
        "entry_params": {"donchian_len": 10, "bb_len": 14, "vwap_len": 12, "sqz_min_bars": 2, "adx_max": 35.0, "wick_ratio": 0.3, "funding_abs_pct": 0.03, "vol_mult": 1.2, "body_atr_mult": 0.4},
        "gate_primitive": gate_prim,
        "gate_params": {"adx_threshold": 15.0, "min_abs_funding_pct": 0.02, "vol_mult": 1.1},
        "execution": {
            "entry_mode": "taker",
            "risk_pct": 1.0,
            "sl_atr_mult": 2.0,
            "rr_fixed": 2.0,
            "time_stop_bars": 12,
            "retest_ttl_bars": 2,
            "max_fee_to_r_pct": 0.15,
        },
        "expiry_fuses": {
            "ttl_days": 14,
            "regime_invalidation": {"adx_4h_min": 16.0, "adx_4h_max": 0.0, "min_abs_funding": 0.0, "min_bars": 3},
            "live_decay_kill": {"min_trades": 8, "min_pf_kill": 0.90, "max_dd_pct": 12.0},
        },
        "rationale": "Unit test playbook",
        "source": "test",
    }
    pb.update(overrides)
    return pb


# ---------------------------------------------------------------------------
# 1. Phase 1 Polish: Production Host on VST mode + Taker MinQty Fill% audit
# ---------------------------------------------------------------------------

def test_perp_adapter_forces_production_host_under_vst(monkeypatch):
    cfg = _example_cfg()
    cfg["execution"]["mode"] = "vst"
    cfg["api"]["bingx_base_url"] = "https://open-api-vst.bingx.com"
    adp = adapters.get_adapter("bingx", "perp", cfg=cfg)

    seen_urls: list[str] = []

    class FakeResp:
        ok = True

        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def fake_get(url, params=None, timeout=8, **kwargs):
        seen_urls.append(str(url))
        if "bookTicker" in url:
            return FakeResp({"code": 0, "data": {"bidPrice": "100.0", "askPrice": "100.01"}})
        if "premiumIndex" in url:
            return FakeResp({"code": 0, "data": {"symbol": "ETH-USDT", "markPrice": "100.0", "lastFundingRate": "0.0001", "nextFundingTime": int((time.time() + 3600) * 1000)}})
        if "ticker" in url:
            return FakeResp({"code": 0, "data": {"lastPrice": "100.0", "priceChangePercent": "1.2", "quoteVolume": "250000000"}})
        if "klines" in url:
            now_ms = int(time.time() * 1000) - 20_000_000
            return FakeResp({"code": 0, "data": [{"time": now_ms, "open": "100", "high": "101", "low": "99", "close": "100.5", "volume": "500"}]})
        return FakeResp({"code": 0, "data": {}})

    monkeypatch.setattr(bingx_api.requests, "get", fake_get)
    bt = adp.fetch_book_ticker("ETH-USDT")
    tk = adp.fetch_ticker("ETH-USDT")
    fr = adp.fetch_funding("ETH-USDT")
    df = adp.fetch_klines("ETH-USDT", "1h", limit=10)

    assert bt["ok"] and bt["spread_bps"] == 1.0
    assert tk["quote_volume_usd"] == 250_000_000.0
    assert fr["ok"] and fr["funding_rate"] == 0.01
    assert not df.empty
    assert seen_urls
    assert all(u.startswith("https://open-api.bingx.com/") for u in seen_urls)
    assert all("open-api-vst" not in u for u in seen_urls)


def test_backtester_taker_fill_rate_excludes_min_qty(monkeypatch):
    cfg = _example_cfg()
    cfg["symbols"] = ["ETH-USDT"]
    cfg["exec_tf"] = "4h"
    cfg["risk"]["initial_capital"] = 50.0
    cfg["risk"]["risk_pct"] = 3.0
    cfg["risk"]["sizing_mode"] = "percent"
    cfg["risk"]["use_live_commission_rate"] = False
    cfg["strategy"]["name"] = "donchian_trend"
    cfg["strategy"]["btc_mode"] = "Off"
    cfg["early_catcher"] = {"strategy": "donchian_trend", "entry_mode": "taker", "max_fee_to_r_pct": 0.25}

    monkeypatch.setattr(
        "market_specs.get_contract_spec",
        lambda sym, refresh=False: {"symbol": sym, "mintick": 0.01, "min_qty": 0.01, "min_usdt": 2.0},
    )
    # High ETH price + wide bars force qty < 0.01 on $50 cap, verifying MinQty is separated cleanly
    df4 = _make_bars(260, bar_ms=14_400_000, px0=3500.0, amp=120.0, slope=2.0)
    df1d = _make_bars(100, bar_ms=86_400_000, start_ms=1_735_000_000_000, px0=3000.0, amp=100.0, slope=10.0)
    res = backtester.run_backtest(df4, df1d, df1d, cfg, None)
    assert "signals_min_qty" in res
    assert "signals_gap_skip" in res
    assert res["signals_min_qty"] == res["blocked"]["MinQty"]
    if res["signals_total"] > 0 and res["signals_min_qty"] == res["signals_total"]:
        assert res["signals_filled"] == 0
        assert res["signal_fill_rate"] == 0.0


# ---------------------------------------------------------------------------
# 2. All 5 Track-3 Primitives (zero-lookahead) + validate_playbook() bounds
# ---------------------------------------------------------------------------

def test_validate_playbook_rejects_bad_inputs():
    # Valid passes
    clean = ephemeral_engine.validate_playbook(_valid_pb())
    assert clean["playbook_id"] == "test_pb_btc_4h"
    assert clean["execution"]["risk_pct"] == 1.0

    # Reject unknown entry primitive
    with pytest.raises(ValueError, match="Unknown entry_primitive"):
        ephemeral_engine.validate_playbook(_valid_pb(entry_prim="exec_python"))

    # Reject unknown gate primitive
    with pytest.raises(ValueError, match="Unknown gate_primitive"):
        ephemeral_engine.validate_playbook(_valid_pb(gate_prim="magic_gate"))

    # Reject path traversal playbook_id
    with pytest.raises(ValueError, match="Invalid playbook_id"):
        ephemeral_engine.validate_playbook(_valid_pb(pid="../evil"))

    # Reject out-of-bounds risk_pct, sl_atr_mult, rr_fixed, time_stop_bars, ttl_days, max_dd_pct, min_pf_kill
    for patch_target, bad_val, field in (
        ("execution", 2.5, "risk_pct"),
        ("execution", 0.2, "risk_pct"),
        ("execution", 5.0, "sl_atr_mult"),
        ("execution", 1.1, "rr_fixed"),
        ("execution", 100, "time_stop_bars"),
        ("expiry_fuses", 45, "ttl_days"),
    ):
        pb = _valid_pb()
        pb[patch_target][field] = bad_val
        with pytest.raises(ValueError, match=field):
            ephemeral_engine.validate_playbook(pb)

    pb_dd = _valid_pb()
    pb_dd["expiry_fuses"]["live_decay_kill"]["max_dd_pct"] = 20.0
    with pytest.raises(ValueError, match="max_dd_pct"):
        ephemeral_engine.validate_playbook(pb_dd)

    pb_pf = _valid_pb()
    pb_pf["expiry_fuses"]["live_decay_kill"]["min_pf_kill"] = 1.25
    with pytest.raises(ValueError, match="min_pf_kill"):
        ephemeral_engine.validate_playbook(pb_pf)


def test_all_5_primitives_zero_lookahead():
    n = 80
    # Base flat-to-trending bars with controlled spikes
    df = _make_bars(n, px0=100.0, amp=0.5, slope=0.05, vol=1000.0)
    bias_up = np.ones(n, dtype=np.int64)
    adx_lo = np.full(n, 15.0)

    # 1) donchian_breakout spike at bar 55
    df_d = df.copy()
    df_d.loc[55, ["open", "high", "low", "close"]] = [102.7, 108.0, 102.5, 107.5]
    s_d = ephemeral_engine.generate_playbook_signals(df_d, _valid_pb(entry_prim="donchian_breakout", gate_prim="htf_ema_aligned"), htf_bias=bias_up)
    assert s_d[55] is not None and s_d[55]["side"] == "LONG"
    # Zero lookahead: corrupting bar 56 must NOT alter bar 55
    df_d2 = df_d.copy()
    df_d2.loc[56, ["open", "high", "low", "close"]] = [200.0, 250.0, 50.0, 220.0]
    s_d2 = ephemeral_engine.generate_playbook_signals(df_d2, _valid_pb(entry_prim="donchian_breakout", gate_prim="htf_ema_aligned"), htf_bias=bias_up)
    assert s_d2[55] == s_d[55]

    # 2) funding_squeeze_continuation (negative funding + green momentum + volume surge)
    df_f = df.copy()
    df_f.loc[55, ["open", "high", "low", "close", "volume"]] = [102.5, 106.0, 102.4, 105.5, 3500.0]
    s_f = ephemeral_engine.generate_playbook_signals(df_f, _valid_pb(entry_prim="funding_squeeze_continuation", gate_prim="funding_extreme"), funding_rate=-0.06)
    assert s_f[55] is not None and s_f[55]["side"] == "LONG"
    # Opposite/neutral funding must block
    s_f_blk = ephemeral_engine.generate_playbook_signals(df_f, _valid_pb(entry_prim="funding_squeeze_continuation", gate_prim="funding_extreme"), funding_rate=0.005)
    assert s_f_blk[55] is None

    # 3) range_edge_fade (lower BB sweep + rejection wick in low ADX oscillating chop)
    ts_r = 1_740_000_000_000 + np.arange(n, dtype=np.int64) * 3_600_000
    c_r = 100.0 + 0.3 * np.sin(np.arange(n) * 0.8)
    o_r = c_r - 0.05
    df_r = pd.DataFrame({
        "ts": ts_r, "open": o_r,
        "high": np.maximum(o_r, c_r) + 0.25,
        "low": np.minimum(o_r, c_r) - 0.25,
        "close": c_r, "volume": np.full(n, 1000.0),
    })
    df_r.loc[55, ["open", "high", "low", "close"]] = [100.1, 100.2, 97.5, 100.05]
    s_r = ephemeral_engine.generate_playbook_signals(df_r, _valid_pb(entry_prim="range_edge_fade", gate_prim="adx_below"), htf_adx=adx_lo)
    assert s_r[55] is not None and s_r[55]["side"] == "LONG"

    # 4) volatility_squeeze (BB inside KC compression then expansion candle above bb_mid)
    df_sq = _make_bars(n, px0=100.0, amp=0.05, slope=0.0, vol=1000.0)
    df_sq.loc[:35, "high"] = 101.5
    df_sq.loc[:35, "low"] = 98.5
    # Bars 36..54 ultra tight (BB inside KC) -> bar 55 releases upward sharply
    df_sq.loc[55, ["open", "high", "low", "close"]] = [100.0, 106.0, 99.9, 105.5]
    s_sq = ephemeral_engine.generate_playbook_signals(df_sq, _valid_pb(entry_prim="volatility_squeeze", gate_prim="none"))
    assert len(s_sq) == n
    assert s_sq[55] is not None and s_sq[55]["side"] == "LONG"

    # 5) vwap_reclaim (sweep below rolling VWAP then reclaim green close above)
    df_v = _make_bars(n, px0=100.0, amp=0.3, slope=0.0, vol=1000.0)
    df_v.loc[55, ["open", "high", "low", "close"]] = [99.9, 100.6, 98.0, 100.5]
    s_v = ephemeral_engine.generate_playbook_signals(df_v, _valid_pb(entry_prim="vwap_reclaim", gate_prim="none"))
    assert s_v[55] is not None and s_v[55]["side"] == "LONG"


# ---------------------------------------------------------------------------
# 3. Auto-Expiry Fuses (TTL, Regime Invalidation, Live Decay) + Atomic Retire
# ---------------------------------------------------------------------------

def test_expiry_fuses_and_atomic_retirement(tmp_path):
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    pod_cfg = {
        "mode": "shadow",
        "lifecycle": "ephemeral",
        "strategy": "ephemeral:test_pb_btc_4h",
        "playbook_id": "test_pb_btc_4h",
        "exec_tf": "4h",
        "deployed_at_utc": "2026-12-20T12:00:00Z",
        "expires_at_utc": "2027-01-05T12:00:00Z",
        "expiry_fuses": {
            "ttl_days": 14,
            "regime_invalidation": {"adx_4h_min": 18.0, "adx_4h_max": 0.0, "min_abs_funding": 0.0, "min_bars": 3},
            "live_decay_kill": {"min_trades": 8, "min_pf_kill": 0.90, "max_dd_pct": 12.0},
        },
    }
    pod_state = {"ephemeral_breach_bars": 0}

    # Fuse 1: TTL healthy -> expired
    f_ok = ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 25.0}, [], now_utc=now)
    assert not f_ok["tripped"] and f_ok["breach_bars"] == 0 and f_ok["ttl_days_left"] == 6.0

    f_ttl = ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 25.0}, [], now_utc=now + timedelta(days=7))
    assert f_ttl["tripped"] and f_ttl["fuse"] == "ttl_days"

    # Fuse 2: Regime invalidation increments consecutive breach counter strictly in pod_state
    assert not ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 14.0}, [], now_utc=now)["tripped"]
    assert pod_state["ephemeral_breach_bars"] == 1
    assert not ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 13.0}, [], now_utc=now)["tripped"]
    assert pod_state["ephemeral_breach_bars"] == 2
    # Reset when healthy
    assert not ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 22.0}, [], now_utc=now)["tripped"]
    assert pod_state["ephemeral_breach_bars"] == 0
    # Trip on 3rd consecutive breach
    ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 12.0}, [], now_utc=now)
    ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 12.0}, [], now_utc=now)
    f_reg = ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 12.0}, [], now_utc=now)
    assert f_reg["tripped"] and f_reg["fuse"] == "regime_invalidation" and pod_state["ephemeral_breach_bars"] == 3

    # Fuse 3: Live decay kill (PF < 0.90)
    bad_trades_pf = [{"status": "SL", "pnl_usd": -1.0} for _ in range(6)] + [{"status": "TP", "pnl_usd": 1.5} for _ in range(2)]
    pod_state["ephemeral_breach_bars"] = 0
    f_pf = ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 25.0}, bad_trades_pf, now_utc=now, base_capital=50.0)
    assert f_pf["tripped"] and f_pf["fuse"] == "live_decay_kill" and "LIVE_DECAY_PF" in f_pf["reason"]

    # Fuse 3: Live decay kill (DD > 12%)
    bad_trades_dd = [{"status": "TP", "pnl_usd": 5.0}] * 4 + [{"status": "SL", "pnl_usd": -3.0}] * 4
    f_dd = ephemeral_engine.evaluate_expiry_fuses(pod_cfg, pod_state, {"adx_4h": 25.0}, bad_trades_dd, now_utc=now, base_capital=50.0)
    assert f_dd["tripped"] and f_dd["fuse"] == "live_decay_kill" and "LIVE_DECAY_DD" in f_dd["reason"]

    # Atomic retirement writes /undo snapshot + removes from config + appends retired_pods.json
    cfg_file = str(tmp_path / "config.json")
    ret_file = str(tmp_path / "retired_pods.json")
    cfg = _example_cfg()
    cfg["pairs"]["BTC-USDT"] = pod_cfg
    state_io.atomic_write_json(cfg_file, cfg)

    out = ephemeral_engine.retire_ephemeral_pod(
        "BTC-USDT", cfg, reason="TTL_EXPIRED", pod_trades=bad_trades_pf, playbook=_valid_pb(),
        cfg_path=cfg_file, retired_path=ret_file, now_utc=now,
    )
    assert out["ok"]
    assert "BTC-USDT" not in cfg["pairs"]
    assert "BTC-USDT" not in state_io.load_json_safe(cfg_file, {})["pairs"]
    retired = ephemeral_engine.load_retired_pods(ret_file)
    assert len(retired) == 1 and retired[0]["symbol"] == "BTC-USDT" and retired[0]["live_trades"] == 8
    # /undo snapshot created
    bak_dir = os.path.join(str(tmp_path), "config_backups")
    assert os.path.isdir(bak_dir) and len(os.listdir(bak_dir)) >= 1


# ---------------------------------------------------------------------------
# 4. Tactical Strategist: Gemini Schema Validation + Fallback + Stress Gate
# ---------------------------------------------------------------------------

def test_tactical_strategist_gemini_fallback_and_stress(tmp_path, monkeypatch):
    cfg = _example_cfg()
    prop_file = str(tmp_path / "tactical_proposals.json")
    weather = {
        "btc": {"price": 95000.0, "dir_4h": 1, "adx_4h": 27.5, "dir_1d": 1},
        "anomaly_leaders": [{"symbol": "SUI-USDT", "chg_1h_pct": 8.2, "funding_rate_pct": -0.05}],
        "funding_outliers": [{"symbol": "SUI-USDT", "vol_m": 45.0, "chg_24h_pct": 12.0, "funding_rate_pct": -0.06}],
        "volatility_outliers": [{"symbol": "SUI-USDT", "vol_m": 45.0, "chg_24h_pct": 12.0, "funding_rate_pct": -0.06}],
    }

    # Case A: Gemini returns valid structured JSON
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    class FakeGeminiResp:
        ok = True
        status_code = 200

        def json(self):
            return {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "regime": "SHORT_SQUEEZE_SEASON",
                                "summary": "SUI squeeze <tag>",
                                "playbook_id": "gem_sui_sqz",
                                "title": "SUI Squeeze",
                                "symbol": "SUI-USDT",
                                "exec_tf": "1h",
                                "direction": "LONG_ONLY",
                                "entry_primitive": "funding_squeeze_continuation",
                                "gate_primitive": "funding_extreme",
                                "entry_mode": "taker",
                                "risk_pct": 1.0,
                                "sl_atr_mult": 2.0,
                                "rr_fixed": 2.2,
                                "time_stop_bars": 24,
                                "ttl_days": 10,
                                "adx_4h_min": 0.0,
                                "adx_4h_max": 0.0,
                                "min_abs_funding": 0.02,
                                "min_pf_kill": 0.90,
                                "max_dd_pct": 12.0,
                            })
                        }]
                    }
                }]
            }

    monkeypatch.setattr(ai_analyst.requests, "post", lambda *a, **k: FakeGeminiResp())
    gem = ai_analyst.generate_tactical_proposal(weather, cfg)
    assert gem is not None and gem["ai_status"] == "ok" and gem["regime"] == "SHORT_SQUEEZE_SEASON"

    # Case B: Gemini fails / emits invalid bounds -> deterministic fallback
    monkeypatch.setattr(ai_analyst.requests, "post", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("timeout")))
    assert ai_analyst.generate_tactical_proposal(weather, cfg) is None

    monkeypatch.setattr(tactical_strategist, "build_market_weather_context", lambda c, adapter=None: weather)
    monkeypatch.setattr(
        tactical_strategist,
        "run_stress_gate",
        lambda pb, c, days=None: {
            "stress_days": 60, "stress_pf": 1.42, "stress_n": 11, "stress_dd": 6.4,
            "stress_fee_pct": 5.2, "stress_net": 4.80, "stress_verdict": "PASS_STRESS",
        },
    )
    rep = tactical_strategist.generate_tactical_report(cfg, run_stress=True, proposals_path=prop_file)
    assert rep["ai_status"] == "fallback"
    assert rep["regime"] == "SHORT_SQUEEZE_SEASON"
    assert len(rep["proposals"]) == 1
    p0 = rep["proposals"][0]
    assert p0["stress_verdict"] == "PASS_STRESS" and p0["stress_pf"] == 1.42 and p0["stress_n"] == 11

    html_txt, mk = tactical_strategist.format_tactical_html(rep)
    assert "PASS_STRESS" in html_txt and "Deploy Ephemeral (SHADOW)" in json.dumps(mk)
    assert len(tactical_strategist.load_proposals(prop_file)) == 1


# ---------------------------------------------------------------------------
# 5. Telegram /tactical, /playbooks, /status badge & HTML escaping
# ---------------------------------------------------------------------------

def test_telegram_tactical_playbooks_status_badge_and_escaping(tmp_path, monkeypatch):
    cfg = _example_cfg()
    cfg["ephemeral_playbooks"]["max_active_ephemeral"] = 1
    cfg_file = str(tmp_path / "config.json")
    prop_file = str(tmp_path / "tactical_proposals.json")
    ret_file = str(tmp_path / "retired_pods.json")
    pb_dir = str(tmp_path / "playbooks")
    state_io.atomic_write_json(cfg_file, cfg)

    # Seed proposal with HTML chars to prove escaping
    pb = _valid_pb(pid="tg_pb_sui_1h", symbol="SUI-USDT", title="SUI <Breakout> & Co")
    state_io.atomic_write_json(prop_file, {"proposals": [{"proposal_id": "p1234567", "status": "pending", "playbook": pb}]})

    # BOT_COMMANDS registered
    cmds = {c["command"] for c in telegram_bot.BOT_COMMANDS}
    assert {"tactical", "playbooks"}.issubset(cmds)

    # Deploy SHADOW ephemeral pod
    st = {"pair_states": {}}
    ok, chg, msg = telegram_bot._deploy_tactical_proposal(
        "p1234567", cfg, state=st, proposals_path=prop_file, playbooks_dir=pb_dir, cfg_path=cfg_file
    )
    assert ok and chg and "SUI-USDT" in cfg["pairs"]
    assert cfg["pairs"]["SUI-USDT"]["lifecycle"] == "ephemeral"
    assert cfg["pairs"]["SUI-USDT"]["mode"] == "shadow"
    assert "⏳" in msg

    # Cap enforcement (max_active_ephemeral=1) blocks a second different symbol
    pb2 = _valid_pb(pid="tg_pb_doge_1h", symbol="DOGE-USDT")
    state_io.atomic_write_json(prop_file, {"proposals": [{"proposal_id": "p2", "status": "pending", "playbook": pb2}]})
    ok2, _, msg2 = telegram_bot._deploy_tactical_proposal(
        "p2", cfg, state=st, proposals_path=prop_file, playbooks_dir=pb_dir, cfg_path=cfg_file
    )
    assert not ok2 and "cap reached" in msg2.lower()

    # /status overview shows ⏳ Nd left badge; /status <SYM> shows Ephemeral Fuses health
    monkeypatch.setattr("bingx_api.fetch_live_ticker", lambda sym, **kw: {"price": 2.5, "change_pct": 1.0, "funding_rate": 0.01})
    monkeypatch.setattr("tracker.get_open_trades", lambda *a, **kw: [])
    monkeypatch.setattr("tracker.get_open_shadow_trades", lambda *a, **kw: [])
    monkeypatch.setattr("tracker._read_rows", lambda *a, **kw: [])
    overview_txt, _ = telegram_bot._status_view(cfg, st)
    assert "⏳" in overview_txt and "left" in overview_txt
    dive_txt, _ = telegram_bot._status_view(cfg, st, symbol="SUI-USDT")
    assert "Ephemeral Fuses" in dive_txt

    # Renew +7d
    ok_rn, msg_rn = ephemeral_engine.renew_ephemeral_pod("tg_pb_sui_1h", days=7, config=cfg, cfg_path=cfg_file)
    assert ok_rn and "Renewed" in msg_rn

    # /playbooks active view & escaping
    pb_txt, pb_mk = telegram_bot._playbooks_view(cfg, st, tab="active", retired_path=ret_file)
    assert "tg_pb_sui_1h" in pb_txt and "Retire SUI-USDT" in json.dumps(pb_mk)

    # Retire -> shows in retired view
    ephemeral_engine.retire_ephemeral_pod("SUI-USDT", cfg, reason="<MANUAL>", playbook=pb, cfg_path=cfg_file, retired_path=ret_file)
    ret_txt, _ = telegram_bot._playbooks_view(cfg, st, tab="retired", retired_path=ret_file)
    assert "&lt;MANUAL&gt;" in ret_txt and "tg_pb_sui_1h" in ret_txt

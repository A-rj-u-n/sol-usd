import email.utils
import json
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import requests

import ai_analyst
import bingx_api
import intel_feed
import main
import pair_radar
import telegram_bot
import tracker


class _FakeResp:
    def __init__(self, payload=None, text="", status_code=200):
        self._payload = payload
        self.text = text
        self.content = text.encode("utf-8") if isinstance(text, str) else b""
        self.status_code = status_code
        self.ok = 200 <= status_code < 300

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _rss_xml(items: list[tuple[str, str, float]]) -> str:
    body = []
    for title, link, pub_ts in items:
        dt_str = email.utils.formatdate(pub_ts, usegmt=True)
        body.append(
            f"<item><title>{title}</title><link>{link}</link><pubDate>{dt_str}</pubDate></item>"
        )
    return f'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>{"".join(body)}</channel></rss>'


def _make_klines_df(n_bars: int, bar_ms: int, start_price: float = 100.0, drift: float = 0.001, amp: float = 0.01) -> pd.DataFrame:
    end_ms = 1_770_000_000_000
    ts = [end_ms - (n_bars - 1 - i) * bar_ms for i in range(n_bars)]
    closes = []
    p = start_price
    for i in range(n_bars):
        cyc = amp * np.sin(i / 5.0)
        p = max(1.0, p * (1.0 + drift + cyc * 0.15))
        closes.append(p)
    closes_arr = np.array(closes, dtype=float)
    opens = np.roll(closes_arr, 1)
    opens[0] = start_price
    highs = np.maximum(opens, closes_arr) * (1.0 + amp * 0.5)
    lows = np.minimum(opens, closes_arr) * (1.0 - amp * 0.5)
    vols = np.full(n_bars, 15000.0, dtype=float)
    return pd.DataFrame({
        "ts": ts,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes_arr,
        "volume": vols,
    })


# ---------------------------------------------------------------------------
# 1. Intel Feed: RSS + cryptocurrency.cv parsing, dedupe, fallback
# ---------------------------------------------------------------------------

def test_intel_feed_rss_and_cv_dedupe_and_fallback(monkeypatch, tmp_path):
    now = time.time()
    fresh_1 = now - 600
    fresh_2 = now - 1200
    stale_old = now - 10 * 3600  # > 6h should be dropped

    coindesk_xml = _rss_xml([
        ("Solana network sees temporary outage risk amid unlock", "https://coindesk.com/sol-1?utm_source=x", fresh_1),
        ("Stale Bitcoin story from yesterday", "https://coindesk.com/old-1", stale_old),
    ])
    cointelegraph_xml = _rss_xml([
        ("Solana network sees temporary outage risk amid unlock!", "https://cointelegraph.com/dup-title", fresh_2),
        ("SOL url dupe with tracking", "https://coindesk.com/sol-1?ref=ct", fresh_2),
        ("Bitcoin ETF inflows surge after SEC filing", "https://cointelegraph.com/btc-etf", fresh_1),
    ])

    cv_state = {"fail": False}

    def fake_get(url, params=None, timeout=None, headers=None):
        if "coindesk.com" in url:
            return _FakeResp(text=coindesk_xml)
        if "cointelegraph.com" in url:
            return _FakeResp(text=cointelegraph_xml)
        if "decrypt.co" in url:
            return _FakeResp(text=_rss_xml([]))
        if "theblock.co" in url:
            raise requests.Timeout("theblock timed out")
        if "cryptocurrency.cv" in url:
            if cv_state["fail"]:
                raise requests.ConnectionError("cv down")
            if "/api/breaking" in url:
                return _FakeResp({
                    "articles": [
                        {
                            "title": "Solana network sees temporary outage risk amid unlock",  # dedupe vs RSS
                            "link": "https://coindesk.com/sol-1",
                        },
                        {
                            "title": "HYPE liquidation spike triggers volatility",
                            "link": "https://cryptocurrency.cv/hype-1",
                        },
                    ]
                })
            if "/api/fear-greed" in url:
                return _FakeResp({"current": {"value": 28, "valueClassification": "Fear"}})
            if "/api/trending" in url:
                return _FakeResp({"trending": [{"topic": "HYPE", "count": 42, "sentiment": "bullish"}]})
        return _FakeResp({}, status_code=404)

    monkeypatch.setattr(requests, "get", fake_get)
    cache_path = tmp_path / "intel_cache.json"
    snap = intel_feed.refresh_intel_cache(
        active_symbols=["SOL-USDT", "HYPE-USDT"],
        config={},
        force=True,
        cache_path=str(cache_path),
    )
    assert cache_path.exists()
    assert snap["cv_ok"] is True
    assert snap["fear_greed"]["value"] == 28
    assert snap["trending"][0]["topic"] == "HYPE"

    titles = [a["title"] for a in snap["articles"]]
    assert len(titles) == 3  # 1 CV unique + SOL Coindesk + BTC ETF (dupes & >6h dropped)
    sol_art = [a for a in snap["articles"] if "Solana" in a["title"]][0]
    assert "SOL" in sol_art["symbols"]
    assert "outage" in sol_art["risk_flags"] and "unlock" in sol_art["risk_flags"]

    # Fallback: cryptocurrency.cv unreachable -> RSS-only still succeeds
    cv_state["fail"] = True
    snap2 = intel_feed.refresh_intel_cache(
        active_symbols=["SOL-USDT"],
        config={},
        force=True,
        cache_path=str(cache_path),
    )
    assert snap2["cv_ok"] is False
    assert len(snap2["articles"]) == 2
    assert snap2["fear_greed"] == {}


# ---------------------------------------------------------------------------
# 2. BingX Public Derivatives Telemetry
# ---------------------------------------------------------------------------

def test_bingx_public_derivatives_helpers(monkeypatch):
    future_ms = int((time.time() + 12 * 60) * 1000)
    oi_vals = iter(["125000.0", "130000.0"])
    bt_mode = {"nested": True}

    def fake_get(url, params=None, timeout=None):
        if "/quote/premiumIndex" in url:
            return _FakeResp({
                "code": 0,
                "data": [{
                    "symbol": "SOL-USDT",
                    "markPrice": "145.50",
                    "indexPrice": "145.45",
                    "lastFundingRate": "-0.00025",
                    "nextFundingTime": future_ms,
                }],
            })
        if "/quote/bookTicker" in url:
            if bt_mode["nested"]:
                return _FakeResp({
                    "code": 0,
                    "data": {"book_ticker": {"symbol": "SOL-USDT", "bid_price": "100.00", "ask_price": "100.10"}},
                })
            return _FakeResp({
                "code": 0,
                "data": {"symbol": "SOL-USDT", "bidPrice": "100.00", "askPrice": "100.04"},
            })
        if "/quote/openInterest" in url:
            return _FakeResp({"code": 0, "data": {"symbol": "SOL-USDT", "openInterest": next(oi_vals)}})
        return _FakeResp({"code": -1}, status_code=404)

    monkeypatch.setattr(requests, "get", fake_get)

    prem = bingx_api.fetch_premium_index("SOL-USDT")
    assert prem["ok"] is True
    assert prem["funding_rate"] == pytest.approx(-0.025, rel=1e-4)
    assert 10.5 <= prem["mins_to_funding"] <= 13.0

    bt1 = bingx_api.fetch_book_ticker("SOL-USDT")
    assert bt1["ok"] is True
    assert bt1["spread_bps"] == pytest.approx(10.0, abs=0.05)

    bt_mode["nested"] = False
    bt2 = bingx_api.fetch_book_ticker("SOL-USDT")
    assert bt2["spread_bps"] == pytest.approx(4.0, abs=0.05)

    oi_cache = {}
    oi1 = bingx_api.fetch_open_interest("SOL-USDT", oi_cache=oi_cache)
    assert oi1["ok"] is True and oi1["oi_delta_pct"] is None
    oi2 = bingx_api.fetch_open_interest("SOL-USDT", oi_cache=oi_cache)
    assert oi2["oi_delta_pct"] == pytest.approx(4.0, abs=0.01)


# ---------------------------------------------------------------------------
# 3. AI Risk Governor + Shadow Mode + Autopsy Section 8
# ---------------------------------------------------------------------------

def test_risk_governor_guardrails_fail_open_and_shadow_non_interference(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    cfg = {
        "ai_governor": {
            "enabled": True,
            "mode": "shadow",
            "max_spread_bps": 8.0,
            "funding_warn_mins": 15,
            "min_funding_flag_pct": 0.005,
            "timeout_sec": 3,
        }
    }
    intel = {
        "macro": {"in_blast_radius": True, "next_high_impact": {"name": "CPI", "mins": 10}},
        "articles": [{"symbols": ["SOL"], "risk_flags": ["outage"], "title": "SOL RPC outage"}],
        "fear_greed": {"value": 30, "classification": "Fear"},
    }
    deriv = {"spread_bps": 11.2, "funding_rate": 0.02, "mins_to_funding": 9.0, "oi_delta_pct": 1.2}
    sig_ctx = {"price": 140.0, "atr_rank": 45.0, "regime_state": "TREND"}

    # Valid LLM schema
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _FakeResp({
            "candidates": [{"content": {"parts": [{"text": json.dumps({
                "ai_mult": 0.5,
                "risk_flags": ["CUSTOM_FLAG"],
                "ai_reason": "Elevated spread near CPI",
            })}]}}]
        }),
    )
    gov = ai_analyst.evaluate_risk_governor("SOL-USDT", "LONG", "PB", sig_ctx, intel, deriv, cfg)
    assert gov["available"] is True
    assert gov["ai_mult"] == 0.5
    assert set(["WIDE_SPREAD", "IMMINENT_FUNDING", "MACRO_BLAST_RADIUS", "SYSTEMIC_NEWS_RISK", "CUSTOM_FLAG"]).issubset(set(gov["risk_flags"]))

    # Invalid ai_mult rejected cleanly -> fails open to 1.0
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _FakeResp({
            "candidates": [{"content": {"parts": [{"text": '{"ai_mult": 0.77, "risk_flags": [], "ai_reason": "bad"}'}]}}]
        }),
    )
    gov_bad = ai_analyst.evaluate_risk_governor("SOL-USDT", "LONG", "PB", sig_ctx, intel, deriv, cfg)
    assert gov_bad["available"] is False
    assert gov_bad["ai_mult"] == 1.0
    assert gov_bad["ai_reason"] == "fallback_invalid_schema"

    # Network timeout -> fail open fallback_timeout
    def raise_timeout(*a, **k):
        raise requests.Timeout("llm slow")

    monkeypatch.setattr(requests, "post", raise_timeout)
    gov_to = ai_analyst.evaluate_risk_governor("SOL-USDT", "LONG", "PB", sig_ctx, intel, deriv, cfg)
    assert gov_to["available"] is False
    assert gov_to["ai_mult"] == 1.0
    assert gov_to["ai_reason"] == "fallback_timeout"

    # main._attach_ai_governor_telemetry attaches telemetry without mutating sig sizing/risk
    monkeypatch.setattr(bingx_api, "fetch_symbol_derivatives_snapshot", lambda sym, exec_cfg=None: deriv)
    monkeypatch.setattr(intel_feed, "load_cached_intel", lambda: intel)
    monkeypatch.setattr(
        ai_analyst,
        "evaluate_risk_governor",
        lambda **kw: {"ai_mult": 0.0, "risk_flags": ["MACRO_BLAST_RADIUS"], "ai_reason": "CPI veto shadow", "mode": "shadow", "available": True},
    )
    sig = {"side": "LONG", "triggers": "PB", "qty": 1.5, "sl_dist": 2.0}
    sig_before = dict(sig)
    ctx_live = {"price": 140.0, "atr_rank": 50.0}
    main._attach_ai_governor_telemetry("SOL-USDT", sig, ctx_live, {"mode": "vst"}, cfg)
    assert sig == sig_before  # shadow mode leaves signal quantities/stops completely untouched
    assert ctx_live["ai_mult"] == 0.0
    assert ctx_live["spread_bps"] == 11.2


def test_autopsy_section8_raw_vs_ai_governed_scorecard(monkeypatch, tmp_path):
    csv_path = tmp_path / "trades.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(csv_path))

    # Build 32 closed trades: 20 winners (+$3, ai_mult=1.0) and 12 losers (-$2.5, ai_mult=0.0 vetoed!)
    rows = []
    for i in range(32):
        r = {c: "" for c in tracker.COLUMNS}
        r["signal_id"] = f"T{i:03d}"
        r["timestamp_utc"] = (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=4 * i)).isoformat()
        r["exit_time_utc"] = (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=4 * i + 2)).isoformat()
        r["symbol"] = "SOL-USDT"
        r["side"] = "LONG"
        r["trigger"] = "PB"
        r["exec_mode"] = "vst"
        r["status"] = "CLOSED"
        r["pnl_usd"] = "3.0" if i < 20 else "-2.5"
        r["r_multiple"] = "1.5" if i < 20 else "-1.0"
        r["ai_mult"] = "1.0" if i < 20 else ("0.0" if i < 30 else "0.5")
        r["ai_reason"] = "ok" if i < 20 else "MACRO_BLAST_RADIUS"
        r["spread_bps"] = "2.1"
        r["funding_rate"] = "0.01"
        r["mins_to_funding"] = "45"
        rows.append(r)

    pd.DataFrame(rows, columns=tracker.COLUMNS).to_csv(csv_path, index=False)
    rep = tracker.compute_autopsy_report("all", mode_filter="all", min_shadow_trades=30)
    assert "8. AI Risk Governor Shadow Scorecard:" in rep
    assert "READY FOR LIVE VETO" in rep
    assert "Raw (32): PF <b>2.00</b>" in rep
    assert "AI-Gov (22, 10 veto / 2 half): PF <b>24.00</b>" in rep

    # Verify below threshold shows SHADOW COLLECTING
    pd.DataFrame(rows[:10], columns=tracker.COLUMNS).to_csv(csv_path, index=False)
    rep_small = tracker.compute_autopsy_report("all", mode_filter="all", min_shadow_trades=30)
    assert "SHADOW COLLECTING (10/30)" in rep_small


# ---------------------------------------------------------------------------
# 4. Pair Radar Schema Guardrails & 5 Promotion Gates
# ---------------------------------------------------------------------------

def test_proposal_grid_schema_guardrails(monkeypatch, tmp_path):
    # Invalid strategy rejected
    with pytest.raises(ValueError, match="Strategy"):
        pair_radar.validate_proposed_grid({"strategy": "grid_martingale", "grid": {"risk.risk_pct": [2.0]}})

    # Too many combinations (>20) rejected
    with pytest.raises(ValueError, match="20"):
        pair_radar.validate_proposed_grid({
            "strategy": "early_ifvg",
            "grid": {
                "early_ifvg.rr_fixed": [1.4, 1.6, 1.8, 2.0, 2.2],
                "early_ifvg.time_stop_bars": [4, 6, 8, 10, 12],
            },
        })

    # risk_pct > 3.0 rejected
    with pytest.raises(ValueError, match="risk_pct"):
        pair_radar.validate_proposed_grid({"strategy": "v6.1", "grid": {"risk.risk_pct": [3.5]}})

    # max_fee_to_r_pct > 0.12 rejected
    with pytest.raises(ValueError, match="max_fee_to_r_pct"):
        pair_radar.validate_proposed_grid({"strategy": "early_ifvg", "grid": {"early_ifvg.max_fee_to_r_pct": [0.20]}})

    # Forbidden martingale key rejected
    with pytest.raises(ValueError, match="Forbidden"):
        pair_radar.validate_proposed_grid({"strategy": "v6.1", "grid": {"martingale_mult": [2.0]}})

    # propose_pair_grid falls back cleanly to heuristic when LLM outputs >20 combos
    monkeypatch.setattr(
        ai_analyst,
        "propose_pair_grid_llm",
        lambda sym, fp, cfg: {
            "strategy": "early_ifvg",
            "grid": {"a": [1, 2, 3, 4, 5], "b": [1, 2, 3, 4, 5]},  # 25 > 20!
        },
    )
    fp = {"symbol": "HYPE-USDT", "sweep_reversal_rate": 0.58, "breakout_follow_through": 0.30, "chop_4h_pct": 60.0}
    prop = pair_radar.propose_pair_grid("HYPE-USDT", fp, cfg={}, configs_dir=str(tmp_path))
    assert prop["source"] == "heuristic_fallback"
    assert prop["strategy"] == "early_ifvg"
    assert prop["total_combos"] <= 20
    assert (tmp_path / "grid_HYPE-USDT.json").exists()


def test_five_promotion_gates_pass_and_fail_cases(monkeypatch, tmp_path):
    # HYPE early_ifvg benchmark metrics -> PASS ALL 5 GATES
    ok_hype, failed_hype, gates_hype = pair_radar.check_promotion_gates({
        "stitched_oos_pf": 1.65,
        "profitable_windows": 4,
        "n_windows": 5,
        "min_window_pf": 0.85,
        "worst_eq_dd_pct": 16.0,
        "oos_trades": 83,
        "fee_pct_gross": 13.8,
    }, days=180)
    assert ok_hype is True
    assert failed_hype == []
    assert all(gates_hype.values())

    # SOL v6.1 benchmark metrics -> FAIL Gate 1 (PF 1.13 < 1.25)
    ok_sol, failed_sol, gates_sol = pair_radar.check_promotion_gates({
        "stitched_oos_pf": 1.13,
        "profitable_windows": 4,
        "n_windows": 5,
        "min_window_pf": 0.78,
        "worst_eq_dd_pct": 19.0,
        "oos_trades": 95,
        "fee_pct_gross": 18.0,
    }, days=180)
    assert ok_sol is False
    assert gates_sol["pf_gate"] is False
    assert any("OOS PF 1.13 < 1.25" in f for f in failed_sol)

    # ETH squeeze_ignition metrics -> FAIL Gate 1 (PF 1.18 < 1.25)
    ok_eth, failed_eth, gates_eth = pair_radar.check_promotion_gates({
        "stitched_oos_pf": 1.18,
        "profitable_windows": 4,
        "n_windows": 5,
        "min_window_pf": 0.72,
        "worst_eq_dd_pct": 18.0,
        "oos_trades": 64,
        "fee_pct_gross": 19.5,
    }, days=180)
    assert ok_eth is False
    assert any("OOS PF 1.18 < 1.25" in f for f in failed_eth)

    # Individual failure checks for gates 2, 3, 4, 5
    _, fail_w, g_w = pair_radar.check_promotion_gates({
        "stitched_oos_pf": 1.40, "profitable_windows": 2, "n_windows": 5, "min_window_pf": 0.50,
        "worst_eq_dd_pct": 15.0, "oos_trades": 60, "fee_pct_gross": 15.0,
    })
    assert g_w["windows_gate"] is False and any("windows" in x.lower() for x in fail_w)

    _, fail_dd, g_dd = pair_radar.check_promotion_gates({
        "stitched_oos_pf": 1.40, "profitable_windows": 4, "n_windows": 5, "min_window_pf": 0.90,
        "worst_eq_dd_pct": 28.4, "oos_trades": 60, "fee_pct_gross": 15.0,
    })
    assert g_dd["eq_dd_gate"] is False and any("EqDD" in x for x in fail_dd)

    _, fail_n, g_n = pair_radar.check_promotion_gates({
        "stitched_oos_pf": 1.40, "profitable_windows": 4, "n_windows": 5, "min_window_pf": 0.90,
        "worst_eq_dd_pct": 15.0, "oos_trades": 32, "fee_pct_gross": 15.0,
    }, days=180)
    assert g_n["trades_gate"] is False and any("trades 32 < 40" in x for x in fail_n)

    _, fail_fee, g_fee = pair_radar.check_promotion_gates({
        "stitched_oos_pf": 1.40, "profitable_windows": 4, "n_windows": 5, "min_window_pf": 0.90,
        "worst_eq_dd_pct": 15.0, "oos_trades": 60, "fee_pct_gross": 38.2,
    })
    assert g_fee["fees_gate"] is False and any("Fees 38.2%" in x for x in fail_fee)

    # End-to-end mocked evaluate_proposal_gates saves proposed_<SYM>.json on pass
    df15 = _make_klines_df(300, 15 * 60_000)
    df1h = _make_klines_df(100, 60 * 60_000)
    df4h = _make_klines_df(40, 4 * 60 * 60_000)
    monkeypatch.setattr(pair_radar.sweep, "load_dataset", lambda cfg, days=180, need_btc=False, refresh=False: (df15, df1h, df4h, None))
    monkeypatch.setattr(pair_radar.sweep, "load_btc_15m", lambda cfg, days=180, refresh=False: df15)
    monkeypatch.setattr(
        pair_radar.sweep,
        "_build_wf_windows",
        lambda *a, **kw: [
            {"is": [(df15, df1h, df4h, None, df15)], "oos": [(df15, df1h, df4h, None, df15)]}
            for _ in range(5)
        ],
    )
    monkeypatch.setattr(
        pair_radar.backtester,
        "run_backtest",
        lambda *a, **kw: {"n": 18, "gross_win": 36.0, "gross_loss": 20.0, "net": 12.0, "total_fees": 4.0, "pf": 1.8, "max_eq_dd_pct": 12.0},
    )
    ev = pair_radar.evaluate_proposal_gates(
        "HYPE-USDT",
        {"strategy": "early_ifvg", "grid": {"early_ifvg.rr_fixed": [1.6]}},
        cfg={},
        days=180,
        configs_dir=str(tmp_path),
    )
    assert ev["passed"] is True
    assert (tmp_path / "proposed_HYPE-USDT.json").exists()


# ---------------------------------------------------------------------------
# 5. Radar Ranking & Non-Blocking Worker Locks
# ---------------------------------------------------------------------------

def test_radar_two_tier_scan_and_telegram_worker_locks(monkeypatch, tmp_path):
    monkeypatch.setattr(
        bingx_api,
        "fetch_universe_tickers",
        lambda timeout=10, exec_cfg=None: {
            "ok": True,
            "tickers": {
                "BTC-USDT": {"symbol": "BTC-USDT", "quote_volume": 900_000_000.0, "spread_bps": 0.2, "change_pct": 2.0, "last_price": 80000.0},
                "ETH-USDT": {"symbol": "ETH-USDT", "quote_volume": 450_000_000.0, "spread_bps": 0.4, "change_pct": 1.8, "last_price": 2500.0},
                "SOL-USDT": {"symbol": "SOL-USDT", "quote_volume": 180_000_000.0, "spread_bps": 0.6, "change_pct": 4.5, "last_price": 150.0},
                "HOTCOIN-USDT": {"symbol": "HOTCOIN-USDT", "quote_volume": 22_000_000.0, "spread_bps": 5.5, "change_pct": 18.0, "last_price": 12.0},
                "LOWVOL-USDT": {"symbol": "LOWVOL-USDT", "quote_volume": 80_000_000.0, "spread_bps": 1.2, "change_pct": 1.0, "last_price": 2.0},
                "NCCOGOLD2USD-USDT": {"symbol": "NCCOGOLD2USD-USDT", "quote_volume": 980_000_000.0, "spread_bps": 0.1, "change_pct": -5.0, "last_price": 3000.0},
                "NCSINASDAQ1002USD-USDT": {"symbol": "NCSINASDAQ1002USD-USDT", "quote_volume": 40_000_000.0, "spread_bps": 1.4, "change_pct": 1.2, "last_price": 20000.0},
                "USDC-USDT": {"symbol": "USDC-USDT", "quote_volume": 300_000_000.0, "spread_bps": 0.1, "change_pct": 0.0, "last_price": 1.0},
                "ILLIQ-USDT": {"symbol": "ILLIQ-USDT", "quote_volume": 5_000_000.0, "spread_bps": 2.0, "change_pct": 30.0, "last_price": 1.0},
            },
        },
    )
    monkeypatch.setattr(
        bingx_api,
        "fetch_premium_index",
        lambda symbol=None, timeout=8, exec_cfg=None: {
            "ok": True,
            "items": {
                "BTC-USDT": {"funding_rate": 0.01, "mins_to_funding": 120.0},
                "ETH-USDT": {"funding_rate": 0.008, "mins_to_funding": 120.0},
                "SOL-USDT": {"funding_rate": 0.012, "mins_to_funding": 120.0},
                "HOTCOIN-USDT": {"funding_rate": -0.05, "mins_to_funding": 120.0},
            },
        },
    )

    df_calm = _make_klines_df(700, 15 * 60_000, start_price=100.0, drift=0.0005, amp=0.006)
    df_flat = _make_klines_df(700, 15 * 60_000, start_price=2.0, drift=0.0, amp=0.0005)  # ATR/Fee < 4.0
    df_hot = _make_klines_df(700, 15 * 60_000, start_price=10.0, drift=0.0025, amp=0.035)
    df_4h = _make_klines_df(120, 4 * 60 * 60_000, start_price=100.0, drift=0.002, amp=0.015)

    def fake_kline_loader(sym, api_cfg, lookback_15m_bars=1000):
        if sym == "HOTCOIN-USDT":
            return df_hot, df_4h
        if sym == "LOWVOL-USDT":
            return df_flat, df_4h
        return df_calm, df_4h

    monkeypatch.setattr(pair_radar, "_load_radar_klines", fake_kline_loader)

    res = pair_radar.scan_universe(
        config={"pairs": {"SOL-USDT": {"mode": "vst"}}},
        intel_snapshot={
            "articles": [{"symbols": ["HOTCOIN"], "title": "HOTCOIN rally"}],
            "trending": [{"topic": "HOTCOIN", "count": 99}],
            "fear_greed": {"value": 61, "classification": "Greed"},
        },
        cache_path=str(tmp_path / "radar_cache.json"),
    )
    assert res["ok"] is True
    assert res["drops"]["non_crypto"] == 3  # NCCO, NCSI, USDC excluded
    assert res["drops"]["low_vol"] == 1  # ILLIQ < $15M
    assert res["drops"]["low_atr_fee"] == 1  # LOWVOL < 4.0 ATR/Fee

    hot_syms = [r["symbol"] for r in res["hot_now"]]
    ever_syms = [r["symbol"] for r in res["evergreen_core"]]
    for bad in ("ILLIQ-USDT", "LOWVOL-USDT", "NCCOGOLD2USD-USDT", "NCSINASDAQ1002USD-USDT", "USDC-USDT"):
        assert bad not in hot_syms and bad not in ever_syms
    assert "BTC-USDT" not in hot_syms and "ETH-USDT" not in hot_syms  # majors excluded from Tier 1
    assert hot_syms[0] == "HOTCOIN-USDT"  # $22M / 5.5 bps qualifies for Tier 1 ($15M / <8 bps)
    assert ever_syms[0] == "BTC-USDT" and ever_syms[1] == "ETH-USDT"
    assert "SOL-USDT" in ever_syms
    assert "HOTCOIN-USDT" not in ever_syms  # <$50M vol & >=4 bps spread

    # Non-blocking Telegram /radar and /pair research concurrency locks
    sent_msgs = []
    monkeypatch.setattr(telegram_bot, "send_telegram", lambda text, reply_markup=None, state=None: sent_msgs.append((text, reply_markup)))
    monkeypatch.setattr(telegram_bot, "TELEGRAM_TOKEN", "tok")
    monkeypatch.setattr(telegram_bot, "TELEGRAM_CHAT_ID", "123")

    gate = threading.Event()
    monkeypatch.setattr(intel_feed, "refresh_intel_cache", lambda **kw: (gate.wait(2.0), {})[1])
    monkeypatch.setattr(pair_radar, "scan_universe", lambda **kw: res)

    ok1, _ = telegram_bot._start_radar_worker(config={})
    ok2, msg2 = telegram_bot._start_radar_worker(config={})
    assert ok1 is True
    assert ok2 is False and "already running" in msg2.lower()
    gate.set()
    telegram_bot._RADAR_STATE["thread"].join(timeout=3.0)
    assert any("Hot Now" in t and mk and "radar:research:" in json.dumps(mk) for t, mk in sent_msgs)

    # /pair research command dispatches non-blocking worker and shows Promote to SHADOW
    res_gate = threading.Event()
    monkeypatch.setattr(pair_radar, "compute_pair_fingerprint", lambda sym, **kw: (res_gate.wait(2.0), {"ok": True, "atr_pct_median": 0.9, "chop_4h_pct": 55.0, "sweep_reversal_rate": 0.52})[1])
    monkeypatch.setattr(pair_radar, "propose_pair_grid", lambda sym, fp, cfg=None: {"strategy": "early_ifvg", "source": "heuristic_fallback"})
    monkeypatch.setattr(pair_radar, "evaluate_proposal_gates", lambda sym, prop, cfg=None, days=180: {
        "ok": True,
        "passed": True,
        "config_path": "configs/proposed_HYPE-USDT.json",
        "failed_gates": [],
        "metrics": {"strategy": "early_ifvg", "selected_label": "ifvg_1", "stitched_oos_pf": 1.65, "oos_trades": 83, "oos_net": 45.0, "profitable_windows": 4, "n_windows": 5, "min_window_pf": 0.85, "worst_eq_dd_pct": 16.0, "fee_pct_gross": 13.8},
    })
    monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResp({"ok": True, "result": [{"update_id": 1, "message": {"message_id": 50, "chat": {"id": 123}, "text": "/pair research HYPE-USDT"}}]}))
    monkeypatch.setattr(requests, "post", lambda *a, **k: _FakeResp({"ok": True}))

    state_bot = {"tg_offset": 0}
    telegram_bot.process_commands({}, state_bot)
    ok_dup, dup_msg = telegram_bot._start_pair_research_worker("SOL-USDT", config={})
    assert ok_dup is False and "already running" in dup_msg.lower()
    res_gate.set()
    telegram_bot._RESEARCH_STATE["thread"].join(timeout=3.0)
    assert any("PASS ALL 5 GATES" in t and mk and "Promote HYPE-USDT to SHADOW" in json.dumps(mk) for t, mk in sent_msgs)

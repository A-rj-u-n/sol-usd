import json
import os
import threading
import time

import numpy as np
import pandas as pd
import pytest

import adapters
import backtester
import market_specs
import onboard_lab
import state_io
import strategy_registry
import sweep
import telegram_bot
import tracker


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _make_bars(n: int, bar_ms: int, start_ms: int = 1_740_000_000_000, px0: float = 100.0, slope: float = 0.0) -> pd.DataFrame:
    ts = start_ms + np.arange(n, dtype=np.int64) * bar_ms
    closes = px0 + np.arange(n, dtype=float) * slope
    opens = closes - (slope * 0.5 if slope else 0.0)
    highs = np.maximum(opens, closes) + px0 * 0.004
    lows = np.minimum(opens, closes) - px0 * 0.004
    vols = np.full(n, 2000.0)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


# ---------------------------------------------------------------------------
# 1. IPRateLimiter pacing & Perp / Spot MarketAdapters
# ---------------------------------------------------------------------------

def test_rate_limiter_and_adapters(monkeypatch):
    lim = adapters.IPRateLimiter(max_requests=4, window_sec=0.25)
    t0 = time.monotonic()
    lim.acquire(endpoint_key="kline", min_interval_sec=0.05)
    slept = lim.acquire(endpoint_key="kline", min_interval_sec=0.05)
    assert slept >= 0.03
    assert (time.monotonic() - t0) >= 0.04
    assert lim.current_window_count() == 2

    perp = adapters.get_adapter("bingx", "perp", cfg=_example_cfg())
    spot = adapters.get_adapter("bingx", "spot", cfg=_example_cfg())
    assert perp.market == "perp" and perp.maker_fee_pct == 0.02 and perp.taker_fee_pct == 0.05
    assert spot.market == "spot" and spot.maker_fee_pct == 0.10 and spot.taker_fee_pct == 0.10
    assert perp.normalize_symbol("btc") == "BTC-USDT"
    assert spot.normalize_symbol("ethusdt") == "ETH-USDT"

    # Mock spot spec fallback and verify 0.10% / 5.0 USDT defaults
    class FakeErrResp:
        def raise_for_status(self):
            raise RuntimeError("offline")

    monkeypatch.setattr("adapters.bingx_spot.requests.get", lambda *a, **k: FakeErrResp())
    s_spec = spot.get_contract_specs("BTC-USDT")
    assert s_spec["maker_fee_pct"] == 0.10
    assert s_spec["taker_fee_pct"] == 0.10
    assert s_spec["min_usdt"] >= 5.0

    # v8.0 Phase 4: Spot rejects VST mode loudly (no demo environment on BingX Spot)
    with pytest.raises(ValueError, match="no VST mode"):
        spot.place_bracket("BTC-USDT", {}, {"execution": {"mode": "vst"}})
    with pytest.raises(ValueError, match="no VST mode"):
        spot.reconcile_fills("BTC-USDT", {"execution": {"mode": "vst"}})


# ---------------------------------------------------------------------------
# 2. strategy_registry Track-1 + Track-2 dynamic discovery & fault isolation
# ---------------------------------------------------------------------------

def test_strategy_registry_track2_discovery_and_isolation(tmp_path):
    strategy_registry.ensure_initialized()
    core_names = set(strategy_registry.list_strategy_names(track="core"))
    assert {"v6.1", "early_ifvg", "squeeze_ignition", "two_brain", "donchian_trend"}.issubset(core_names)

    # Leading underscore template MUST be ignored
    (tmp_path / "_ignored_plugin.py").write_text("raise RuntimeError('should never load')\n", encoding="utf-8")
    # Broken plugin MUST be caught & isolated without crashing
    (tmp_path / "broken_plugin.py").write_text("def oops(:\n  pass\n", encoding="utf-8")
    # Valid plugin MUST auto-register cleanly
    (tmp_path / "good_custom.py").write_text(
        "from strategy_registry import register_strategy\n"
        "def gen_ok(df, params=None, **kw):\n"
        "    return [None] * len(df)\n"
        "@register_strategy(name='good_custom_test', track='custom', supported_tfs=('1h',), min_atr_fee_ratio=2.0, signal_fn=gen_ok)\n"
        "def eval_ok(*a, **kw):\n"
        "    return {'signal': None, 'reason': 'ok', 'context': {}}\n",
        encoding="utf-8",
    )

    loaded = strategy_registry.discover_custom_strategies(custom_dir=str(tmp_path), force=True)
    assert "good_custom.py" in loaded
    assert strategy_registry.is_registered_strategy("good_custom_test")
    assert "broken_plugin.py" in strategy_registry.get_custom_load_errors()
    assert "_ignored_plugin.py" not in strategy_registry.get_custom_load_errors()


# ---------------------------------------------------------------------------
# 3. donchian_trend zero-lookahead signal generation
# ---------------------------------------------------------------------------

def test_donchian_trend_zero_lookahead():
    n = 120
    df = _make_bars(n, 3_600_000, px0=100.0, slope=0.35)
    # Add a clear breakout jump at bar 80
    df.loc[80, ["open", "high", "low", "close"]] = [df.loc[79, "close"], df.loc[79, "close"] + 12.0, df.loc[79, "close"] - 0.5, df.loc[79, "close"] + 10.0]
    bias = np.ones(n, dtype=np.int64)

    sigs_a = strategy_registry.generate_donchian_trend_signals(
        df, params={"donchian_len": 20, "adx_min": 5.0, "min_atr_fee_ratio": 1.0, "sl_atr_mult": 2.0, "rr_fixed": 2.5}, htf_bias=bias
    )
    assert sigs_a[80] is not None
    assert sigs_a[80]["side"] == "LONG"
    assert sigs_a[80]["trig"] == "DONCH"
    assert sigs_a[80]["rr_fixed"] == 2.5
    assert sigs_a[80]["time_stop_bars"] == 48

    # Mutate strictly future bars (> 80) and verify bars 0..80 are bit-for-bit identical
    df_mut = df.copy()
    df_mut.loc[81:, ["open", "high", "low", "close"]] *= 0.2
    sigs_b = strategy_registry.generate_donchian_trend_signals(
        df_mut, params={"donchian_len": 20, "adx_min": 5.0, "min_atr_fee_ratio": 1.0, "sl_atr_mult": 2.0, "rr_fixed": 2.5}, htf_bias=bias
    )
    assert sigs_a[:81] == sigs_b[:81]


# ---------------------------------------------------------------------------
# 4. onboard_lab pruning, blueprint generation & strict Lab-vs-Live isolation
# ---------------------------------------------------------------------------

def test_onboard_lab_pruning_and_readonly_isolation(monkeypatch, tmp_path):
    monkeypatch.setattr(market_specs, "get_contract_spec", lambda sym, refresh=False: {"mintick": 0.1, "min_qty": 0.001, "price_prec": 1, "qty_prec": 3})
    st_file = tmp_path / "bot_state.json"
    tr_file = tmp_path / "trades.csv"
    sh_file = tmp_path / "shadow_signals.csv"
    monkeypatch.setattr(tracker, "TRADES_FILE", str(tr_file))
    monkeypatch.setattr(tracker, "SHADOW_FILE", str(sh_file))

    class FakeAdapter(adapters.MarketAdapter):
        venue = "bingx"
        market = "perp"
        maker_fee_pct = 0.02
        taker_fee_pct = 0.05
        def normalize_symbol(self, raw): return "BTC-USDT"
        def get_contract_specs(self, symbol, refresh=False):
            return {"symbol": "BTC-USDT", "maker_fee_pct": 0.02, "taker_fee_pct": 0.05, "mintick": 0.1, "min_qty": 0.001, "min_usdt": 5.0}
        def fetch_klines(self, symbol, tf, limit=350, end_ms=None): return _make_bars(120, 3_600_000)
        def fetch_ticker(self, symbol): return {"price": 90000.0, "quote_volume_usd": 500_000_000.0, "funding_rate": 0.01}
        def fetch_book_ticker(self, symbol): return {"ok": True, "bid": 89999.0, "ask": 90001.0, "spread_bps": 0.22}
        def place_bracket(self, *a, **k): raise AssertionError("Lab must NEVER place orders")
        def reconcile_fills(self, *a, **k): raise AssertionError("Lab must NEVER reconcile orders")

    # Force low 15m ATR/fee (2.5) and healthy 1h/4h ATR/fee so 15m cells get pruned cleanly!
    def fake_load_or_fetch(sym, interval, bars, days, api_cfg, refresh=False):
        if interval == "15m":
            df = _make_bars(320, 900_000, px0=100.0, slope=0.0)
            df["high"] = df["close"] + 0.08
            df["low"] = df["close"] - 0.08
            return df
        bar_ms = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}[interval]
        df = _make_bars(1600, bar_ms, px0=100.0, slope=0.05)
        df["high"] = df["close"] + 1.5
        df["low"] = df["close"] - 1.5
        return df

    monkeypatch.setattr(sweep, "_load_or_fetch", fake_load_or_fetch)
    monkeypatch.setattr(
        backtester,
        "run_backtest",
        lambda *a, **k: {
            "n": 8, "gw": 12.0, "gl": 6.0, "net": 6.0, "pf": 2.0, "exp_r": 0.4,
            "total_fees": 0.8, "max_dd_pct": 5.0, "max_eq_dd_pct": 6.0,
            "avg_adv_sel_1b_r": 0.05, "avg_adv_sel_3b_r": 0.12,
            "signals_total": 8, "signals_filled": 8,
        },
    )

    rep = onboard_lab.run_onboard("BTC-USDT", days=180, market="perp", cfg=_example_cfg(), adapter=FakeAdapter())
    assert rep.fingerprint["atr_fee_15m"] < 3.0
    assert any(p["tf"] == "15m" and p["strategy"] == "early_ifvg" for p in rep.pruned_cells)
    assert any(r["tf"] == "4h" and r["strategy"] == "donchian_trend" for r in rep.matrix_rows)
    assert rep.verdict == "PASS"
    assert rep.best_blueprint["mode"] == "shadow"
    # Strict read-only Lab-vs-Live isolation
    assert not st_file.exists()
    assert not tr_file.exists()
    assert not sh_file.exists()


# ---------------------------------------------------------------------------
# 5. Telegram /onboard lock, HTML escaping & 1-tap Deploy Best to SHADOW
# ---------------------------------------------------------------------------

def test_telegram_onboard_lock_escaping_and_deploy_shadow(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg = _example_cfg()
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(telegram_bot, "_CONFIG_FILE", str(cfg_path))
    monkeypatch.setattr(telegram_bot, "TELEGRAM_TOKEN", "tok")
    monkeypatch.setattr(telegram_bot, "TELEGRAM_CHAT_ID", "123")

    # Verify _ONBOARD_LOCK blocks concurrent second run
    acquired = telegram_bot._ONBOARD_LOCK.acquire(blocking=False)
    assert acquired
    telegram_bot._ONBOARD_STATE["symbol"] = "BTC-USDT"
    try:
        ok2, msg2 = telegram_bot._start_onboard_worker("ETH-USDT", cfg, days=180)
        assert ok2 is False and "already active" in msg2
    finally:
        telegram_bot._ONBOARD_STATE["symbol"] = ""
        telegram_bot._ONBOARD_LOCK.release()

    # Run mocked /onboard worker and verify HTML escaping + blueprint storage
    sent_msgs = []
    monkeypatch.setattr(telegram_bot, "send_telegram", lambda txt, reply_markup=None, state=None: sent_msgs.append((txt, reply_markup)))
    fake_rep = onboard_lab.OnboardReport(
        symbol="ETH-USDT",
        market="perp",
        days=180,
        fingerprint={
            "regime_profile": "INSTITUTIONAL_TREND", "vol_24h_usd": 3e8, "spread_bps": 0.5,
            "atr_fee_15m": 4.0, "atr_fee_1h": 9.0, "atr_fee_4h": 18.0, "rt_fee_pct": 0.07,
            "er_1h": 0.31, "er_4h": 0.35, "funding_rate": 0.01,
        },
        pruned_cells=[{"tf": "15m", "strategy": "early_ifvg", "reason": "low <atr>"}],
        matrix_rows=[{
            "symbol": "ETH-USDT", "tf": "4h", "strategy": "donchian_trend", "track": "core",
            "entry_mode": "taker", "days": 180, "oos_n": 18, "n_gate_label": "N>=15 (4h)",
            "fill_pct": 100.0, "oos_pf": 1.75, "exp_r": 0.35, "net": 11.2, "fees": 0.9,
            "fee_pct_gross": 8.0, "win_str": "4/5", "min_win_pf": 0.9, "eq_dd_pct": 9.2,
            "adv_1b": 0.1, "adv_3b": 0.2, "passed": True, "verdict": "PASS", "failed_gates": "",
        }],
        best_blueprint={"mode": "shadow", "strategy": "donchian_trend", "market": "perp", "exec_tf": "4h", "params": {"risk_pct": 3.0, "rr_fixed": 2.5}},
        verdict="PASS",
        verdict_reason="donchian_trend (4h) <ok>",
    )
    monkeypatch.setattr(telegram_bot.onboard_lab, "run_onboard", lambda *a, **k: fake_rep)
    ok, _ = telegram_bot._start_onboard_worker("eth", cfg, days=180, market="perp")
    assert ok is True
    telegram_bot._ONBOARD_STATE["thread"].join(timeout=10)
    assert sent_msgs
    body_html, mk = sent_msgs[-1]
    assert "&lt;ok&gt;" in body_html  # HTML escaped
    assert "onb:deploy:ETH-USDT:perp" in [b["callback_data"] for row in mk["inline_keyboard"] for b in row]

    # Trigger 1-tap Deploy Best to SHADOW callback and confirm snapshot for /undo
    class FakeGetResp:
        def raise_for_status(self): pass
        def json(self):
            return {"result": [{
                "update_id": 10,
                "callback_query": {
                    "id": "cb1",
                    "data": "onb:deploy:ETH-USDT:perp",
                    "message": {"chat": {"id": 123}, "message_id": 55},
                },
            }]}

    monkeypatch.setattr(telegram_bot.requests, "get", lambda *a, **k: FakeGetResp())
    monkeypatch.setattr(telegram_bot, "answer_callback", lambda *a, **k: None)
    cfg_chg, _ = telegram_bot.process_commands(cfg, {"last_update_id": 0})
    assert cfg_chg is True
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["pairs"]["ETH-USDT"]["mode"] == "shadow"
    assert saved["pairs"]["ETH-USDT"]["strategy"] == "donchian_trend"
    assert saved["pairs"]["ETH-USDT"]["exec_tf"] == "4h"
    assert len(state_io.list_config_snapshots(str(cfg_path))) == 1

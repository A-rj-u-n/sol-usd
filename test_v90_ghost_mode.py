import csv
import time

import pytest

import ghost_tracker
import state_io


# ---------------------------------------------------------------------------
# (a) Spawn deduplication and max_open_ghosts = 50 cap
# ---------------------------------------------------------------------------

def test_spawn_ghost_dedupe_and_cap(tmp_path, monkeypatch):
    bs = str(tmp_path / "bot_state.json")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs)
    st = {"open_ghosts": []}

    g1 = ghost_tracker.spawn_ghost(
        st, "SOL-USDT", "15m", "v6.1", "SHIELD", "test shield",
        "LONG", 100.0, 98.0, 104.0, 2.0, "TREND", 1_740_000_000_000,
    )
    assert g1 is not None and len(st["open_ghosts"]) == 1
    assert len(state_io.load_state(path=bs)["open_ghosts"]) == 1  # persisted atomically

    # Duplicate (symbol, strategy, side, block_reason) must be rejected
    g_dup = ghost_tracker.spawn_ghost(
        st, "SOL-USDT", "15m", "v6.1", "SHIELD", "other detail",
        "LONG", 101.0, 99.0, 105.0, 2.0, "TREND", 1_740_000_900_000,
    )
    assert g_dup is None and len(st["open_ghosts"]) == 1

    # Different block_reason on same symbol/side is allowed
    g2 = ghost_tracker.spawn_ghost(
        st, "SOL-USDT", "15m", "v6.1", "BUCKET_CAP", "high_flow_l1",
        "LONG", 100.0, 98.0, 104.0, 2.0, "TREND", 1_740_000_900_000,
    )
    assert g2 is not None and len(st["open_ghosts"]) == 2

    # Hard cap max_open_ghosts = 50
    for i in range(60):
        ghost_tracker.spawn_ghost(
            st, f"SYM{i}-USDT", "15m", "v6.1", "CHOP", "adx",
            "LONG", 10.0, 9.0, 12.0, 1.0, "CHOP", 1_740_000_000_000 + i,
        )
    assert len(st["open_ghosts"]) == 50


# ---------------------------------------------------------------------------
# (b) Conservative SL_HIT tie-breaker when both SL and TP hit in same bar
# ---------------------------------------------------------------------------

def test_ghost_same_bar_sl_tp_tie_breaker(tmp_path, monkeypatch):
    bs = str(tmp_path / "bot_state.json")
    csv_p = str(tmp_path / "shadow_signals.csv")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs)
    st = {"open_ghosts": []}

    ghost_tracker.spawn_ghost(
        st, "HYPE-USDT", "15m", "early_ifvg", "FeeGate", "f2r",
        "LONG", 100.0, 98.0, 104.0, 2.0, "CHOP", 1000,
    )
    # Single bar touches BOTH SL (98.0) and TP (104.0)
    resolved = ghost_tracker.update_ghosts(st, "HYPE-USDT", bar_high=106.0, bar_low=97.0, bar_close=101.0, bar_ts=2000, csv_path=csv_p)
    assert len(resolved) == 1
    assert resolved[0]["outcome"] == "SL_HIT"
    assert resolved[0]["exit_px"] == 98.0
    assert st["open_ghosts"] == []


# ---------------------------------------------------------------------------
# (c) TIMEOUT resolution at max_bars=48 with mfe_r / mae_r tracking
# ---------------------------------------------------------------------------

def test_ghost_timeout_and_mfe_mae_tracking(tmp_path, monkeypatch):
    bs = str(tmp_path / "bot_state.json")
    csv_p = str(tmp_path / "shadow_signals.csv")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs)
    st = {"open_ghosts": []}

    ghost_tracker.spawn_ghost(
        st, "SOL-USDT", "15m", "v6.1", "CHOP", "adx",
        "LONG", 100.0, 98.0, 110.0, 2.0, "CHOP", 0,
    )
    # Feed 47 neutral bars (with 1 excursion up to 103.0 -> +1.5R MFE, down to 99.0 -> +0.5R MAE)
    for b in range(1, 48):
        hi = 103.0 if b == 5 else 101.0
        lo = 99.0 if b == 10 else 99.5
        res = ghost_tracker.update_ghosts(st, "SOL-USDT", bar_high=hi, bar_low=lo, bar_close=100.5, bar_ts=b * 900_000, csv_path=csv_p, max_bars=48)
        assert res == []
    assert len(st["open_ghosts"]) == 1

    # Bar 48 triggers TIMEOUT at bar_close=101.0
    res_end = ghost_tracker.update_ghosts(st, "SOL-USDT", bar_high=101.2, bar_low=100.2, bar_close=101.0, bar_ts=48 * 900_000, csv_path=csv_p, max_bars=48)
    assert len(res_end) == 1
    r0 = res_end[0]
    assert r0["outcome"] == "TIMEOUT"
    assert r0["bars_held"] == 48
    assert r0["exit_px"] == 101.0
    assert r0["mfe_r"] == pytest.approx(1.5)
    assert r0["mae_r"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# (d) BingX VIP 0 fee math (0.02% maker / 0.05% taker) & exact 23-col CSV
# ---------------------------------------------------------------------------

def test_ghost_vip0_fees_and_exact_csv_schema(tmp_path, monkeypatch):
    bs = str(tmp_path / "bot_state.json")
    csv_p = str(tmp_path / "shadow_signals.csv")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs)
    st = {"open_ghosts": []}

    # TP_HIT: maker entry (0.02%) + maker TP exit (0.02%)
    ghost_tracker.spawn_ghost(st, "BTC-USDT", "1h", "donchian_trend", "MAX_POS", "2/2", "LONG", 100.0, 98.0, 104.0, 2.0, "TREND", 1000)
    tp_res = ghost_tracker.update_ghosts(st, "BTC-USDT", bar_high=105.0, bar_low=99.5, bar_close=104.5, bar_ts=2000, csv_path=csv_p)[0]
    # gross_r = (104 - 100) / 2 = 2.0; fee_r = (100*0.0002 + 104*0.0002) / 2 = 0.0204
    assert tp_res["outcome"] == "TP_HIT"
    assert tp_res["gross_r"] == pytest.approx(2.0, abs=1e-4)
    assert tp_res["fee_r"] == pytest.approx(0.0204, abs=1e-4)
    assert tp_res["net_r"] == pytest.approx(1.9796, abs=1e-4)
    assert tp_res["net_pnl_usd"] == pytest.approx(3.9592, abs=1e-4)

    # SL_HIT: maker entry (0.02%) + taker SL exit (0.05%)
    ghost_tracker.spawn_ghost(st, "ETH-USDT", "1h", "donchian_trend", "SHIELD", "exploit", "LONG", 100.0, 98.0, 104.0, 2.0, "TREND", 1000)
    sl_res = ghost_tracker.update_ghosts(st, "ETH-USDT", bar_high=100.5, bar_low=97.0, bar_close=98.2, bar_ts=2000, csv_path=csv_p)[0]
    # gross_r = -1.0; fee_r = (100*0.0002 + 98*0.0005) / 2 = 0.0345
    assert sl_res["outcome"] == "SL_HIT"
    assert sl_res["gross_r"] == pytest.approx(-1.0, abs=1e-4)
    assert sl_res["fee_r"] == pytest.approx(0.0345, abs=1e-4)
    assert sl_res["net_r"] == pytest.approx(-1.0345, abs=1e-4)

    # Verify exact 23-column header
    expected_cols = [
        "ghost_id", "opened_ts", "closed_ts", "symbol", "timeframe", "strategy",
        "block_reason", "block_detail", "side", "entry_px", "sl_px", "tp_px",
        "exit_px", "risk_usd", "outcome", "bars_held", "gross_r", "fee_r",
        "net_r", "net_pnl_usd", "mfe_r", "mae_r", "regime_4h",
    ]
    assert len(expected_cols) == 23
    with open(csv_p, "r", encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    assert header == expected_cols


# ---------------------------------------------------------------------------
# (e) /audit counterfactual sign inversion (Saved vs Cost) & empty CSV
# ---------------------------------------------------------------------------

def test_ghost_audit_sign_inversion_and_empty_csv(tmp_path):
    empty_sum = ghost_tracker.summarize_ghosts(str(tmp_path / "missing.csv"), days=30)
    assert empty_sum["total_count"] == 0
    empty_html = ghost_tracker.format_ghost_audit_html(empty_sum)
    assert "Ghost Mode Counterfactuals (Last 30d)" in empty_html

    now = int(time.time())
    csv_p = str(tmp_path / "shadow_signals.csv")
    with open(csv_p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ghost_tracker.GHOST_COLUMNS)
        w.writeheader()
        # SHIELD blocked a loser (-$2.00) -> Saved +$2.00
        w.writerow({"closed_ts": now - 3600, "block_reason": "SHIELD", "outcome": "SL_HIT", "net_r": "-1.0", "net_pnl_usd": "-2.0"})
        # BUCKET_CAP blocked a winner (+$3.00) -> Cost -$3.00
        w.writerow({"closed_ts": now - 3600, "block_reason": "BUCKET_CAP", "outcome": "TP_HIT", "net_r": "1.5", "net_pnl_usd": "3.0"})
        # Old row (>30d ago) must be excluded
        w.writerow({"closed_ts": now - 40 * 86400, "block_reason": "CHOP", "outcome": "SL_HIT", "net_r": "-1.0", "net_pnl_usd": "-5.0"})

    summary = ghost_tracker.summarize_ghosts(csv_p, days=30, now_ts=float(now))
    assert summary["total_count"] == 2
    assert summary["by_reason"]["SHIELD"]["saved_usd"] == pytest.approx(2.0)
    assert summary["by_reason"]["BUCKET_CAP"]["saved_usd"] == pytest.approx(-3.0)
    assert summary["net_saved_usd"] == pytest.approx(-1.0)
    html_block = ghost_tracker.format_ghost_audit_html(summary)
    assert "Saved +$2.00" in html_block
    assert "Cost -$3.00" in html_block
    assert "Net Gate Value:" in html_block
    assert "CHOP" not in html_block

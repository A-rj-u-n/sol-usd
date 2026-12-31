import os

import numpy as np
import pandas as pd
import pytest

import analog_search
import telegram_bot


def _make_synth_ohlcv(n: int = 360, bar_ms: int = 900_000, start_ms: int = 1_740_000_000_000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    ts = start_ms + np.arange(n, dtype=np.int64) * bar_ms
    steps = rng.normal(0.0, 0.4, size=n)
    closes = 100.0 + np.cumsum(steps)
    opens = closes - rng.normal(0.0, 0.15, size=n)
    highs = np.maximum(opens, closes) + rng.uniform(0.1, 0.6, size=n)
    lows = np.minimum(opens, closes) - rng.uniform(0.1, 0.6, size=n)
    vols = rng.uniform(800.0, 2200.0, size=n)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


# ---------------------------------------------------------------------------
# (a) Zero lookahead: mutating future bars > i leaves row i identical
# ---------------------------------------------------------------------------

def test_analog_features_zero_lookahead():
    df_a = _make_synth_ohlcv(260)
    df_4h_a = _make_synth_ohlcv(80, bar_ms=14_400_000, start_ms=1_738_000_000_000)
    X_a, atr_a = analog_search.compute_feature_matrix(df_a, df_4h=df_4h_a, tf="15m")

    # Mutate all bars strictly after i=120
    df_b = df_a.copy()
    df_b.loc[121:, ["open", "high", "low", "close"]] *= 3.5
    df_b.loc[121:, "volume"] *= 10.0
    # Mutate 4h bars that close strictly after df_a.ts[120] + 900_000
    cutoff_ms = int(df_a["ts"].iloc[120]) + 900_000
    df_4h_b = df_4h_a.copy()
    future_4h = (df_4h_b["ts"] + 14_400_000) > cutoff_ms
    df_4h_b.loc[future_4h, ["open", "high", "low", "close"]] *= 4.0

    X_b, atr_b = analog_search.compute_feature_matrix(df_b, df_4h=df_4h_b, tf="15m")
    np.testing.assert_allclose(X_a[:121], X_b[:121], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(atr_a[:121], atr_b[:121], rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# (b) min_gap_bars separation & exclusion of most recent min_gap_bars rows
# ---------------------------------------------------------------------------

def test_query_analogs_min_gap_separation():
    rng = np.random.default_rng(7)
    n = 150
    Z = rng.normal(5.0, 0.5, size=(n, len(analog_search.FEATURE_NAMES))).astype(np.float32)
    # Place identical cluster at rows 40..45 (must only pick 1!) and row 140 (must be excluded by tail gap=24)
    q = np.zeros(len(analog_search.FEATURE_NAMES), dtype=np.float64)
    Z[40:46] = 0.0
    Z[140] = 0.0
    Z[90] = 0.05

    idx = {
        "Z": Z,
        "mean": np.zeros(len(analog_search.FEATURE_NAMES)),
        "std": np.ones(len(analog_search.FEATURE_NAMES)),
        "net_r_long": np.full(n, 1.5, dtype=np.float32),
        "mfe_long": np.full(n, 2.2, dtype=np.float32),
        "mae_long": np.full(n, 0.5, dtype=np.float32),
        "net_r_short": np.full(n, -1.0, dtype=np.float32),
        "mfe_short": np.full(n, 0.4, dtype=np.float32),
        "mae_short": np.full(n, 1.1, dtype=np.float32),
    }

    res = analog_search.query_analogs(idx, q, "LONG", top_k=5, min_gap_bars=24)
    picks = sorted(res["indices"])
    assert len(picks) > 0
    assert all(p < (n - 24) for p in picks)  # tail row 140 excluded
    for a, b in zip(picks, picks[1:]):
        assert (b - a) > 24  # non-overlapping ±min_gap_bars enforced


# ---------------------------------------------------------------------------
# (c) Conservative SL_HIT tie-breaker & BingX VIP 0 fee math on forward labels
# ---------------------------------------------------------------------------

def test_forward_label_tie_breaker_and_vip0_fees():
    # Entry=100, sl_dist=2 (SL=98, TP=104)
    c = np.array([100.0, 101.0])
    h = np.array([100.5, 106.0])  # touches TP (104)
    l = np.array([99.5, 97.0])    # AND touches SL (98) in same bar!
    out, net_r, mfe, mae = analog_search._label_side(0, "LONG", 100.0, 2.0, h, l, c, forward_bars=5)
    assert out == -1  # conservative SL_HIT
    # gross_r = -1.0; fee_r = (100*0.0002 + 98*0.0005) / 2 = 0.0345
    assert net_r == pytest.approx(-1.0345, abs=1e-4)

    # Clean TP_HIT: maker entry (0.02%) + maker TP exit (0.02%)
    h_tp = np.array([100.5, 105.0])
    l_tp = np.array([99.5, 99.5])
    out_tp, net_r_tp, mfe_tp, mae_tp = analog_search._label_side(0, "LONG", 100.0, 2.0, h_tp, l_tp, c, forward_bars=5)
    assert out_tp == 1
    # gross_r = +2.0; fee_r = (100*0.0002 + 104*0.0002) / 2 = 0.0204
    assert net_r_tp == pytest.approx(1.9796, abs=1e-4)
    assert mfe_tp == pytest.approx(2.5, abs=1e-4)
    assert mae_tp == pytest.approx(0.25, abs=1e-4)


# ---------------------------------------------------------------------------
# (d) .npz save/load round-trip parity
# ---------------------------------------------------------------------------

def test_analog_npz_round_trip_parity(tmp_path):
    k_dir = tmp_path / "klines"
    a_dir = tmp_path / "analogs"
    k_dir.mkdir()
    df_15 = _make_synth_ohlcv(260)
    df_4h = _make_synth_ohlcv(80, bar_ms=14_400_000, start_ms=1_738_000_000_000)
    df_15.to_csv(k_dir / "SOL-USDT_15m_180d.csv", index=False)
    df_4h.to_csv(k_dir / "SOL-USDT_4h_180d.csv", index=False)

    built = analog_search.build_analog_index("SOL-USDT", "15m", klines_dir=str(k_dir), cache_dir=str(a_dir), forward_bars=24)
    assert built is not None and built["Z"].shape[1] == len(analog_search.FEATURE_NAMES)
    assert (a_dir / "SOL-USDT_15m.npz").exists()

    loaded = analog_search.load_analog_index("SOL-USDT", "15m", cache_dir=str(a_dir))
    assert loaded is not None
    for k in ("Z", "mean", "std", "net_r_long", "net_r_short", "outcome_long", "outcome_short"):
        np.testing.assert_allclose(built[k], loaded[k])


# ---------------------------------------------------------------------------
# (e) Missing/sparse cache graceful handling & /dna command formatting
# ---------------------------------------------------------------------------

def test_missing_sparse_cache_and_dna_command_formatting(tmp_path):
    assert {"dna"}.issubset({c["command"] for c in telegram_bot.BOT_COMMANDS})

    # Missing index -> count == 0 safely
    miss = analog_search.query_analogs(None, {k: 0.0 for k in analog_search.FEATURE_NAMES}, "LONG")
    assert miss["count"] == 0 and "0 analogs" in miss["summary_line"]

    # Sparse index (fewer than top_k non-overlapping episodes)
    Z = np.zeros((30, len(analog_search.FEATURE_NAMES)), dtype=np.float32)
    sparse = {
        "Z": Z, "mean": np.zeros(len(analog_search.FEATURE_NAMES)), "std": np.ones(len(analog_search.FEATURE_NAMES)),
        "net_r_long": np.full(30, 1.2, dtype=np.float32), "mfe_long": np.full(30, 1.9, dtype=np.float32), "mae_long": np.full(30, 0.6, dtype=np.float32),
        "net_r_short": np.full(30, -0.8, dtype=np.float32), "mfe_short": np.full(30, 0.5, dtype=np.float32), "mae_short": np.full(30, 1.0, dtype=np.float32),
    }
    res_l = analog_search.query_analogs(sparse, {k: 0.0 for k in analog_search.FEATURE_NAMES}, "LONG", top_k=10, min_gap_bars=24)
    assert res_l["count"] == 1
    assert "🧬 DNA Match (1 analogs):" in res_l["summary_line"]
    assert "MFE 1.9R / MAE -0.6R" in res_l["summary_line"]

    html_out = analog_search.format_dna_command_html("SOL-USDT", "15m", {"LONG": res_l, "SHORT": miss})
    assert "Historical Analog DNA — SOL-USDT" in html_out
    assert "Similarity:" in html_out
    assert "No analog index cache" in html_out

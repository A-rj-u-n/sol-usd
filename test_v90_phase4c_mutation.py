import csv
import json
import os

import numpy as np
import pandas as pd
import pytest

import mutation_lab
import ops_tools


def _make_bars(n: int = 260, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = 1_740_000_000_000 + np.arange(n, dtype=np.int64) * 900_000
    steps = rng.normal(0.05, 0.45, size=n)
    closes = 100.0 + np.cumsum(steps)
    opens = closes - rng.normal(0.0, 0.15, size=n)
    highs = np.maximum(opens, closes) + rng.uniform(0.15, 0.65, size=n)
    lows = np.minimum(opens, closes) - rng.uniform(0.15, 0.65, size=n)
    vols = rng.uniform(900.0, 2000.0, size=n)
    return pd.DataFrame({"ts": ts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})


# ---------------------------------------------------------------------------
# (a) find_worst_cluster identifies worst losing cluster & handles empty CSVs
# ---------------------------------------------------------------------------

def test_find_worst_cluster_and_empty_csvs(tmp_path):
    assert mutation_lab.find_worst_cluster(str(tmp_path / "no1.csv"), str(tmp_path / "no2.csv")) is None

    t_csv = str(tmp_path / "trades.csv")
    s_csv = str(tmp_path / "shadow.csv")
    with open(t_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "strategy", "regime_4h", "status", "r_multiple"])
        w.writeheader()
        for _ in range(4):
            w.writerow({"symbol": "SOL-USDT", "strategy": "v6.1", "regime_4h": "TREND", "status": "TP_HIT", "r_multiple": "1.5"})
        for _ in range(3):
            w.writerow({"symbol": "ETH-USDT", "strategy": "v6.1", "regime_4h": "CHOP", "status": "SL_HIT", "r_multiple": "-1.0"})
    with open(s_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "strategy", "regime_4h", "outcome", "net_r"])
        w.writeheader()
        for _ in range(4):
            w.writerow({"symbol": "HYPE-USDT", "strategy": "early_ifvg", "regime_4h": "CHOP", "outcome": "SL_HIT", "net_r": "-1.2"})

    worst = mutation_lab.find_worst_cluster(t_csv, s_csv, min_samples=3)
    assert worst is not None
    assert (worst["symbol"], worst["strategy"], worst["regime_4h"]) == ("HYPE-USDT", "early_ifvg", "CHOP")
    assert worst["total_net_r"] == pytest.approx(-4.8)


# ---------------------------------------------------------------------------
# (b) propose_mutations enforces clamps & falls back cleanly on bad LLM/timeout
# ---------------------------------------------------------------------------

def test_propose_mutations_clamps_and_fallback():
    cluster = {"symbol": "HYPE-USDT", "strategy": "early_ifvg", "regime_4h": "CHOP", "count": 4, "total_net_r": -4.8}

    def wild_llm(prompt):
        return json.dumps([
            {"name": "m1", "rationale": "extreme", "params": {"atr_rank_lo": 999, "adx_min": 1, "rr_fixed": 99.0, "time_stop_bars": 500, "max_fee_to_r_pct": 99.0}},
            {"name": "m2", "rationale": "tiny", "params": {"atr_rank_lo": 0, "adx_min": 50, "rr_fixed": 0.5, "time_stop_bars": 2, "max_fee_to_r_pct": 0.5}},
            {"name": "m3", "rationale": "ok", "params": {"adx_min": 25, "rr_fixed": 2.5}},
        ])

    clamped = mutation_lab.propose_mutations(cluster, mutation_lab.DEFAULT_BASE_PARAMS, llm_client=wild_llm)
    assert len(clamped) == 3
    p1 = clamped[0]["params"]
    assert p1["atr_rank_lo"] == 60.0 and p1["adx_min"] == 15.0 and p1["rr_fixed"] == 4.0 and p1["time_stop_bars"] == 96 and p1["max_fee_to_r_pct"] == 25.0
    p2 = clamped[1]["params"]
    assert p2["atr_rank_lo"] == 10.0 and p2["adx_min"] == 35.0 and p2["rr_fixed"] == 1.5 and p2["time_stop_bars"] == 12 and p2["max_fee_to_r_pct"] == 5.0

    # Timeout / malformed JSON -> 3 deterministic heuristic mutations
    fb_to = mutation_lab.propose_mutations(cluster, mutation_lab.DEFAULT_BASE_PARAMS, llm_client=lambda p: (_ for _ in ()).throw(TimeoutError("to")))
    fb_bad = mutation_lab.propose_mutations(cluster, mutation_lab.DEFAULT_BASE_PARAMS, llm_client=lambda p: "{bad")
    assert len(fb_to) == 3 and len(fb_bad) == 3
    assert fb_to[0]["name"] == "tighter_time_stop"


# ---------------------------------------------------------------------------
# (c) evaluate_mutation_oos + VIP 0 fees + min_oos_trades gate
# ---------------------------------------------------------------------------

def test_evaluate_mutation_oos_and_promotion_gate(tmp_path, monkeypatch):
    df = _make_bars(240)
    res = mutation_lab.evaluate_mutation_oos(df, mutation_lab.DEFAULT_BASE_PARAMS, mutation_lab.DEFAULT_BASE_PARAMS, split_ratio=0.7)
    for k in ("oos_net_r", "oos_max_dd_pct", "oos_profit_factor", "oos_trades", "win_rate"):
        assert k in res

    # Low sample (oos_trades < min_oos_trades) MUST fail promotion gate even if net_r improves
    t_csv = str(tmp_path / "trades.csv")
    with open(t_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "strategy", "regime_4h", "status", "r_multiple"])
        w.writeheader()
        for _ in range(3):
            w.writerow({"symbol": "SOL-USDT", "strategy": "v6.1", "regime_4h": "CHOP", "status": "SL_HIT", "r_multiple": "-1.0"})

    seq = iter([
        {"oos_net_r": -2.0, "oos_max_dd_pct": 10.0, "oos_profit_factor": 0.5, "oos_trades": 12, "win_rate": 30.0},  # baseline
        {"oos_net_r": 5.0, "oos_max_dd_pct": 2.0, "oos_profit_factor": 3.0, "oos_trades": 4, "win_rate": 75.0},    # rejected (N=4 < 10)
        {"oos_net_r": -1.0, "oos_max_dd_pct": 12.0, "oos_profit_factor": 0.8, "oos_trades": 12, "win_rate": 40.0}, # rejected (DD higher)
        {"oos_net_r": 3.5, "oos_max_dd_pct": 4.0, "oos_profit_factor": 2.1, "oos_trades": 12, "win_rate": 60.0},   # PASS!
    ])
    monkeypatch.setattr(mutation_lab, "evaluate_mutation_oos", lambda *a, **k: next(seq))
    out_dir = str(tmp_path / "mutations")
    rep = mutation_lab.run_mutation_lab(
        trades_csv=t_csv, shadow_csv=str(tmp_path / "none.csv"),
        out_dir=out_dir, min_oos_trades=10, notify=False, df_override=df,
        llm_client=lambda p: json.dumps([
            {"name": "low_n", "rationale": "r1", "params": {"adx_min": 30}},
            {"name": "bad_dd", "rationale": "r2", "params": {"adx_min": 20}},
            {"name": "winner", "rationale": "r3", "params": {"adx_min": 25, "rr_fixed": 2.5}},
        ]),
    )
    assert rep["winner"] is not None and rep["winner"]["name"] == "winner"
    assert rep["saved_path"] is not None and os.path.exists(rep["saved_path"])
    assert "🧬 <b>Mutation Lab:" in rep["message"]


# ---------------------------------------------------------------------------
# (d) End-to-end run_mutation_lab writes candidate JSON without touching config.json
# ---------------------------------------------------------------------------

def test_run_mutation_lab_never_touches_config_json(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"sentinel": true}', encoding="utf-8")
    before = cfg_file.read_text(encoding="utf-8")

    t_csv = str(tmp_path / "trades.csv")
    k_dir = tmp_path / "klines"
    k_dir.mkdir()
    _make_bars(240).to_csv(k_dir / "SOL-USDT_15m_180d.csv", index=False)
    with open(t_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "strategy", "regime_4h", "status", "r_multiple"])
        w.writeheader()
        for _ in range(3):
            w.writerow({"symbol": "SOL-USDT", "strategy": "v6.1", "regime_4h": "CHOP", "status": "SL_HIT", "r_multiple": "-1.0"})

    sent: list[str] = []
    rep = mutation_lab.run_mutation_lab(
        symbol="SOL-USDT", trades_csv=t_csv, shadow_csv=str(tmp_path / "s.csv"),
        klines_dir=str(k_dir), out_dir=str(tmp_path / "muts"),
        notify=True, send_fn=sent.append, llm_client=lambda p: "{bad",
    )
    assert rep["ok"] is True and len(sent) == 1
    assert cfg_file.read_text(encoding="utf-8") == before


# ---------------------------------------------------------------------------
# (e) /ask system prompt contains multi-tool completion instruction
# ---------------------------------------------------------------------------

def test_ask_system_prompt_multi_tool_instruction():
    captured: list[list[dict]] = []

    def fake_llm(messages):
        captured.append(messages)
        return {"answer": "done"}

    ops_tools.run_tool_calling_ask("Check shields and open positions", {}, {}, llm_client=fake_llm)
    sys_msg = captured[0][0]["content"]
    assert "Never tell the user to run a tool themselves." in sys_msg
    assert "call all needed tools within your tool-call budget" in sys_msg

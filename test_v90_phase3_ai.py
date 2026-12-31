import csv
import json
import os
import time

import ops_tools
import prosecutor
import state_io
import vlm_jury


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _example_cfg() -> dict:
    with open(os.path.join(BASE_DIR, "config.example.json"), "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# (a) Prosecutor: strict JSON, SHADOW vs HALF_RISK, TRAP_WARN & fail-open
# ---------------------------------------------------------------------------

def test_prosecutor_modes_json_and_fail_open():
    payload = {
        "symbol": "SOL-USDT", "side": "LONG", "strategy": "v6.1",
        "entry_px": 100.0, "sl_px": 98.0, "tp_px": 104.0,
        "regime_4h": "TREND", "atr_rank": 70.0, "funding_rate": 0.04,
        "oi_delta": 3.5, "spread_bps": 2.0, "recent_headlines": [], "dna_summary": "",
    }
    long_case = "Late chase into crowded perpetual longs above local liquidity sweep; funding elevated across venues and weakening momentum." * 3

    def fake_trap_llm(prompt, timeout_sec):
        assert "devil's advocate" in prompt.lower()
        return json.dumps({
            "trap_score": 86,
            "verdict": "TRAP_WARN",
            "red_flags": ["high funding", "liquidity sweep"],
            "case": long_case,
        })

    # SHADOW mode -> risk_mult stays 1.0 even when trap_score > 80
    cfg_sh = _example_cfg()
    cfg_sh["ai_meta_layer"]["prosecutor_mode"] = "SHADOW"
    res_sh = prosecutor.evaluate_setup(payload, cfg_sh, llm_client=fake_trap_llm)
    assert res_sh["verdict"] == "TRAP_WARN"
    assert res_sh["trap_score"] == 86
    assert res_sh["risk_mult"] == 1.0
    assert len(res_sh["case"]) <= 200 and res_sh["case"].endswith("...")
    line = prosecutor.format_prosecutor_line(res_sh, escape_html=True)
    assert line.startswith("⚖️ Prosecutor TRAP_WARN (86%):")

    # HALF_RISK mode -> risk_mult drops to 0.5 when trap_score > 80
    cfg_hr = _example_cfg()
    cfg_hr["ai_meta_layer"]["prosecutor_mode"] = "HALF_RISK"
    res_hr = prosecutor.evaluate_setup(payload, cfg_hr, llm_client=fake_trap_llm)
    assert res_hr["verdict"] == "TRAP_WARN" and res_hr["risk_mult"] == 0.5

    # Timeout / malformed JSON -> strictly fail-open PROSECUTOR_TIMEOUT
    def fake_timeout(prompt, timeout_sec):
        raise TimeoutError("timed out")

    r_to = prosecutor.evaluate_setup(payload, cfg_hr, llm_client=fake_timeout)
    assert r_to == {"trap_score": 0, "verdict": "PROSECUTOR_TIMEOUT", "red_flags": [], "case": "", "risk_mult": 1.0}

    r_bad = prosecutor.evaluate_setup(payload, cfg_hr, llm_client=lambda p, t: "{not valid json")
    assert r_bad["verdict"] == "PROSECUTOR_TIMEOUT" and r_bad["risk_mult"] == 1.0


# ---------------------------------------------------------------------------
# (b) VLM Jury: PNG handling, grades, fail-open, CSV schema & /audit summary
# ---------------------------------------------------------------------------

def test_vlm_jury_async_csv_and_audit_summary(tmp_path):
    cfg = _example_cfg()
    vlm_csv = str(tmp_path / "vlm_grades.csv")
    t_csv = str(tmp_path / "trades.csv")
    s_csv = str(tmp_path / "shadow_signals.csv")
    now_ms = int(time.time() * 1000)

    # Empty PNG -> fail-open without raising
    empty_res = vlm_jury.grade_chart_png(b"", {"symbol": "SOL-USDT"}, cfg)
    assert empty_res["ok"] is False and empty_res["grade"] in ("A+", "A", "B", "C")

    # Error in VLM client -> fail-open
    err_res = vlm_jury.grade_chart_png(b"\x89PNGFAKE", {"symbol": "SOL-USDT"}, cfg, llm_client=lambda b, c, t: (_ for _ in ()).throw(RuntimeError("boom")))
    assert err_res["ok"] is False

    # Empty CSV summary
    es = vlm_jury.summarize_vlm_grades(str(tmp_path / "missing.csv"), t_csv, s_csv, days=30)
    assert es["total_grades"] == 0
    assert "Prosecutor &amp; 🎨 VLM Jury (Last 30d)" in vlm_jury.format_vlm_audit_html(es)

    # Async grading appends exact 10-column header to vlm_grades.csv
    def fake_vlm(raw_png, caption, timeout_sec):
        assert raw_png.startswith(b"\x89PNG")
        assert "SOL-USDT" in caption
        return {"grade": "A+", "structure_quality": "CLEAN", "notes": "Clean sweep + IFVG reclaim with strong volume."}

    th = vlm_jury.grade_setup_async(
        b"\x89PNGDATA",
        {"ts": now_ms, "symbol": "SOL-USDT", "timeframe": "15m", "strategy": "v6.1", "side": "LONG", "entry_px": 100, "sl_px": 98, "tp_px": 104, "trap_score": 85, "trap_verdict": "TRAP_WARN"},
        cfg, csv_path=vlm_csv, llm_client=fake_vlm,
    )
    th.join(timeout=5)
    assert os.path.exists(vlm_csv)
    with open(vlm_csv, "r", encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    assert header == [
        "ts", "symbol", "timeframe", "strategy", "side",
        "grade", "structure_quality", "notes", "trap_score", "trap_verdict",
    ]

    # Seed matching trade outcome & verify correlation summary
    with open(t_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "side", "status", "r_multiple", "timestamp_utc"])
        w.writeheader()
        w.writerow({"symbol": "SOL-USDT", "side": "LONG", "status": "TP_HIT", "r_multiple": "2.0", "timestamp_utc": now_ms})

    summ = vlm_jury.summarize_vlm_grades(vlm_csv, t_csv, s_csv, days=30)
    assert summ["total_grades"] == 1
    assert summ["grade_counts"]["A+"] == 1
    assert summ["trap_warn_count"] == 1
    assert summ["correlations"]["A+"]["win_rate"] == 100.0
    assert summ["correlations"]["A+"]["avg_net_r"] == 2.0
    html_out = vlm_jury.format_vlm_audit_html(summ)
    assert "A+: <b>1</b>" in html_out and "TRAP_WARN" in html_out


# ---------------------------------------------------------------------------
# (c) ops_tools whitelist enforcement, fresh state reads & /ask 3-round cap
# ---------------------------------------------------------------------------

def test_ops_tools_whitelist_and_ask_3_round_cap(tmp_path, monkeypatch):
    bs = str(tmp_path / "bot_state.json")
    monkeypatch.setattr(state_io, "DEFAULT_STATE_FILE", bs)
    state_io.save_state({"equity": 77.5, "day_start_equity": 70.0, "paused": False, "pair_states": {"SOL-USDT": {"regime_state": "TREND"}}}, path=bs)

    # Reject unknown / mutating tool names explicitly
    bad = ops_tools.execute_tool_call("place_order", {"symbol": "SOL-USDT"})
    assert bad["ok"] is False and "Rejected" in bad["error"]

    # Read-only whitelisted call reads fresh disk state
    live = ops_tools.execute_tool_call("get_live_status")
    assert live["ok"] is True and live["data"]["equity"] == 77.5 and live["data"]["daily_pnl"] == 7.5

    # Successful tool-calling loop citing exact tool output
    cfg = _example_cfg()
    cfg["ai_meta_layer"]["ask_max_tool_rounds"] = 3
    calls_seen: list[int] = []

    def fake_agent(messages):
        calls_seen.append(len(messages))
        if len(calls_seen) == 1:
            return {"tool_call": {"name": "get_live_status", "args": {}}}
        return {"answer": "Equity is $77.50 (+$7.50 today)."}

    res = ops_tools.run_tool_calling_ask("What is equity?", cfg, {}, llm_client=fake_agent)
    assert res["ai_status"] == "ok" and res["tools_used"] == ["get_live_status"]
    assert "$77.50" in res["answer"]

    # Exceeding max 3 rounds falls back cleanly without infinite looping
    round_counter = [0]

    def endless_tool(messages):
        round_counter[0] += 1
        return {"tool_call": {"name": "get_active_shields", "args": {}}}

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fb_res = ops_tools.run_tool_calling_ask("Loop?", cfg, {"equity": 77.5, "pair_states": {}}, llm_client=endless_tool)
    assert round_counter[0] == 3
    assert fb_res["ai_status"] == "fallback"
    assert len(fb_res["tools_used"]) == 3

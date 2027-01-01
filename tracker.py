import copy
import csv
import html
import os
import time
from datetime import datetime, timezone
import pandas as pd

import bingx_api
import execution
import indicators
import market_specs
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE = os.path.join(BASE_DIR, "trades.csv")
SHADOW_FILE = os.path.join(BASE_DIR, "shadow_signals.csv")

_MISSING_POS_CONFIRM: dict[str, int] = {}

COLUMNS = [
    "signal_id", "timestamp_utc", "symbol", "side", "trigger", "score",
    "entry", "init_sl", "sl", "tp1", "tp2", "sl_pct", "tp_pct", "qty", "risk_usd",
    "exit_mode", "tp1_hit", "be_done", "last_graded_ts", "status",
    "exit_price", "exit_time_utc", "pnl_usd", "r_multiple",
    "bars_held", "mfe_r", "mae_r", "post_bars_tracked", "post_tp_max_r",
    "wick_out_to_tp", "sl_overshoot_atr", "autopsy_tag", "atr_at_entry",
    "exec_mode", "order_id",
    # Exchange bracket tracking & exact wall-clock entry timestamp
    "sl_order_id", "tp_order_id", "entry_wall_ts_ms",
    # Entry market context snapshot
    "entry_adx15", "entry_rsi15", "entry_chop15", "entry_atr_rank", "entry_htf",
    # Post-exit & efficiency telemetry
    "exit_eff_pct", "giveback_r", "post_mfe_r", "post_mae_r",
    "post_first_hit", "hold_delta_r",
    # Mutually exclusive 2-axis verdicts
    "setup_verdict", "exit_verdict",
    # 4h regime entry context, post-fill adverse selection, and exit slippage audit
    "regime_4h", "adx_4h", "er_4h",
    "adv_sel_1b_r", "adv_sel_3b_r",
    "planned_exit", "slip_r",
    # Shadow AI Risk Governor & BingX microstructure telemetry
    "ai_mult", "ai_reason", "spread_bps", "funding_rate", "mins_to_funding",
    # Early Catcher runtime order & time-stop metadata
    "entry_mode", "retest_ttl_bars", "time_stop_bars",
    # Per-pair execution timeframe ("15m" | "1h")
    "exec_tf",
]


def _bar_ms_for_tf(exec_tf: str | None) -> int:
    return 3_600_000 if str(exec_tf or "15m").lower().strip() == "1h" else 900_000


def _ensure_file(path: str = TRADES_FILE) -> None:
    if not os.path.exists(path):
        state_io.atomic_write_csv(path, COLUMNS, [])


def _read_rows(path: str = TRADES_FILE) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in COLUMNS:
            if r.get(k) is None:
                r[k] = ""
        if not r.get("init_sl") and r.get("sl"):
            r["init_sl"] = r["sl"]
    return rows


def _write_rows(rows: list[dict], path: str = TRADES_FILE) -> None:
    state_io.atomic_write_csv(path, COLUMNS, [{k: r.get(k, "") for k in COLUMNS} for r in rows])


def _parse_ts_ms(ts_str: str) -> int:
    if not ts_str:
        return 0
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return int(datetime.strptime(ts_str, fmt).replace(tzinfo=timezone.utc).timestamp() * 1000)
        except Exception:
            continue
    return 0


def _f(val, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except Exception:
        return default


def get_open_trades(symbol: str | None = None, include_pending: bool = False) -> list[dict]:
    statuses = ("OPEN", "PENDING_LIMIT") if include_pending else ("OPEN",)
    return [
        r for r in _read_rows(TRADES_FILE)
        if r.get("status") in statuses and (symbol is None or r.get("symbol") == symbol)
    ]


def get_open_shadow_trades(symbol: str, include_pending: bool = True) -> list[dict]:
    statuses = ("OPEN", "PENDING_LIMIT") if include_pending else ("OPEN",)
    return [
        r for r in _read_rows(SHADOW_FILE)
        if r.get("status") in statuses and r.get("symbol") == symbol
    ]


def get_open_trade(symbol: str) -> dict | None:
    opens = get_open_trades(symbol)
    return opens[-1] if opens else None


def can_stack_trade(
    sig: dict,
    open_trades: list[dict],
    live_px: float,
    risk_cfg: dict,
    exec_enabled: bool = False,
    live_positions: list[dict] | None = None,
) -> tuple[bool, str]:
    """Shared stacking/Hedge-Mode guard used by main.py (regular + AI auto) and telegram_bot.py (ai_take)."""
    side_u = str(sig["side"]).upper()
    max_open = int(risk_cfg.get("max_open_trades", 2))

    # Live exchange position guard blocks duplicate entries even if trades.csv is out of sync
    if exec_enabled and live_positions:
        active_ex_sides = {
            str(p.get("positionSide", "")).upper()
            for p in live_positions
            if isinstance(p, dict) and abs(float(p.get("positionAmt") or 0)) > 0
        }
        if side_u in active_ex_sides:
            return False, f"Hedge Mode: {side_u} already open on BingX"
        if len(active_ex_sides) >= max_open:
            return False, f"Max open BingX positions ({max_open}) reached"
        opp_ex = [s for s in active_ex_sides if s != side_u]
        first_trig_raw = str(sig.get("triggers", "")).split()[0] if sig.get("triggers") else ""
        first_trig_norm = "SW" if first_trig_raw.startswith("SW_") else first_trig_raw
        if opp_ex and not (risk_cfg.get("allow_opp_rb", True) and first_trig_norm in ("RB", "SW")):
            return False, "Opposite trend trade blocked while BingX position open"

    if not open_trades:
        return True, "OK"
    if len(open_trades) >= max_open:
        return False, f"Max open trades ({max_open}) reached"

    first_trig = str(sig.get("triggers", "")).split()[0] if sig.get("triggers") else ""
    first_trig_norm = "SW" if first_trig.startswith("SW_") else first_trig
    same_side = [t for t in open_trades if str(t.get("side", "")).upper() == side_u]
    opp_side = [t for t in open_trades if str(t.get("side", "")).upper() != side_u]

    if same_side:
        if exec_enabled:
            return False, f"Hedge Mode: {side_u} already open on BingX"
        if not risk_cfg.get("allow_pyramid", True):
            return False, "Same-side pyramiding disabled"
        t0 = same_side[0]
        entry0, qty0 = float(t0["entry"]), float(t0["qty"])
        risk0 = max(float(t0.get("risk_usd") or 1.0), 0.01)
        sgn = 1 if str(t0["side"]).upper() == "LONG" else -1
        cur_r = sgn * (live_px - entry0) * qty0 / risk0
        diff_family = first_trig_norm != (t0.get("trigger") or "").split()[0]
        if cur_r >= float(risk_cfg.get("pyramid_min_r", 0.8)) or diff_family:
            return True, "PYRAMID_OK"
        return False, f"Pyramid blocked (Trade #1 at {cur_r:+.2f}R, same family)"

    if opp_side:
        if risk_cfg.get("allow_opp_rb", True) and first_trig_norm in ("RB", "SW"):
            return True, "OPP_REV_OK"
        return False, "Opposite trend trade blocked while open"

    return True, "OK"


VALID_PAIR_MODES = ("off", "shadow", "vst", "live")

_PAIR_KEY_SECTION = {
    "risk_pct": "risk", "margin_pct": "risk", "margin_usd": "risk", "risk_usd": "risk",
    "leverage": "risk", "rr_fixed": "risk", "be_at_r": "risk", "exit_mode": "risk",
    "rev_size_mult": "risk", "max_stop_pct": "risk", "max_open_trades": "risk",
    "allow_pyramid": "risk", "allow_opp_rb": "risk", "maker_tp": "risk",
    "min_score": "strategy", "mtf_mode": "strategy", "btc_mode": "strategy",
    "mem_bars": "strategy", "max_chase_atr": "strategy", "enabled_triggers": "strategy",
    "atr_rank_lo": "strategy", "atr_rank_hi": "strategy", "chop_max": "strategy",
    "adx_min": "strategy", "sl_mult": "strategy", "stop_mode": "strategy",
    "chop_mode": "regime", "chop_risk_mult": "regime",
}

_EARLY_CATCHER_KEYS = {
    "entry_mode", "retest_ttl_bars", "maker_fill_penetration_pct", "max_fee_to_r_pct",
    "time_stop_bars", "sweep_lookback", "min_fvg_atr", "invert_window", "min_body_ratio",
    "sl_buffer_atr", "squeeze_min_bars", "squeeze_atr_hi", "vol_mult", "sqz_min_body_ratio",
    "sl_mode", "sqz_sl_buffer_atr", "speed_filter_on", "speed_atr_mult", "rs_btc_mode",
    "rs_lookback", "regime_filter", "early_brain",
}


def get_configured_pairs(config: dict) -> dict[str, dict]:
    """
    Returns normalized {SYMBOL: pair_cfg} registry.
    Backward-compatible with single-symbol configs lacking a 'pairs' section.
    """
    pairs = config.get("pairs")
    if isinstance(pairs, dict) and pairs:
        out: dict[str, dict] = {}
        for sym, raw in pairs.items():
            sym_u = str(sym).upper().strip()
            if not sym_u:
                continue
            entry = copy.deepcopy(raw) if isinstance(raw, dict) else {}
            mode = str(entry.get("mode", "shadow")).lower().strip()
            if mode not in VALID_PAIR_MODES:
                mode = "shadow"
            entry["mode"] = mode
            entry.setdefault("strategy", "v6.1")
            out[sym_u] = entry
        if out:
            return out

    exec_cfg = config.get("execution", {})
    default_mode = (
        str(exec_cfg.get("mode", "vst")).lower()
        if exec_cfg.get("enabled", False)
        else "shadow"
    )
    if default_mode not in VALID_PAIR_MODES:
        default_mode = "shadow"
    syms = config.get("symbols") or ["SOL-USDT"]
    return {str(s).upper().strip(): {"mode": default_mode, "strategy": "v6.1"} for s in syms if str(s).strip()}


def get_pair_config(config: dict, symbol: str) -> dict:
    """Builds a per-symbol config with pair execution mode and optional parameter overrides applied."""
    sym_u = str(symbol).upper().strip()
    cfg = copy.deepcopy(config)
    cfg["symbols"] = [sym_u]

    pairs = get_configured_pairs(config)
    p_cfg = pairs.get(sym_u, {})
    pair_mode = str(p_cfg.get("mode", "shadow")).lower()
    global_exec = bool(config.get("execution", {}).get("enabled", False))

    ex = cfg.setdefault("execution", {})
    if pair_mode in ("vst", "live") and global_exec:
        ex["enabled"] = True
        ex["mode"] = pair_mode
    else:
        ex["enabled"] = False

    # Forward configured strategy & exec_tf ("15m" | "1h") with zero-lookahead HTF pairing
    strat_name = str(p_cfg.get("strategy") or cfg.get("strategy", {}).get("name") or "v6.1").strip().lower()
    cfg.setdefault("strategy", {})["name"] = strat_name
    cfg.setdefault("early_catcher", {})["strategy"] = strat_name

    exec_tf = str(p_cfg.get("exec_tf") or cfg.get("exec_tf") or "15m").strip().lower()
    if exec_tf not in ("15m", "1h"):
        exec_tf = "15m"
    cfg["exec_tf"] = exec_tf
    cfg["strategy"]["exec_tf"] = exec_tf
    cfg.setdefault("risk", {})["exec_tf"] = exec_tf
    if exec_tf == "1h":
        cfg["timeframes"] = {"entry": "1h", "htf_1": "4h", "htf_2": "1d"}
    else:
        cfg["timeframes"] = {"entry": "15m", "htf_1": "1h", "htf_2": "4h"}

    # Apply nested params/overrides and flat per-pair overrides (e.g., risk_pct, rr_fixed, time_stop_bars)
    ov_items: dict = {}
    if isinstance(p_cfg.get("overrides"), dict):
        ov_items.update(p_cfg["overrides"])
    if isinstance(p_cfg.get("params"), dict):
        ov_items.update(p_cfg["params"])
    for k, v in p_cfg.items():
        if k not in ("mode", "strategy", "overrides", "params", "confirmed_exec", "added_ts"):
            ov_items[k] = v

    for k, v in ov_items.items():
        if k in ("risk", "strategy", "regime", "shock_and_ai", "early_catcher") and isinstance(v, dict):
            cfg.setdefault(k, {}).update(v)
        elif "." in k:
            sec, sub = k.split(".", 1)
            cfg.setdefault(sec, {})[sub] = v
        elif k in _EARLY_CATCHER_KEYS:
            cfg.setdefault("early_catcher", {})[k] = v
            if k == "time_stop_bars":
                cfg.setdefault("risk", {})["max_bars"] = int(v)
            elif k == "maker_fill_penetration_pct":
                cfg.setdefault("risk", {})["maker_fill_penetration_pct"] = float(v)
        elif k in _PAIR_KEY_SECTION:
            cfg.setdefault(_PAIR_KEY_SECTION[k], {})[k] = v
            if k == "rr_fixed":
                cfg.setdefault("early_catcher", {})["rr_fixed"] = v

    return cfg


def check_portfolio_risk_caps(
    sig: dict,
    symbol: str,
    config: dict,
    equity: float,
    live_positions_all: list[dict] | None = None,
) -> tuple[bool, str]:
    """
    Enforces global portfolio caps across ALL active symbols before opening any new exchange trade:
      - risk.max_total_open_positions (default 2)
      - risk.max_portfolio_risk_pct (default 6.0%)
    """
    risk_cfg = config.get("risk", {})
    max_total_pos = int(risk_cfg.get("max_total_open_positions", 2))
    max_port_risk_pct = float(risk_cfg.get("max_portfolio_risk_pct", 6.0))
    exec_enabled = bool(config.get("execution", {}).get("enabled", False))

    all_open = get_open_trades()
    if exec_enabled:
        active_rows = [r for r in all_open if r.get("exec_mode") in ("vst", "live")]
    else:
        active_rows = list(all_open)

    active_keys = {(str(r.get("symbol", "")).upper(), str(r.get("side", "")).upper()) for r in active_rows}
    open_risk_usd = sum(max(_f(r.get("risk_usd")), 0.0) for r in active_rows)

    if exec_enabled and live_positions_all:
        leverage = max(float(risk_cfg.get("leverage", 10)), 1.0)
        for p in live_positions_all:
            if not isinstance(p, dict):
                continue
            amt = abs(float(p.get("positionAmt") or 0))
            if amt <= 0:
                continue
            p_sym = str(p.get("symbol", "")).upper()
            p_side = str(p.get("positionSide", "")).upper()
            if (p_sym, p_side) not in active_keys:
                active_keys.add((p_sym, p_side))
                avg_px = float(p.get("avgPrice") or p.get("entryPrice") or 0)
                if avg_px > 0:
                    open_risk_usd += (amt * avg_px) / leverage

    total_open_count = len(active_keys)
    if max_total_pos > 0 and total_open_count >= max_total_pos:
        return False, f"Portfolio max open positions ({total_open_count}/{max_total_pos}) reached"

    new_risk_usd = max(float(sig.get("risk_usd") or 0.0), 0.0)
    eff_eq = max(float(equity), 1.0)
    proj_risk_pct = (open_risk_usd + new_risk_usd) / eff_eq * 100.0
    if max_port_risk_pct > 0 and proj_risk_pct > max_port_risk_pct + 1e-9:
        return False, f"Portfolio risk cap ({proj_risk_pct:.2f}% > {max_port_risk_pct:.2f}%)"

    # Correlation Bucket Cap (prevents double-exposing two correlated alts in the same bucket)
    bucket_cfg = config.get("correlation_buckets") or {}
    max_per_bucket = int(bucket_cfg.get("max_positions_per_bucket", 0) or 0)
    if max_per_bucket > 0:
        pairs_map = get_configured_pairs(config)
        sym_u = str(symbol or "").upper().strip()
        target_bucket = str((pairs_map.get(sym_u) or {}).get("correlation_bucket") or "").strip().lower()
        if target_bucket:
            bucket_open = 0
            for (o_sym, _) in active_keys:
                if o_sym == sym_u:
                    continue
                o_bucket = str((pairs_map.get(o_sym) or {}).get("correlation_bucket") or "").strip().lower()
                if o_bucket == target_bucket:
                    bucket_open += 1
            if bucket_open >= max_per_bucket:
                return False, f"BUCKET_CAP ({target_bucket}: {bucket_open}/{max_per_bucket})"

    return True, "OK"


def _build_signal_id(symbol: str, bar_ts_ms: int, triggers: str) -> str:
    return f"{symbol}_{bar_ts_ms}_{str(triggers or 'SIG').replace(' ', '_')}"


def _build_signal_row(
    sig: dict,
    symbol: str,
    bar_ts_ms: int,
    exec_mode: str = "paper",
    order_id: str = "",
    ctx: dict | None = None,
    sl_order_id: str = "",
    tp_order_id: str = "",
    entry_wall_ts_ms: int = 0,
) -> dict:
    ctx = ctx or {}
    dt = datetime.fromtimestamp(bar_ts_ms / 1000, tz=timezone.utc)
    signal_id = sig.get("signal_id") or _build_signal_id(symbol, bar_ts_ms, sig.get("triggers", "SIG"))
    htf_str = f"{ctx.get('trend15', 0)}/{ctx.get('dir1', 0)}/{ctx.get('dir2', 0)}" if ctx else ""
    return {
        "signal_id": signal_id,
        "timestamp_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": symbol,
        "side": sig["side"],
        "trigger": sig["triggers"],
        "score": int(sig.get("score", 0)),
        "entry": f"{sig['entry']:.4f}",
        "init_sl": f"{sig['sl']:.4f}",
        "sl": f"{sig['sl']:.4f}",
        "tp1": f"{sig.get('tp1', sig['tp2']):.4f}",
        "tp2": f"{sig['tp2']:.4f}",
        "sl_pct": f"{sig.get('sl_pct', 0.0):.2f}",
        "tp_pct": f"{sig.get('tp_pct', 0.0):.2f}",
        "qty": f"{sig['qty']:.4f}",
        "risk_usd": f"{sig['risk_usd']:.2f}",
        "exit_mode": sig.get("exit_mode", "Fixed R:R"),
        "tp1_hit": "0",
        "be_done": "0",
        "last_graded_ts": str(bar_ts_ms),
        "status": "OPEN",
        "exit_price": "", "exit_time_utc": "", "pnl_usd": "", "r_multiple": "",
        "bars_held": "0", "mfe_r": "0.00", "mae_r": "0.00",
        "post_bars_tracked": "0", "post_tp_max_r": "0.00",
        "wick_out_to_tp": "False", "sl_overshoot_atr": "0.00",
        "autopsy_tag": "", "atr_at_entry": f"{sig.get('atr', 0.5):.4f}",
        "exec_mode": exec_mode,
        "order_id": str(order_id or ""),
        "sl_order_id": str(sl_order_id or ""),
        "tp_order_id": str(tp_order_id or ""),
        "entry_wall_ts_ms": str(int(entry_wall_ts_ms or 0)) if entry_wall_ts_ms else "",
        "entry_adx15": f"{ctx['adx15']:.1f}" if "adx15" in ctx else "",
        "entry_rsi15": f"{ctx['rsi15']:.1f}" if "rsi15" in ctx else "",
        "entry_chop15": f"{ctx['chop']:.1f}" if "chop" in ctx else "",
        "entry_atr_rank": f"{ctx['atr_rank']:.1f}" if "atr_rank" in ctx else "",
        "entry_htf": htf_str,
        "exit_eff_pct": "", "giveback_r": "", "post_mfe_r": "0.00", "post_mae_r": "0.00",
        "post_first_hit": "", "hold_delta_r": "",
        "setup_verdict": "", "exit_verdict": "",
        "regime_4h": str(ctx.get("regime_state") or ""),
        "adx_4h": f"{float(ctx['adx4']):.1f}" if (ctx.get("adx4") is not None and not pd.isna(ctx.get("adx4"))) else "",
        "er_4h": f"{float(ctx['er4']):.2f}" if (ctx.get("er4") is not None and not pd.isna(ctx.get("er4"))) else "",
        "adv_sel_1b_r": "",
        "adv_sel_3b_r": "",
        "planned_exit": "",
        "slip_r": "",
        "ai_mult": f"{float(ctx['ai_mult']):.2f}" if (ctx.get("ai_mult") is not None and ctx.get("ai_mult") != "") else "",
        "ai_reason": str(ctx.get("ai_reason") or "")[:120],
        "spread_bps": f"{float(ctx['spread_bps']):.2f}" if (ctx.get("spread_bps") is not None and ctx.get("spread_bps") != "") else "",
        "funding_rate": f"{float(ctx['funding_rate']):.5f}" if (ctx.get("funding_rate") is not None and ctx.get("funding_rate") != "") else "",
        "mins_to_funding": f"{float(ctx['mins_to_funding']):.1f}" if (ctx.get("mins_to_funding") is not None and ctx.get("mins_to_funding") != "") else "",
        "entry_mode": str(sig.get("entry_mode") or ""),
        "retest_ttl_bars": str(int(sig["retest_ttl_bars"])) if sig.get("retest_ttl_bars") else "",
        "time_stop_bars": str(int(sig["time_stop_bars"])) if sig.get("time_stop_bars") else "",
        "exec_tf": str(sig.get("exec_tf") or ctx.get("exec_tf") or "15m"),
    }


def log_signal(
    sig: dict,
    symbol: str,
    bar_ts_ms: int,
    exec_mode: str = "paper",
    order_id: str = "",
    ctx: dict | None = None,
    sl_order_id: str = "",
    tp_order_id: str = "",
    entry_wall_ts_ms: int = 0,
    status_override: str = "",
) -> str:
    _ensure_file(TRADES_FILE)
    row = _build_signal_row(
        sig, symbol, bar_ts_ms,
        exec_mode=exec_mode, order_id=order_id, ctx=ctx,
        sl_order_id=sl_order_id, tp_order_id=tp_order_id, entry_wall_ts_ms=entry_wall_ts_ms,
    )
    if status_override:
        row["status"] = status_override
    rows = _read_rows(TRADES_FILE)
    if any(r.get("signal_id") == row["signal_id"] for r in rows):
        return row["signal_id"]
    rows.append(row)
    _write_rows(rows, TRADES_FILE)
    return row["signal_id"]


def log_shadow_signal(
    sig: dict,
    symbol: str,
    bar_ts_ms: int,
    ctx: dict | None = None,
    status_override: str = "",
) -> str:
    _ensure_file(SHADOW_FILE)
    row = _build_signal_row(sig, symbol, bar_ts_ms, exec_mode="shadow", order_id="", ctx=ctx)
    if status_override:
        row["status"] = status_override
    elif str(sig.get("entry_mode", "")).lower() == "maker_retest":
        row["status"] = "PENDING_LIMIT"
    rows = _read_rows(SHADOW_FILE)
    if any(r.get("signal_id") == row["signal_id"] for r in rows):
        return row["signal_id"]
    rows.append(row)
    _write_rows(rows, SHADOW_FILE)
    return row["signal_id"]


def _compute_exit_efficiency(row: dict) -> None:
    """Computes exit efficiency % and giveback R, keeping MFE/MAE consistent with mid-bar fills."""
    actual_r = _f(row.get("r_multiple"))
    mfe_r = _f(row.get("mfe_r"))
    mae_r = _f(row.get("mae_r"))

    if actual_r > mfe_r:
        mfe_r = actual_r
        row["mfe_r"] = f"{mfe_r:.2f}"
    if actual_r < 0 and abs(actual_r) > mae_r:
        mae_r = abs(actual_r)
        row["mae_r"] = f"{mae_r:.2f}"

    giveback = max(0.0, mfe_r - actual_r) if mfe_r > 0 else 0.0
    eff_pct = (actual_r / mfe_r * 100.0) if mfe_r > 0.05 else 0.0
    row["giveback_r"] = f"{giveback:.2f}"
    row["exit_eff_pct"] = f"{eff_pct:.0f}"


def _classify_setup_verdict(row: dict, orig_first_hit: str | None = None) -> str:
    """
    Mutually exclusive judgment of the STRATEGY SETUP ONLY (entry, init_sl, tp2),
    strictly independent of manual or breakeven exit intervention.
    """
    st = row.get("status", "")
    mfe = _f(row.get("mfe_r"))
    mae = _f(row.get("mae_r"))
    wick_tp = row.get("wick_out_to_tp") == "True"
    post_bars = int(row.get("post_bars_tracked") or 0)
    first_hit = orig_first_hit if orig_first_hit is not None else row.get("post_first_hit", "")

    if "TP" in st:
        return "SETUP_CLEAN_WIN" if mae < 0.5 else "SETUP_SWEATY_WIN"

    if "SL" in st:
        if wick_tp or first_hit == "HIT_TP":
            return "SETUP_EARLY_ENTRY"
        if mfe >= 1.0:
            return "SETUP_LATE_ENTRY"
        return "SETUP_WRONG_CALL"

    if first_hit == "HIT_TP":
        return "SETUP_CLEAN_WIN" if mae < 0.5 else "SETUP_SWEATY_WIN"
    if first_hit == "HIT_SL":
        if wick_tp:
            return "SETUP_EARLY_ENTRY"
        if mfe >= 1.0:
            return "SETUP_LATE_ENTRY"
        return "SETUP_WRONG_CALL"
    if first_hit in ("NEITHER", "EXPIRED") or post_bars >= 16:
        return "SETUP_STALLED"
    return "PENDING_4H"


def _classify_exit_verdict(row: dict) -> str:
    """
    Mutually exclusive judgment of HOW THE TRADE WAS CLOSED (Bot vs. Manual),
    using 4h post-exit counterfactuals, exit efficiency, and giveback.
    """
    st = row.get("status", "")
    actual_r = _f(row.get("r_multiple"))
    mfe = _f(row.get("mfe_r"))
    giveback = _f(row.get("giveback_r"))
    eff = _f(row.get("exit_eff_pct"))
    post_tp_max = _f(row.get("post_tp_max_r"))
    wick_tp = row.get("wick_out_to_tp") == "True"
    first_hit = row.get("post_first_hit", "")
    delta_r = _f(row.get("hold_delta_r"))
    post_bars = int(row.get("post_bars_tracked") or 0)
    resolved = first_hit in ("HIT_SL", "HIT_TP", "NEITHER", "EXPIRED") or post_bars >= 16

    if "MANUAL" in st or "PANIC" in st:
        if not resolved:
            return "PENDING_4H"
        if first_hit == "EXPIRED":
            return "MANUAL_NEUTRAL"
        if actual_r < 0 and (first_hit == "HIT_TP" or delta_r <= -0.35):
            return "MANUAL_WRONG"
        if delta_r <= -0.35:
            return "MANUAL_EARLY"
        if mfe >= 1.0 and (giveback >= 0.70 or eff < 40.0) and first_hit != "HIT_TP":
            return "MANUAL_LATE"
        if delta_r >= 0.25:
            return "MANUAL_RIGHT"
        return "MANUAL_NEUTRAL"

    if "TP" in st:
        return "BOT_TP_EARLY" if post_tp_max >= 1.0 else "BOT_TP_CLEAN"

    if "EMERGENCY" in st:
        return "BOT_EMERGENCY_UNPROTECTED"

    if "SL" in st:
        ov_atr = _f(row.get("sl_overshoot_atr"))
        if wick_tp:
            return "BOT_SL_TIGHT"
        if actual_r < -1.25 or ov_atr > 0.5:
            return "BOT_SL_SLIPPAGE"
        if mfe >= 1.2:
            return "BOT_SL_NO_TRAIL"
        return "BOT_SL_GOOD"

    if "BE" in st:
        if not resolved:
            return "PENDING_4H"
        if first_hit == "HIT_SL":
            return "BOT_BE_GOOD"
        if first_hit == "HIT_TP":
            return "BOT_BE_EARLY"
        return "BOT_BE_NEUTRAL"

    if "TIME" in st:
        if not resolved:
            return "PENDING_4H"
        if first_hit == "HIT_TP" or delta_r <= -0.35:
            return "BOT_TIME_EARLY"
        if first_hit == "HIT_SL" or delta_r >= 0.25:
            return "BOT_TIME_GOOD"
        return "BOT_TIME_NEUTRAL"

    return "BOT_OTHER"


def _populate_exit_slippage(row: dict) -> None:
    """Computes planned_exit (sl or tp2) and signed slip_r for SL/BE/TP exits."""
    st = str(row.get("status") or "")
    exit_px = _f(row.get("exit_price"))
    entry = _f(row.get("entry"))
    init_sl = _f(row.get("init_sl") or row.get("sl"))
    risk_dist = abs(entry - init_sl)
    if exit_px <= 0 or risk_dist <= 0:
        return
    if "TP" in st:
        planned = _f(row.get("tp2"))
    elif "SL" in st or "BE" in st:
        planned = _f(row.get("sl"), init_sl)
    else:
        return
    if planned <= 0:
        return
    sgn = 1 if str(row.get("side", "")).upper() == "LONG" else -1
    slip_r = sgn * (exit_px - planned) / risk_dist
    row["planned_exit"] = f"{planned:.4f}"
    row["slip_r"] = f"{slip_r:+.4f}"


def _apply_verdicts(row: dict, orig_first_hit: str | None = None) -> None:
    _compute_exit_efficiency(row)
    sv = _classify_setup_verdict(row, orig_first_hit=orig_first_hit)
    ev = _classify_exit_verdict(row)
    row["setup_verdict"] = sv
    row["exit_verdict"] = ev
    row["autopsy_tag"] = sv


def _extract_order_id(res: dict | None) -> str:
    if not isinstance(res, dict):
        return ""
    raw = res.get("data") or {}
    if isinstance(raw, dict):
        od = raw.get("order", raw)
        if isinstance(od, dict):
            return str(od.get("orderId") or od.get("orderID") or "")
    return ""


def _order_covers_qty(order: dict, target_qty: float, min_qty: float) -> bool:
    if str(order.get("closePosition", "")).lower() == "true":
        return True
    orig_q = _f(order.get("origQty") or order.get("quantity"))
    exec_q = _f(order.get("executedQty"))
    rem_q = max(0.0, orig_q - exec_q)
    return rem_q >= max(0.0, target_qty - max(min_qty * 0.5, 1e-6))


def _verify_or_repair_bracket(
    symbol: str,
    pos_side: str,
    filled_qty: float,
    sl_px: float,
    tp_px: float,
    signal_id: str,
    config: dict,
) -> dict:
    """
    Mandatory post-entry openOrders verification.
    - Never declares SL missing on ok=False openOrders responses.
    - If ok=True and SL is missing: places standalone Hedge Mode STOP_MARKET fallback,
      re-verifies via openOrders, and emergency-closes ONLY if both inline SL and fallback fail.
    """
    exec_cfg = config.get("execution", {})
    risk_cfg = config.get("risk", {})
    retries = max(1, int(exec_cfg.get("verify_bracket_retries", 3)))
    sl_wt = str(exec_cfg.get("sl_working_type", "CONTRACT_PRICE") or "CONTRACT_PRICE")
    tp_wt = str(exec_cfg.get("tp_working_type", "CONTRACT_PRICE") or "CONTRACT_PRICE")
    maker_tp = bool(risk_cfg.get("maker_tp", False))
    prec = execution.get_contract_precision(symbol, exec_cfg)
    min_qty = float(prec.get("min_qty", 0.04))

    sl_order_id = ""
    tp_order_id = ""
    ever_ok = False
    for attempt in range(retries):
        if attempt > 0:
            time.sleep(0.4 * attempt)
        open_res = execution.get_open_orders(symbol, exec_cfg)
        if not open_res.get("ok"):
            continue
        ever_ok = True
        found = execution.find_bracket_orders(execution.extract_orders_list(open_res), pos_side)
        cov_sl = [o for o in found["sl_orders"] if _order_covers_qty(o, filled_qty, min_qty)]
        if cov_sl:
            sl_order_id = str(cov_sl[0].get("orderId") or "")
        if found["tp_orders"]:
            tp_order_id = str(found["tp_orders"][0].get("orderId") or "")
        if sl_order_id and tp_order_id:
            break
        if sl_order_id and attempt >= 1:
            break

    if not ever_ok:
        return {
            "sl_verified": False,
            "sl_order_id": "",
            "tp_order_id": "",
            "fallback_used": False,
            "emergency_needed": False,
            "warning": "openOrders unreachable after entry; watchdog will re-verify",
        }

    fallback_used = False
    warning = ""
    # Standalone TP fallback (best-effort; never triggers emergency close on its own)
    if not tp_order_id and tp_px > 0:
        tp_res = execution.place_standalone_tp(
            symbol, pos_side, filled_qty, tp_px,
            maker_tp=maker_tp, exec_cfg=exec_cfg, working_type=tp_wt,
            client_order_id=execution.make_client_order_id(signal_id, "TP"),
        )
        if tp_res.get("ok"):
            tp_order_id = _extract_order_id(tp_res)
        else:
            warning = f"TP missing & fallback failed: {tp_res.get('msg')}"

    if sl_order_id:
        return {
            "sl_verified": True,
            "sl_order_id": sl_order_id,
            "tp_order_id": tp_order_id,
            "fallback_used": False,
            "emergency_needed": False,
            "warning": warning,
        }

    # SL confirmed missing (openOrders ok=True) -> standalone SL fallback
    fallback_used = True
    sl_res = execution.place_standalone_sl(
        symbol, pos_side, filled_qty, sl_px,
        exec_cfg=exec_cfg, working_type=sl_wt,
        client_order_id=execution.make_client_order_id(signal_id, "SL"),
    )
    if sl_res.get("ok"):
        fb_oid = _extract_order_id(sl_res)
        # Re-verify via openOrders
        verify_ok = False
        for v_att in range(2):
            if v_att > 0:
                time.sleep(0.4)
            v_res = execution.get_open_orders(symbol, exec_cfg)
            if v_res.get("ok"):
                found_v = execution.find_bracket_orders(execution.extract_orders_list(v_res), pos_side)
                cov_v = [o for o in found_v["sl_orders"] if _order_covers_qty(o, filled_qty, min_qty)]
                if cov_v:
                    sl_order_id = str(cov_v[0].get("orderId") or fb_oid)
                    verify_ok = True
                    break
            elif fb_oid:
                sl_order_id = fb_oid
                verify_ok = True
                break
        if verify_ok:
            return {
                "sl_verified": True,
                "sl_order_id": sl_order_id,
                "tp_order_id": tp_order_id,
                "fallback_used": True,
                "emergency_needed": False,
                "warning": "Inline SL missing; standalone SL fallback succeeded",
            }

    return {
        "sl_verified": False,
        "sl_order_id": "",
        "tp_order_id": tp_order_id,
        "fallback_used": fallback_used,
        "emergency_needed": True,
        "warning": f"Inline SL missing & standalone SL fallback failed: {sl_res.get('msg')}",
    }


def open_trade_with_execution(
    sig: dict,
    symbol: str,
    bar_ts_ms: int,
    config: dict,
    ctx: dict | None = None,
) -> dict:
    """
    Executes on BingX (VST or Live) when execution.enabled is True, fetches the actual fill,
    verifies SL/TP orders via openOrders (with standalone SL fallback or emergency close),
    and logs to trades.csv with exec_mode + order_id + sl_order_id + tp_order_id + entry context.
    """
    exec_cfg = config.get("execution", {})
    risk_cfg = config.get("risk", {})
    signal_id = sig.get("signal_id") or _build_signal_id(symbol, bar_ts_ms, sig.get("triggers", "SIG"))

    if not exec_cfg.get("enabled", False):
        sig_id = log_signal(sig, symbol, bar_ts_ms, exec_mode="paper", order_id="", ctx=ctx)
        return {"ok": True, "mode": "paper", "order_id": "", "signal_id": sig_id, "sig": sig, "msg": "Paper logged"}

    mode = exec_cfg.get("mode", "vst").lower()
    test_only = bool(exec_cfg.get("test_only", False))
    pos_side = sig["side"].upper()

    open_ex = [
        t for t in get_open_trades(symbol, include_pending=True)
        if t.get("exec_mode") in ("vst", "live") and t.get("side", "").upper() == pos_side
    ]
    if open_ex:
        return {
            "ok": False,
            "mode": mode,
            "code": -10,
            "msg": f"Same-side {sig['side']} already open/pending on BingX ({open_ex[0]['signal_id']})",
        }

    req_sig = dict(sig)
    req_sig["signal_id"] = signal_id
    cid = execution.make_client_order_id(signal_id)
    res = execution.place_bracket_order(symbol, req_sig, config, test_only=test_only, client_order_id=cid)
    if not res.get("ok"):
        if res.get("postonly_rejected"):
            log_shadow_signal(req_sig, symbol, bar_ts_ms, ctx=ctx, status_override="POSTONLY_REJECTED")
            return {
                "ok": False,
                "postonly_rejected": True,
                "mode": mode,
                "code": res.get("code"),
                "msg": res.get("msg", "PostOnly rejected (price crossed limit)"),
            }
        return {
            "ok": False,
            "mode": mode,
            "code": res.get("code"),
            "msg": res.get("msg", "BingX order rejected"),
        }

    raw_data = res.get("data") or {}
    order_data = raw_data.get("order", raw_data) if isinstance(raw_data, dict) else {}
    order_id = str(order_data.get("orderId") or order_data.get("orderID") or "")
    sub = res.get("submitted", {})
    entry_wall_ts_ms = int(time.time() * 1000)

    is_maker_retest = str(sig.get("entry_mode", "taker")).lower() == "maker_retest"
    filled_qty = float(sub.get("qty") or sig["qty"])
    fill_px = float(order_data.get("avgPrice") or 0)
    ord_status_u = str(order_data.get("status") or "").upper()
    ord_exec_qty = float(order_data.get("executedQty") or 0)

    if not test_only and order_id and fill_px <= 0 and not is_maker_retest:
        for att in range(3):
            time.sleep(0.4 * (att + 1))
            q_res = execution.get_order(symbol, order_id, exec_cfg)
            if q_res.get("ok"):
                q_raw = q_res.get("data") or {}
                od = q_raw.get("order", q_raw) if isinstance(q_raw, dict) else {}
                if float(od.get("avgPrice") or 0) > 0:
                    fill_px = float(od["avgPrice"])
                if float(od.get("executedQty") or 0) > 0:
                    filled_qty = float(od["executedQty"])
                if fill_px > 0 and filled_qty > 0:
                    break

    actual_sig = dict(sig)
    actual_sig["signal_id"] = signal_id
    actual_sig["qty"] = filled_qty
    if fill_px > 0:
        actual_sig["entry"] = fill_px
    elif is_maker_retest and sub.get("limit_px"):
        actual_sig["entry"] = float(sub["limit_px"])
    if sub.get("sl"):
        actual_sig["sl"] = float(sub["sl"])
    if sub.get("tp"):
        actual_sig["tp2"] = float(sub["tp"])
        if actual_sig.get("exit_mode") == "Fixed R:R":
            actual_sig["tp1"] = float(sub["tp"])
    actual_sig["risk_usd"] = round(filled_qty * abs(actual_sig["entry"] - actual_sig["sl"]), 2)

    # Resting maker_retest LIMIT order (not yet filled on BingX): track as PENDING_LIMIT until filled or TTL expires
    if is_maker_retest and not test_only and order_id and ord_status_u != "FILLED" and ord_exec_qty <= 0 and fill_px <= 0:
        sig_id = log_signal(
            actual_sig, symbol, bar_ts_ms,
            exec_mode=mode, order_id=order_id, ctx=ctx,
            entry_wall_ts_ms=entry_wall_ts_ms, status_override="PENDING_LIMIT",
        )
        return {
            "ok": True,
            "pending_limit": True,
            "mode": mode,
            "order_id": order_id,
            "sl_order_id": "",
            "tp_order_id": "",
            "sl_verified": False,
            "fallback_used": False,
            "warning": "LIMIT order resting; SL/TP verification deferred until fill",
            "signal_id": sig_id,
            "sig": actual_sig,
            "msg": "Pending LIMIT placed",
        }

    sl_order_id = ""
    tp_order_id = ""
    sl_verified = True
    warning = ""
    fallback_used = False

    if not test_only:
        ver = _verify_or_repair_bracket(
            symbol=symbol,
            pos_side=pos_side,
            filled_qty=filled_qty,
            sl_px=float(actual_sig["sl"]),
            tp_px=float(actual_sig["tp2"] if actual_sig.get("exit_mode") == "Fixed R:R" else actual_sig["tp1"]),
            signal_id=signal_id,
            config=config,
        )
        sl_order_id = ver["sl_order_id"]
        tp_order_id = ver["tp_order_id"]
        sl_verified = ver["sl_verified"]
        warning = ver["warning"]
        fallback_used = ver["fallback_used"]

        if ver["emergency_needed"] and bool(exec_cfg.get("emergency_close_on_unprotected", True)):
            em_res = execution.close_position_side(
                symbol, pos_side, filled_qty, exec_cfg,
                tracked_order_ids=[tp_order_id] if tp_order_id else None,
                client_order_id=execution.make_client_order_id(signal_id, "EM"),
            )
            em_px = 0.0
            if em_res.get("ok"):
                em_raw = em_res.get("data") or {}
                em_od = em_raw.get("order", em_raw) if isinstance(em_raw, dict) else {}
                em_px = float(em_od.get("avgPrice") or 0.0)
            if em_px <= 0:
                em_px = float(bingx_api.fetch_live_ticker(symbol, exec_cfg=exec_cfg).get("price") or actual_sig["entry"])
            sgn = 1 if pos_side == "LONG" else -1
            fee_pct = risk_cfg.get("fee_pct_side", 0.05) / 100.0
            fee_usd = risk_cfg.get("fee_usd_side", 0.0)
            gross = sgn * (em_px - actual_sig["entry"]) * filled_qty
            fees = (filled_qty * actual_sig["entry"] + filled_qty * em_px) * fee_pct + 2 * fee_usd
            net_pnl = gross - fees
            risk_u = max(float(actual_sig["risk_usd"]), 0.01)

            _ensure_file(TRADES_FILE)
            row = _build_signal_row(
                actual_sig, symbol, bar_ts_ms,
                exec_mode=mode, order_id=order_id, ctx=ctx,
                sl_order_id="", tp_order_id=tp_order_id, entry_wall_ts_ms=entry_wall_ts_ms,
            )
            row["status"] = "EMERGENCY_UNPROTECTED_CLOSE"
            row["exit_price"] = f"{em_px:.4f}"
            row["exit_time_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            row["pnl_usd"] = f"{net_pnl:.2f}"
            row["r_multiple"] = f"{net_pnl / risk_u:.2f}"
            _apply_verdicts(row)
            rows = _read_rows(TRADES_FILE)
            if not any(r.get("signal_id") == row["signal_id"] for r in rows):
                rows.append(row)
                _write_rows(rows, TRADES_FILE)

            return {
                "ok": False,
                "emergency_closed": True,
                "close_ok": bool(em_res.get("ok")),
                "mode": mode,
                "order_id": order_id,
                "signal_id": signal_id,
                "sig": actual_sig,
                "closed_row": row,
                "msg": f"EMERGENCY_UNPROTECTED_CLOSE: {warning} (close_ok={em_res.get('ok')})",
            }

    logged_mode = "paper" if test_only else mode
    sig_id = log_signal(
        actual_sig, symbol, bar_ts_ms,
        exec_mode=logged_mode, order_id=order_id, ctx=ctx,
        sl_order_id=sl_order_id, tp_order_id=tp_order_id, entry_wall_ts_ms=entry_wall_ts_ms,
    )
    return {
        "ok": True,
        "mode": f"{mode}_test" if test_only else mode,
        "order_id": order_id,
        "sl_order_id": sl_order_id,
        "tp_order_id": tp_order_id,
        "sl_verified": sl_verified,
        "fallback_used": fallback_used,
        "warning": warning,
        "signal_id": sig_id,
        "sig": actual_sig,
        "msg": "Executed",
    }


def reconcile_exchange_trades(
    symbol: str | None = None,
    config: dict | None = None,
    status_override: dict[str, str] | None = None,
    confirm_missing: bool = True,
) -> list[dict]:
    """
    Syncs OPEN / PENDING_LIMIT vst/live rows in trades.csv with BingX positions.
    When symbol is None, checks all configured vst/live pairs (plus any open vst/live rows).
    Safety invariants:
    - Never closes or cancels on failed/non-list get_open_positions() responses (e.g., 109500).
    - Requires 2 consecutive ok=True missing checks OR confirmed positionHistory / filled close order.
    - Aborts cleanly ONLY if BOTH get_position_history() AND get_all_orders() fail; degrades gracefully
      to allOrders if positionHistory fails or returns empty.
    - Cancels ONLY tracked order IDs (sl_order_id, tp_order_id).
    - Never uses one-sided price proximity to overwrite MANUAL_EXCHANGE into SL_HIT/TP_HIT.
    """
    cfg = config or state_io.load_json_safe(os.path.join(BASE_DIR, "config.json"), {})
    if symbol is None:
        all_closed: list[dict] = []
        seen_syms: list[str] = []
        for s_k, p_info in get_configured_pairs(cfg).items():
            if str(p_info.get("mode", "shadow")).lower() in ("vst", "live") and s_k not in seen_syms:
                seen_syms.append(s_k)
        for r in _read_rows(TRADES_FILE):
            rs = str(r.get("symbol") or "").upper().strip()
            if rs and r.get("status") in ("OPEN", "PENDING_LIMIT") and r.get("exec_mode") in ("vst", "live") and rs not in seen_syms:
                seen_syms.append(rs)
        for sym_i in seen_syms:
            p_cfg = get_pair_config(cfg, sym_i)
            all_closed.extend(
                reconcile_exchange_trades(
                    sym_i,
                    p_cfg,
                    status_override=status_override,
                    confirm_missing=confirm_missing,
                )
            )
        return all_closed

    exec_cfg = cfg.get("execution", {})
    risk_cfg = cfg.get("risk", {})
    overrides = status_override or {}
    rows = _read_rows(TRADES_FILE)
    ex_pending = [
        r for r in rows
        if r.get("symbol") == symbol and r.get("status") == "PENDING_LIMIT" and r.get("exec_mode") in ("vst", "live")
    ]
    ex_open = [
        r for r in rows
        if r.get("symbol") == symbol and r.get("status") == "OPEN" and r.get("exec_mode") in ("vst", "live")
    ]
    if not ex_open and not ex_pending:
        return []

    modified = False
    now_ms = int(time.time() * 1000)

    for prow in ex_pending:
        oid = str(prow.get("order_id") or "").strip()
        if not oid:
            continue
        q_res = execution.get_order(symbol, oid, exec_cfg)
        if not q_res.get("ok"):
            continue
        q_raw = q_res.get("data") or {}
        od = q_raw.get("order", q_raw) if isinstance(q_raw, dict) else {}
        ost = str(od.get("status") or "").upper()
        exec_q = float(od.get("executedQty") or 0)
        avg_p = float(od.get("avgPrice") or 0)
        if ost == "FILLED" or exec_q > 0:
            fill_entry = avg_p if avg_p > 0 else _f(prow.get("entry"))
            fill_qty = exec_q if exec_q > 0 else _f(prow.get("qty"))
            prow["entry"] = f"{fill_entry:.4f}"
            prow["qty"] = f"{fill_qty:.4f}"
            prow["risk_usd"] = f"{fill_qty * abs(fill_entry - _f(prow.get('sl'))):.2f}"
            prow["status"] = "OPEN"
            prow["bars_held"] = "0"
            prow["entry_wall_ts_ms"] = str(now_ms)
            prow["last_graded_ts"] = str(now_ms)
            prow["timestamp_utc"] = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            ver = _verify_or_repair_bracket(
                symbol=symbol,
                pos_side=str(prow.get("side", "LONG")).upper(),
                filled_qty=fill_qty,
                sl_px=_f(prow.get("sl")),
                tp_px=_f(prow.get("tp2")),
                signal_id=prow["signal_id"],
                config=cfg,
            )
            prow["sl_order_id"] = ver.get("sl_order_id", "")
            prow["tp_order_id"] = ver.get("tp_order_id", "")
            ex_open.append(prow)
            modified = True
        elif ost in ("CANCELED", "CANCELLED", "EXPIRED", "REJECTED"):
            prow["status"] = "TTL_EXPIRED"
            modified = True
        else:
            p_ts = _parse_ts_ms(prow.get("timestamp_utc", ""))
            ttl_b = max(1, int(_f(prow.get("retest_ttl_bars"), 2)))
            p_bar_ms = _bar_ms_for_tf(prow.get("exec_tf") or cfg.get("exec_tf"))
            elapsed_b = (now_ms - p_ts) // p_bar_ms if p_ts > 0 else 0
            if elapsed_b >= ttl_b:
                c_res = execution.cancel_order_by_id(symbol, oid, exec_cfg)
                if c_res.get("ok"):
                    prow["status"] = "TTL_EXPIRED"
                    modified = True

    if not ex_open:
        if modified:
            _write_rows(rows, TRADES_FILE)
        return []

    pos_res = execution.get_open_positions(symbol, exec_cfg)
    if not pos_res.get("ok") or not isinstance(pos_res.get("data"), list):
        print(f"[RECONCILE WARN] {symbol} get_open_positions failed (code={pos_res.get('code')}): {pos_res.get('msg')}")
        if modified:
            _write_rows(rows, TRADES_FILE)
        return []

    active_sides: dict[str, dict] = {}
    for p in pos_res["data"]:
        if isinstance(p, dict) and str(p.get("symbol", "")).upper() == symbol.upper():
            amt = abs(float(p.get("positionAmt") or 0))
            if amt > 0:
                active_sides[str(p.get("positionSide", "")).upper()] = p

    for r in ex_open:
        if r.get("side", "").upper() in active_sides:
            _MISSING_POS_CONFIRM.pop(r["signal_id"], None)

    need_close = [r for r in ex_open if r.get("side", "").upper() not in active_sides]
    if not need_close:
        if modified:
            _write_rows(rows, TRADES_FILE)
        return []

    entry_times = [
        int(r.get("entry_wall_ts_ms") or 0) or _parse_ts_ms(r.get("timestamp_utc", ""))
        for r in need_close
    ]
    valid_entries = [t for t in entry_times if t > 0]
    hist_start_ms = max(0, min(valid_entries) - 60_000) if valid_entries else None

    hist_res = execution.get_position_history(
        symbol,
        limit=20,
        exec_cfg=exec_cfg,
        start_time_ms=hist_start_ms,
        end_time_ms=now_ms,
    )
    ord_res = execution.get_all_orders(symbol, limit=25, exec_cfg=exec_cfg)
    if not hist_res.get("ok"):
        print(
            f"[RECONCILE WARN] {symbol} get_position_history failed "
            f"(code={hist_res.get('code')}): {hist_res.get('msg')} — using allOrders fallback"
        )
    if not ord_res.get("ok"):
        print(
            f"[RECONCILE WARN] {symbol} get_all_orders failed "
            f"(code={ord_res.get('code')}): {ord_res.get('msg')}"
        )
    # Never fabricate exit prices when BOTH history and orders APIs fail
    if not hist_res.get("ok") and not ord_res.get("ok"):
        if modified:
            _write_rows(rows, TRADES_FILE)
        return []

    hist_raw = hist_res.get("data") if (hist_res.get("ok") and isinstance(hist_res.get("data"), list)) else []
    hist_list = sorted(
        [h for h in hist_raw if isinstance(h, dict)],
        key=lambda x: int(x.get("closeTime") or x.get("updateTime") or 0),
        reverse=True,
    )
    ord_list = execution.extract_orders_list(ord_res) if ord_res.get("ok") else []

    taker_fee_pct = float(risk_cfg.get("fee_pct_side", 0.05)) / 100.0
    maker_fee_pct = float(risk_cfg.get("maker_fee_pct", 0.02)) / 100.0
    maker_tp = bool(risk_cfg.get("maker_tp", False))
    fee_usd = float(risk_cfg.get("fee_usd_side", 0.0))
    closed_now: list[dict] = []

    for row in need_close:
        sig_id = row["signal_id"]
        wall_ms = int(row.get("entry_wall_ts_ms") or 0)
        entry_ts_ms = wall_ms if wall_ms > 0 else _parse_ts_ms(row["timestamp_utc"])
        if wall_ms > 0 and (now_ms - wall_ms) < 5000:
            continue

        side_u = row["side"].upper()
        close_order_side = "SELL" if side_u == "LONG" else "BUY"
        entry = float(row["entry"])
        qty = float(row["qty"])
        risk_usd = _f(row.get("risk_usd"))
        is_long = side_u == "LONG"
        sl_oid = str(row.get("sl_order_id") or "").strip()
        tp_oid = str(row.get("tp_order_id") or "").strip()

        # Find matching closed position in positionHistory first
        hist_match = None
        hist_exit_px = 0.0
        hist_pnl = None
        hist_pnl_is_net = False
        hist_close_ms = 0
        for h in hist_list:
            h_close_ms = int(h.get("closeTime") or h.get("updateTime") or 0)
            if str(h.get("positionSide", "")).upper() == side_u and h_close_ms >= (entry_ts_ms - 2000):
                hist_match = h
                hist_exit_px = float(h.get("avgClosePrice") or h.get("closePrice") or 0)
                # Priority: netProfit (already after-fee) -> realizedProfit (US) -> realisedProfit (legacy) -> positionProfit
                if h.get("netProfit") is not None:
                    hist_pnl = float(h["netProfit"])
                    hist_pnl_is_net = True
                elif h.get("realizedProfit") is not None:
                    hist_pnl = float(h["realizedProfit"])
                elif h.get("realisedProfit") is not None:
                    hist_pnl = float(h["realisedProfit"])
                elif h.get("positionProfit") is not None:
                    hist_pnl = float(h["positionProfit"])
                hist_close_ms = h_close_ms
                break

        # Match closing order strictly by tracked SL/TP order ID first, then time-filtered filled close
        exit_status = overrides.get(sig_id, "MANUAL_EXCHANGE")
        order_exit_px = 0.0
        exit_ts_ms = hist_close_ms or now_ms
        matched_order = None
        for o in ord_list:
            oid = str(o.get("orderId") or "").strip()
            if oid and oid in (sl_oid, tp_oid) and str(o.get("status", "")).upper() == "FILLED":
                matched_order = o
                if sig_id not in overrides:
                    exit_status = "SL_HIT" if oid == sl_oid else "TP_HIT"
                break

        if matched_order is None:
            for o in sorted(ord_list, key=lambda x: int(x.get("updateTime") or x.get("time") or 0), reverse=True):
                if (
                    str(o.get("positionSide", "")).upper() == side_u
                    and str(o.get("side", "")).upper() == close_order_side
                    and str(o.get("status", "")).upper() == "FILLED"
                    and int(o.get("updateTime") or o.get("time") or 0) >= (entry_ts_ms - 2000)
                ):
                    matched_order = o
                    if sig_id not in overrides:
                        otype = str(o.get("type") or o.get("origType") or "").upper()
                        if "STOP" in otype and "TAKE_PROFIT" not in otype:
                            exit_status = "SL_HIT"
                        elif "TAKE_PROFIT" in otype:
                            exit_status = "TP_HIT"
                    break

        if matched_order is not None:
            order_exit_px = float(matched_order.get("avgPrice") or matched_order.get("price") or 0)
            ord_ts = int(matched_order.get("updateTime") or matched_order.get("time") or 0)
            if ord_ts > 0 and hist_close_ms <= 0:
                exit_ts_ms = ord_ts

        # Require 2 consecutive ok=True missing checks OR confirmed positionHistory / filled closing order
        if confirm_missing and sig_id not in overrides and hist_match is None and matched_order is None:
            cnt = _MISSING_POS_CONFIRM.get(sig_id, 0) + 1
            _MISSING_POS_CONFIRM[sig_id] = cnt
            if cnt < 2:
                continue

        exit_price = hist_exit_px or order_exit_px
        if exit_price <= 0:
            # Never fabricate tp2/sl as exit_price — keep OPEN and retry next cycle
            continue

        # Cancel ONLY this trade's tracked leftover orders (never blind side-wide cancel)
        tracked_ids = [oid for oid in (sl_oid, tp_oid) if oid]
        if tracked_ids:
            execution.cancel_tracked_orders(symbol, tracked_ids, exec_cfg)
        _MISSING_POS_CONFIRM.pop(sig_id, None)

        # Side-specific PnL (exact exit fee leg honors maker_tp when TP_HIT)
        sgn = 1 if is_long else -1
        est_gross = sgn * (exit_price - entry) * qty
        en_fee_pct = maker_fee_pct if row.get("entry_mode") == "maker_retest" else taker_fee_pct
        ex_fee_pct = maker_fee_pct if (exit_status == "TP_HIT" and maker_tp) else taker_fee_pct
        est_fees = (qty * entry * en_fee_pct) + (qty * exit_price * ex_fee_pct) + (2 * fee_usd)

        if hist_pnl is not None:
            net_pnl = hist_pnl if hist_pnl_is_net else (hist_pnl - est_fees)
        else:
            net_pnl = est_gross - est_fees

        inc = market_specs.fetch_trade_realized_fees(
            symbol,
            max(0, exit_ts_ms - 15000),
            exit_ts_ms + 5000,
            mode=row.get("exec_mode", "live"),
        )
        if inc.get("ok") and abs(float(inc.get("realized_pnl_usd", 0.0))) > 0:
            inc_net = float(inc["net_usd"])
            if (inc_net > 0) == (est_gross > 0) and abs(inc_net - net_pnl) < max(1.0, abs(est_gross) * 0.5):
                net_pnl = inc_net

        r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0

        row["status"] = exit_status
        row["exit_price"] = f"{exit_price:.4f}"
        row["exit_time_utc"] = datetime.fromtimestamp(exit_ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        row["pnl_usd"] = f"{net_pnl:.2f}"
        row["r_multiple"] = f"{r_mult:.2f}"
        _populate_exit_slippage(row)
        _apply_verdicts(row)
        closed_now.append(dict(row))
        modified = True

    if modified:
        _write_rows(rows, TRADES_FILE)
    return closed_now


def watchdog_check_exchange_protection(
    symbol: str,
    config: dict,
    confirm_sleep_sec: float = 2.0,
) -> list[dict]:
    """
    Polling watchdog ensuring:
    1. Every open BingX position has a matching OPEN row in trades.csv (restart recovery / adoption).
    2. Every open BingX position has an active SL order covering its size.
    Safety: NEVER repairs or emergency-closes on ok=False API responses; requires 2 ok=True
    confirmations (~2s apart) before declaring an SL missing.
    """
    exec_cfg = config.get("execution", {})
    risk_cfg = config.get("risk", {})
    if not exec_cfg.get("enabled", False):
        return []

    pos_res = execution.get_open_positions(symbol, exec_cfg)
    ord_res = execution.get_open_orders(symbol, exec_cfg)
    if not pos_res.get("ok") or not isinstance(pos_res.get("data"), list) or not ord_res.get("ok"):
        return []

    active_sides: dict[str, dict] = {}
    for p in pos_res["data"]:
        if isinstance(p, dict) and str(p.get("symbol", "")).upper() == symbol.upper():
            amt = abs(float(p.get("positionAmt") or 0))
            if amt > 0:
                active_sides[str(p.get("positionSide", "")).upper()] = p
    if not active_sides:
        return []

    orders = execution.extract_orders_list(ord_res)
    rows = _read_rows(TRADES_FILE)
    ex_open_by_side = {
        r.get("side", "").upper(): r
        for r in rows
        if r.get("symbol") == symbol and r.get("status") == "OPEN" and r.get("exec_mode") in ("vst", "live")
    }
    mode = exec_cfg.get("mode", "vst").lower()
    sl_wt = str(exec_cfg.get("sl_working_type", "CONTRACT_PRICE") or "CONTRACT_PRICE")
    em_close = bool(exec_cfg.get("emergency_close_on_unprotected", True))
    prec = execution.get_contract_precision(symbol, exec_cfg)
    min_qty = float(prec.get("min_qty", 0.04))

    events: list[dict] = []
    modified = False
    now_ms = int(time.time() * 1000)

    for side_u, pos in active_sides.items():
        pos_amt = abs(float(pos.get("positionAmt") or 0))
        avg_px = float(pos.get("avgPrice") or pos.get("entryPrice") or 0)
        found = execution.find_bracket_orders(orders, side_u)
        cov_sl = [o for o in found["sl_orders"] if _order_covers_qty(o, pos_amt, min_qty)]
        sl_oid = str(cov_sl[0].get("orderId") or "") if cov_sl else ""
        tp_oid = str(found["tp_orders"][0].get("orderId") or "") if found["tp_orders"] else ""
        row = ex_open_by_side.get(side_u)

        # 1. Adopt orphaned BingX position (crash recovery / manual open)
        if row is None:
            sl_px_est = float(cov_sl[0].get("stopPrice") or 0) if cov_sl else 0.0
            tp_px_est = float(found["tp_orders"][0].get("stopPrice") or found["tp_orders"][0].get("price") or 0) if found["tp_orders"] else 0.0
            bar_ts_ms = (now_ms // 900_000) * 900_000
            adopted_sig = {
                "signal_id": f"{symbol}_{now_ms}_ADOPT_{side_u}",
                "side": side_u,
                "triggers": "ADOPTED",
                "score": 0,
                "entry": avg_px,
                "sl": sl_px_est,
                "tp1": tp_px_est or avg_px,
                "tp2": tp_px_est or avg_px,
                "sl_pct": (abs(avg_px - sl_px_est) / avg_px * 100.0) if (avg_px > 0 and sl_px_est > 0) else 0.0,
                "tp_pct": (abs(tp_px_est - avg_px) / avg_px * 100.0) if (avg_px > 0 and tp_px_est > 0) else 0.0,
                "qty": pos_amt,
                "risk_usd": (pos_amt * abs(avg_px - sl_px_est)) if (avg_px > 0 and sl_px_est > 0) else 0.0,
                "exit_mode": risk_cfg.get("exit_mode", "Fixed R:R"),
            }
            _ensure_file(TRADES_FILE)
            row = _build_signal_row(
                adopted_sig, symbol, bar_ts_ms,
                exec_mode=mode, order_id="", ctx={},
                sl_order_id=sl_oid, tp_order_id=tp_oid, entry_wall_ts_ms=now_ms,
            )
            rows.append(row)
            ex_open_by_side[side_u] = row
            modified = True
            events.append({
                "type": "ADOPTED_POSITION",
                "symbol": symbol,
                "side": side_u,
                "qty": pos_amt,
                "entry": avg_px,
                "sl_order_id": sl_oid,
                "tp_order_id": tp_oid,
            })

        # Sync tracked order IDs if present
        if sl_oid and row.get("sl_order_id") != sl_oid:
            row["sl_order_id"] = sl_oid
            modified = True
        if tp_oid and row.get("tp_order_id") != tp_oid:
            row["tp_order_id"] = tp_oid
            modified = True
        if sl_oid:
            continue

        # 2. Missing SL detected on check #1 -> confirm on check #2 (~2s later) with ok=True
        if confirm_sleep_sec > 0:
            time.sleep(confirm_sleep_sec)
        pos_res2 = execution.get_open_positions(symbol, exec_cfg)
        ord_res2 = execution.get_open_orders(symbol, exec_cfg)
        if not pos_res2.get("ok") or not isinstance(pos_res2.get("data"), list) or not ord_res2.get("ok"):
            # Never repair or close on a failed confirmation call
            continue
        still_active = any(
            isinstance(p, dict)
            and str(p.get("symbol", "")).upper() == symbol.upper()
            and str(p.get("positionSide", "")).upper() == side_u
            and abs(float(p.get("positionAmt") or 0)) > 0
            for p in pos_res2["data"]
        )
        if not still_active:
            continue
        found2 = execution.find_bracket_orders(execution.extract_orders_list(ord_res2), side_u)
        cov_sl2 = [o for o in found2["sl_orders"] if _order_covers_qty(o, pos_amt, min_qty)]
        if cov_sl2:
            row["sl_order_id"] = str(cov_sl2[0].get("orderId") or "")
            modified = True
            continue

        # Confirmed missing across 2 ok=True checks
        tracked_sl = _f(row.get("sl"))
        if tracked_sl <= 0:
            events.append({
                "type": "WATCHDOG_ORPHAN_NO_SL",
                "symbol": symbol,
                "side": side_u,
                "qty": pos_amt,
                "entry": avg_px,
            })
            continue

        live_px = float(bingx_api.fetch_live_ticker(symbol, exec_cfg=exec_cfg).get("price") or 0.0)
        breached = (side_u == "LONG" and live_px > 0 and live_px <= tracked_sl) or (
            side_u == "SHORT" and live_px > 0 and live_px >= tracked_sl
        )
        if breached and em_close:
            em_res = execution.close_position_side(
                symbol, side_u, pos_amt, exec_cfg,
                tracked_order_ids=[row.get("tp_order_id", "")] if row.get("tp_order_id") else None,
                client_order_id=execution.make_client_order_id(row["signal_id"], "WEM"),
            )
            events.append({
                "type": "WATCHDOG_EMERGENCY_CLOSE",
                "symbol": symbol,
                "side": side_u,
                "qty": pos_amt,
                "sl": tracked_sl,
                "live_px": live_px,
                "close_ok": bool(em_res.get("ok")),
                "reason": "SL missing & price breached SL",
            })
            if em_res.get("ok"):
                ex_px = live_px
                sgn = 1 if side_u == "LONG" else -1
                fee_pct = float(risk_cfg.get("fee_pct_side", 0.05)) / 100.0
                fee_usd = float(risk_cfg.get("fee_usd_side", 0.0))
                entry_p = _f(row.get("entry"), avg_px)
                gross = sgn * (ex_px - entry_p) * pos_amt
                fees = (pos_amt * entry_p + pos_amt * ex_px) * fee_pct + 2 * fee_usd
                net_pnl = gross - fees
                risk_u = max(_f(row.get("risk_usd")), 0.01)
                row["status"] = "EMERGENCY_UNPROTECTED_CLOSE"
                row["exit_price"] = f"{ex_px:.4f}"
                row["exit_time_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                row["pnl_usd"] = f"{net_pnl:.2f}"
                row["r_multiple"] = f"{net_pnl / risk_u:.2f}"
                _apply_verdicts(row)
                modified = True
            continue

        # Attempt standalone SL repair
        rep = execution.place_standalone_sl(
            symbol, side_u, pos_amt, tracked_sl,
            exec_cfg=exec_cfg, working_type=sl_wt,
            client_order_id=execution.make_client_order_id(row["signal_id"], "WRS"),
        )
        if rep.get("ok"):
            rep_oid = _extract_order_id(rep)
            row["sl_order_id"] = rep_oid
            modified = True
            events.append({
                "type": "WATCHDOG_SL_REPAIRED",
                "symbol": symbol,
                "side": side_u,
                "qty": pos_amt,
                "sl": tracked_sl,
                "sl_order_id": rep_oid,
            })
        elif em_close:
            em_res = execution.close_position_side(
                symbol, side_u, pos_amt, exec_cfg,
                tracked_order_ids=[row.get("tp_order_id", "")] if row.get("tp_order_id") else None,
                client_order_id=execution.make_client_order_id(row["signal_id"], "WEM"),
            )
            events.append({
                "type": "WATCHDOG_EMERGENCY_CLOSE",
                "symbol": symbol,
                "side": side_u,
                "qty": pos_amt,
                "sl": tracked_sl,
                "live_px": live_px,
                "close_ok": bool(em_res.get("ok")),
                "reason": f"SL repair failed: {rep.get('msg')}",
            })
            if em_res.get("ok"):
                ex_px = live_px or avg_px
                sgn = 1 if side_u == "LONG" else -1
                fee_pct = float(risk_cfg.get("fee_pct_side", 0.05)) / 100.0
                fee_usd = float(risk_cfg.get("fee_usd_side", 0.0))
                entry_p = _f(row.get("entry"), avg_px)
                gross = sgn * (ex_px - entry_p) * pos_amt
                fees = (pos_amt * entry_p + pos_amt * ex_px) * fee_pct + 2 * fee_usd
                net_pnl = gross - fees
                risk_u = max(_f(row.get("risk_usd")), 0.01)
                row["status"] = "EMERGENCY_UNPROTECTED_CLOSE"
                row["exit_price"] = f"{ex_px:.4f}"
                row["exit_time_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                row["pnl_usd"] = f"{net_pnl:.2f}"
                row["r_multiple"] = f"{net_pnl / risk_u:.2f}"
                _apply_verdicts(row)
                modified = True
        else:
            events.append({
                "type": "WATCHDOG_SL_MISSING_CRITICAL",
                "symbol": symbol,
                "side": side_u,
                "qty": pos_amt,
                "sl": tracked_sl,
                "reason": f"SL repair failed: {rep.get('msg')}",
            })

    if modified:
        _write_rows(rows, TRADES_FILE)
    return events


def _grade_file(path: str, symbol: str, df_15m: pd.DataFrame, risk_cfg: dict) -> tuple[list[dict], list[dict]]:
    rows = _read_rows(path)
    if not rows or df_15m.empty:
        return [], []

    max_bars = risk_cfg.get("max_bars", 96)
    be_at_r = risk_cfg.get("be_at_r", 0.0)
    tp1_pct = risk_cfg.get("tp1_pct", 60) / 100.0
    be_buf = risk_cfg.get("be_buf", 0.1) / 100.0
    trail_mult = risk_cfg.get("trail_mult", 2.0)
    fee_pct = risk_cfg.get("fee_pct_side", 0.05) / 100.0
    maker_fee_pct = risk_cfg.get("maker_fee_pct", 0.02) / 100.0
    maker_tp = bool(risk_cfg.get("maker_tp", False))
    pen_pct = max(0.0, float(risk_cfg.get("maker_fill_penetration_pct", 0.0)))
    fee_usd = risk_cfg.get("fee_usd_side", 0.0)
    slip_px = risk_cfg.get("slip_ticks", 3) * risk_cfg.get("mintick", 0.001)

    atr_series = indicators.atr(df_15m, 14)
    closed_now, events = [], []
    modified = False

    for row in rows:
        if row.get("symbol") != symbol:
            continue

        entry = _f(row.get("entry"))
        init_sl = _f(row.get("init_sl") or row.get("sl"))
        sl = _f(row.get("sl"))
        tp1 = _f(row.get("tp1") or row.get("tp2"), entry)
        tp2 = _f(row.get("tp2"), entry)
        qty = _f(row.get("qty"))
        side = row["side"]
        is_long = side == "LONG"
        sgn = 1 if is_long else -1
        risk_usd = _f(row.get("risk_usd"))
        risk_dist = abs(entry - init_sl)
        is_exchange = row.get("exec_mode") in ("vst", "live")
        if risk_dist <= 0:
            continue

        row_bar_ms = _bar_ms_for_tf(row.get("exec_tf") or risk_cfg.get("exec_tf"))
        entry_ts_ms = _parse_ts_ms(row.get("timestamp_utc", ""))
        if entry_ts_ms > 0 and (row.get("adv_sel_1b_r", "") == "" or row.get("adv_sel_3b_r", "") == ""):
            first_bar_ts = int(df_15m["ts"].iloc[0])
            if first_bar_ts <= entry_ts_ms + row_bar_ms:
                after_bars = df_15m[df_15m["ts"] > entry_ts_ms]
                if len(after_bars) >= 1 and row.get("adv_sel_1b_r", "") == "":
                    c1 = float(after_bars.iloc[0]["close"])
                    row["adv_sel_1b_r"] = f"{sgn * (c1 - entry) / risk_dist:+.3f}"
                    modified = True
                if len(after_bars) >= 3 and row.get("adv_sel_3b_r", "") == "":
                    c3 = float(after_bars.iloc[2]["close"])
                    row["adv_sel_3b_r"] = f"{sgn * (c3 - entry) / risk_dist:+.3f}"
                    modified = True

        if row.get("status") == "PENDING_LIMIT" and not is_exchange:
            entry_ts_ms = _parse_ts_ms(row["timestamp_utc"])
            last_graded = int(row.get("last_graded_ts") or entry_ts_ms)
            ttl_bars = max(1, int(_f(row.get("retest_ttl_bars"), 2)))
            pending_bars = int(row.get("bars_held") or 0)
            req_px = entry * (1.0 - pen_pct / 100.0) if is_long else entry * (1.0 + pen_pct / 100.0)
            new_idx = df_15m.index[df_15m["ts"] > last_graded]
            for idx in new_idx:
                bar = df_15m.loc[idx]
                bar_ts = int(bar["ts"])
                high, low = float(bar["high"]), float(bar["low"])
                pending_bars += 1
                row["last_graded_ts"] = str(bar_ts)
                row["bars_held"] = str(pending_bars)
                modified = True

                touched = (is_long and low <= req_px) or ((not is_long) and high >= req_px)
                if touched:
                    # Filled at limit price; check same-bar SL conservatively (disallow same-bar TP)
                    sl_same_bar = (is_long and low <= sl) or ((not is_long) and high >= sl)
                    if sl_same_bar:
                        gross = sgn * (sl - entry) * qty
                        fees = qty * entry * maker_fee_pct + qty * sl * fee_pct + 2 * fee_usd + slip_px * qty
                        net_pnl = gross - fees
                        r_mult = net_pnl / risk_usd if risk_usd > 0 else -1.0
                        row["status"] = "SL_HIT"
                        row["bars_held"] = "1"
                        row["exit_price"] = f"{sl:.4f}"
                        row["exit_time_utc"] = datetime.fromtimestamp(bar_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        row["pnl_usd"] = f"{net_pnl:.2f}"
                        row["r_multiple"] = f"{r_mult:.2f}"
                        _populate_exit_slippage(row)
                        _apply_verdicts(row)
                        closed_now.append(dict(row))
                    else:
                        row["status"] = "OPEN"
                        row["bars_held"] = "0"
                        row["timestamp_utc"] = datetime.fromtimestamp(bar_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        row["last_graded_ts"] = str(bar_ts)
                    break
                elif pending_bars >= ttl_bars:
                    row["status"] = "TTL_EXPIRED"
                    break

        if row.get("status") == "OPEN":
            entry_ts_ms = _parse_ts_ms(row["timestamp_utc"])
            last_graded = int(row.get("last_graded_ts") or entry_ts_ms)
            row_max_bars = int(_f(row.get("time_stop_bars"), 0)) or max_bars
            fixed_mode = row.get("exit_mode", "Fixed R:R") == "Fixed R:R"
            tp1_done = row.get("tp1_hit", "0") == "1"
            be_done = row.get("be_done", "0") == "1"
            mfe_r = _f(row.get("mfe_r"))
            mae_r = _f(row.get("mae_r"))
            bars_held = int(row.get("bars_held") or 0)

            new_idx = df_15m.index[df_15m["ts"] > last_graded]
            for idx in new_idx:
                bar = df_15m.loc[idx]
                bar_ts = int(bar["ts"])
                high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
                a = float(atr_series.loc[idx])
                bars_held += 1

                fav = (high - entry) / risk_dist if is_long else (entry - low) / risk_dist
                adv = (entry - low) / risk_dist if is_long else (high - entry) / risk_dist
                mfe_r, mae_r = max(mfe_r, fav), max(mae_r, adv)
                row["bars_held"] = str(bars_held)
                row["mfe_r"], row["mae_r"] = f"{mfe_r:.2f}", f"{mae_r:.2f}"
                row["last_graded_ts"] = str(bar_ts)
                modified = True

                if is_exchange:
                    if row_max_bars > 0 and bars_held >= row_max_bars:
                        events.append({
                            "type": "TIME_STOP_REQ",
                            "signal_id": row["signal_id"],
                            "symbol": symbol,
                            "side": side,
                            "qty": qty,
                            "tracked_order_ids": [
                                oid for oid in (row.get("sl_order_id", ""), row.get("tp_order_id", "")) if oid
                            ],
                        })
                    continue

                outcome, exit_price = None, None
                if fixed_mode:
                    if is_long:
                        if low <= sl:
                            outcome, exit_price = ("BE_HIT" if be_done else "SL_HIT"), sl
                        elif high >= tp2:
                            outcome, exit_price = "TP_HIT", tp2
                        elif be_at_r > 0 and not be_done and high >= entry + risk_dist * be_at_r:
                            be_done = True
                            sl = max(sl, entry * (1 + be_buf))
                            row["be_done"], row["sl"] = "1", f"{sl:.4f}"
                            events.append({"type": "BE", "symbol": symbol, "side": side, "be_at_r": be_at_r, "sl": sl})
                    else:
                        if high >= sl:
                            outcome, exit_price = ("BE_HIT" if be_done else "SL_HIT"), sl
                        elif low <= tp2:
                            outcome, exit_price = "TP_HIT", tp2
                        elif be_at_r > 0 and not be_done and low <= entry - risk_dist * be_at_r:
                            be_done = True
                            sl = min(sl, entry * (1 - be_buf))
                            row["be_done"], row["sl"] = "1", f"{sl:.4f}"
                            events.append({"type": "BE", "symbol": symbol, "side": side, "be_at_r": be_at_r, "sl": sl})
                else:
                    if is_long:
                        if low <= sl:
                            outcome, exit_price = ("BE_TRAIL" if tp1_done else "SL_HIT"), sl
                        elif not tp1_done and high >= tp1:
                            tp1_done = True
                            sl = max(sl, entry * (1 + be_buf))
                            row["tp1_hit"], row["sl"] = "1", f"{sl:.4f}"
                            events.append({"type": "TP1", "symbol": symbol, "side": side, "price": tp1, "sl": sl})
                        if outcome is None and high >= tp2:
                            outcome, exit_price = "TP2_HIT", tp2
                        elif outcome is None and tp1_done and trail_mult > 0:
                            sl = max(sl, entry * (1 + be_buf), close - a * trail_mult)
                            row["sl"] = f"{sl:.4f}"
                    else:
                        if high >= sl:
                            outcome, exit_price = ("BE_TRAIL" if tp1_done else "SL_HIT"), sl
                        elif not tp1_done and low <= tp1:
                            tp1_done = True
                            sl = min(sl, entry * (1 - be_buf))
                            row["tp1_hit"], row["sl"] = "1", f"{sl:.4f}"
                            events.append({"type": "TP1", "symbol": symbol, "side": side, "price": tp1, "sl": sl})
                        if outcome is None and low <= tp2:
                            outcome, exit_price = "TP2_HIT", tp2
                        elif outcome is None and tp1_done and trail_mult > 0:
                            sl = min(sl, entry * (1 - be_buf), close + a * trail_mult)
                            row["sl"] = f"{sl:.4f}"

                if outcome is None and row_max_bars > 0 and bars_held >= row_max_bars:
                    outcome, exit_price = "TIME_STOP", close

                if outcome is not None:
                    if not fixed_mode and tp1_done:
                        gross = sgn * ((tp1 - entry) * qty * tp1_pct + (exit_price - entry) * qty * (1 - tp1_pct))
                    else:
                        gross = sgn * (exit_price - entry) * qty
                    is_mk_en = row.get("entry_mode") == "maker_retest"
                    en_fp = maker_fee_pct if is_mk_en else fee_pct
                    ex_fp = maker_fee_pct if ("TP" in outcome and maker_tp) else fee_pct
                    en_sl = 0.0 if is_mk_en else slip_px * qty
                    ex_sl = 0.0 if ("TP" in outcome and maker_tp) else slip_px * qty
                    fees = qty * entry * en_fp + qty * exit_price * ex_fp + 2 * fee_usd + en_sl + ex_sl
                    net_pnl = gross - fees
                    r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0

                    row["status"] = outcome
                    row["exit_price"] = f"{exit_price:.4f}"
                    row["exit_time_utc"] = datetime.fromtimestamp(bar_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    row["pnl_usd"] = f"{net_pnl:.2f}"
                    row["r_multiple"] = f"{r_mult:.2f}"
                    _populate_exit_slippage(row)
                    _apply_verdicts(row)
                    closed_now.append(dict(row))
                    break

        # 16-bar (4-hour) post-exit autopsy for ALL closed trade types (TP, SL, BE, TIME, MANUAL, PANIC)
        st_row = row.get("status", "")
        if st_row != "OPEN" and row.get("exit_time_utc"):
            tracked = int(row.get("post_bars_tracked") or 0)
            needs_backfill = (not row.get("setup_verdict")) or (not row.get("exit_verdict"))
            if tracked < 16 or needs_backfill:
                exit_ts_ms = _parse_ts_ms(row["exit_time_utc"])
                window_end = exit_ts_ms + 16 * 900_000
                if int(df_15m["ts"].iloc[0]) > window_end:
                    row["post_bars_tracked"] = "16"
                    if not row.get("post_first_hit"):
                        row["post_first_hit"] = "EXPIRED"
                    _apply_verdicts(row)
                    modified = True
                    continue

                post_idx = df_15m.index[(df_15m["ts"] > exit_ts_ms) & (df_15m["ts"] <= window_end)]
                if len(post_idx) > tracked or (needs_backfill and len(post_idx) > 0):
                    atr_e = max(_f(row.get("atr_at_entry"), 0.5), 1e-6)
                    exit_px = _f(row.get("exit_price"), entry)
                    actual_r = _f(row.get("r_multiple"))
                    check_sl = init_sl if "BE" in st_row else sl

                    post_tp_max = 0.0
                    overshoot_max = 0.0
                    post_mfe_r = 0.0
                    post_mae_r = 0.0
                    orig_first_hit = ""
                    cur_first_hit = ""
                    wick_tp = False
                    last_post_close = float(df_15m.loc[post_idx[-1], "close"])

                    for idx in post_idx:
                        b = df_15m.loc[idx]
                        hi, lo = float(b["high"]), float(b["low"])

                        pf = ((hi - exit_px) / risk_dist) if is_long else ((exit_px - lo) / risk_dist)
                        pa = ((exit_px - lo) / risk_dist) if is_long else ((hi - exit_px) / risk_dist)
                        post_mfe_r = max(post_mfe_r, pf)
                        post_mae_r = max(post_mae_r, pa)

                        # Original setup counterfactual (init_sl vs tp2)
                        if not orig_first_hit:
                            if is_long:
                                if lo <= init_sl:
                                    orig_first_hit = "HIT_SL"
                                elif hi >= tp2:
                                    orig_first_hit = "HIT_TP"
                            else:
                                if hi >= init_sl:
                                    orig_first_hit = "HIT_SL"
                                elif lo <= tp2:
                                    orig_first_hit = "HIT_TP"
                        elif orig_first_hit == "HIT_SL":
                            if (is_long and hi >= tp2) or (not is_long and lo <= tp2):
                                wick_tp = True

                        # Active bracket counterfactual (check_sl vs tp2)
                        if not cur_first_hit:
                            if is_long:
                                if lo <= check_sl:
                                    cur_first_hit = "HIT_SL"
                                elif hi >= tp2:
                                    cur_first_hit = "HIT_TP"
                            else:
                                if hi >= check_sl:
                                    cur_first_hit = "HIT_SL"
                                elif lo <= tp2:
                                    cur_first_hit = "HIT_TP"

                        if "TP" in st_row:
                            extra_r = ((hi - tp2) / risk_dist) if is_long else ((tp2 - lo) / risk_dist)
                            post_tp_max = max(post_tp_max, extra_r)
                        elif "SL" in st_row:
                            if (is_long and hi >= tp2) or (not is_long and lo <= tp2):
                                wick_tp = True
                            ov = ((init_sl - lo) / atr_e) if is_long else ((hi - init_sl) / atr_e)
                            overshoot_max = max(overshoot_max, ov)

                    if "TP" in st_row:
                        hold_delta_r = -post_tp_max
                    elif "SL" in st_row:
                        hold_delta_r = 0.0
                    else:
                        if cur_first_hit == "HIT_SL":
                            hold_r = sgn * (check_sl - entry) / risk_dist
                        elif cur_first_hit == "HIT_TP":
                            hold_r = sgn * (tp2 - entry) / risk_dist
                        else:
                            hold_r = sgn * (last_post_close - entry) / risk_dist
                        hold_delta_r = actual_r - hold_r

                    final_cur_hit = cur_first_hit or ("NEITHER" if len(post_idx) >= 16 else "")
                    final_orig_hit = orig_first_hit or ("NEITHER" if len(post_idx) >= 16 else "")

                    row["post_bars_tracked"] = str(len(post_idx))
                    row["post_tp_max_r"] = f"{post_tp_max:.2f}"
                    row["wick_out_to_tp"] = "True" if wick_tp else "False"
                    row["sl_overshoot_atr"] = f"{overshoot_max:.2f}"
                    row["post_mfe_r"] = f"{post_mfe_r:.2f}"
                    row["post_mae_r"] = f"{post_mae_r:.2f}"
                    row["post_first_hit"] = final_cur_hit
                    row["hold_delta_r"] = f"{hold_delta_r:+.2f}"
                    _apply_verdicts(row, orig_first_hit=final_orig_hit)
                    modified = True
                elif needs_backfill:
                    _apply_verdicts(row)
                    modified = True

    if modified:
        _write_rows(rows, path)
    return closed_now, events


def grade_open_trades(
    symbol: str,
    df_15m: pd.DataFrame,
    risk_cfg: dict,
    shadow_closed_out: list[dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    sh_closed, _ = _grade_file(SHADOW_FILE, symbol, df_15m, risk_cfg)
    if shadow_closed_out is not None and sh_closed:
        shadow_closed_out.extend(sh_closed)
    return _grade_file(TRADES_FILE, symbol, df_15m, risk_cfg)


def force_close_all_open(symbol: str, live_price: float, risk_cfg: dict | None = None) -> tuple[int, float]:
    """Closes all OPEN paper trades at live_price with fees deducted (never touches vst/live positions)."""
    risk_cfg = risk_cfg or {}
    fee_pct = risk_cfg.get("fee_pct_side", 0.05) / 100.0
    fee_usd = risk_cfg.get("fee_usd_side", 0.0)
    slip_px = risk_cfg.get("slip_ticks", 3) * risk_cfg.get("mintick", 0.001)

    rows = _read_rows(TRADES_FILE)
    count, total_pnl = 0, 0.0
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for row in rows:
        if row.get("symbol") == symbol and row.get("status") == "OPEN" and row.get("exec_mode") in ("", "paper"):
            entry, qty = float(row["entry"]), float(row["qty"])
            risk_usd = _f(row.get("risk_usd"))
            sgn = 1 if row["side"] == "LONG" else -1
            gross = sgn * (live_price - entry) * qty
            fees = 2 * (qty * entry * fee_pct + fee_usd + slip_px * qty)
            net_pnl = gross - fees
            r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0
            row["status"] = "MANUAL_CLOSE"
            row["exit_price"] = f"{live_price:.4f}"
            row["exit_time_utc"] = now_str
            row["pnl_usd"] = f"{net_pnl:.2f}"
            row["r_multiple"] = f"{r_mult:.2f}"
            _apply_verdicts(row)
            count += 1
            total_pnl += net_pnl
    if count:
        _write_rows(rows, TRADES_FILE)
    return count, round(total_pnl, 2)


def mark_exchange_trades_panicked(symbol: str, live_price: float, risk_cfg: dict | None = None) -> tuple[int, float]:
    """Marks OPEN vst/live trades as PANIC_CLOSE in trades.csv after panic_close_all() runs."""
    risk_cfg = risk_cfg or {}
    fee_pct = risk_cfg.get("fee_pct_side", 0.05) / 100.0
    fee_usd = risk_cfg.get("fee_usd_side", 0.0)
    rows = _read_rows(TRADES_FILE)
    count, total_pnl = 0, 0.0
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for row in rows:
        if row.get("symbol") == symbol and row.get("status") == "OPEN" and row.get("exec_mode") in ("vst", "live"):
            entry, qty = float(row["entry"]), float(row["qty"])
            risk_usd = _f(row.get("risk_usd"))
            sgn = 1 if row["side"] == "LONG" else -1
            gross = sgn * (live_price - entry) * qty
            fees = 2 * (qty * entry * fee_pct + fee_usd)
            net_pnl = gross - fees
            r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0
            row["status"] = "PANIC_CLOSE"
            row["exit_price"] = f"{live_price:.4f}"
            row["exit_time_utc"] = now_str
            row["pnl_usd"] = f"{net_pnl:.2f}"
            row["r_multiple"] = f"{r_mult:.2f}"
            _apply_verdicts(row)
            count += 1
            total_pnl += net_pnl
    if count:
        _write_rows(rows, TRADES_FILE)
    return count, round(total_pnl, 2)


def _match_mode(row: dict, mode_filter: str | None) -> bool:
    if not mode_filter or mode_filter.lower() == "all":
        return True
    mf = mode_filter.lower()
    em = (row.get("exec_mode") or "").lower()
    if mf == "paper":
        return em in ("", "paper")
    return em == mf


def _match_symbol(row: dict, symbol_filter: str | None) -> bool:
    if not symbol_filter or str(symbol_filter).lower() in ("all", ""):
        return True
    return str(row.get("symbol") or "").upper().strip() == str(symbol_filter).upper().strip()


def get_known_symbols(config: dict | None = None) -> list[str]:
    """Returns ordered union of configured pairs plus symbols seen in trades.csv / shadow_signals.csv."""
    seen: list[str] = []
    if config:
        for sym in get_configured_pairs(config).keys():
            su = str(sym).upper().strip()
            if su and su not in seen:
                seen.append(su)
    for path in (TRADES_FILE, SHADOW_FILE):
        for r in _read_rows(path):
            su = str(r.get("symbol") or "").upper().strip()
            if su and su not in seen:
                seen.append(su)
    return seen


def find_trade_by_id(trade_id: str | None = None) -> tuple[dict | None, str]:
    """Looks up a closed trade in trades.csv or shadow_signals.csv (or latest closed if omitted/'latest')."""
    tid = str(trade_id or "").strip()
    is_latest = (not tid) or tid.lower() == "latest"
    closed_candidates: list[tuple[dict, str]] = []
    for path, src_lbl in ((TRADES_FILE, "trades.csv"), (SHADOW_FILE, "shadow_signals.csv")):
        for r in _read_rows(path):
            if r.get("status") in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED"):
                continue
            if not is_latest:
                if str(r.get("signal_id") or "").strip() == tid or str(r.get("order_id") or "").strip() == tid:
                    return r, src_lbl
            else:
                closed_candidates.append((r, src_lbl))
    if is_latest and closed_candidates:
        closed_candidates.sort(
            key=lambda x: _parse_ts_ms(x[0].get("exit_time_utc") or x[0].get("timestamp_utc") or ""),
            reverse=True,
        )
        return closed_candidates[0]
    return None, ""


def _match_trigger_key(row: dict, strat_key: str) -> bool:
    first = (row.get("trigger") or "").split()[0].upper()
    sk = strat_key.upper()
    if first == sk:
        return True
    if sk == "IFVG" and "IFVG" in first:
        return True
    if sk == "SQZ" and ("SQZ" in first or "SQUEEZE" in first):
        return True
    return False


def compute_stats(
    initial_capital: float = 50.0,
    mode_filter: str | None = None,
    symbol_filter: str | None = None,
) -> tuple[dict, dict]:
    rows = [
        r for r in _read_rows(TRADES_FILE)
        if r.get("status") != "OPEN" and _match_mode(r, mode_filter) and _match_symbol(r, symbol_filter)
    ]
    overall = {
        "n": 0, "wins": 0, "losses": 0, "be": 0, "gw": 0.0, "gl": 0.0,
        "max_streak": 0, "max_win_streak": 0, "tp": 0, "sl": 0, "other": 0, "total_r": 0.0, "net": 0.0,
    }
    trig_keys = ["PB", "BO", "ST", "MC", "RV", "SQ", "AV", "RB", "SW", "IFVG", "SQZ", "NC_LONG", "NC_SHORT", "SW_LONG", "SW_SHORT"]
    by_trig = {k: {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0} for k in trig_keys}
    cur_streak = 0
    cur_win_streak = 0

    for r in rows:
        pnl = _f(r.get("pnl_usd"))
        rm = _f(r.get("r_multiple"))
        st = r.get("status", "")
        overall["n"] += 1
        overall["total_r"] += rm
        if pnl > 0:
            overall["wins"] += 1
            overall["gw"] += pnl
            cur_streak = 0
            cur_win_streak += 1
            overall["max_win_streak"] = max(overall["max_win_streak"], cur_win_streak)
        elif pnl < 0:
            overall["losses"] += 1
            overall["gl"] += -pnl
            cur_win_streak = 0
            cur_streak += 1
            overall["max_streak"] = max(overall["max_streak"], cur_streak)
        else:
            overall["be"] += 1

        if "TP" in st:
            overall["tp"] += 1
        elif "SL" in st:
            overall["sl"] += 1
        else:
            overall["other"] += 1

        first_trig = (r.get("trigger") or "UNK").split()[0]
        t = by_trig.setdefault(first_trig, {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0})
        t["n"] += 1
        if pnl > 0:
            t["wins"] += 1
            t["gw"] += pnl
        elif pnl < 0:
            t["gl"] += -pnl

    overall["net"] = overall["gw"] - overall["gl"]
    overall["net_pct"] = overall["net"] / initial_capital * 100 if initial_capital > 0 else 0.0
    overall["wr"] = overall["wins"] / overall["n"] * 100 if overall["n"] > 0 else 0.0
    overall["pf"] = overall["gw"] / overall["gl"] if overall["gl"] > 0 else (99.0 if overall["gw"] > 0 else 0.0)
    overall["exp_r"] = overall["total_r"] / overall["n"] if overall["n"] > 0 else 0.0
    return overall, by_trig


def _avg(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _manual_autopsy_report(closed: list[dict], mode_lbl: str = "ALL") -> str:
    manual = [r for r in closed if "MANUAL" in r.get("status", "") or "PANIC" in r.get("status", "")]
    if not manual:
        return f"✋ <b>Manual Close Audit ({mode_lbl}):</b> No manual or panic closes logged yet."

    ex_counts: dict[str, int] = {}
    setup_counts: dict[str, int] = {}
    effs, givebacks, deltas, actual_rs = [], [], [], []
    for r in manual:
        ev = r.get("exit_verdict") or "PENDING_4H"
        sv = r.get("setup_verdict") or "PENDING_4H"
        ex_counts[ev] = ex_counts.get(ev, 0) + 1
        setup_counts[sv] = setup_counts.get(sv, 0) + 1
        actual_rs.append(_f(r.get("r_multiple")))
        if r.get("exit_eff_pct") != "":
            effs.append(_f(r.get("exit_eff_pct")))
        if r.get("giveback_r") != "":
            givebacks.append(_f(r.get("giveback_r")))
        if r.get("hold_delta_r") != "" and ev != "PENDING_4H" and r.get("post_first_hit") != "EXPIRED":
            deltas.append(_f(r.get("hold_delta_r")))

    lines = [
        f"✋ <b>Manual Close Audit — {mode_lbl} ({len(manual)} trades)</b>",
        f"• Realized: <b>{sum(actual_rs):+.2f}R</b> | Net Edge vs. Holding: <b>{sum(deltas):+.2f}R</b> ({len(deltas)} graded)",
        f"• Avg Exit Eff: <b>{_avg(effs):.0f}%</b> | Avg Giveback: <b>{_avg(givebacks):.2f}R</b>",
        "\n<b>Manual Exit Verdicts (Mutually Exclusive):</b>",
    ]
    for k, v in sorted(ex_counts.items(), key=lambda x: -x[1]):
        lines.append(f"• <code>{k}</code>: <b>{v}</b> ({v / len(manual) * 100:.0f}%)")

    lines.append("\n<b>Underlying Strategy Setup Verdicts:</b>")
    for k, v in sorted(setup_counts.items(), key=lambda x: -x[1]):
        lines.append(f"• <code>{k}</code>: <b>{v}</b>")

    lines.append("\n<b>Recent Manual Closes:</b>")
    for r in manual[-6:]:
        tr = html.escape(str(r.get("trigger", "")))
        ev = r.get("exit_verdict") or "PENDING_4H"
        sv = r.get("setup_verdict") or "PENDING_4H"
        dr = r.get("hold_delta_r") or "pending"
        lines.append(
            f"• <b>{r['side']}</b> <code>{tr}</code>: {_f(r.get('r_multiple')):+.2f}R (MFE {_f(r.get('mfe_r')):.2f}R) → <code>{ev}</code> | Setup: <code>{sv}</code> (Δ {dr}R)"
        )
    return "\n".join(lines)


def _strategy_autopsy_report(closed: list[dict], strat_key: str, mode_lbl: str = "ALL") -> str:
    key = strat_key.upper()
    rows = [r for r in closed if _match_trigger_key(r, key)]
    if not rows:
        return f"🔬 <b>Strategy Autopsy ({html.escape(key)} — {mode_lbl}):</b> No closed trades yet."

    n = len(rows)
    wins = [r for r in rows if _f(r.get("pnl_usd")) > 0]
    losses = [r for r in rows if _f(r.get("pnl_usd")) < 0]
    wr = len(wins) / n * 100.0
    net_usd = sum(_f(r.get("pnl_usd")) for r in rows)
    tot_r = sum(_f(r.get("r_multiple")) for r in rows)

    sv_counts: dict[str, int] = {}
    ev_counts: dict[str, int] = {}
    for r in rows:
        sv = r.get("setup_verdict") or r.get("autopsy_tag") or "PENDING_4H"
        ev = r.get("exit_verdict") or "PENDING_4H"
        sv_counts[sv] = sv_counts.get(sv, 0) + 1
        ev_counts[ev] = ev_counts.get(ev, 0) + 1

    lines = [
        f"🔬 <b>Strategy Deep-Dive: <code>{html.escape(key)}</code> — {mode_lbl} ({n} trades)</b>",
        f"• WR: <b>{wr:.1f}%</b> ({len(wins)}W/{len(losses)}L) | Net: <b>${net_usd:+.2f}</b> | Total: <b>{tot_r:+.2f}R</b> (Avg {tot_r / n:+.2f}R)",
        f"• Avg Bars: <b>{_avg([_f(r.get('bars_held')) for r in rows]):.1f}</b> | Exit Eff: <b>{_avg([_f(r.get('exit_eff_pct')) for r in rows if r.get('exit_eff_pct') != '']):.0f}%</b> | Giveback: <b>{_avg([_f(r.get('giveback_r')) for r in rows if r.get('giveback_r') != '']):.2f}R</b>",
        "\n<b>1. Setup Verdicts (Strategy Quality Only):</b>",
    ]
    for k, v in sorted(sv_counts.items(), key=lambda x: -x[1]):
        lines.append(f"• <code>{k}</code>: <b>{v}</b> ({v / n * 100:.0f}%)")

    lines.append("\n<b>2. Exit Verdicts (Bot vs. Manual):</b>")
    for k, v in sorted(ev_counts.items(), key=lambda x: -x[1]):
        lines.append(f"• <code>{k}</code>: <b>{v}</b>")

    win_mae = _avg([_f(r.get("mae_r")) for r in wins])
    win_mfe = _avg([_f(r.get("mfe_r")) for r in wins])
    los_mfe = _avg([_f(r.get("mfe_r")) for r in losses])
    los_mae = _avg([_f(r.get("mae_r")) for r in losses])
    lines.append(
        f"\n<b>3. Excursion Profile:</b>\n"
        f"• Wins: Avg MFE <b>{win_mfe:.2f}R</b> / MAE <b>{win_mae:.2f}R</b>\n"
        f"• Losses: Avg MFE <b>{los_mfe:.2f}R</b> / MAE <b>{los_mae:.2f}R</b>"
    )

    wrong = [r for r in rows if r.get("setup_verdict") == "SETUP_WRONG_CALL"]
    ctx_wins = [r for r in wins if r.get("entry_chop15")]
    ctx_wrong = [r for r in wrong if r.get("entry_chop15")]
    if ctx_wins or ctx_wrong:
        lines.append("\n<b>4. Entry Regime (Chop / ADX / Score):</b>")
        if ctx_wins:
            lines.append(
                f"• Wins ({len(ctx_wins)}): Chop <b>{_avg([_f(r['entry_chop15']) for r in ctx_wins]):.1f}</b> | "
                f"ADX <b>{_avg([_f(r['entry_adx15']) for r in ctx_wins]):.1f}</b> | "
                f"Score <b>{_avg([_f(r['score']) for r in ctx_wins]):.1f}/9</b>"
            )
        if ctx_wrong:
            lines.append(
                f"• Wrong Calls ({len(ctx_wrong)}): Chop <b>{_avg([_f(r['entry_chop15']) for r in ctx_wrong]):.1f}</b> | "
                f"ADX <b>{_avg([_f(r['entry_adx15']) for r in ctx_wrong]):.1f}</b> | "
                f"Score <b>{_avg([_f(r['score']) for r in ctx_wrong]):.1f}/9</b>"
            )

    lines.append("\n<b>Recent Trades:</b>")
    for r in rows[-5:]:
        sv = r.get("setup_verdict") or "PENDING"
        ev = r.get("exit_verdict") or "PENDING"
        lines.append(f"• {r['side']} ({r.get('score', '?')}/9): <b>{_f(r.get('r_multiple')):+.2f}R</b> | <code>{sv}</code> / <code>{ev}</code>")

    return "\n".join(lines)


def get_ai_governor_readiness(
    min_shadow_trades: int = 30,
    initial_capital: float = 50.0,
    closed_rows: list[dict] | None = None,
) -> dict:
    """Computes Raw vs AI-Governed simulated scorecard & readiness gate for live veto mode."""
    if closed_rows is None:
        closed_rows = [
            r for r in _read_rows(TRADES_FILE)
            if r.get("status") not in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED")
            and r.get("exit_time_utc", "") != ""
        ]
    gov_rows = [r for r in closed_rows if r.get("ai_mult", "") != ""]
    if not gov_rows:
        return {
            "n": 0, "sim_n": 0, "vetoed_n": 0, "half_n": 0,
            "raw_pf": 0.0, "ai_pf": 0.0, "raw_net": 0.0, "ai_net": 0.0,
            "raw_dd": 0.0, "ai_dd": 0.0, "ready": False,
            "badge": f"SHADOW COLLECTING (0/{min_shadow_trades})",
        }

    raw_gw = raw_gl = sim_gw = sim_gl = 0.0
    raw_eq = raw_peak = float(initial_capital)
    sim_eq = sim_peak = float(initial_capital)
    raw_dd = sim_dd = 0.0
    sim_n = vetoed_n = half_n = 0
    for r in gov_rows:
        pnl = _f(r.get("pnl_usd"))
        mult = _f(r.get("ai_mult"), 1.0)
        if pnl > 0:
            raw_gw += pnl
        elif pnl < 0:
            raw_gl += -pnl
        raw_eq += pnl
        raw_peak = max(raw_peak, raw_eq)
        raw_dd = max(raw_dd, (raw_peak - raw_eq) / max(raw_peak, 1.0) * 100.0)

        if mult <= 0.0:
            vetoed_n += 1
            continue
        if mult < 1.0:
            half_n += 1
        sim_n += 1
        spnl = pnl * mult
        if spnl > 0:
            sim_gw += spnl
        elif spnl < 0:
            sim_gl += -spnl
        sim_eq += spnl
        sim_peak = max(sim_peak, sim_eq)
        sim_dd = max(sim_dd, (sim_peak - sim_eq) / max(sim_peak, 1.0) * 100.0)

    raw_pf = raw_gw / raw_gl if raw_gl > 0 else (99.0 if raw_gw > 0 else 0.0)
    ai_pf = sim_gw / sim_gl if sim_gl > 0 else (99.0 if sim_gw > 0 else 0.0)
    ready = len(gov_rows) >= min_shadow_trades and ai_pf > raw_pf
    if ready:
        badge = "READY FOR LIVE VETO"
    elif len(gov_rows) < min_shadow_trades:
        badge = f"SHADOW COLLECTING ({len(gov_rows)}/{min_shadow_trades})"
    else:
        badge = "HOLD SHADOW (AI PF <= Raw PF)"

    return {
        "n": len(gov_rows),
        "sim_n": sim_n,
        "vetoed_n": vetoed_n,
        "half_n": half_n,
        "raw_pf": raw_pf,
        "ai_pf": ai_pf,
        "raw_net": raw_gw - raw_gl,
        "ai_net": sim_gw - sim_gl,
        "raw_dd": raw_dd,
        "ai_dd": sim_dd,
        "ready": ready,
        "badge": badge,
    }


def compute_autopsy_report(
    scope: str | None = None,
    mode_filter: str | None = None,
    min_shadow_trades: int = 30,
    initial_capital: float = 50.0,
    symbol_filter: str | None = None,
) -> str:
    mf = (mode_filter or "all").lower()
    sc = (scope or "all").strip()
    if sc.lower() in ("vst", "paper", "live") and mf == "all":
        mf = sc.lower()
        sc = "all"

    sym_lbl = str(symbol_filter).upper().strip() if symbol_filter and str(symbol_filter).lower() != "all" else ""
    mode_lbl = f"{mf.upper()} | {sym_lbl}" if sym_lbl else mf.upper()
    closed = [
        r for r in _read_rows(TRADES_FILE)
        if r.get("status") != "OPEN" and _match_mode(r, mf) and _match_symbol(r, symbol_filter)
    ]
    shadows = [
        r for r in _read_rows(SHADOW_FILE)
        if r.get("status") != "OPEN" and _match_symbol(r, symbol_filter)
    ]

    if sc.lower() not in ("all", ""):
        if sc.lower() == "manual":
            return _manual_autopsy_report(closed, mode_lbl)
        return _strategy_autopsy_report(closed, sc, mode_lbl)

    if not closed and not shadows:
        return f"🔬 <b>Autopsy ({mode_lbl}):</b> No closed trades or shadow signals yet."

    lines = [f"🔬 <b>2-Axis Trade Autopsy — {mode_lbl}</b>"]
    if closed:
        sv_tags: dict[str, int] = {}
        ev_tags: dict[str, int] = {}
        by_trig: dict[str, dict] = {}
        bot_rows, man_rows = [], []

        for r in closed:
            sv = r.get("setup_verdict") or r.get("autopsy_tag") or "PENDING_4H"
            ev = r.get("exit_verdict") or "PENDING_4H"
            sv_tags[sv] = sv_tags.get(sv, 0) + 1
            ev_tags[ev] = ev_tags.get(ev, 0) + 1

            if "MANUAL" in r.get("status", "") or "PANIC" in r.get("status", ""):
                man_rows.append(r)
            else:
                bot_rows.append(r)

            tr = (r.get("trigger") or "UNK").split()[0]
            d = by_trig.setdefault(tr, {"r": [], "mfe": [], "mae": [], "sv": {}})
            d["r"].append(_f(r.get("r_multiple")))
            d["mfe"].append(_f(r.get("mfe_r")))
            d["mae"].append(_f(r.get("mae_r")))
            d["sv"][sv] = d["sv"].get(sv, 0) + 1

        lines.append("<b>1. Setup Verdicts (Strategy Quality Only):</b>")
        for k, v in sorted(sv_tags.items(), key=lambda x: -x[1]):
            lines.append(f"• <code>{k}</code>: <b>{v}</b>")

        lines.append("\n<b>2. Exit Verdicts (Bot vs. Manual):</b>")
        for k, v in sorted(ev_tags.items(), key=lambda x: -x[1]):
            lines.append(f"• <code>{k}</code>: <b>{v}</b>")

        bot_r = sum(_f(r.get("r_multiple")) for r in bot_rows)
        man_r = sum(_f(r.get("r_multiple")) for r in man_rows)
        man_deltas = [
            _f(r.get("hold_delta_r")) for r in man_rows
            if r.get("hold_delta_r") != "" and r.get("exit_verdict") != "PENDING_4H" and r.get("post_first_hit") != "EXPIRED"
        ]
        lines.append(
            f"\n<b>3. Bot vs. Manual Split:</b>\n"
            f"• Bot Exits ({len(bot_rows)}): <b>{bot_r:+.2f}R</b>\n"
            f"• Manual Exits ({len(man_rows)}): <b>{man_r:+.2f}R</b> | Edge vs. Holding: <b>{sum(man_deltas):+.2f}R</b>"
        )

        lines.append("\n<b>4. By Strategy (Avg R | MFE/MAE | Top Verdict):</b>")
        for tr, d in by_trig.items():
            top_sv = max(d["sv"].items(), key=lambda x: x[1])[0]
            lines.append(
                f"• <b>{html.escape(tr)}</b> ({len(d['r'])}): {_avg(d['r']):+.2f}R | "
                f"{_avg(d['mfe']):.2f}/{_avg(d['mae']):.2f}R | <code>{top_sv}</code>"
            )

        # 5. By 4h Regime
        lines.append("\n<b>5. By 4h Regime:</b>")
        reg_buckets: dict[str, list[dict]] = {"TREND": [], "CHOP": []}
        for r in closed:
            rk = (r.get("regime_4h") or "").strip().upper()
            if rk in ("TREND", "CHOP"):
                reg_buckets[rk].append(r)
            elif rk:
                reg_buckets.setdefault(rk, []).append(r)
        for rk, r_rows in reg_buckets.items():
            if not r_rows:
                lines.append(f"• <b>{rk}</b> (0): —")
                continue
            nr = len(r_rows)
            wr_r = sum(1 for x in r_rows if _f(x.get("pnl_usd")) > 0) / nr * 100.0
            gw_r = sum(_f(x.get("pnl_usd")) for x in r_rows if _f(x.get("pnl_usd")) > 0)
            gl_r = sum(-_f(x.get("pnl_usd")) for x in r_rows if _f(x.get("pnl_usd")) < 0)
            pf_r = gw_r / gl_r if gl_r > 0 else (99.0 if gw_r > 0 else 0.0)
            exp_r = _avg([_f(x.get("r_multiple")) for x in r_rows])
            net_r = gw_r - gl_r
            lines.append(
                f"• <b>{html.escape(rk)}</b> ({nr}): {wr_r:.1f}% WR | PF {pf_r:.2f} | Exp {exp_r:+.2f}R | ${net_r:+.2f}"
            )

        # 6. Slippage Audit
        sl_slips = [
            _f(r["slip_r"]) for r in closed
            if r.get("slip_r", "") != "" and ("SL" in r.get("status", "") or "BE" in r.get("status", ""))
        ]
        tp_slips = [
            _f(r["slip_r"]) for r in closed
            if r.get("slip_r", "") != "" and "TP" in r.get("status", "")
        ]
        overshoots = sum(1 for s in (sl_slips + tp_slips) if s < -0.25)
        lines.append("\n<b>6. Slippage Audit:</b>")
        if sl_slips or tp_slips:
            if sl_slips:
                lines.append(f"• SL ({len(sl_slips)}): avg <b>{_avg(sl_slips):+.3f}R</b> | worst <b>{min(sl_slips):+.3f}R</b>")
            if tp_slips:
                lines.append(f"• TP ({len(tp_slips)}): avg <b>{_avg(tp_slips):+.3f}R</b> | worst <b>{min(tp_slips):+.3f}R</b>")
            lines.append(f"• Overshoots (&gt;0.25R): <b>{overshoots}</b>")
        else:
            lines.append("• No SL/TP slippage rows recorded yet")

        # 7. Post-Fill Adverse Selection (1b / 3b R)
        adv_win_1, adv_win_3, adv_los_1, adv_los_3 = [], [], [], []
        adv_by_trig: dict[str, tuple[list[float], list[float]]] = {}
        for r in closed:
            v1_s, v3_s = r.get("adv_sel_1b_r", ""), r.get("adv_sel_3b_r", "")
            if v1_s == "" and v3_s == "":
                continue
            is_win = _f(r.get("pnl_usd")) > 0
            tr_k = (r.get("trigger") or "UNK").split()[0]
            b1, b3 = adv_by_trig.setdefault(tr_k, ([], []))
            if v1_s != "":
                v1 = _f(v1_s)
                (adv_win_1 if is_win else adv_los_1).append(v1)
                b1.append(v1)
            if v3_s != "":
                v3 = _f(v3_s)
                (adv_win_3 if is_win else adv_los_3).append(v3)
                b3.append(v3)
        lines.append("\n<b>7. Post-Fill Adverse Selection (1b/3b R):</b>")
        if adv_win_1 or adv_los_1 or adv_win_3 or adv_los_3:
            lines.append(
                f"• Wins: 1b <b>{_avg(adv_win_1):+.2f}R</b> / 3b <b>{_avg(adv_win_3):+.2f}R</b> | "
                f"Losses: 1b <b>{_avg(adv_los_1):+.2f}R</b> / 3b <b>{_avg(adv_los_3):+.2f}R</b>"
            )
            trig_parts = [
                f"<code>{html.escape(tk)}</code>({_avg(b1):+.2f}/{_avg(b3):+.2f}R)"
                for tk, (b1, b3) in adv_by_trig.items()
            ]
            lines.append("• By Trig: " + ", ".join(trig_parts))
        else:
            lines.append("• No 1b/3b adverse-selection rows yet")

        # 8. AI Risk Governor Shadow Scorecard
        gov = get_ai_governor_readiness(
            min_shadow_trades=min_shadow_trades,
            initial_capital=initial_capital,
            closed_rows=closed,
        )
        lines.append("\n<b>8. AI Risk Governor Shadow Scorecard:</b>")
        if gov["n"] > 0:
            lines.append(
                f"• Raw ({gov['n']}): PF <b>{gov['raw_pf']:.2f}</b> | Net <b>${gov['raw_net']:+.2f}</b> | DD <b>{gov['raw_dd']:.1f}%</b>\n"
                f"• AI-Gov ({gov['sim_n']}, {gov['vetoed_n']} veto / {gov['half_n']} half): PF <b>{gov['ai_pf']:.2f}</b> | Net <b>${gov['ai_net']:+.2f}</b> | DD <b>{gov['ai_dd']:.1f}%</b>\n"
                f"• Readiness: <code>{gov['badge']}</code>"
            )
        else:
            lines.append(f"• Readiness: <code>{gov['badge']}</code>")

        lines.append("<i>Filter: /autopsy vst | /autopsy manual | /autopsy PB | /autopsy vst RB</i>")

    if shadows:
        window_beats, window_matches = 0, []
        for tr in closed:
            t_start = _parse_ts_ms(tr.get("timestamp_utc", ""))
            t_end = _parse_ts_ms(tr.get("exit_time_utc", "")) or (t_start + 900_000)
            tr_r = _f(tr.get("r_multiple"))
            peers = [
                s for s in shadows
                if (t_start - 900_000) <= _parse_ts_ms(s.get("timestamp_utc", "")) <= t_end
            ]
            if peers:
                best_p = max(peers, key=lambda x: _f(x.get("r_multiple")))
                worst_p = min(peers, key=lambda x: _f(x.get("r_multiple")))
                bp_r, wp_r = _f(best_p.get("r_multiple")), _f(worst_p.get("r_multiple"))
                if bp_r > tr_r:
                    window_beats += 1
                window_matches.append(
                    f"• Taken {html.escape(str(tr['trigger']))} ({tr_r:+.2f}R) vs. Best {html.escape(str(best_p['trigger']))} ({bp_r:+.2f}R) / Worst {html.escape(str(worst_p['trigger']))} ({wp_r:+.2f}R)"
                )

        best_sh = max(shadows, key=lambda x: _f(x.get("r_multiple")))
        worst_sh = min(shadows, key=lambda x: _f(x.get("r_multiple")))
        lines.append(
            f"\n👻 <b>Shadow Signals ({len(shadows)} closed):</b>\n"
            f"• Overall Best: <b>{html.escape(str(best_sh['trigger']))}</b> ({_f(best_sh.get('r_multiple')):+.2f}R)\n"
            f"• Overall Worst: <b>{html.escape(str(worst_sh['trigger']))}</b> ({_f(worst_sh.get('r_multiple')):+.2f}R)"
        )
        if window_matches:
            lines.append(f"\n⚖️ <b>Same-Window Taken vs. Shadow</b> (outperformed {window_beats}/{len(window_matches)}x):")
            lines.extend(window_matches[-3:])

    return "\n".join(lines)


def compute_session_heatmap(mode_filter: str | None = None, symbol_filter: str | None = None) -> str:
    mf = (mode_filter or "all").lower()
    sym_lbl = str(symbol_filter).upper().strip() if symbol_filter and str(symbol_filter).lower() != "all" else ""
    lbl = f"{mf.upper()} | {sym_lbl}" if sym_lbl else mf.upper()
    closed = [
        r for r in _read_rows(TRADES_FILE)
        if r.get("status") != "OPEN" and _match_mode(r, mf) and _match_symbol(r, symbol_filter)
    ]
    if not closed:
        return f"🕒 <b>Session Heatmap ({lbl}):</b> No closed trades yet."
    sessions = {"Asia (00-08 UTC)": [], "London (08-16 UTC)": [], "NY (16-24 UTC)": []}
    for r in closed:
        try:
            ts = r["timestamp_utc"]
            hr = int(ts.split("T")[1].split(":")[0]) if "T" in ts else int(ts.split(" ")[1].split(":")[0])
            key = "Asia (00-08 UTC)" if hr < 8 else ("London (08-16 UTC)" if hr < 16 else "NY (16-24 UTC)")
            sessions[key].append(_f(r.get("r_multiple")))
        except Exception:
            continue
    lines = [f"🕒 <b>Session Win-Rate Heatmap — {lbl}</b>"]
    for name, rs in sessions.items():
        if not rs:
            lines.append(f"• {name}: 0 trades")
            continue
        wr = sum(1 for x in rs if x > 0) / len(rs) * 100
        lines.append(f"• <b>{name}</b>: {len(rs)} trades | {wr:.0f}% WR | {sum(rs):+.2f}R")
    return "\n".join(lines)
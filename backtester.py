import numpy as np
import pandas as pd
import indicators
import market_specs
import regime
import strategies
import strategy_registry


def _align_htf(ts_15m: np.ndarray, htf_df: pd.DataFrame, htf_bar_ms: int, entry_bar_ms: int = 900_000) -> list[dict]:
    htf_close_ts = htf_df["ts"].to_numpy(dtype=np.int64) + htf_bar_ms
    entry_close_ts = ts_15m + entry_bar_ms
    idx = np.searchsorted(htf_close_ts, entry_close_ts, side="right") - 1
    out = []
    for i in idx:
        if i < 0:
            out.append({"dir": 0, "rsi": 50.0, "adx": 0.0, "above_fast": False, "below_fast": False})
        else:
            row = htf_df.iloc[i]
            out.append({
                "dir": int(row["dir"]), "rsi": float(row["rsi"]), "adx": float(row["adx"]),
                "above_fast": bool(row["above_fast"]), "below_fast": bool(row["below_fast"]),
            })
    return out


def _precompute_avwaps(df: pd.DataFrame, lb50: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(df)
    hlc3 = ((df["high"] + df["low"] + df["close"]) / 3.0).to_numpy()
    vol, lows, highs = df["volume"].to_numpy(), df["low"].to_numpy(), df["high"].to_numpy()
    roll_lo = df["low"].rolling(lb50, min_periods=1).min().to_numpy()
    roll_hi = df["high"].rolling(lb50, min_periods=1).max().to_numpy()
    av_l, av_s = np.full(n, np.nan), np.full(n, np.nan)
    pv_l = v_l = pv_s = v_s = 0.0
    for i in range(n):
        if lows[i] <= roll_lo[i]:
            pv_l, v_l = hlc3[i] * vol[i], vol[i]
        else:
            pv_l += hlc3[i] * vol[i]
            v_l += vol[i]
        av_l[i] = pv_l / v_l if v_l > 0 else np.nan
        if highs[i] >= roll_hi[i]:
            pv_s, v_s = hlc3[i] * vol[i], vol[i]
        else:
            pv_s += hlc3[i] * vol[i]
            v_s += vol[i]
        av_s[i] = pv_s / v_s if v_s > 0 else np.nan
    return av_l, av_s


def _linreg_end(arr: np.ndarray) -> float:
    slope, intercept = np.polyfit(np.arange(len(arr)), arr, 1)
    return float(slope * (len(arr) - 1) + intercept)


def run_backtest(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    config: dict,
    df_btc_1h: pd.DataFrame | None = None,
    df_btc_15m: pd.DataFrame | None = None,
) -> dict:
    strat = config.get("strategy", {})
    risk = config.get("risk", {})
    shock_cfg = config.get("shock_and_ai", {})
    reg_cfg = config.get("regime", {})
    exec_cfg = config.get("execution", {})
    strat_name = strategies.resolve_strategy_name(config)
    ec_cfg = strategies.get_early_cfg(config)

    htf_fast, htf_slow = strat.get("htf_fast", 20), strat.get("htf_slow", 50)
    exec_tf = str(config.get("exec_tf") or strat.get("exec_tf") or "15m").lower().strip()
    if exec_tf == "4h":
        entry_bar_ms, htf1_bar_ms, htf2_bar_ms, btc_bar_ms, reg_bar_ms = (
            14_400_000, 86_400_000, 86_400_000, 86_400_000, 14_400_000
        )
    elif exec_tf == "1h":
        entry_bar_ms, htf1_bar_ms, htf2_bar_ms, btc_bar_ms, reg_bar_ms = (
            3_600_000, 14_400_000, 86_400_000, 14_400_000, 14_400_000
        )
    else:
        entry_bar_ms, htf1_bar_ms, htf2_bar_ms, btc_bar_ms, reg_bar_ms = (
            900_000, 3_600_000, 14_400_000, 3_600_000, 14_400_000
        )

    ts_15m = df_15m["ts"].to_numpy(dtype=np.int64)
    ctx1_list = _align_htf(ts_15m, indicators.compute_htf_series(df_1h, htf_fast, htf_slow), htf1_bar_ms, entry_bar_ms=entry_bar_ms)
    ctx2_list = _align_htf(ts_15m, indicators.compute_htf_series(df_4h, htf_fast, htf_slow), htf2_bar_ms, entry_bar_ms=entry_bar_ms)
    btc_list = (
        _align_htf(ts_15m, indicators.compute_htf_series(df_btc_1h, htf_fast, htf_slow), btc_bar_ms, entry_bar_ms=entry_bar_ms)
        if df_btc_1h is not None
        else [{"dir": 0}] * len(df_15m)
    )

    # Zero-lookahead 4h Regime State Machine ("TREND" / "CHOP")
    chop_mode = reg_cfg.get("chop_mode", "off")  # "off" | "pause" | "half_size" | "profile"
    chop_risk_mult = float(reg_cfg.get("chop_risk_mult", 0.5))
    chop_overrides = reg_cfg.get("chop_overrides", {})
    if exec_tf == "4h":
        df_reg_4h = df_15m
        reg_states, _, _ = regime.align_regime_to_15m(
            ts_15m, df_reg_4h, reg_cfg, bar_15m_ms=entry_bar_ms, bar_4h_ms=reg_bar_ms
        )
    elif exec_tf == "1h":
        df_reg_4h = df_1h if (df_1h is not None and not df_1h.empty) else df_4h
        reg_states, _, _ = regime.align_regime_to_15m(
            ts_15m, df_reg_4h, reg_cfg, bar_15m_ms=entry_bar_ms, bar_4h_ms=reg_bar_ms
        )
    else:
        df_reg_4h = df_4h
        reg_states, _, _ = regime.align_regime_to_15m(ts_15m, df_reg_4h, reg_cfg)

    # Dynamic BingX contract specs & live API commission rates
    sym = config.get("symbols", ["SOL-USDT"])[0]
    spec = market_specs.get_contract_spec(sym)
    mintick = float(spec.get("mintick", risk.get("mintick", 0.001)))
    min_qty = float(spec.get("min_qty", 0.04))

    taker_fee_pct = float(risk.get("fee_pct_side", 0.05))
    maker_fee_pct = float(risk.get("maker_fee_pct", 0.02))
    if risk.get("use_live_commission_rate", True):
        live_comm = market_specs.get_live_commission_rates(exec_cfg.get("mode", "live"))
        taker_fee_pct = float(live_comm["taker_pct"])
        maker_fee_pct = float(live_comm["maker_pct"])

    maker_tp = bool(risk.get("maker_tp", False))
    fee_pct = taker_fee_pct / 100.0
    tp_fee_pct = (maker_fee_pct if maker_tp else taker_fee_pct) / 100.0
    fee_usd = float(risk.get("fee_usd_side", 0.0))
    slip_ticks = int(risk.get("slip_ticks", 3))
    slip_px = slip_ticks * mintick
    tp_slip_px = 0.0 if maker_tp else slip_px

    c, o = df_15m["close"].to_numpy(), df_15m["open"].to_numpy()
    h, l, v = df_15m["high"].to_numpy(), df_15m["low"].to_numpy(), df_15m["volume"].to_numpy()

    emaF = indicators.ema(df_15m["close"], strat.get("ema_fast", 21)).to_numpy()
    emaM = indicators.ema(df_15m["close"], strat.get("ema_mid", 50)).to_numpy()
    emaS = indicators.ema(df_15m["close"], strat.get("ema_slow", 200)).to_numpy()
    rsi15 = indicators.rsi(df_15m["close"], 14).to_numpy()
    atr15 = indicators.atr(df_15m, 14).to_numpy()
    chop15 = indicators.choppiness(df_15m, 14).to_numpy()
    diP, diM, adx15 = indicators.dmi_adx(df_15m, 14)
    diP, diM, adx15 = diP.to_numpy(), diM.to_numpy(), adx15.to_numpy()
    volMA = df_15m["volume"].rolling(20).mean().to_numpy()
    macdL = (indicators.ema(df_15m["close"], 12) - indicators.ema(df_15m["close"], 26)).to_numpy()
    macdSg = indicators.ema(pd.Series(macdL), 9).to_numpy()
    stDir = indicators.supertrend_dir(df_15m, 3.0, 10).to_numpy()
    bbBasis = df_15m["close"].rolling(20).mean().to_numpy()
    bbDev = (2.0 * df_15m["close"].rolling(20).std(ddof=0)).to_numpy()
    bbUp, bbLo = bbBasis + bbDev, bbBasis - bbDev
    kcMid = indicators.ema(df_15m["close"], 20).to_numpy()
    kcAtr = indicators.atr(df_15m, 20).to_numpy()
    sqzOn = (bbLo > kcMid - 1.5 * kcAtr) & (bbUp < kcMid + 1.5 * kcAtr)
    mid_donch = ((df_15m["high"].rolling(20).max() + df_15m["low"].rolling(20).min()) / 2.0).to_numpy()
    sqz_src = c - (mid_donch + bbBasis) / 2.0

    last_ph, last_pl = indicators.pivot_levels(df_15m, 5, 5)
    lb50, lb100 = strat.get("lb50", 50), strat.get("lb100", 100)
    roll_lo50 = df_15m["low"].rolling(lb50).min().to_numpy()
    roll_hi50 = df_15m["high"].rolling(lb50).max().to_numpy()
    avwapL, avwapS = _precompute_avwaps(df_15m, lb50)
    lr_weights = np.arange(lb100, dtype=float) - (lb100 - 1) / 2.0

    base_enabled = set(strat.get("enabled_triggers", ["PB", "BO", "ST", "MC", "RB", "SW"]))
    chop_enabled = set(chop_overrides.get("enabled_triggers", list(base_enabled)))
    min_score = strat.get("min_score", 6)
    mtf_mode, btc_mode = strat.get("mtf_mode", "Strict"), strat.get("btc_mode", "Off")
    mem_bars, max_chase_atr = strat.get("mem_bars", 2), strat.get("max_chase_atr", 1.0)
    htf_rsi_max = strat.get("htf_rsi_max", 75.0)
    rsi_max_l, rsi_min_s = strat.get("rsi_max_l", 70.0), strat.get("rsi_min_s", 30.0)
    adx_min, bo_vol_mult = strat.get("adx_min", 20.0), strat.get("bo_vol_mult", 1.3)
    sqz_min_bars, rev_lookback = strat.get("sqz_min_bars", 6), strat.get("rev_lookback", 20)
    room_atr = strat.get("room_atr", 1.5)
    atr_lo, base_atr_hi = strat.get("atr_rank_lo", 5.0), strat.get("atr_rank_hi", 95.0)
    chop_max = strat.get("chop_max", 0.0)
    stop_mode, sl_mult, swing_len = strat.get("stop_mode", "Swing"), strat.get("sl_mult", 1.5), strat.get("swing_len", 10)
    min_stop_atr, max_stop_atr = strat.get("min_stop_atr", 1.0), strat.get("max_stop_atr", 3.0)

    init_cap = float(risk.get("initial_capital", 50.0))
    equity = peak_eq = peak_float_eq = init_cap
    max_dd_usd = max_dd_pct = 0.0
    max_eq_dd_usd = max_eq_dd_pct = 0.0
    total_fees = 0.0

    sizing_mode = risk.get("sizing_mode", "fixed")  # "fixed" | "percent"
    risk_pct = float(risk.get("risk_pct", 3.0))
    margin_pct = float(risk.get("margin_pct", 60.0))
    margin_usd, leverage = float(risk.get("margin_usd", 30.0)), float(risk.get("leverage", 10))
    risk_target, rev_size_mult = float(risk.get("risk_usd", 3.0)), float(risk.get("rev_size_mult", 0.5))
    allow_long, allow_short = risk.get("allow_long", True), risk.get("allow_short", True)
    max_open = int(risk.get("max_open_trades", 2))
    allow_pyramid, pyramid_min_r = risk.get("allow_pyramid", True), float(risk.get("pyramid_min_r", 0.8))
    allow_opp_rb = risk.get("allow_opp_rb", True)
    anti_tilt = risk.get("anti_tilt", True)
    anti_tilt_losses = int(risk.get("anti_tilt_losses", 2))
    anti_tilt_mult = float(risk.get("anti_tilt_mult", 0.5))
    fixed_mode = risk.get("exit_mode", "Fixed R:R") == "Fixed R:R"
    base_rr_fixed, be_at_r = float(risk.get("rr_fixed", 2.0)), float(risk.get("be_at_r", 0.0))
    tp1_r, tp2_r = float(risk.get("tp1_r", 1.0)), float(risk.get("tp2_r", 2.5))
    tp1_pct, be_buf = float(risk.get("tp1_pct", 60)) / 100.0, float(risk.get("be_buf", 0.1)) / 100.0
    trail_mult = float(risk.get("trail_mult", 2.0))
    max_stop_pct, liq_safety = float(risk.get("max_stop_pct", 2.0)), float(risk.get("liq_safety", 0.5))
    use_cost, max_cost_pct = risk.get("use_cost_filter", True), float(risk.get("max_cost_pct", 40.0))
    cd_win, cd_loss, cd_loss_opp = int(risk.get("cd_win", 2)), int(risk.get("cd_loss", 5)), int(risk.get("cd_loss_opp", 2))
    max_bars = int(risk.get("max_bars", 96))

    shock_enabled = shock_cfg.get("enabled", True)
    shock_atr_mult = float(shock_cfg.get("shock_atr_mult", 3.0))
    shock_vol_mult = float(shock_cfg.get("shock_vol_mult", 3.0))
    shock_pause_bars = int(shock_cfg.get("shock_pause_bars", 2))

    open_positions: list[dict] = []
    pending_ec: dict | None = None
    last_exit_i, last_exit_side, last_was_loss = -1000, None, False
    consec_losses = 0
    shock_pause_until_i = -1
    mem = {"LONG": None, "SHORT": None}
    trades = []
    signals_total = 0
    signals_filled = 0
    signals_min_qty = 0
    signals_gap_skip = 0
    autopsy_tags = {"CLEAN_TP": 0, "LEFT_MONEY": 0, "WICK_OUT_STOP_HUNT": 0, "NEAR_MISS_TP": 0, "WRONG_DIRECTION": 0}
    blk = {
        "In trade": 0, "Vol/chop": 0, "Regime Chop": 0, "Shock pause": 0, "Cooldown": 0,
        "Score": 0, "MTF": 0, "TF1 RSI": 0, "BTC": 0, "Stop wide": 0, "Cost": 0,
        "MinQty": 0, "PASSED": 0, "Range/Side": 0,
        "Speed Filter": 0, "ALT/BTC RS": 0, "Regime Filter": 0, "FeeGate": 0, "TTL Expired": 0,
    }

    n_bars = len(df_15m)
    start_i = max(210, lb100 + 2)
    chop_bars_seen = 0
    eval_bars_seen = 0

    ec_signals: list[dict | None] | None = None
    rs_long_ok = np.ones(n_bars, dtype=bool)
    rs_short_ok = np.ones(n_bars, dtype=bool)
    if strat_name in ("early_ifvg", "squeeze_ignition", "two_brain"):
        ec_brain = strat_name if strat_name in ("early_ifvg", "squeeze_ignition") else str(ec_cfg["early_brain"]).lower()
        if ec_brain == "early_ifvg":
            ec_signals = strategies.generate_early_ifvg_signals(df_15m, config, atr15=atr15, start_i=start_i)
        elif ec_brain == "squeeze_ignition":
            ec_signals = strategies.generate_squeeze_ignition_signals(
                df_15m, config, atr15=atr15, sqz_on=sqzOn, vol_ma=volMA, start_i=start_i
            )
        else:
            raise ValueError(f"Unknown early_brain '{ec_brain}'")
        if str(ec_cfg["rs_btc_mode"]).lower() == "confirm":
            rs_long_ok, rs_short_ok = strategies.align_btc_15m_rs(
                ts_15m,
                c,
                df_btc_15m,
                rs_lookback=int(ec_cfg["rs_lookback"]),
                symbol=sym,
                btc_symbol=config.get("btc_symbol", "BTC-USDT"),
            )
    elif strat_name != "v6.1":
        # Track-1 donchian_trend, Track-2 custom plugins, and Track-3 ephemeral:<id> playbooks
        htf_bias = np.array([int(x.get("dir", 0)) for x in ctx2_list], dtype=np.int64)
        if not np.any(htf_bias):
            htf_bias = np.array([int(x.get("dir", 0)) for x in ctx1_list], dtype=np.int64)
        htf_adx = np.array([float(x.get("adx", 0.0)) for x in ctx2_list], dtype=np.float64)
        if not np.any(htf_adx > 0):
            htf_adx = np.array([float(x.get("adx", 0.0)) for x in ctx1_list], dtype=np.float64)
        if strat_name.startswith("ephemeral:"):
            import ephemeral_engine
            pb_id = strat_name.split(":", 1)[1].strip()
            pb_obj = config.get("_ephemeral_playbook") or ephemeral_engine.load_playbook(pb_id)
            ec_signals = ephemeral_engine.generate_playbook_signals(
                df_15m,
                pb_obj,
                htf_bias=htf_bias,
                htf_adx=htf_adx,
                taker_fee_pct=taker_fee_pct,
                maker_fee_pct=maker_fee_pct,
                maker_tp=maker_tp,
            )
        else:
            meta = strategy_registry.get_strategy_meta(strat_name)
            merged_p = dict(meta.get("default_params") or {})
            merged_p.update({k: v for k, v in strat.items() if k != "name"})
            merged_p.update(ec_cfg)
            ec_signals = strategy_registry.generate_strategy_signals_for_backtest(
                strat_name,
                df_15m,
                params=merged_p,
                htf_bias=htf_bias,
                taker_fee_pct=taker_fee_pct,
                maker_fee_pct=maker_fee_pct,
                maker_tp=maker_tp,
            )

    def _compute_qty(dist_val: float, px_val: float, is_rev_flag: bool, reg_mult: float) -> float:
        if sizing_mode == "percent":
            eff_r_usd = max(equity, 1.0) * (risk_pct / 100.0)
            eff_m_usd = max(equity, 1.0) * (margin_pct / 100.0)
        else:
            eff_r_usd = risk_target
            eff_m_usd = min(margin_usd, max(equity, 1.0))
        tilt_m = anti_tilt_mult if (anti_tilt and consec_losses >= anti_tilt_losses) else 1.0
        return min(eff_r_usd / dist_val, eff_m_usd * leverage / px_val) * (rev_size_mult if is_rev_flag else 1.0) * tilt_m * reg_mult

    for i in range(start_i, n_bars):
        eval_bars_seen += 1
        # 0. Fill queued Early Catcher entries (taker on next bar open, or maker_retest limit touch)
        if pending_ec is not None:
            if i > pending_ec["expires_i"] or len(open_positions) >= max_open:
                if i > pending_ec["expires_i"]:
                    blk["TTL Expired"] += 1
                pending_ec = None
            else:
                p_side = pending_ec["side"]
                p_long = p_side == "LONG"
                p_sgn = 1 if p_long else -1
                p_sl = pending_ec["sl"]
                p_mode = pending_ec["entry_mode"]
                fill_px = None
                if p_mode == "taker":
                    # Next bar open entry (skip if price gapped past SL)
                    if (p_long and o[i] > p_sl) or ((not p_long) and o[i] < p_sl):
                        fill_px = float(o[i])
                    else:
                        signals_gap_skip += 1
                        pending_ec = None
                else:
                    lim = float(pending_ec["limit_px"])
                    pen_pct = max(0.0, float(ec_cfg.get("maker_fill_penetration_pct", 0.0)))
                    req_px = lim * (1.0 - pen_pct / 100.0) if p_long else lim * (1.0 + pen_pct / 100.0)
                    touched = (p_long and l[i] <= req_px) or ((not p_long) and h[i] >= req_px)
                    if touched:
                        fill_px = lim

                if fill_px is not None:
                    p_dist = abs(fill_px - p_sl)
                    if p_dist > 0.0:
                        p_qty = _compute_qty(p_dist, fill_px, pending_ec.get("is_rev", False), 1.0)
                        if p_qty >= min_qty:
                            signals_filled += 1
                            blk["PASSED"] += 1
                            is_mk = p_mode == "maker_retest"
                            open_positions.append({
                                "brain": pending_ec["brain"],
                                "side": p_side,
                                "trig": pending_ec["trig"],
                                "entry_i": i,
                                "entry": fill_px,
                                "dist": p_dist,
                                "sl": p_sl,
                                "tp1": fill_px + p_sgn * p_dist * pending_ec["rr_fixed"],
                                "tp2": fill_px + p_sgn * p_dist * pending_ec["rr_fixed"],
                                "qty": p_qty,
                                "risk_usd": p_qty * p_dist,
                                "tp1_done": False,
                                "be_done": False,
                                "mfe_r": 0.0,
                                "mae_r": 0.0,
                                "fixed_mode": True,
                                "entry_fee_pct": (maker_fee_pct / 100.0) if is_mk else fee_pct,
                                "entry_slip_px": 0.0 if is_mk else slip_px,
                                "time_stop_bars": pending_ec["time_stop_bars"],
                                "opened_at_open": not is_mk,
                                "just_opened_retest": is_mk,
                            })
                        else:
                            blk["MinQty"] += 1
                            signals_min_qty += 1
                    pending_ec = None

        # 1. Manage open positions (always active even if regime flips)
        still_open = []
        for pos in open_positions:
            side = pos["side"]
            is_long = side == "LONG"
            pos_fixed = pos.get("fixed_mode", fixed_mode)
            retest_fill_bar = bool(pos.get("just_opened_retest", False))
            if retest_fill_bar:
                pos["just_opened_retest"] = False

            fav = (h[i] - pos["entry"]) / pos["dist"] if is_long else (pos["entry"] - l[i]) / pos["dist"]
            adv = (pos["entry"] - l[i]) / pos["dist"] if is_long else (h[i] - pos["entry"]) / pos["dist"]
            pos["mfe_r"], pos["mae_r"] = max(pos["mfe_r"], fav), max(pos["mae_r"], adv)

            outcome, exit_px = None, None
            if pos_fixed:
                if is_long:
                    if l[i] <= pos["sl"]:
                        outcome, exit_px = ("BE" if pos["be_done"] else "SL"), pos["sl"]
                    elif (not retest_fill_bar) and h[i] >= pos["tp2"]:
                        outcome, exit_px = "TP", pos["tp2"]
                    elif (not retest_fill_bar) and be_at_r > 0 and not pos["be_done"] and h[i] >= pos["entry"] + pos["dist"] * be_at_r:
                        pos["be_done"], pos["sl"] = True, max(pos["sl"], pos["entry"] * (1 + be_buf))
                else:
                    if h[i] >= pos["sl"]:
                        outcome, exit_px = ("BE" if pos["be_done"] else "SL"), pos["sl"]
                    elif (not retest_fill_bar) and l[i] <= pos["tp2"]:
                        outcome, exit_px = "TP", pos["tp2"]
                    elif (not retest_fill_bar) and be_at_r > 0 and not pos["be_done"] and l[i] <= pos["entry"] - pos["dist"] * be_at_r:
                        pos["be_done"], pos["sl"] = True, min(pos["sl"], pos["entry"] * (1 - be_buf))
            else:
                if is_long:
                    if l[i] <= pos["sl"]:
                        outcome, exit_px = ("BE" if pos["tp1_done"] else "SL"), pos["sl"]
                    elif not pos["tp1_done"] and h[i] >= pos["tp1"]:
                        pos["tp1_done"], pos["sl"] = True, max(pos["sl"], pos["entry"] * (1 + be_buf))
                    if outcome is None and h[i] >= pos["tp2"]:
                        outcome, exit_px = "TP2", pos["tp2"]
                    elif outcome is None and pos["tp1_done"] and trail_mult > 0:
                        pos["sl"] = max(pos["sl"], pos["entry"] * (1 + be_buf), c[i] - atr15[i] * trail_mult)
                else:
                    if h[i] >= pos["sl"]:
                        outcome, exit_px = ("BE" if pos["tp1_done"] else "SL"), pos["sl"]
                    elif not pos["tp1_done"] and l[i] <= pos["tp1"]:
                        pos["tp1_done"], pos["sl"] = True, min(pos["sl"], pos["entry"] * (1 - be_buf))
                    if outcome is None and l[i] <= pos["tp2"]:
                        outcome, exit_px = "TP2", pos["tp2"]
                    elif outcome is None and pos["tp1_done"] and trail_mult > 0:
                        pos["sl"] = min(pos["sl"], pos["entry"] * (1 - be_buf), c[i] + atr15[i] * trail_mult)

            ts_lim = pos.get("time_stop_bars")
            if ts_lim is not None:
                bars_held_pos = (i - pos["entry_i"] + 1) if pos.get("opened_at_open") else (i - pos["entry_i"])
                if outcome is None and ts_lim > 0 and bars_held_pos >= ts_lim:
                    outcome, exit_px = "TIME", c[i]
            elif outcome is None and max_bars > 0 and (i - pos["entry_i"]) >= max_bars:
                outcome, exit_px = "TIME", c[i]

            if outcome is not None:
                sgn = 1 if is_long else -1
                e_fee_pct = pos.get("entry_fee_pct", fee_pct)
                e_slip_px = pos.get("entry_slip_px", slip_px)
                entry_fee = pos["qty"] * pos["entry"] * e_fee_pct + fee_usd + e_slip_px * pos["qty"]
                if not pos_fixed and pos["tp1_done"]:
                    q1 = pos["qty"] * tp1_pct
                    q2 = pos["qty"] * (1.0 - tp1_pct)
                    gross = sgn * ((pos["tp1"] - pos["entry"]) * q1 + (exit_px - pos["entry"]) * q2)
                    tp1_fee = q1 * pos["tp1"] * tp_fee_pct + fee_usd + tp_slip_px * q1
                    rem_tp = outcome == "TP2"
                    rem_fee = q2 * exit_px * (tp_fee_pct if rem_tp else fee_pct) + fee_usd + (tp_slip_px if rem_tp else slip_px) * q2
                    fees = entry_fee + tp1_fee + rem_fee
                else:
                    gross = sgn * (exit_px - pos["entry"]) * pos["qty"]
                    is_tp = outcome in ("TP", "TP2")
                    ex_fee = pos["qty"] * exit_px * (tp_fee_pct if is_tp else fee_pct) + fee_usd + (tp_slip_px if is_tp else slip_px) * pos["qty"]
                    fees = entry_fee + ex_fee

                net = gross - fees
                total_fees += fees
                equity += net
                peak_eq = max(peak_eq, equity)
                peak_float_eq = max(peak_float_eq, equity)
                dd_u = peak_eq - equity
                dd_p = (dd_u / max(peak_eq, 1.0)) * 100.0
                if dd_u > max_dd_usd:
                    max_dd_usd = dd_u
                if dd_p > max_dd_pct:
                    max_dd_pct = dd_p
                eq_dd_closed_u = max(0.0, peak_float_eq - equity)
                eq_dd_closed_p = (eq_dd_closed_u / max(peak_float_eq, 1.0)) * 100.0
                if eq_dd_closed_u > max_eq_dd_usd:
                    max_eq_dd_usd = eq_dd_closed_u
                if eq_dd_closed_p > max_eq_dd_pct:
                    max_eq_dd_pct = eq_dd_closed_p

                post_hi, post_lo = h[i + 1 : min(n_bars, i + 17)], l[i + 1 : min(n_bars, i + 17)]
                if "TP" in outcome:
                    extra_r = (
                        ((post_hi.max() - pos["tp2"]) / pos["dist"] if is_long else (pos["tp2"] - post_lo.min()) / pos["dist"])
                        if len(post_hi) else 0.0
                    )
                    autopsy_tags["LEFT_MONEY" if extra_r >= 1.0 else "CLEAN_TP"] += 1
                elif outcome == "SL":
                    wick_tp = bool((np.any(post_hi >= pos["tp2"]) if is_long else np.any(post_lo <= pos["tp2"])) if len(post_hi) else False)
                    if wick_tp:
                        autopsy_tags["WICK_OUT_STOP_HUNT"] += 1
                    elif pos["mfe_r"] >= 1.2:
                        autopsy_tags["NEAR_MISS_TP"] += 1
                    else:
                        autopsy_tags["WRONG_DIRECTION"] += 1

                r_val = net / pos["risk_usd"] if pos["risk_usd"] > 0 else 0.0
                ei = pos["entry_i"]
                off = 0 if pos.get("opened_at_open") else 1
                idx_1b = ei + off
                idx_3b = ei + off + 2
                adv_1b = (sgn * (c[idx_1b] - pos["entry"]) / pos["dist"]) if (idx_1b < n_bars) else None
                adv_3b = (sgn * (c[idx_3b] - pos["entry"]) / pos["dist"]) if (idx_3b < n_bars) else None
                trades.append({
                    "brain": pos.get("brain", "v6.1"),
                    "side": side, "trig": pos["trig"], "pnl": net, "r": r_val,
                    "mfe_r": pos["mfe_r"], "adv_1b": adv_1b, "adv_3b": adv_3b,
                })
                last_exit_i, last_exit_side, last_was_loss = i, side, net < 0
                consec_losses = (consec_losses + 1) if net < 0 else (0 if net > 0 else consec_losses)
            else:
                still_open.append(pos)
        open_positions = still_open

        # Track intrabar worst-case floating equity drawdown while trades remain open
        if open_positions:
            worst_float = 0.0
            close_float = 0.0
            for pos in open_positions:
                is_long = pos["side"] == "LONG"
                sgn = 1 if is_long else -1
                worst_px = l[i] if is_long else h[i]
                pos_fixed = pos.get("fixed_mode", fixed_mode)
                if not pos_fixed and pos["tp1_done"]:
                    q1 = pos["qty"] * tp1_pct
                    q2 = pos["qty"] * (1.0 - tp1_pct)
                    tp1_net = sgn * (pos["tp1"] - pos["entry"]) * q1 - (q1 * pos["tp1"] * tp_fee_pct + fee_usd + tp_slip_px * q1)
                    worst_float += tp1_net + sgn * (worst_px - pos["entry"]) * q2
                    close_float += tp1_net + sgn * (c[i] - pos["entry"]) * q2
                else:
                    worst_float += sgn * (worst_px - pos["entry"]) * pos["qty"]
                    close_float += sgn * (c[i] - pos["entry"]) * pos["qty"]
            worst_eq = equity + worst_float
            eq_dd_u = max(0.0, peak_float_eq - worst_eq)
            eq_dd_p = (eq_dd_u / max(peak_float_eq, 1.0)) * 100.0
            if eq_dd_u > max_eq_dd_usd:
                max_eq_dd_usd = eq_dd_u
            if eq_dd_p > max_eq_dd_pct:
                max_eq_dd_pct = eq_dd_p
            peak_float_eq = max(peak_float_eq, equity + close_float)

        # 2. Volatility Shock Tripwire
        a = atr15[i]
        v_ma = volMA[i] if (not np.isnan(volMA[i]) and volMA[i] > 0) else 1.0
        vol_mult = v[i] / v_ma
        range_atr = (h[i] - l[i]) / max(a, 1e-6)
        if shock_enabled and (range_atr >= shock_atr_mult or vol_mult >= shock_vol_mult):
            shock_pause_until_i = max(shock_pause_until_i, i + shock_pause_bars)

        # 3. 4h Regime Routing & Pluggable Brain Selection
        is_chop = (chop_mode != "off") and (reg_states[i] == "CHOP")
        if reg_states[i] == "CHOP":
            chop_bars_seen += 1

        if strat_name == "v6.1":
            run_v61, run_ec = True, False
        elif strat_name == "two_brain":  # v6.1 in 4h TREND, Early Catcher in 4h CHOP
            if reg_states[i] == "TREND":
                run_v61, run_ec = True, False
                if pending_ec is not None:
                    pending_ec = None
            else:
                run_v61, run_ec = False, True
                mem["LONG"] = mem["SHORT"] = None
        else:
            run_v61, run_ec = False, True

        if run_ec and ec_signals is not None:
            ec_sig = ec_signals[i]
            if ec_sig is None:
                continue
            ec_reg_f = str(ec_cfg["regime_filter"]).lower()
            if ec_reg_f == "chop_only" and reg_states[i] != "CHOP":
                blk["Regime Filter"] += 1
                continue
            if ec_reg_f == "trend_only" and reg_states[i] != "TREND":
                blk["Regime Filter"] += 1
                continue
            if ec_cfg["speed_filter_on"] and not strategies.check_speed_filter(
                ec_sig["side"], i, c, float(a), float(ec_cfg["speed_atr_mult"])
            ):
                blk["Speed Filter"] += 1
                continue
            if str(ec_cfg["rs_btc_mode"]).lower() == "confirm":
                if (ec_sig["side"] == "LONG" and not rs_long_ok[i]) or (
                    ec_sig["side"] == "SHORT" and not rs_short_ok[i]
                ):
                    blk["ALT/BTC RS"] += 1
                    continue
            if open_positions:
                if len(open_positions) >= max_open:
                    blk["In trade"] += 1
                    continue
                same_s = [p for p in open_positions if p["side"] == ec_sig["side"]]
                if same_s or len(open_positions) > 0:
                    blk["In trade"] += 1
                    continue
            cd_req_ec = (cd_loss if ec_sig["side"] == last_exit_side else cd_loss_opp) if last_was_loss else cd_win
            if i - last_exit_i < cd_req_ec:
                blk["Cooldown"] += 1
                continue
            # Hard Fee-to-Risk Gate: (entry_fee_pct + exit_fee_pct) / sl_dist_pct <= max_fee_to_r_pct
            e_mode = ec_sig["entry_mode"]
            ref_entry = float(ec_sig["limit_px"]) if e_mode == "maker_retest" else float(c[i])
            sl_px_ec = float(ec_sig["sl"])
            sl_dist_pct = abs(ref_entry - sl_px_ec) / max(ref_entry, 1e-9) * 100.0
            e_fee_p = maker_fee_pct if e_mode == "maker_retest" else taker_fee_pct
            x_fee_p = maker_fee_pct if maker_tp else taker_fee_pct
            fee_to_r = (e_fee_p + x_fee_p) / max(sl_dist_pct, 1e-9)
            max_f2r = float(ec_sig.get("max_fee_to_r_pct", 0.10))
            if max_f2r > 0 and fee_to_r > max_f2r + 1e-9:
                blk["FeeGate"] += 1
                continue
            if i + 1 >= n_bars:
                continue
            signals_total += 1
            ttl = 1 if e_mode == "taker" else max(1, int(ec_sig["retest_ttl_bars"]))
            pending_ec = {
                "brain": ec_sig["brain"],
                "side": ec_sig["side"],
                "trig": ec_sig["trig"],
                "sl": sl_px_ec,
                "rr_fixed": float(ec_sig["rr_fixed"]),
                "time_stop_bars": int(ec_sig["time_stop_bars"]),
                "entry_mode": e_mode,
                "limit_px": float(ec_sig["limit_px"]),
                "expires_i": i + ttl,
                "is_rev": bool(ec_sig.get("is_rev", False)),
            }
            continue

        if not run_v61:
            continue

        bar_triggers = base_enabled
        bar_rr = base_rr_fixed
        bar_atr_hi = base_atr_hi
        regime_risk_mult = 1.0

        if is_chop and chop_mode == "half_size":
            regime_risk_mult = chop_risk_mult
        elif is_chop and chop_mode == "profile":
            bar_triggers = chop_enabled
            bar_rr = float(chop_overrides.get("rr_fixed", base_rr_fixed))
            bar_atr_hi = float(chop_overrides.get("atr_rank_hi", base_atr_hi))
            regime_risk_mult = chop_risk_mult

        # 4. Trigger Evaluation
        hi50p, lo50p = h[i - lb50 : i].max(), l[i - lb50 : i].min()
        hi20p, lo20p = h[i - 20 : i].max(), l[i - 20 : i].min()
        t1L = (c[i - 1] <= emaF[i - 1] and c[i] > emaF[i]) and emaF[i] > emaM[i] > emaS[i] and c[i] > o[i]
        t1S = (c[i - 1] >= emaF[i - 1] and c[i] < emaF[i]) and emaF[i] < emaM[i] < emaS[i] and c[i] < o[i]
        t2L = c[i] > hi50p and v[i] > v_ma * bo_vol_mult and (c[i] - o[i]) > a * 0.4
        t2S = c[i] < lo50p and v[i] > v_ma * bo_vol_mult and (o[i] - c[i]) > a * 0.4
        t3L = (stDir[i] - stDir[i - 1]) < 0
        t3S = (stDir[i] - stDir[i - 1]) > 0
        t4L = (macdL[i - 1] <= macdSg[i - 1] and macdL[i] > macdSg[i]) and macdL[i] < 0 and c[i] > emaS[i]
        t4S = (macdL[i - 1] >= macdSg[i - 1] and macdL[i] < macdSg[i]) and macdL[i] > 0 and c[i] < emaS[i]
        t5L = "RV" in bar_triggers and (c[i - 1] <= bbLo[i - 1] and c[i] > bbLo[i]) and rsi15[i] < 40 and c[i] > o[i]
        t5S = "RV" in bar_triggers and (c[i - 1] >= bbUp[i - 1] and c[i] < bbUp[i]) and rsi15[i] > 60 and c[i] < o[i]

        t6L = t6S = False
        if "SQ" in bar_triggers and (not sqzOn[i]) and sqzOn[i - 1]:
            run_prev = 0
            for k in range(i - 1, max(i - 50, -1), -1):
                if sqzOn[k]:
                    run_prev += 1
                else:
                    break
            if run_prev >= sqz_min_bars:
                sm, sm_p = _linreg_end(sqz_src[i - 19 : i + 1]), _linreg_end(sqz_src[i - 20 : i])
                t6L = sm > 0 and sm > sm_p and c[i] > bbBasis[i]
                t6S = sm < 0 and sm < sm_p and c[i] < bbBasis[i]

        t7L = "AV" in bar_triggers and (not np.isnan(avwapL[i])) and l[i] <= avwapL[i] and c[i] > avwapL[i] and c[i] > o[i] and emaF[i] > emaM[i]
        t7S = "AV" in bar_triggers and (not np.isnan(avwapS[i])) and h[i] >= avwapS[i] and c[i] < avwapS[i] and c[i] < o[i] and emaF[i] < emaM[i]

        low_rec = bool(np.any(l[max(0, i - rev_lookback + 1) : i + 1] <= roll_lo50[max(0, i - rev_lookback + 1) : i + 1]))
        hi_rec = bool(np.any(h[max(0, i - rev_lookback + 1) : i + 1] >= roll_hi50[max(0, i - rev_lookback + 1) : i + 1]))
        t8L = "RB" in bar_triggers and low_rec and not np.isnan(last_ph[i]) and not np.isnan(last_ph[i - 1]) and (c[i - 1] <= last_ph[i - 1] and c[i] > last_ph[i]) and c[i] > emaF[i] and v[i] > v_ma and (c[i] - l[max(0, i - 29) : i + 1].min()) <= 6 * a
        t8S = "RB" in bar_triggers and hi_rec and not np.isnan(last_pl[i]) and not np.isnan(last_pl[i - 1]) and (c[i - 1] >= last_pl[i - 1] and c[i] < last_pl[i]) and c[i] < emaF[i] and v[i] > v_ma and (h[max(0, i - 29) : i + 1].max() - c[i]) <= 6 * a

        t9L = "SW" in bar_triggers and l[i] < lo20p and c[i] > lo20p and (min(o[i], c[i]) - l[i]) >= 1.5 * a and vol_mult >= 2.5
        t9S = "SW" in bar_triggers and h[i] > hi20p and c[i] < hi20p and (h[i] - max(o[i], c[i])) >= 1.5 * a and vol_mult >= 2.5

        trigsL = [n for n, cond in [("PB", t1L), ("BO", t2L), ("ST", t3L), ("MC", t4L), ("SQ", t6L), ("AV", t7L)] if cond and n in bar_triggers]
        trigsS = [n for n, cond in [("PB", t1S), ("BO", t2S), ("ST", t3S), ("MC", t4S), ("SQ", t6S), ("AV", t7S)] if cond and n in bar_triggers]

        if is_chop and chop_mode == "pause":
            if trigsL or trigsS or t5L or t5S or t8L or t8S or t9L or t9S:
                blk["Regime Chop"] += 1
            mem["LONG"] = mem["SHORT"] = None
            continue

        if trigsL:
            mem["LONG"] = (i, " ".join(trigsL), c[i])
        if trigsS:
            mem["SHORT"] = (i, " ".join(trigsS), c[i])

        def _act(sk: str) -> str | None:
            m = mem[sk]
            if not m:
                return None
            bi, ts, px = m
            if i == bi:
                return ts
            if mem_bars <= 0 or (i - bi) > mem_bars:
                return None
            moved = (c[i] - px) if sk == "LONG" else (px - c[i])
            return f"{ts} (late)" if moved <= max_chase_atr * a else None

        actL, actS = _act("LONG"), _act("SHORT")
        if not (actL or actS or t5L or t5S or t8L or t8S or t9L or t9S):
            continue

        atr_win = atr15[i - lb100 + 1 : i + 1]
        atr_rank = float(np.sum(atr_win[:-1] <= atr_win[-1]) / (lb100 - 1) * 100)
        regime_ok = (atr_lo <= atr_rank <= bar_atr_hi) and (chop_max <= 0 or chop15[i] <= chop_max)
        sw_ok = atr_rank >= atr_lo
        if not regime_ok and not (sw_ok and (t9L or t9S)):
            blk["Vol/chop"] += 1
            continue

        ctx1, ctx2 = ctx1_list[i], ctx2_list[i]
        d1, d2, btc_d = ctx1["dir"], ctx2["dir"], btc_list[i]["dir"]
        mid50 = (h[i - lb50 + 1 : i + 1].max() + l[i - lb50 + 1 : i + 1].min()) / 2.0
        hi100p, lo100p = h[i - lb100 : i].max(), l[i - lb100 : i].min()
        slope = float(np.dot(lr_weights, c[i - lb100 + 1 : i + 1]))
        trend15 = 1 if (emaF[i] > emaM[i] and c[i] > emaS[i]) else (-1 if (emaF[i] < emaM[i] and c[i] < emaS[i]) else 0)
        volSup = v[i] > v_ma
        roomL = (c[i] > hi100p) or ((hi100p - c[i]) >= room_atr * a)
        roomS = (c[i] < lo100p) or ((c[i] - lo100p) >= room_atr * a)
        scoreL = sum([trend15 == 1, d1 == 1, d2 == 1, 48 < rsi15[i] < rsi_max_l, adx15[i] > adx_min and diP[i] > diM[i], volSup, slope > 0, roomL, c[i] > mid50])
        scoreS = sum([trend15 == -1, d1 == -1, d2 == -1, rsi_min_s < rsi15[i] < 52, adx15[i] > adx_min and diM[i] > diP[i], volSup, slope < 0, roomS, c[i] < mid50])

        mtfL, mtfS = indicators.mtf_allows("LONG", mtf_mode, ctx1, ctx2), indicators.mtf_allows("SHORT", mtf_mode, ctx1, ctx2)
        btcL = btc_mode == "Off" or (btc_d == 1 if btc_mode == "BTC trend agrees" else btc_d >= 0)
        btcS = btc_mode == "Off" or (btc_d == -1 if btc_mode == "BTC trend agrees" else btc_d <= 0)
        htfL, htfS = ctx1["rsi"] < htf_rsi_max, ctx1["rsi"] > (100 - htf_rsi_max)
        range_regime = adx15[i] < adx_min and ctx1["adx"] < 25

        cand_side, cand_trig, is_rev, is_sw = None, None, False, False
        if allow_long and regime_ok and actL and scoreL >= min_score and mtfL and htfL and btcL:
            cand_side, cand_trig = "LONG", actL
        elif allow_long and regime_ok and t5L and range_regime and htfL and btcL:
            cand_side, cand_trig = "LONG", "RV"
        elif allow_long and regime_ok and t8L and htfL and btcL:
            cand_side, cand_trig, is_rev = "LONG", "RB", True
        elif allow_long and sw_ok and t9L:
            cand_side, cand_trig, is_rev, is_sw = "LONG", "SW", True, True
        elif allow_short and regime_ok and actS and scoreS >= min_score and mtfS and htfS and btcS:
            cand_side, cand_trig = "SHORT", actS
        elif allow_short and regime_ok and t5S and range_regime and htfS and btcS:
            cand_side, cand_trig = "SHORT", "RV"
        elif allow_short and regime_ok and t8S and htfS and btcS:
            cand_side, cand_trig, is_rev = "SHORT", "RB", True
        elif allow_short and sw_ok and t9S:
            cand_side, cand_trig, is_rev, is_sw = "SHORT", "SW", True, True
        else:
            if (actL and scoreL < min_score) or (actS and scoreS < min_score):
                blk["Score"] += 1
            elif (actL and not mtfL) or (actS and not mtfS):
                blk["MTF"] += 1
            elif (actL and not htfL) or (actS and not htfS):
                blk["TF1 RSI"] += 1
            elif (actL and not btcL) or (actS and not btcS) or (t8L and not btcL) or (t8S and not btcS):
                blk["BTC"] += 1
            else:
                blk["Range/Side"] += 1
            continue

        if i < shock_pause_until_i and not is_sw:
            blk["Shock pause"] += 1
            continue

        if open_positions:
            if len(open_positions) >= max_open:
                blk["In trade"] += 1
                continue
            first_tr = cand_trig.split()[0]
            same_s = [p for p in open_positions if p["side"] == cand_side]
            opp_s = [p for p in open_positions if p["side"] != cand_side]
            if same_s:
                p0 = same_s[0]
                sgn0 = 1 if p0["side"] == "LONG" else -1
                cur_r = sgn0 * (c[i] - p0["entry"]) / max(p0["dist"], 1e-6)
                diff_fam = first_tr != p0["trig"].split()[0]
                if not (allow_pyramid and (cur_r >= pyramid_min_r or diff_fam)):
                    blk["In trade"] += 1
                    continue
            elif opp_s:
                if not (allow_opp_rb and first_tr in ("RB", "SW")):
                    blk["In trade"] += 1
                    continue

        cd_req = (cd_loss if cand_side == last_exit_side else cd_loss_opp) if last_was_loss else cd_win
        if i - last_exit_i < cd_req:
            blk["Cooldown"] += 1
            continue

        if is_sw:
            dist = max((c[i] - l[i] if cand_side == "LONG" else h[i] - c[i]) + 0.1 * a, min_stop_atr * a)
        else:
            dist = a * sl_mult if stop_mode == "ATR" else (
                min(max(c[i] - l[i - swing_len + 1 : i + 1].min() + 0.2 * a, min_stop_atr * a), max_stop_atr * a)
                if cand_side == "LONG"
                else min(max(h[i - swing_len + 1 : i + 1].max() - c[i] + 0.2 * a, min_stop_atr * a), max_stop_atr * a)
            )
        if (dist / c[i] * 100) > min(max_stop_pct * (1.25 if is_sw else 1.0), liq_safety * 100 / leverage):
            blk["Stop wide"] += 1
            continue

        # 5. Dynamic % Compounding vs. Fixed Dollar Sizing
        if sizing_mode == "percent":
            eff_risk_usd = max(equity, 1.0) * (risk_pct / 100.0)
            eff_margin_usd = max(equity, 1.0) * (margin_pct / 100.0)
        else:
            eff_risk_usd = risk_target
            eff_margin_usd = min(margin_usd, max(equity, 1.0))

        tilt_m = anti_tilt_mult if (anti_tilt and consec_losses >= anti_tilt_losses) else 1.0
        qty = min(eff_risk_usd / dist, eff_margin_usd * leverage / c[i]) * (rev_size_mult if is_rev else 1.0) * tilt_m * regime_risk_mult
        if qty < min_qty:
            blk["MinQty"] += 1
            continue

        risk_usd = qty * dist
        cost = 2 * (qty * c[i] * fee_pct + fee_usd + slip_px * qty)
        if use_cost and risk_usd > 0 and (cost / risk_usd * 100) > max_cost_pct:
            blk["Cost"] += 1
            continue

        blk["PASSED"] += 1
        signals_total += 1
        signals_filled += 1
        m1, m2 = (bar_rr, bar_rr) if fixed_mode else (tp1_r, tp2_r)
        sgn = 1 if cand_side == "LONG" else -1
        open_positions.append({
            "brain": "v6.1",
            "side": cand_side, "trig": cand_trig, "entry_i": i, "entry": c[i], "dist": dist,
            "sl": c[i] - sgn * dist, "tp1": c[i] + sgn * dist * m1, "tp2": c[i] + sgn * dist * m2,
            "qty": qty, "risk_usd": risk_usd, "tp1_done": False, "be_done": False,
            "mfe_r": 0.0, "mae_r": 0.0,
            "fixed_mode": fixed_mode, "entry_fee_pct": fee_pct, "entry_slip_px": slip_px,
        })
        mem[cand_side] = None

    n = len(trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    gw = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gl = sum(-t["pnl"] for t in trades if t["pnl"] < 0)
    net = gw - gl
    tot_r = sum(t["r"] for t in trades)
    pf = gw / gl if gl > 0 else (99.0 if gw > 0 else 0.0)

    cur_w = cur_l = max_w = max_l = 0
    for t in trades:
        if t["pnl"] > 0:
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
        elif t["pnl"] < 0:
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)

    adv_1b_vals = [t["adv_1b"] for t in trades if t.get("adv_1b") is not None]
    adv_3b_vals = [t["adv_3b"] for t in trades if t.get("adv_3b") is not None]
    avg_adv_sel_1b_r = (sum(adv_1b_vals) / len(adv_1b_vals)) if adv_1b_vals else 0.0
    avg_adv_sel_3b_r = (sum(adv_3b_vals) / len(adv_3b_vals)) if adv_3b_vals else 0.0

    by_brain: dict[str, dict] = {}
    for t in trades:
        bk = t.get("brain", "v6.1")
        b = by_brain.setdefault(bk, {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0, "tot_r": 0.0})
        b["n"] += 1
        b["tot_r"] += t["r"]
        if t["pnl"] > 0:
            b["wins"] += 1
            b["gw"] += t["pnl"]
        elif t["pnl"] < 0:
            b["gl"] += -t["pnl"]
    for b in by_brain.values():
        b["net"] = round(b["gw"] - b["gl"], 4)
        b["wr"] = round((b["wins"] / b["n"] * 100.0) if b["n"] else 0.0, 1)
        b["pf"] = round((b["gw"] / b["gl"]) if b["gl"] > 0 else (99.0 if b["gw"] > 0 else 0.0), 2)
        b["exp_r"] = round((b["tot_r"] / b["n"]) if b["n"] else 0.0, 4)

    eligible_signals = max(0, signals_total - signals_min_qty)
    fill_rate = (signals_filled / eligible_signals * 100.0) if eligible_signals > 0 else (100.0 if n > 0 else 0.0)
    fee_pct_of_gross = (total_fees / gw * 100.0) if gw > 0 else (999.0 if total_fees > 0 else 0.0)

    return {
        "strategy_name": strat_name,
        "n": n, "wins": wins, "wr": (wins / n * 100 if n else 0.0),
        "gw": gw, "gl": gl, "pf": pf, "net": net, "tot_r": tot_r, "exp_r": (tot_r / n if n else 0.0),
        "max_dd_usd": max_dd_usd, "max_dd_pct": max_dd_pct,
        "max_eq_dd_usd": max_eq_dd_usd, "max_eq_dd_pct": max_eq_dd_pct,
        "avg_adv_sel_1b_r": round(avg_adv_sel_1b_r, 4),
        "avg_adv_sel_3b_r": round(avg_adv_sel_3b_r, 4),
        "total_fees": round(total_fees, 4),
        "fee_pct_of_gross": round(fee_pct_of_gross, 1),
        "signals_total": signals_total,
        "signals_filled": signals_filled,
        "signals_min_qty": signals_min_qty,
        "signals_gap_skip": signals_gap_skip,
        "signal_fill_rate": round(fill_rate, 1),
        "by_brain": by_brain,
        "max_win_streak": max_w, "max_loss_streak": max_l,
        "taker_fee_pct": taker_fee_pct, "maker_fee_pct": maker_fee_pct,
        "chop_bars_pct": round(chop_bars_seen / max(eval_bars_seen, 1) * 100.0, 1),
        "blocked": blk, "autopsy": autopsy_tags,
    }


if __name__ == "__main__":
    import copy
    import json
    import bingx_api

    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    sym = cfg.get("symbols", ["SOL-USDT"])[0]
    api_cfg = cfg.get("api", {})
    print(f"Fetching 30-day BingX klines for {sym}...")
    df15 = bingx_api.fetch_klines_paginated(sym, "15m", 3000, api_cfg)
    df1h = bingx_api.fetch_klines_paginated(sym, "1h", 800, api_cfg)
    df4h = bingx_api.fetch_klines(sym, "4h", 250, api_cfg)

    def make_cfg(**overrides):
        c_run = copy.deepcopy(cfg)
        for k, v in overrides.items():
            if "." in k:
                sec, sub = k.split(".", 1)
                c_run.setdefault(sec, {})[sub] = v
            elif k in c_run["strategy"]:
                c_run["strategy"][k] = v
            elif k in c_run["risk"]:
                c_run["risk"][k] = v
            elif k in c_run.get("shock_and_ai", {}):
                c_run["shock_and_ai"][k] = v
        return c_run

    scenarios = [
        ("1. BASELINE (off, fixed, taker)       ", make_cfg()),
        ("2. 4h Regime: pause in CHOP           ", make_cfg(**{"regime.chop_mode": "pause"})),
        ("3. 4h Regime: half_size in CHOP       ", make_cfg(**{"regime.chop_mode": "half_size"})),
        ("4. 4h Regime: profile switch in CHOP  ", make_cfg(**{"regime.chop_mode": "profile"})),
        ("5. Pause + 3% Compound + Maker TP     ", make_cfg(**{
            "regime.chop_mode": "pause", "risk.sizing_mode": "percent",
            "risk.risk_pct": 3.0, "risk.maker_tp": True,
        })),
    ]

    print(f"\n=== 30-Day Backtest ({len(df15)} bars) ===")
    for label, c_run in scenarios:
        r = run_backtest(df15, df1h, df4h, c_run)
        print(
            f"{label}: {r['n']:2d} tr | WR {r['wr']:5.1f}% | PF {r['pf']:4.2f} | "
            f"Exp {r['exp_r']:+.2f}R | Net ${r['net']:+6.2f} | DD {r['max_dd_pct']:4.1f}% | "
            f"Strk +{r['max_win_streak']}/-{r['max_loss_streak']}"
        )
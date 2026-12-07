import numpy as np
import pandas as pd
import indicators


def _align_htf(ts_15m: np.ndarray, htf_df: pd.DataFrame) -> list[dict]:
    htf_ts = htf_df["ts"].to_numpy()
    idx = np.searchsorted(htf_ts, ts_15m, side="right") - 1
    out = []
    for i in idx:
        if i < 0:
            out.append({"dir": 0, "rsi": 50.0, "adx": 0.0, "above_fast": False, "below_fast": False})
        else:
            row = htf_df.iloc[i]
            out.append({
                "dir": int(row["dir"]),
                "rsi": float(row["rsi"]),
                "adx": float(row["adx"]),
                "above_fast": bool(row["above_fast"]),
                "below_fast": bool(row["below_fast"]),
            })
    return out


def run_backtest(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    config: dict,
    df_btc_1h: pd.DataFrame | None = None,
) -> dict:
    strat = config.get("strategy", {})
    risk = config.get("risk", {})

    htf_fast, htf_slow = strat.get("htf_fast", 20), strat.get("htf_slow", 50)
    ts_15m = df_15m["ts"].to_numpy()
    ctx1_list = _align_htf(ts_15m, indicators.compute_htf_series(df_1h, htf_fast, htf_slow))
    ctx2_list = _align_htf(ts_15m, indicators.compute_htf_series(df_4h, htf_fast, htf_slow))
    btc_list = (
        _align_htf(ts_15m, indicators.compute_htf_series(df_btc_1h, htf_fast, htf_slow))
        if df_btc_1h is not None
        else [{"dir": 0}] * len(df_15m)
    )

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
    last_ph, last_pl = indicators.pivot_levels(df_15m, 5, 5)
    lb50, lb100 = strat.get("lb50", 50), strat.get("lb100", 100)
    roll_lo50 = df_15m["low"].rolling(lb50).min().to_numpy()
    roll_hi50 = df_15m["high"].rolling(lb50).max().to_numpy()

    enabled = set(strat.get("enabled_triggers", ["PB", "BO", "ST", "MC", "RB"]))
    min_score = strat.get("min_score", 6)
    mtf_mode = strat.get("mtf_mode", "Strict")
    btc_mode = strat.get("btc_mode", "Off")
    mem_bars = strat.get("mem_bars", 2)
    max_chase_atr = strat.get("max_chase_atr", 1.0)
    htf_rsi_max = strat.get("htf_rsi_max", 75.0)
    adx_min = strat.get("adx_min", 20.0)
    bo_vol_mult = strat.get("bo_vol_mult", 1.3)
    rev_lookback = strat.get("rev_lookback", 20)
    room_atr = strat.get("room_atr", 1.5)
    atr_lo, atr_hi = strat.get("atr_rank_lo", 5.0), strat.get("atr_rank_hi", 95.0)
    chop_max = strat.get("chop_max", 0.0)
    stop_mode = strat.get("stop_mode", "Swing")
    sl_mult = strat.get("sl_mult", 1.5)
    swing_len = strat.get("swing_len", 10)
    min_stop_atr, max_stop_atr = strat.get("min_stop_atr", 1.0), strat.get("max_stop_atr", 3.0)

    equity = risk.get("initial_capital", 50.0)
    margin_usd = risk.get("margin_usd", 10.0)
    leverage = risk.get("leverage", 10)
    risk_target = risk.get("risk_usd", 5.0)
    rev_size_mult = risk.get("rev_size_mult", 0.5)
    fixed_mode = risk.get("exit_mode", "Fixed R:R") == "Fixed R:R"
    rr_fixed = risk.get("rr_fixed", 2.0)
    be_at_r = risk.get("be_at_r", 0.0)
    tp1_r, tp2_r = risk.get("tp1_r", 1.0), risk.get("tp2_r", 2.5)
    tp1_pct = risk.get("tp1_pct", 60) / 100.0
    be_buf = risk.get("be_buf", 0.1) / 100.0
    trail_mult = risk.get("trail_mult", 2.0)
    max_stop_pct = risk.get("max_stop_pct", 2.0)
    liq_safety = risk.get("liq_safety", 0.5)
    fee_pct = risk.get("fee_pct_side", 0.05) / 100.0
    fee_usd = risk.get("fee_usd_side", 0.0)
    slip_px = risk.get("slip_ticks", 3) * risk.get("mintick", 0.001)
    use_cost = risk.get("use_cost_filter", True)
    max_cost_pct = risk.get("max_cost_pct", 40.0)
    cd_win = risk.get("cd_win", 2)
    cd_loss = risk.get("cd_loss", 5)
    cd_loss_opp = risk.get("cd_loss_opp", 2)
    max_bars = risk.get("max_bars", 96)

    pos = None
    last_exit_i, last_exit_side, last_was_loss = -1000, None, False
    mem = {"LONG": None, "SHORT": None}
    trades = []
    blk = {
        "In trade": 0, "Vol/chop": 0, "Cooldown": 0, "Score": 0,
        "MTF": 0, "TF1 RSI": 0, "BTC": 0, "Stop wide": 0, "Cost": 0, "PASSED": 0,
    }

    start_i = max(210, lb100 + 2)
    for i in range(start_i, len(df_15m)):
        if pos is not None:
            outcome, exit_px = None, None
            side = pos["side"]
            if fixed_mode:
                if side == "LONG":
                    if l[i] <= pos["sl"]:
                        outcome, exit_px = ("BE" if pos["be_done"] else "SL"), pos["sl"]
                    elif h[i] >= pos["tp2"]:
                        outcome, exit_px = "TP", pos["tp2"]
                    elif be_at_r > 0 and not pos["be_done"] and h[i] >= pos["entry"] + pos["dist"] * be_at_r:
                        pos["be_done"] = True
                        pos["sl"] = max(pos["sl"], pos["entry"] * (1 + be_buf))
                else:
                    if h[i] >= pos["sl"]:
                        outcome, exit_px = ("BE" if pos["be_done"] else "SL"), pos["sl"]
                    elif l[i] <= pos["tp2"]:
                        outcome, exit_px = "TP", pos["tp2"]
                    elif be_at_r > 0 and not pos["be_done"] and l[i] <= pos["entry"] - pos["dist"] * be_at_r:
                        pos["be_done"] = True
                        pos["sl"] = min(pos["sl"], pos["entry"] * (1 - be_buf))
            else:
                if side == "LONG":
                    if l[i] <= pos["sl"]:
                        outcome, exit_px = ("BE" if pos["tp1_done"] else "SL"), pos["sl"]
                    elif not pos["tp1_done"] and h[i] >= pos["tp1"]:
                        pos["tp1_done"] = True
                        pos["sl"] = max(pos["sl"], pos["entry"] * (1 + be_buf))
                    if outcome is None and h[i] >= pos["tp2"]:
                        outcome, exit_px = "TP2", pos["tp2"]
                    elif outcome is None and pos["tp1_done"] and trail_mult > 0:
                        pos["sl"] = max(pos["sl"], pos["entry"] * (1 + be_buf), c[i] - atr15[i] * trail_mult)
                else:
                    if h[i] >= pos["sl"]:
                        outcome, exit_px = ("BE" if pos["tp1_done"] else "SL"), pos["sl"]
                    elif not pos["tp1_done"] and l[i] <= pos["tp1"]:
                        pos["tp1_done"] = True
                        pos["sl"] = min(pos["sl"], pos["entry"] * (1 - be_buf))
                    if outcome is None and l[i] <= pos["tp2"]:
                        outcome, exit_px = "TP2", pos["tp2"]
                    elif outcome is None and pos["tp1_done"] and trail_mult > 0:
                        pos["sl"] = min(pos["sl"], pos["entry"] * (1 - be_buf), c[i] + atr15[i] * trail_mult)

            if outcome is None and max_bars > 0 and (i - pos["entry_i"]) >= max_bars:
                outcome, exit_px = "TIME", c[i]

            if outcome is not None:
                sgn = 1 if side == "LONG" else -1
                if not fixed_mode and pos["tp1_done"]:
                    gross = sgn * ((pos["tp1"] - pos["entry"]) * pos["qty"] * tp1_pct + (exit_px - pos["entry"]) * pos["qty"] * (1 - tp1_pct))
                else:
                    gross = sgn * (exit_px - pos["entry"]) * pos["qty"]
                fees = 2 * (pos["qty"] * pos["entry"] * fee_pct + fee_usd + slip_px * pos["qty"])
                net = gross - fees
                equity += net
                trades.append({"side": side, "trig": pos["trig"], "pnl": net, "r": net / pos["risk_usd"]})
                last_exit_i, last_exit_side, last_was_loss, pos = i, side, net < 0, None
            continue

        # Raw triggers
        a = atr15[i]
        hi50p, lo50p = h[i - lb50: i].max(), l[i - lb50: i].min()
        t1L = (c[i - 1] <= emaF[i - 1] and c[i] > emaF[i]) and emaF[i] > emaM[i] > emaS[i] and c[i] > o[i]
        t1S = (c[i - 1] >= emaF[i - 1] and c[i] < emaF[i]) and emaF[i] < emaM[i] < emaS[i] and c[i] < o[i]
        t2L = c[i] > hi50p and v[i] > volMA[i] * bo_vol_mult and (c[i] - o[i]) > a * 0.4
        t2S = c[i] < lo50p and v[i] > volMA[i] * bo_vol_mult and (o[i] - c[i]) > a * 0.4
        t3L = (stDir[i] - stDir[i - 1]) < 0
        t3S = (stDir[i] - stDir[i - 1]) > 0
        t4L = (macdL[i - 1] <= macdSg[i - 1] and macdL[i] > macdSg[i]) and macdL[i] < 0 and c[i] > emaS[i]
        t4S = (macdL[i - 1] >= macdSg[i - 1] and macdL[i] < macdSg[i]) and macdL[i] > 0 and c[i] < emaS[i]

        low_rec = bool(np.any(l[max(0, i - rev_lookback + 1): i + 1] <= roll_lo50[max(0, i - rev_lookback + 1): i + 1]))
        hi_rec = bool(np.any(h[max(0, i - rev_lookback + 1): i + 1] >= roll_hi50[max(0, i - rev_lookback + 1): i + 1]))
        t8L = "RB" in enabled and low_rec and not np.isnan(last_ph[i]) and not np.isnan(last_ph[i - 1]) and (c[i - 1] <= last_ph[i - 1] and c[i] > last_ph[i]) and c[i] > emaF[i] and v[i] > volMA[i] and (c[i] - l[max(0, i - 29): i + 1].min()) <= 6 * a
        t8S = "RB" in enabled and hi_rec and not np.isnan(last_pl[i]) and not np.isnan(last_pl[i - 1]) and (c[i - 1] >= last_pl[i - 1] and c[i] < last_pl[i]) and c[i] < emaF[i] and v[i] > volMA[i] and (h[max(0, i - 29): i + 1].max() - c[i]) <= 6 * a

        trigsL = [n for n, cond in [("PB", t1L), ("BO", t2L), ("ST", t3L), ("MC", t4L)] if cond and n in enabled]
        trigsS = [n for n, cond in [("PB", t1S), ("BO", t2S), ("ST", t3S), ("MC", t4S)] if cond and n in enabled]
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
        if not (actL or actS or t8L or t8S):
            continue

        # Regime gate
        atr_win = atr15[i - lb100 + 1: i + 1]
        atr_rank = float(np.sum(atr_win[:-1] <= atr_win[-1]) / (lb100 - 1) * 100)
        if not (atr_lo <= atr_rank <= atr_hi) or (chop_max > 0 and chop15[i] > chop_max):
            blk["Vol/chop"] += 1
            continue

        ctx1, ctx2 = ctx1_list[i], ctx2_list[i]
        d1, d2, btc_d = ctx1["dir"], ctx2["dir"], btc_list[i]["dir"]
        mid50 = (h[i - lb50 + 1: i + 1].max() + l[i - lb50 + 1: i + 1].min()) / 2.0
        hi100p, lo100p = h[i - lb100: i].max(), l[i - lb100: i].min()
        slope = c[i] - c[i - lb100]
        trend15 = 1 if (emaF[i] > emaM[i] and c[i] > emaS[i]) else (-1 if (emaF[i] < emaM[i] and c[i] < emaS[i]) else 0)
        volSup = v[i] > volMA[i]
        roomL = (c[i] > hi100p) or ((hi100p - c[i]) >= room_atr * a)
        roomS = (c[i] < lo100p) or ((c[i] - lo100p) >= room_atr * a)
        scoreL = sum([trend15 == 1, d1 == 1, d2 == 1, 48 < rsi15[i] < 70, adx15[i] > adx_min and diP[i] > diM[i], volSup, slope > 0, roomL, c[i] > mid50])
        scoreS = sum([trend15 == -1, d1 == -1, d2 == -1, 30 < rsi15[i] < 52, adx15[i] > adx_min and diM[i] > diP[i], volSup, slope < 0, roomS, c[i] < mid50])

        mtfL = indicators.mtf_allows("LONG", mtf_mode, ctx1, ctx2)
        mtfS = indicators.mtf_allows("SHORT", mtf_mode, ctx1, ctx2)
        btcL = btc_mode == "Off" or (btc_d == 1 if btc_mode == "BTC trend agrees" else btc_d >= 0)
        btcS = btc_mode == "Off" or (btc_d == -1 if btc_mode == "BTC trend agrees" else btc_d <= 0)
        htfL, htfS = ctx1["rsi"] < htf_rsi_max, ctx1["rsi"] > (100 - htf_rsi_max)

        cand_side, cand_trig, is_rev = None, None, False
        if actL and scoreL >= min_score and mtfL and htfL and btcL:
            cand_side, cand_trig = "LONG", actL
        elif t8L and htfL and btcL:
            cand_side, cand_trig, is_rev = "LONG", "RB", True
        elif actS and scoreS >= min_score and mtfS and htfS and btcS:
            cand_side, cand_trig = "SHORT", actS
        elif t8S and htfS and btcS:
            cand_side, cand_trig, is_rev = "SHORT", "RB", True
        else:
            if (actL and scoreL < min_score) or (actS and scoreS < min_score):
                blk["Score"] += 1
            elif (actL and not mtfL) or (actS and not mtfS):
                blk["MTF"] += 1
            elif (actL and not htfL) or (actS and not htfS):
                blk["TF1 RSI"] += 1
            else:
                blk["BTC"] += 1
            continue

        # Directional cooldown check
        cd_req = (cd_loss if cand_side == last_exit_side else cd_loss_opp) if last_was_loss else cd_win
        if i - last_exit_i < cd_req:
            blk["Cooldown"] += 1
            continue

        dist = a * sl_mult if stop_mode == "ATR" else (
            min(max(c[i] - l[i - swing_len + 1: i + 1].min() + 0.2 * a, min_stop_atr * a), max_stop_atr * a)
            if cand_side == "LONG"
            else min(max(h[i - swing_len + 1: i + 1].max() - c[i] + 0.2 * a, min_stop_atr * a), max_stop_atr * a)
        )
        if (dist / c[i] * 100) > min(max_stop_pct, liq_safety * 100 / leverage):
            blk["Stop wide"] += 1
            continue

        qty = min(risk_target / dist, min(margin_usd, max(equity, 1.0)) * leverage / c[i]) * (rev_size_mult if is_rev else 1.0)
        risk_usd = qty * dist
        cost = 2 * (qty * c[i] * fee_pct + fee_usd + slip_px * qty)
        if use_cost and (cost / risk_usd * 100) > max_cost_pct:
            blk["Cost"] += 1
            continue

        blk["PASSED"] += 1
        m1, m2 = (rr_fixed, rr_fixed) if fixed_mode else (tp1_r, tp2_r)
        sgn = 1 if cand_side == "LONG" else -1
        pos = {
            "side": cand_side, "trig": cand_trig, "entry_i": i, "entry": c[i], "dist": dist,
            "sl": c[i] - sgn * dist, "tp1": c[i] + sgn * dist * m1, "tp2": c[i] + sgn * dist * m2,
            "qty": qty, "risk_usd": risk_usd, "tp1_done": False, "be_done": False,
        }
        mem[cand_side] = None

    n = len(trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    gw = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gl = sum(-t["pnl"] for t in trades if t["pnl"] < 0)
    net = gw - gl
    pf = gw / gl if gl > 0 else (99.0 if gw > 0 else 0.0)
    return {
        "n": n, "wins": wins, "wr": (wins / n * 100 if n else 0.0),
        "pf": pf, "net": net, "tot_r": sum(t["r"] for t in trades), "blocked": blk,
    }

if __name__ == "__main__":
    import copy
    import json
    import time
    import bingx_api

    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    sym = cfg.get("symbols", ["SOL-USDT"])[0]
    api_cfg = cfg.get("api", {})
    print(f"Fetching BingX klines for {sym}...")
    df15 = bingx_api.fetch_klines(sym, "15m", 1000, api_cfg)
    time.sleep(1.1)
    df1h = bingx_api.fetch_klines(sym, "1h", 300, api_cfg)
    time.sleep(1.1)
    df4h = bingx_api.fetch_klines(sym, "4h", 300, api_cfg)

    def make_cfg(**overrides):
        c = copy.deepcopy(cfg)
        c["strategy"]["mtf_mode"] = "Strict"
        c["risk"]["cd_loss_opp"] = c["risk"].get("cd_loss", 5)
        for k, v in overrides.items():
            if k in c["strategy"]:
                c["strategy"][k] = v
            elif k in c["risk"]:
                c["risk"][k] = v
        return c

    no_pb = [t for t in cfg["strategy"]["enabled_triggers"] if t != "PB"]

    scenarios = [
        ("1. v5.1 Baseline (Strict, sym CD=5) ", make_cfg()),
        ("2. Strict + opp CD=2                ", make_cfg(cd_loss_opp=2)),
        ("3. Strict + PB OFF                  ", make_cfg(enabled_triggers=no_pb)),
        ("4. Strict + PB OFF + opp CD=2       ", make_cfg(enabled_triggers=no_pb, cd_loss_opp=2)),
        ("5. Strict + PB OFF + BE@1.0R        ", make_cfg(enabled_triggers=no_pb, be_at_r=1.0)),
        ("6. Strict + PB OFF + Chop<=61.8     ", make_cfg(enabled_triggers=no_pb, chop_max=61.8)),
    ]

    print(f"\n=== 10-Day Isolation Backtest ({len(df15)} bars) ===")
    for label, c_run in scenarios:
        r = run_backtest(df15, df1h, df4h, c_run)
        print(
            f"{label}: {r['n']:2d} tr | WR {r['wr']:5.1f}% | "
            f"PF {r['pf']:4.2f} | Net ${r['net']:+6.2f} ({r['tot_r']:+5.2f}R)"
        )
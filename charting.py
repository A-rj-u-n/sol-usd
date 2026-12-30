import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import indicators


def _fmt_px(px: float) -> str:
    ap = abs(float(px))
    if ap >= 1.0:
        return f"{px:.3f}"
    if ap >= 0.01:
        return f"{px:.5f}"
    return f"{px:.7f}"


def render_chart_png(
    df_15m: pd.DataFrame,
    symbol: str,
    config: dict,
    open_trades: list[dict] | dict | None = None,
    bars: int = 90,
    closed_trade: dict | None = None,
) -> io.BytesIO:
    strat = config.get("strategy", {})
    df = df_15m.copy()
    df["ema_f"] = indicators.ema(df["close"], strat.get("ema_fast", 21))
    df["ema_m"] = indicators.ema(df["close"], strat.get("ema_mid", 50))
    df["ema_s"] = indicators.ema(df["close"], strat.get("ema_slow", 200))

    view = df.iloc[-bars:].reset_index(drop=True)
    x = np.arange(len(view))

    fig, ax = plt.subplots(figsize=(10.4, 5.4), dpi=140)
    fig.patch.set_facecolor("#131722")
    ax.set_facecolor("#131722")

    up = view["close"] >= view["open"]
    colors = np.where(up, "#26a69a", "#ef5350")
    ax.vlines(x, view["low"], view["high"], color=colors, linewidth=1.0, zorder=2)
    last_px = float(view["close"].iloc[-1])
    min_body = max(abs(last_px) * 1e-4, 1e-8)
    body_lo = np.minimum(view["open"], view["close"])
    body_h = np.maximum(np.abs(view["close"] - view["open"]), min_body)
    ax.bar(x, body_h, bottom=body_lo, width=0.62, color=colors, edgecolor=colors, zorder=3)

    ax.plot(x, view["ema_f"], color="#00bcd4", linewidth=1.1, label=f"EMA {strat.get('ema_fast', 21)}", zorder=4)
    ax.plot(x, view["ema_m"], color="#ff9800", linewidth=1.1, label=f"EMA {strat.get('ema_mid', 50)}", zorder=4)
    ax.plot(x, view["ema_s"], color="#9e9e9e", linewidth=1.4, label=f"EMA {strat.get('ema_slow', 200)}", zorder=4)

    trades_to_plot = []
    if closed_trade:
        trades_to_plot = [closed_trade]
    elif isinstance(open_trades, dict):
        trades_to_plot = [open_trades]
    elif isinstance(open_trades, list):
        trades_to_plot = open_trades

    palettes = [("#2196f3", "#ef5350", "#4caf50"), ("#ab47bc", "#ff7043", "#66bb6a")]
    for idx_t, tr in enumerate(trades_to_plot):
        entry = float(tr["entry"])
        sl = float(tr["sl"])
        tp = float(tr.get("tp2") or tr.get("tp1") or entry)
        c_e, c_sl, c_tp = palettes[idx_t % len(palettes)]
        prefix = f"#{idx_t + 1} " if len(trades_to_plot) > 1 else ""
        ax.axhline(entry, color=c_e, linestyle="--", linewidth=1.0, label=f"{prefix}Entry {_fmt_px(entry)}")
        ax.axhline(sl, color=c_sl, linestyle="--", linewidth=1.0, label=f"{prefix}SL {_fmt_px(sl)}")
        ax.axhline(tp, color=c_tp, linestyle="--", linewidth=1.0, label=f"{prefix}TP {_fmt_px(tp)}")
        if closed_trade and closed_trade.get("exit_price"):
            ex_px = float(closed_trade["exit_price"])
            ex_col = "#00e676" if float(closed_trade.get("pnl_usd") or 0) >= 0 else "#ff1744"
            ax.axhline(ex_px, color=ex_col, linestyle="-", linewidth=1.2, alpha=0.85, label=f"Exit {_fmt_px(ex_px)} ({closed_trade.get('status')})")
            ex_x = len(view) - 1
            if closed_trade.get("exit_time_utc"):
                try:
                    ex_ts = int(pd.Timestamp(closed_trade["exit_time_utc"]).timestamp() * 1000)
                    ex_x = int(np.argmin(np.abs(view["ts"].to_numpy() - ex_ts)))
                except Exception:
                    pass
            ax.scatter([ex_x], [ex_px], color=ex_col, s=65, zorder=6, edgecolors="#ffffff", linewidths=0.8)
    ax.axhline(last_px, color="#ffffff", linestyle=":", linewidth=0.7, alpha=0.45)
    ax.annotate(
        f" {_fmt_px(last_px)} ",
        xy=(1.005, last_px),
        xycoords=("axes fraction", "data"),
        va="center",
        ha="left",
        fontsize=8,
        fontweight="bold",
        color="#131722",
        annotation_clip=False,
        bbox=dict(boxstyle="round,pad=0.22", fc="#26a69a" if bool(up.iloc[-1]) else "#ef5350", ec="none"),
    )

    step = max(1, len(view) // 6)
    ticks = list(range(0, len(view), step))
    labels = [pd.to_datetime(view["ts"].iloc[i], unit="ms", utc=True).strftime("%m-%d %H:%M") for i in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, color="#b2b5be", fontsize=8)
    ax.tick_params(axis="y", colors="#b2b5be", labelsize=8)
    ax.grid(True, color="#2a2e39", linestyle=":", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#2a2e39")

    if closed_trade:
        r_mult = closed_trade.get("r_multiple", "")
        tag = closed_trade.get("setup_verdict") or closed_trade.get("autopsy_tag") or ""
        ex_tag = closed_trade.get("exit_verdict") or ""
        extra = f" | {r_mult}R" if r_mult != "" else ""
        if tag or ex_tag:
            extra += f" [{tag or '-'} / {ex_tag or '-'}]"
        mode_lbl = f"Replay ({closed_trade.get('trigger', '')}){extra}"
    else:
        mode_lbl = "15m Live Chart"
    ax.set_title(f"{symbol} • {mode_lbl} (Last: {_fmt_px(last_px)} UTC)", color="#ffffff", fontsize=11, pad=10, loc="left")
    ax.legend(loc="upper left", facecolor="#1e222d", edgecolor="#2a2e39", labelcolor="#d1d4dc", fontsize=7.5, ncol=3)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    buf.seek(0)
    return buf
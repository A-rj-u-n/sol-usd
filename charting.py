import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import indicators


def render_chart_png(
    df_15m: pd.DataFrame,
    symbol: str,
    config: dict,
    open_trade: dict | None = None,
    bars: int = 90,
) -> io.BytesIO:
    strat = config.get("strategy", {})
    df = df_15m.copy()
    df["ema_f"] = indicators.ema(df["close"], strat.get("ema_fast", 21))
    df["ema_m"] = indicators.ema(df["close"], strat.get("ema_mid", 50))
    df["ema_s"] = indicators.ema(df["close"], strat.get("ema_slow", 200))

    view = df.iloc[-bars:].reset_index(drop=True)
    x = np.arange(len(view))

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=140)
    fig.patch.set_facecolor("#131722")
    ax.set_facecolor("#131722")

    up = view["close"] >= view["open"]
    colors = np.where(up, "#26a69a", "#ef5350")
    ax.vlines(x, view["low"], view["high"], color=colors, linewidth=1.0, zorder=2)
    body_lo = np.minimum(view["open"], view["close"])
    body_h = np.maximum(np.abs(view["close"] - view["open"]), 1e-4)
    ax.bar(x, body_h, bottom=body_lo, width=0.62, color=colors, edgecolor=colors, zorder=3)

    ax.plot(x, view["ema_f"], color="#00bcd4", linewidth=1.1, label=f"EMA {strat.get('ema_fast', 21)}", zorder=4)
    ax.plot(x, view["ema_m"], color="#ff9800", linewidth=1.1, label=f"EMA {strat.get('ema_mid', 50)}", zorder=4)
    ax.plot(x, view["ema_s"], color="#9e9e9e", linewidth=1.4, label=f"EMA {strat.get('ema_slow', 200)}", zorder=4)

    if open_trade:
        entry = float(open_trade["entry"])
        sl = float(open_trade["sl"])
        tp = float(open_trade.get("tp2") or open_trade.get("tp1") or entry)
        ax.axhline(entry, color="#2196f3", linestyle="--", linewidth=1.0, label=f"Entry {entry:.3f}")
        ax.axhline(sl, color="#ef5350", linestyle="--", linewidth=1.0, label=f"SL {sl:.3f}")
        ax.axhline(tp, color="#4caf50", linestyle="--", linewidth=1.0, label=f"TP {tp:.3f}")

    step = max(1, len(view) // 6)
    ticks = list(range(0, len(view), step))
    labels = [pd.to_datetime(view["ts"].iloc[i], unit="ms", utc=True).strftime("%m-%d %H:%M") for i in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, color="#b2b5be", fontsize=8)
    ax.tick_params(axis="y", colors="#b2b5be", labelsize=8)
    ax.grid(True, color="#2a2e39", linestyle=":", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#2a2e39")

    last_px = float(view["close"].iloc[-1])
    ax.set_title(f"{symbol} • 15m Live Chart (Last: {last_px:.3f} UTC)", color="#ffffff", fontsize=11, pad=10, loc="left")
    ax.legend(loc="upper left", facecolor="#1e222d", edgecolor="#2a2e39", labelcolor="#d1d4dc", fontsize=8, ncol=3)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf
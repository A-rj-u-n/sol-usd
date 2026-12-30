"""
Template Track-2 Custom Strategy Plugin (NOT auto-loaded because filename starts with '_').

To activate a custom strategy:
  1. Copy this file to strategies_custom/my_breakout.py (no leading underscore).
  2. Rename the strategy in @register_strategy(...) below.
  3. Test safely via: python sweep.py --mode onboard --symbol SOL-USDT --days 180
     or add to a SHADOW pair in Telegram: /pair set SOL strategy my_breakout

Zero-Lookahead Rules:
  - Decisions at index `i` may ONLY inspect bars `0..i` (never `i+1` or future rolling windows).
  - Always use `.shift(1)` on rolling highs/lows when testing breakouts.
  - `htf_bias` (if supplied) is already causally shifted by 1 closed HTF bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import indicators
from strategy_registry import register_strategy


def generate_template_signals(
    df: pd.DataFrame,
    params: dict | None = None,
    htf_bias: np.ndarray | None = None,
    taker_fee_pct: float = 0.05,
    maker_fee_pct: float = 0.02,
    maker_tp: bool = True,
) -> list[dict | None]:
    """
    Returns a list of length len(df) where each entry is either None or a SignalSpec dict:
      {
        "brain": str,               # strategy name
        "side": "LONG" | "SHORT",
        "trig": str,                # short badge e.g. "MYSTR"
        "sl": float,                # absolute stop-loss price
        "rr_fixed": float,          # fixed target R multiple
        "time_stop_bars": int,      # max holding bars on exec_tf
        "entry_mode": "taker" | "maker_retest",
        "limit_px": float,          # entry price if maker_retest
        "retest_ttl_bars": int,     # limit TTL bars
        "max_fee_to_r_pct": float,  # hard round-trip fee / 1R cap
        "is_rev": bool,
      }
    """
    p = dict(params or {})
    ema_len = int(p.get("ema_len", 50))
    rr = float(p.get("rr_fixed", 2.0))
    n = len(df)
    out: list[dict | None] = [None] * n
    if n < ema_len + 20:
        return out

    c = df["close"].to_numpy(dtype=np.float64)
    ema_arr = indicators.ema(df["close"], ema_len).to_numpy(dtype=np.float64)
    atr_arr = indicators.atr(df, 14).to_numpy(dtype=np.float64)

    for i in range(ema_len + 15, n):
        a = atr_arr[i]
        if np.isnan(a) or np.isnan(ema_arr[i]) or np.isnan(ema_arr[i - 1]) or a <= 0:
            continue
        bias = int(htf_bias[i]) if htf_bias is not None and i < len(htf_bias) else 0
        if c[i - 1] <= ema_arr[i - 1] and c[i] > ema_arr[i] and bias >= 0:
            out[i] = {
                "brain": "template_example",
                "side": "LONG",
                "trig": "TMPL",
                "sl": float(c[i] - 2.0 * a),
                "rr_fixed": rr,
                "time_stop_bars": int(p.get("time_stop_bars", 24)),
                "entry_mode": "taker",
                "limit_px": float(c[i]),
                "retest_ttl_bars": 2,
                "max_fee_to_r_pct": float(p.get("max_fee_to_r_pct", 0.12)),
                "is_rev": False,
            }
    return out


# Uncomment when copied to a non-underscore file:
# @register_strategy(
#     name="template_example",
#     track="custom",
#     supported_tfs=("15m", "1h"),
#     entry_mode="taker",
#     min_atr_fee_ratio=4.0,
#     default_params={"ema_len": 50, "rr_fixed": 2.0, "time_stop_bars": 24, "max_fee_to_r_pct": 0.12},
#     description="Example Track-2 EMA cross template",
#     signal_fn=generate_template_signals,
# )
# def _eval_template(symbol, df, ctx1, ctx2, btc_dir, pair_cfg, equity, pair_state, **kwargs):
#     from strategy_registry import _evaluate_signal_fn_bar
#     return _evaluate_signal_fn_bar("template_example", symbol, df, ctx1, ctx2, pair_cfg, equity, pair_state)

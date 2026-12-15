import numpy as np
import pandas as pd

FOUR_H_MS = 14_400_000
FIFTEEN_M_MS = 900_000


def _rma(values: np.ndarray, length: int) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length:
        return out
    alpha = 1.0 / length
    first_valid = -1
    for i in range(length - 1, n):
        w = values[i - length + 1 : i + 1]
        if not np.isnan(w).any():
            out[i] = float(np.mean(w))
            first_valid = i
            break
    if first_valid < 0:
        return out
    for i in range(first_valid + 1, n):
        v = values[i]
        out[i] = out[i - 1] if np.isnan(v) else (alpha * v + (1.0 - alpha) * out[i - 1])
    return out


def compute_adx_4h(df_4h: pd.DataFrame, length: int = 14) -> np.ndarray:
    hi = df_4h["high"].to_numpy(dtype=np.float64)
    lo = df_4h["low"].to_numpy(dtype=np.float64)
    cl = df_4h["close"].to_numpy(dtype=np.float64)

    prev_c = np.empty_like(cl)
    prev_c[0] = np.nan
    prev_c[1:] = cl[:-1]
    tr = np.where(np.isnan(prev_c), hi - lo, np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c))))

    up = np.empty_like(hi)
    dn = np.empty_like(lo)
    up[0], dn[0] = np.nan, np.nan
    up[1:] = hi[1:] - hi[:-1]
    dn[1:] = lo[:-1] - lo[1:]

    plus_dm = np.where(np.isnan(up), np.nan, np.where((up > dn) & (up > 0.0), up, 0.0))
    minus_dm = np.where(np.isnan(dn), np.nan, np.where((dn > up) & (dn > 0.0), dn, 0.0))

    trur = _rma(tr, length)
    with np.errstate(divide="ignore", invalid="ignore"):
        di_p = 100.0 * _rma(plus_dm, length) / trur
        di_m = 100.0 * _rma(minus_dm, length) / trur
        denom = di_p + di_m
        dx = np.where(denom == 0.0, 0.0, 100.0 * np.abs(di_p - di_m) / denom)
    dx[np.isnan(di_p) | np.isnan(di_m)] = np.nan
    return _rma(dx, length)


def compute_kaufman_er(close: np.ndarray, length: int = 12) -> np.ndarray:
    """
    Kaufman Efficiency Ratio (0.0 = pure chop, 1.0 = straight trend)
    over `length` closed 4h bars (default 12 bars = 48 hours).
    """
    n = len(close)
    er = np.full(n, np.nan, dtype=np.float64)
    if n <= length:
        return er
    abs_diff = np.abs(np.diff(close, prepend=close[0]))
    for i in range(length, n):
        direction = abs(close[i] - close[i - length])
        volatility = float(np.sum(abs_diff[i - length + 1 : i + 1]))
        er[i] = (direction / volatility) if volatility > 0.0 else 0.0
    return er


def compute_4h_regime_series(df_4h: pd.DataFrame, regime_cfg: dict | None = None) -> dict:
    """
    Runs a Schmitt-trigger hysteresis + minimum-dwell state machine on closed 4h candles.
    States: "TREND" or "CHOP".
    """
    cfg = regime_cfg or {}
    adx_len = int(cfg.get("adx_len", 14))
    er_len = int(cfg.get("er_len", 12))
    adx_trend = float(cfg.get("adx_trend", 25.0))
    er_trend = float(cfg.get("er_trend", 0.35))
    adx_chop = float(cfg.get("adx_chop", 18.0))
    er_chop = float(cfg.get("er_chop", 0.22))
    min_dwell = int(cfg.get("min_dwell_bars", 2))

    ts = df_4h["ts"].to_numpy(dtype=np.int64)
    cl = df_4h["close"].to_numpy(dtype=np.float64)
    adx = compute_adx_4h(df_4h, adx_len)
    er = compute_kaufman_er(cl, er_len)

    n = len(ts)
    states = np.full(n, "TREND", dtype=object)
    cur_state = "TREND"
    dwell = min_dwell

    for i in range(n):
        a = adx[i]
        e = er[i]
        if np.isnan(a) or np.isnan(e):
            states[i] = cur_state
            continue

        dwell += 1
        if dwell >= min_dwell:
            if cur_state == "TREND" and (a < adx_chop or e < er_chop):
                cur_state = "CHOP"
                dwell = 0
            elif cur_state == "CHOP" and (a >= adx_trend and e >= er_trend):
                cur_state = "TREND"
                dwell = 0

        states[i] = cur_state

    return {"ts": ts, "state": states, "adx": adx, "er": er}


def align_regime_to_15m(
    ts_15m: np.ndarray,
    df_4h: pd.DataFrame,
    regime_cfg: dict | None = None,
    bar_15m_ms: int = FIFTEEN_M_MS,
    bar_4h_ms: int = FOUR_H_MS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-lookahead alignment: each closed 15m bar maps strictly to the latest
    fully closed 4h candle (ts_4h + 4h <= ts_15m + 15m).
    """
    reg = compute_4h_regime_series(df_4h, regime_cfg)
    close_15m = ts_15m + bar_15m_ms
    close_4h = reg["ts"] + bar_4h_ms
    idx = np.searchsorted(close_4h, close_15m, side="right") - 1
    valid = idx >= 0
    safe_idx = np.clip(idx, 0, max(len(close_4h) - 1, 0))

    st_out = np.where(valid, reg["state"][safe_idx], "TREND")
    adx_out = np.where(valid, reg["adx"][safe_idx], np.nan)
    er_out = np.where(valid, reg["er"][safe_idx], np.nan)
    return st_out, adx_out, er_out
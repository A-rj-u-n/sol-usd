"""
Phase 2B Historical Analog Search ("DNA Matching").

Vectorized NumPy engine with compact .npz disk cache under .cache/analogs/.
Zero lookahead on all features; conservative same-bar SL_HIT tie-breaker and
BingX Perpetual Futures VIP 0 fees (0.02% maker / 0.05% taker) on forward labels.
Strictly advisory / telemetry — NEVER blocks or resizes live orders.
"""

from __future__ import annotations

import glob
import html
import os
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KLINES_DIR = os.path.join(BASE_DIR, ".cache", "klines")
DEFAULT_ANALOGS_DIR = os.path.join(BASE_DIR, ".cache", "analogs")

FEATURE_NAMES = (
    "adx_4h",
    "atr_rank",
    "vol_ratio",
    "ema_dist_atr",
    "rsi_14",
    "body_to_range",
    "funding_z",
    "oi_delta",
)

MAKER_FEE_RATE = 0.0002  # 0.02% VIP 0 maker (limit entry / TP)
TAKER_FEE_RATE = 0.0005  # 0.05% VIP 0 taker (SL / TIMEOUT)
_TF_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


# ---------------------------------------------------------------------------
# Pure NumPy / Pandas Causal Indicators (strictly zero lookahead)
# ---------------------------------------------------------------------------

def _wilder_ema(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or length <= 0:
        return out
    alpha = 1.0 / float(length)
    val = np.nan
    for i in range(n):
        x = arr[i]
        if np.isnan(x):
            continue
        if np.isnan(val):
            val = x
        else:
            val = alpha * x + (1.0 - alpha) * val
        out[i] = val
    return out


def _calc_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(c)
    if n == 0:
        return np.array([], dtype=np.float64)
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return _wilder_ema(tr, length)


def _calc_adx(h: np.ndarray, l: np.ndarray, c: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(c)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    up = np.zeros(n, dtype=np.float64)
    dn = np.zeros(n, dtype=np.float64)
    up[1:] = h[1:] - h[:-1]
    dn[1:] = l[:-1] - l[1:]
    plus_dm = np.where((up > dn) & (up > 0.0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0.0), dn, 0.0)
    atr = _calc_atr(h, l, c, length)
    sm_plus = _wilder_ema(plus_dm, length)
    sm_minus = _wilder_ema(minus_dm, length)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_di = np.where(atr > 0.0, 100.0 * sm_plus / atr, 0.0)
        m_di = np.where(atr > 0.0, 100.0 * sm_minus / atr, 0.0)
        denom = p_di + m_di
        dx = np.where(denom > 0.0, 100.0 * np.abs(p_di - m_di) / denom, 0.0)
    adx = _wilder_ema(dx, length)
    return np.nan_to_num(adx, nan=0.0)


def _calc_rsi(c: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(c)
    if n < 2:
        return np.full(n, 50.0, dtype=np.float64)
    diff = np.zeros(n, dtype=np.float64)
    diff[1:] = c[1:] - c[:-1]
    gain = np.where(diff > 0.0, diff, 0.0)
    loss = np.where(diff < 0.0, -diff, 0.0)
    avg_g = _wilder_ema(gain, length)
    avg_l = _wilder_ema(loss, length)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(avg_l > 0.0, avg_g / avg_l, np.inf)
        rsi = np.where(np.isinf(rs), 100.0, 100.0 - (100.0 / (1.0 + rs)))
        rsi = np.where((avg_g == 0.0) & (avg_l == 0.0), 50.0, rsi)
    return np.nan_to_num(rsi, nan=50.0)


def _calc_ema(c: np.ndarray, length: int = 50) -> np.ndarray:
    return pd.Series(c).ewm(span=length, adjust=False).mean().to_numpy(dtype=np.float64)


def _calc_rolling_pct_rank(arr: np.ndarray, window: int = 100) -> np.ndarray:
    n = len(arr)
    out = np.full(n, 50.0, dtype=np.float64)
    if n == 0:
        return out
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = arr[lo : i + 1]
        valid = seg[~np.isnan(seg)]
        if len(valid) <= 1 or np.isnan(arr[i]):
            out[i] = 50.0
        else:
            out[i] = float(np.sum(valid <= arr[i])) / float(len(valid)) * 100.0
    return out


def _align_4h_adx_causal(ts_entry: np.ndarray, df_4h: pd.DataFrame | None, entry_bar_ms: int) -> np.ndarray | None:
    if df_4h is None or len(df_4h) < 20 or "ts" not in df_4h.columns:
        return None
    ts4 = df_4h["ts"].to_numpy(dtype=np.int64)
    h4 = df_4h["high"].to_numpy(dtype=np.float64)
    l4 = df_4h["low"].to_numpy(dtype=np.float64)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    adx4 = _calc_adx(h4, l4, c4, 14)
    # Strictly closed 4h bars: close_ts_4h <= close_ts_entry
    close_4h = ts4 + _TF_MS["4h"]
    close_ent = ts_entry + entry_bar_ms
    idx = np.searchsorted(close_4h, close_ent, side="right") - 1
    out = np.zeros(len(ts_entry), dtype=np.float64)
    valid = idx >= 0
    out[valid] = adx4[idx[valid]]
    return out


def compute_feature_matrix(
    df: pd.DataFrame,
    df_4h: pd.DataFrame | None = None,
    tf: str = "15m",
    funding_z: np.ndarray | None = None,
    oi_delta: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes strictly point-in-time DNA feature matrix (shape [N, 8]) and ATR array.
    Zero lookahead: mutating any bar > i leaves row i bit-for-bit identical.
    """
    n = len(df)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64), np.zeros(0, dtype=np.float64)

    ts = df["ts"].to_numpy(dtype=np.int64) if "ts" in df.columns else np.arange(n, dtype=np.int64) * _TF_MS.get(tf, 900_000)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    atr = _calc_atr(h, l, c, 14)
    entry_bar_ms = _TF_MS.get(str(tf).lower(), 900_000)
    adx_4h = _align_4h_adx_causal(ts, df_4h, entry_bar_ms)
    if adx_4h is None:
        adx_4h = _calc_adx(h, l, c, 14)

    atr_rank = _calc_rolling_pct_rank(atr, window=100)
    vol_ma = pd.Series(v).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = np.where(vol_ma > 0.0, v / vol_ma, 1.0)
    ema50 = _calc_ema(c, 50)
    with np.errstate(divide="ignore", invalid="ignore"):
        ema_dist_atr = np.where(atr > 1e-12, (c - ema50) / atr, 0.0)
    rsi14 = _calc_rsi(c, 14)
    rng = np.maximum(h - l, 1e-9)
    body_to_range = np.abs(c - o) / rng

    fz = np.asarray(funding_z, dtype=np.float64) if (funding_z is not None and len(funding_z) == n) else np.zeros(n, dtype=np.float64)
    oi = np.asarray(oi_delta, dtype=np.float64) if (oi_delta is not None and len(oi_delta) == n) else np.zeros(n, dtype=np.float64)

    X = np.column_stack([adx_4h, atr_rank, vol_ratio, ema_dist_atr, rsi14, body_to_range, fz, oi])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, np.nan_to_num(atr, nan=0.0)


def compute_bar_features(
    df: pd.DataFrame,
    df_4h: pd.DataFrame | None = None,
    tf: str = "15m",
    idx: int = -1,
) -> dict[str, float]:
    """Returns the causal DNA feature dict for bar `idx` (default latest closed bar)."""
    if df is None or df.empty:
        return {k: 0.0 for k in FEATURE_NAMES}
    X, _ = compute_feature_matrix(df, df_4h=df_4h, tf=tf)
    row = X[idx]
    return {k: float(row[j]) for j, k in enumerate(FEATURE_NAMES)}


# ---------------------------------------------------------------------------
# Forward Outcome Labeling (1R SL / 2R TP, conservative SL_HIT, VIP 0 fees)
# ---------------------------------------------------------------------------

def _label_side(
    i: int,
    side: str,
    entry_px: float,
    sl_dist: float,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    forward_bars: int,
) -> tuple[int, float, float, float]:
    """
    Walks forward over bars [i+1 .. i+forward_bars].
    Returns (outcome_code: 1=TP, -1=SL, 0=TIMEOUT, net_r, mfe_r, mae_r).
    """
    n = len(c)
    end_j = min(n, i + 1 + forward_bars)
    if i + 1 >= end_j or sl_dist <= 0.0 or entry_px <= 0.0:
        return 0, 0.0, 0.0, 0.0

    is_long = side == "LONG"
    sgn = 1.0 if is_long else -1.0
    sl = entry_px - sgn * sl_dist
    tp = entry_px + sgn * (2.0 * sl_dist)

    mfe = 0.0
    mae = 0.0
    outcome = 0
    exit_px = float(c[end_j - 1])

    for j in range(i + 1, end_j):
        fav = (sgn * ((h[j] if is_long else l[j]) - entry_px)) / sl_dist
        adv = (sgn * (entry_px - (l[j] if is_long else h[j]))) / sl_dist
        if fav > mfe:
            mfe = fav
        if adv > mae:
            mae = adv

        sl_hit = (l[j] <= sl) if is_long else (h[j] >= sl)
        tp_hit = (h[j] >= tp) if is_long else (l[j] <= tp)
        if sl_hit and tp_hit:
            # Conservative tie-breaker: ALWAYS SL_HIT
            outcome = -1
            exit_px = sl
            break
        if sl_hit:
            outcome = -1
            exit_px = sl
            break
        if tp_hit:
            outcome = 1
            exit_px = tp
            break

    gross_r = (sgn * (exit_px - entry_px)) / sl_dist
    exit_fee_rate = MAKER_FEE_RATE if outcome == 1 else TAKER_FEE_RATE
    fee_r = ((entry_px * MAKER_FEE_RATE) + (exit_px * exit_fee_rate)) / sl_dist
    net_r = gross_r - fee_r
    return outcome, float(net_r), float(mfe), float(mae)


def _find_kline_csv(symbol: str, tf: str, klines_dir: str) -> str | None:
    if not os.path.isdir(klines_dir):
        return None
    sym_u = str(symbol or "").upper().strip()
    tf_l = str(tf or "").lower().strip()
    pattern = os.path.join(klines_dir, f"{sym_u}_{tf_l}*.csv")
    matches = [p for p in glob.glob(pattern) if os.path.isfile(p)]
    if not matches:
        return None
    # Prefer the largest cached history file (e.g., 365d > 180d > 30d)
    matches.sort(key=lambda p: (os.path.getsize(p), os.path.getmtime(p)), reverse=True)
    return matches[0]


def _analog_path(symbol: str, tf: str, cache_dir: str) -> str:
    sym_u = str(symbol or "").upper().strip()
    tf_l = str(tf or "").lower().strip()
    return os.path.join(cache_dir, f"{sym_u}_{tf_l}.npz")


def build_analog_index(
    symbol: str,
    tf: str,
    klines_dir: str = ".cache/klines",
    cache_dir: str = ".cache/analogs",
    forward_bars: int = 48,
    df_override: pd.DataFrame | None = None,
    df_4h_override: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """
    Builds and persists a standardized historical DNA analog index (.npz) for (symbol, tf).
    Returns the loaded index dict (or None if source klines are unavailable/too short).
    """
    sym_u = str(symbol or "").upper().strip()
    tf_l = str(tf or "").lower().strip()

    if df_override is not None:
        df = df_override.copy()
    else:
        csv_p = _find_kline_csv(sym_u, tf_l, klines_dir)
        if not csv_p:
            return None
        df = pd.read_csv(csv_p)

    req_cols = {"open", "high", "low", "close", "volume"}
    if df is None or df.empty or not req_cols.issubset(df.columns):
        return None

    if "ts" in df.columns:
        df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    df_4h = df_4h_override
    if df_4h is None and tf_l != "4h":
        csv_4h = _find_kline_csv(sym_u, "4h", klines_dir)
        if csv_4h:
            try:
                cand4 = pd.read_csv(csv_4h)
                if req_cols.issubset(cand4.columns) and "ts" in cand4.columns:
                    df_4h = cand4.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
            except Exception:
                df_4h = None

    n = len(df)
    fb = max(1, int(forward_bars))
    warmup = min(50, max(15, n // 10))
    usable_end = n - fb
    if usable_end <= warmup:
        return None

    X_all, atr_all = compute_feature_matrix(df, df_4h=df_4h, tf=tf_l)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ts = df["ts"].to_numpy(dtype=np.int64) if "ts" in df.columns else np.arange(n, dtype=np.int64)

    rows_idx = [i for i in range(warmup, usable_end) if atr_all[i] > 0.0 and c[i] > 0.0]
    if not rows_idx:
        return None

    m = len(rows_idx)
    feat_raw = X_all[rows_idx].astype(np.float64)
    mean = np.mean(feat_raw, axis=0)
    std = np.std(feat_raw, axis=0)
    Z = ((feat_raw - mean) / (std + 1e-8)).astype(np.float32)

    outcome_long = np.zeros(m, dtype=np.int8)
    net_r_long = np.zeros(m, dtype=np.float32)
    mfe_long = np.zeros(m, dtype=np.float32)
    mae_long = np.zeros(m, dtype=np.float32)

    outcome_short = np.zeros(m, dtype=np.int8)
    net_r_short = np.zeros(m, dtype=np.float32)
    mfe_short = np.zeros(m, dtype=np.float32)
    mae_short = np.zeros(m, dtype=np.float32)

    for k, i in enumerate(rows_idx):
        ol, nl, ml, al = _label_side(i, "LONG", float(c[i]), float(atr_all[i]), h, l, c, fb)
        os_, ns, ms, as_ = _label_side(i, "SHORT", float(c[i]), float(atr_all[i]), h, l, c, fb)
        outcome_long[k], net_r_long[k], mfe_long[k], mae_long[k] = ol, nl, ml, al
        outcome_short[k], net_r_short[k], mfe_short[k], mae_short[k] = os_, ns, ms, as_

    out_path = _analog_path(sym_u, tf_l, cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    index = {
        "symbol": np.array(sym_u),
        "tf": np.array(tf_l),
        "feature_names": np.array(FEATURE_NAMES),
        "ts": ts[rows_idx].astype(np.int64),
        "Z": Z,
        "mean": mean.astype(np.float64),
        "std": std.astype(np.float64),
        "outcome_long": outcome_long,
        "net_r_long": net_r_long,
        "mfe_long": mfe_long,
        "mae_long": mae_long,
        "outcome_short": outcome_short,
        "net_r_short": net_r_short,
        "mfe_short": mfe_short,
        "mae_short": mae_short,
        "forward_bars": np.array(fb, dtype=np.int32),
    }
    np.savez_compressed(out_path, **index)
    return index


def load_analog_index(symbol: str, tf: str, cache_dir: str = ".cache/analogs") -> dict[str, Any] | None:
    path = _analog_path(symbol, tf, cache_dir)
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    except Exception:
        return None


def load_or_build_index(
    symbol: str,
    tf: str,
    klines_dir: str = ".cache/klines",
    cache_dir: str = ".cache/analogs",
    forward_bars: int = 48,
    force: bool = False,
) -> dict[str, Any] | None:
    if not force:
        loaded = load_analog_index(symbol, tf, cache_dir=cache_dir)
        if loaded is not None:
            return loaded
    return build_analog_index(symbol, tf, klines_dir=klines_dir, cache_dir=cache_dir, forward_bars=forward_bars)


def query_analogs(
    index: dict[str, Any] | None,
    current_features: dict[str, float] | np.ndarray | list[float],
    side: str,
    top_k: int = 10,
    min_gap_bars: int = 24,
) -> dict[str, Any]:
    """
    Finds top_k non-overlapping historical analogs using vectorized Euclidean distance.
    Excludes the most recent min_gap_bars rows and enforces ±min_gap_bars spacing between picks.
    """
    side_u = str(side or "LONG").upper().strip()
    empty = {
        "side": side_u,
        "count": 0,
        "wins": 0,
        "losses": 0,
        "win_rate": 0.0,
        "avg_net_r": 0.0,
        "avg_mfe_r": 0.0,
        "avg_mae_r": 0.0,
        "similarity_score": 0.0,
        "indices": [],
        "summary_line": f"🧬 DNA Match (0 analogs): no historical cache",
    }
    if not isinstance(index, dict) or "Z" not in index:
        return empty

    Z = np.asarray(index["Z"], dtype=np.float64)
    mean = np.asarray(index["mean"], dtype=np.float64)
    std = np.asarray(index["std"], dtype=np.float64)
    n_rows = Z.shape[0]
    gap = max(0, int(min_gap_bars))
    avail_n = n_rows - gap
    if n_rows == 0 or avail_n <= 0:
        return empty

    if isinstance(current_features, dict):
        q_raw = np.array([float(current_features.get(k, 0.0) or 0.0) for k in FEATURE_NAMES], dtype=np.float64)
    else:
        q_raw = np.asarray(current_features, dtype=np.float64)
        if q_raw.shape[0] != Z.shape[1]:
            raise ValueError(f"Expected {Z.shape[1]} features, got {q_raw.shape[0]}")

    q_z = (np.nan_to_num(q_raw, nan=0.0) - mean) / (std + 1e-8)
    dists = np.linalg.norm(Z[:avail_n] - q_z, axis=1)

    picked: list[int] = []
    picked_dists: list[float] = []
    work = dists.copy()
    k_lim = max(1, int(top_k))
    for _ in range(k_lim):
        best_i = int(np.argmin(work))
        best_d = float(work[best_i])
        if not np.isfinite(best_d):
            break
        picked.append(best_i)
        picked_dists.append(best_d)
        lo = max(0, best_i - gap)
        hi = min(avail_n, best_i + gap + 1)
        work[lo:hi] = np.inf

    if not picked:
        return empty

    is_long = side_u == "LONG"
    net_r_arr = np.asarray(index["net_r_long" if is_long else "net_r_short"], dtype=np.float64)[picked]
    mfe_arr = np.asarray(index["mfe_long" if is_long else "mfe_short"], dtype=np.float64)[picked]
    mae_arr = np.asarray(index["mae_long" if is_long else "mae_short"], dtype=np.float64)[picked]

    cnt = len(picked)
    wins = int(np.sum(net_r_arr > 0.0))
    losses = cnt - wins
    wr = round(wins / cnt * 100.0, 1)
    avg_net_r = round(float(np.mean(net_r_arr)), 2)
    avg_mfe_r = round(float(np.mean(mfe_arr)), 2)
    avg_mae_r = round(float(np.mean(mae_arr)), 2)
    dim_sqrt = float(np.sqrt(max(1, Z.shape[1])))
    sim_score = round(float(100.0 * np.exp(-float(np.mean(picked_dists)) / dim_sqrt)), 1)

    summary_line = (
        f"🧬 DNA Match ({cnt} analogs): {wins}W / {losses}L ({wr:.0f}%) | "
        f"Avg {avg_net_r:+.2f}R | MFE {avg_mfe_r:.1f}R / MAE {-abs(avg_mae_r):.1f}R"
    )
    return {
        "side": side_u,
        "count": cnt,
        "wins": wins,
        "losses": losses,
        "win_rate": wr,
        "avg_net_r": avg_net_r,
        "avg_mfe_r": avg_mfe_r,
        "avg_mae_r": avg_mae_r,
        "similarity_score": sim_score,
        "indices": picked,
        "summary_line": summary_line,
    }


def format_dna_command_html(symbol: str, tf: str, results: dict[str, dict[str, Any]]) -> str:
    lines = [f"🧬 <b>Historical Analog DNA — {html.escape(symbol)}</b> (<code>{html.escape(tf)}</code>)"]
    for side in ("LONG", "SHORT"):
        r = results.get(side)
        if not r:
            continue
        if r.get("count", 0) == 0:
            lines.append(f"• <b>{side}:</b> <i>No analog index cache available yet (run /dna refresh).</i>")
        else:
            lines.append(
                f"• <b>{side}:</b> {html.escape(r['summary_line'])}\n"
                f"  Similarity: <b>{r['similarity_score']:.1f}%</b>"
            )
    return "\n".join(lines)

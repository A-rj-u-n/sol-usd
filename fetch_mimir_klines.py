"""
Mimir v2 — Off-VM Multi-Asset BingX Public Swap Kline Fetcher (CLI + Importable).

Downloads historical OHLCV klines from BingX's public perpetual swap endpoint
(/openApi/swap/v3/quote/klines — NO API key required) into:
    {out_dir}/{SYMBOL}_{TF}_{DAYS}d.csv

When BingX stops short of the requested lookback (~93–100d retention cap),
strictly older bars are backfilled from Binance USDS-M Futures (/fapi/v1/klines)
with a stitch price-ratio sanity check.

Polite rate limiting, automatic backoff/retry on HTTP 429/5xx and BingX code 109500,
and skips fresh existing files unless --force is passed.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

DEFAULT_BASKET = (
    "BTC-USDT",
    "ETH-USDT",
    "SOL-USDT",
    "BNB-USDT",
    "XRP-USDT",
    "AVAX-USDT",
    "LINK-USDT",
    "SUI-USDT",
    "DOGE-USDT",
    "NEAR-USDT",
    "ARB-USDT",
    "ADA-USDT",
    "LTC-USDT",
    "HYPE-USDT",
    "TAO-USDT",
)

BINGX_PUBLIC_BASE = "https://open-api.bingx.com"
BINANCE_FAPI_KLINES = "https://fapi.binance.com/fapi/v1/klines"

_TF_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}
_REQUIRED_COLS = ("ts", "open", "high", "low", "close", "volume")


def _parse_rows(raw: Any) -> pd.DataFrame:
    if not isinstance(raw, list) or not raw:
        return pd.DataFrame(columns=list(_REQUIRED_COLS))
    if isinstance(raw[0], dict):
        rows = [r for r in raw if isinstance(r, dict)]
        df = pd.DataFrame(rows).rename(columns={"time": "ts"})
    elif isinstance(raw[0], (list, tuple)):
        rows = [list(r[:6]) for r in raw if isinstance(r, (list, tuple)) and len(r) >= 6]
        df = pd.DataFrame(rows, columns=list(_REQUIRED_COLS))
    else:
        return pd.DataFrame(columns=list(_REQUIRED_COLS))

    if not set(_REQUIRED_COLS).issubset(df.columns):
        return pd.DataFrame(columns=list(_REQUIRED_COLS))

    df = df[list(_REQUIRED_COLS)].copy()
    for col in _REQUIRED_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=list(_REQUIRED_COLS))
    if df.empty:
        return pd.DataFrame(columns=list(_REQUIRED_COLS))
    df["ts"] = df["ts"].astype(np.int64)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    return df.reset_index(drop=True)


def bars_for_days(tf: str, days: int) -> int:
    bar_ms = _TF_MS.get(str(tf).lower().strip(), 900_000)
    total_ms = max(1, int(days)) * 86_400_000
    return int(total_ms // bar_ms)


def _backfill_binance_klines(
    symbol: str,
    tf: str,
    end_ts: int,
    needed_bars: int,
    request_spacing_sec: float = 0.35,
    timeout_sec: int = 15,
    max_retries: int = 4,
    http_get=None,
) -> pd.DataFrame:
    """Backfills older klines (<= end_ts) from Binance USDS-M Futures backwards."""
    b_sym = str(symbol).upper().replace("-", "").replace("/", "")
    getter = http_get or requests.get
    chunks: list[pd.DataFrame] = []
    seen_ts: set[int] = set()
    cursor = int(end_ts)

    while len(seen_ts) < needed_bars:
        batch = min(1500, max(100, needed_bars - len(seen_ts)))
        params = {"symbol": b_sym, "interval": tf, "endTime": cursor, "limit": batch}

        df_p = pd.DataFrame(columns=list(_REQUIRED_COLS))
        fatal_error = False
        for attempt in range(max(1, int(max_retries))):
            backoff = min(12.0, 1.5 * (2 ** attempt))
            try:
                resp = getter(BINANCE_FAPI_KLINES, params=params, timeout=timeout_sec)
                status = getattr(resp, "status_code", 200)
                if status in (418, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {status}")
                if status == 400:
                    fatal_error = True
                    break
                resp.raise_for_status()
                rows = resp.json()
                df_p = _parse_rows(rows)
                break
            except Exception as e:
                print(f"[BINANCE BACKFILL RETRY] {b_sym} {tf} attempt {attempt + 1}/{max_retries}: {e}")
                if attempt + 1 < max_retries:
                    time.sleep(backoff)

        if fatal_error or df_p.empty:
            break

        df_p = df_p.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
        df_p = df_p[df_p["ts"] <= cursor].reset_index(drop=True)
        if df_p.empty:
            break

        new_ts = [int(t) for t in df_p["ts"] if int(t) not in seen_ts]
        if not new_ts:
            break
        seen_ts.update(new_ts)
        chunks.append(df_p)

        earliest = int(df_p["ts"].iloc[0])
        if earliest >= cursor:
            break
        cursor = earliest - 1
        if len(seen_ts) < needed_bars and request_spacing_sec > 0:
            time.sleep(request_spacing_sec)

    if not chunks:
        return pd.DataFrame(columns=list(_REQUIRED_COLS))
    return (
        pd.concat(chunks, ignore_index=True)
        .drop_duplicates(subset=["ts"])
        .sort_values("ts")
        .reset_index(drop=True)
    )


def fetch_bingx_symbol_klines(
    symbol: str,
    tf: str,
    days: int = 180,
    request_spacing_sec: float = 1.05,
    timeout_sec: int = 15,
    max_retries: int = 4,
    base_url: str = BINGX_PUBLIC_BASE,
    http_get=None,
    backfill_binance: bool = True,
) -> pd.DataFrame:
    """
    Paginates BingX public swap v3 klines backwards via endTime (max 1440/page).
    Backfills strictly older bars from Binance USDS-M Futures when BingX stops short.
    No API key required. Respects polite pacing and retries transient errors.
    """
    sym_u = str(symbol or "").upper().strip()
    tf_l = str(tf or "15m").lower().strip()
    target_bars = bars_for_days(tf_l, days) + 1
    url = f"{base_url.rstrip('/')}/openApi/swap/v3/quote/klines"
    getter = http_get or requests.get

    chunks: list[pd.DataFrame] = []
    seen_ts: set[int] = set()
    end_ts: int | None = None

    while len(seen_ts) < target_bars:
        batch = min(1440, max(100, target_bars - len(seen_ts)))
        params: dict[str, Any] = {"symbol": sym_u, "interval": tf_l, "limit": batch}
        if end_ts is not None:
            params["endTime"] = end_ts

        df_page = pd.DataFrame(columns=list(_REQUIRED_COLS))
        for attempt in range(max(1, int(max_retries))):
            backoff = min(12.0, 1.5 * (2 ** attempt))
            try:
                resp = getter(url, params=params, timeout=timeout_sec)
                status = getattr(resp, "status_code", 200)
                if status in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {status}")
                resp.raise_for_status()
                payload = resp.json()
                code = int(payload.get("code", 0) or 0)
                if code != 0:
                    raise RuntimeError(f"BingX code={code} msg={payload.get('msg')}")
                df_page = _parse_rows(payload.get("data"))
                break
            except Exception as e:
                print(f"[MIMIR FETCH RETRY] {sym_u} {tf_l} attempt {attempt + 1}/{max_retries}: {e}")
                if attempt + 1 < max_retries:
                    time.sleep(backoff)

        if df_page.empty:
            break

        df_page = df_page.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
        if end_ts is not None:
            df_page = df_page[df_page["ts"] <= end_ts].reset_index(drop=True)
        if df_page.empty:
            break

        new_ts = [int(t) for t in df_page["ts"] if int(t) not in seen_ts]
        if not new_ts:
            break
        seen_ts.update(new_ts)
        chunks.append(df_page)

        earliest = int(df_page["ts"].iloc[0])
        if end_ts is not None and earliest >= end_ts:
            break
        end_ts = earliest - 1
        if len(seen_ts) < target_bars and request_spacing_sec > 0:
            time.sleep(request_spacing_sec)

    # Backfill strictly older history from Binance USDS-M Futures if BingX hit its retention cap.
    # Guarded by http_get is None so mocked offline unit tests remain isolated.
    if (
        backfill_binance
        and len(seen_ts) < target_bars
        and end_ts is not None
        and http_get is None
        and "bingx.com" in base_url
    ):
        bingx_first_open = 0.0
        if chunks:
            bingx_df = (
                pd.concat(chunks, ignore_index=True)
                .drop_duplicates(subset=["ts"])
                .sort_values("ts")
            )
            if not bingx_df.empty:
                bingx_first_open = float(bingx_df["open"].iloc[0])

        df_bf = _backfill_binance_klines(
            sym_u,
            tf_l,
            end_ts=end_ts,
            needed_bars=target_bars - len(seen_ts),
            request_spacing_sec=max(0.35, min(float(request_spacing_sec), 1.0)),
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
        if not df_bf.empty:
            df_bf = df_bf[df_bf["ts"] <= end_ts].reset_index(drop=True)
            if not df_bf.empty and bingx_first_open > 0:
                ratio = float(df_bf["close"].iloc[-1]) / bingx_first_open
                if 0.25 <= ratio <= 4.0:
                    chunks.append(df_bf)
                    print(f"[BINANCE BACKFILL] {sym_u} {tf_l}: +{len(df_bf)} bars (ratio={ratio:.4f})")
                else:
                    print(
                        f"[BACKFILL WARN] {sym_u} {tf_l} stitch mismatch "
                        f"(ratio={ratio:.2f}) — skipping Binance stitch"
                    )

    if not chunks:
        return pd.DataFrame(columns=list(_REQUIRED_COLS))

    df = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    bar_ms = _TF_MS.get(tf_l, 900_000)
    now_ms = int(time.time() * 1000)
    if not df.empty and (now_ms - int(df["ts"].iloc[-1])) < bar_ms:
        df = df.iloc[:-1].reset_index(drop=True)
    return df.iloc[-bars_for_days(tf_l, days):].reset_index(drop=True)


def fetch_basket(
    symbols: list[str] | tuple[str, ...] = DEFAULT_BASKET,
    tfs: list[str] | tuple[str, ...] = ("15m", "4h"),
    days: int = 180,
    out_dir: str = ".cache/klines",
    force: bool = False,
    fresh_ttl_sec: int = 21_600,
    request_spacing_sec: float = 1.05,
    http_get=None,
) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    summary: dict[str, Any] = {"fetched": [], "skipped": [], "empty": [], "out_dir": out_dir}
    for sym in symbols:
        sym_u = str(sym or "").upper().strip()
        if not sym_u:
            continue
        for tf in tfs:
            tf_l = str(tf or "").lower().strip()
            if not tf_l:
                continue
            out_path = os.path.join(out_dir, f"{sym_u}_{tf_l}_{int(days)}d.csv")
            if (not force) and os.path.exists(out_path):
                age = time.time() - os.path.getmtime(out_path)
                if age < fresh_ttl_sec and os.path.getsize(out_path) > 0:
                    summary["skipped"].append(out_path)
                    print(f"[SKIP FRESH] {out_path} ({age / 60.0:.0f}m old)")
                    continue
            df = fetch_bingx_symbol_klines(
                sym_u,
                tf_l,
                days=days,
                request_spacing_sec=request_spacing_sec,
                http_get=http_get,
            )
            if df.empty:
                summary["empty"].append(f"{sym_u}_{tf_l}")
                print(f"[EMPTY] {sym_u} {tf_l}")
                continue
            df.to_csv(out_path, index=False)
            summary["fetched"].append({"symbol": sym_u, "tf": tf_l, "bars": int(len(df)), "path": out_path})
            print(f"[SAVED] {out_path} ({len(df)} bars)")
            if request_spacing_sec > 0:
                time.sleep(request_spacing_sec)
    return summary


def _parse_funding_rows(raw: Any) -> pd.DataFrame:
    cols = ["ts", "funding_rate"]
    if not isinstance(raw, list) or not raw:
        return pd.DataFrame(columns=cols)
    rows: list[tuple[int, float]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        raw_ts = item.get("fundingTime") if item.get("fundingTime") is not None else item.get("ts")
        raw_fr = item.get("fundingRate") if item.get("fundingRate") is not None else item.get("funding_rate")
        if raw_ts is None or raw_fr is None:
            continue
        try:
            ts_val = int(float(raw_ts))
            fr_val = float(raw_fr)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fr_val):
            rows.append((ts_val, fr_val))
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    return df


def fetch_bingx_symbol_funding(
    symbol: str,
    days: int = 180,
    request_spacing_sec: float = 1.05,
    timeout_sec: int = 15,
    max_retries: int = 4,
    base_url: str = BINGX_PUBLIC_BASE,
    http_get=None,
) -> pd.DataFrame:
    """
    Paginates BingX public swap fundingRate history backwards via endTime (limit=1000).
    No API key required. Fail-open: returns empty DataFrame if symbol has no funding history.
    """
    sym_u = str(symbol or "").upper().strip()
    url = f"{base_url.rstrip('/')}/openApi/swap/v2/quote/fundingRate"
    getter = http_get or requests.get
    now_ms = int(time.time() * 1000)
    cutoff_ms = now_ms - max(1, int(days)) * 86_400_000

    chunks: list[pd.DataFrame] = []
    seen_ts: set[int] = set()
    end_ts: int | None = None

    while True:
        params: dict[str, Any] = {"symbol": sym_u, "limit": 1000}
        if end_ts is not None:
            params["endTime"] = end_ts

        df_page = pd.DataFrame(columns=["ts", "funding_rate"])
        for attempt in range(max(1, int(max_retries))):
            backoff = min(12.0, 1.5 * (2 ** attempt))
            try:
                resp = getter(url, params=params, timeout=timeout_sec)
                status = getattr(resp, "status_code", 200)
                if status in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {status}")
                resp.raise_for_status()
                payload = resp.json()
                code = int(payload.get("code", 0) or 0)
                if code != 0:
                    raise RuntimeError(f"BingX code={code} msg={payload.get('msg')}")
                df_page = _parse_funding_rows(payload.get("data"))
                break
            except Exception as e:
                print(f"[MIMIR FUNDING RETRY] {sym_u} attempt {attempt + 1}/{max_retries}: {e}")
                if attempt + 1 < max_retries:
                    time.sleep(backoff)

        if df_page.empty:
            break
        if end_ts is not None:
            df_page = df_page[df_page["ts"] <= end_ts].reset_index(drop=True)
        if df_page.empty:
            break

        new_ts = [int(t) for t in df_page["ts"] if int(t) not in seen_ts]
        if not new_ts:
            break
        seen_ts.update(new_ts)
        chunks.append(df_page)

        earliest = int(df_page["ts"].iloc[0])
        if earliest <= cutoff_ms or (end_ts is not None and earliest >= end_ts):
            break
        end_ts = earliest - 1
        if request_spacing_sec > 0:
            time.sleep(request_spacing_sec)

    if not chunks:
        return pd.DataFrame(columns=["ts", "funding_rate"])
    df = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    return df[df["ts"] >= cutoff_ms].reset_index(drop=True)


def fetch_funding_basket(
    symbols: list[str] | tuple[str, ...] = DEFAULT_BASKET,
    days: int = 180,
    funding_dir: str = ".cache/funding",
    force: bool = False,
    fresh_ttl_sec: int = 21_600,
    request_spacing_sec: float = 1.05,
    http_get=None,
) -> dict[str, Any]:
    os.makedirs(funding_dir, exist_ok=True)
    summary: dict[str, Any] = {"fetched": [], "skipped": [], "empty": [], "funding_dir": funding_dir}
    for sym in symbols:
        sym_u = str(sym or "").upper().strip()
        if not sym_u:
            continue
        out_path = os.path.join(funding_dir, f"{sym_u}_funding.csv")
        if (not force) and os.path.exists(out_path):
            age = time.time() - os.path.getmtime(out_path)
            if age < fresh_ttl_sec and os.path.getsize(out_path) > 0:
                summary["skipped"].append(out_path)
                print(f"[SKIP FRESH FUNDING] {out_path} ({age / 60.0:.0f}m old)")
                continue
        df = fetch_bingx_symbol_funding(
            sym_u,
            days=days,
            request_spacing_sec=request_spacing_sec,
            http_get=http_get,
        )
        if df.empty:
            summary["empty"].append(sym_u)
            print(f"[EMPTY FUNDING] {sym_u}")
            continue
        df.to_csv(out_path, index=False)
        summary["fetched"].append({"symbol": sym_u, "rows": int(len(df)), "path": out_path})
        print(f"[SAVED FUNDING] {out_path} ({len(df)} rows)")
        if request_spacing_sec > 0:
            time.sleep(request_spacing_sec)
    return summary


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mimir v2.1 — Multi-Asset BingX Public Swap Kline & Funding Fetcher")
    p.add_argument("--symbols", default=",".join(DEFAULT_BASKET), help="Comma-separated BingX swap symbols")
    p.add_argument("--tfs", default="15m,4h", help="Comma-separated timeframes (default: 15m,4h)")
    p.add_argument("--days", type=int, default=180, help="Lookback days per symbol/timeframe")
    p.add_argument("--out-dir", default=".cache/klines", help="Output klines CSV directory")
    p.add_argument("--funding-dir", default=".cache/funding", help="Output funding history CSV directory")
    p.add_argument("--include-funding", action=argparse.BooleanOptionalAction, default=True, help="Fetch historical funding rates (default: true)")
    p.add_argument("--force", action="store_true", help="Re-fetch even if a fresh CSV already exists")
    p.add_argument("--spacing", type=float, default=1.05, help="Seconds between requests")
    return p


if __name__ == "__main__":
    import json

    args = _build_cli().parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    tfs = [t.strip().lower() for t in args.tfs.split(",") if t.strip()]
    res = fetch_basket(symbols=syms, tfs=tfs, days=args.days, out_dir=args.out_dir, force=args.force, request_spacing_sec=args.spacing)
    out: dict[str, Any] = {"fetched_count": len(res["fetched"]), "skipped_count": len(res["skipped"]), "empty": res["empty"]}
    if args.include_funding:
        f_res = fetch_funding_basket(symbols=syms, days=args.days, funding_dir=args.funding_dir, force=args.force, request_spacing_sec=args.spacing)
        out["funding_fetched_count"] = len(f_res["fetched"])
        out["funding_skipped_count"] = len(f_res["skipped"])
        out["funding_empty"] = f_res["empty"]
    print(json.dumps(out, indent=2))
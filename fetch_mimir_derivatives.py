"""
Mimir Phase 2 (v2.5) — 365-Day Binance USDS-M Derivatives Fetcher (CLI + Importable).

Downloads daily zipped 5-minute metrics archives from data.binance.vision (days -365..-2),
stitches recent public REST gap-fill rows (Binance /futures/data/*, no API key, limit <= 200),
and exposes a fail-open TTL-cached live context helper for Oracle VM inference parity.

Output CSVs:
    {out_dir}/{SYMBOL}_metrics_365d.csv
    {out_dir}/raw/{BSYM}/{YYYY-MM-DD}.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import io
import json
import math
import os
import time
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import requests

import fetch_mimir_klines

ARCHIVE_BASE_URL = "https://data.binance.vision/data/futures/um/daily/metrics"
REST_BASE_URL = "https://fapi.binance.com/futures/data"
DEFAULT_OUT_DIR = ".cache/derivatives"

ARCHIVE_CSV_COLS = (
    "create_time",
    "symbol",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)

NUMERIC_METRICS_COLS = (
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)

METRICS_COLS = ("ts", "symbol") + NUMERIC_METRICS_COLS

_TF_MS = {
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

_REST_SPECS = (
    (
        "openInterestHist",
        {"sumOpenInterest": "sum_open_interest", "sumOpenInterestValue": "sum_open_interest_value"},
    ),
    (
        "topLongShortAccountRatio",
        {"longShortRatio": "count_toptrader_long_short_ratio"},
    ),
    (
        "topLongShortPositionRatio",
        {"longShortRatio": "sum_toptrader_long_short_ratio"},
    ),
    (
        "globalLongShortAccountRatio",
        {"longShortRatio": "count_long_short_ratio"},
    ),
    (
        "takerlongshortRatio",
        {"buySellRatio": "sum_taker_long_short_vol_ratio"},
    ),
)

_LIVE_CACHE: dict[str, dict[str, Any]] = {}


def _to_binance_symbol(symbol: str) -> str:
    return str(symbol or "").replace("-", "").replace("/", "").upper().strip()


def _empty_metrics_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(METRICS_COLS))


def parse_metrics_csv(csv_data: str | bytes, symbol: str | None = None) -> pd.DataFrame:
    """
    Parses a `data.binance.vision` daily metrics CSV into normalized columns with
    UTC epoch ms `ts` (int64), deduplicated on `ts` and sorted ascending.
    """
    if isinstance(csv_data, (bytes, bytearray)):
        if not csv_data:
            return _empty_metrics_df()
        buf: Any = io.BytesIO(csv_data)
    else:
        if not csv_data or not str(csv_data).strip():
            return _empty_metrics_df()
        buf = io.StringIO(csv_data)

    try:
        df = pd.read_csv(buf)
    except Exception:
        return _empty_metrics_df()
    if df.empty:
        return _empty_metrics_df()

    df.columns = [str(c).strip() for c in df.columns]
    if "create_time" in df.columns:
        ts_parsed = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        df["ts"] = (ts_parsed - epoch) // pd.Timedelta(milliseconds=1)
        df.loc[ts_parsed.isna(), "ts"] = pd.NA
    elif "ts" in df.columns:
        df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    else:
        return _empty_metrics_df()

    df = df.dropna(subset=["ts"]).copy()
    if df.empty:
        return _empty_metrics_df()
    df["ts"] = df["ts"].astype(np.int64)

    sym_fill = _to_binance_symbol(symbol) if symbol else ""
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
        if sym_fill:
            df.loc[df["symbol"] == "", "symbol"] = sym_fill
    else:
        df["symbol"] = sym_fill

    for col in NUMERIC_METRICS_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
        else:
            df[col] = np.nan

    out = df[list(METRICS_COLS)].drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)
    return out


def _retry_delay_sec(resp: Any, attempt: int, status: int) -> float:
    retry_after = None
    headers = getattr(resp, "headers", None)
    if isinstance(headers, dict):
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
    if retry_after is not None:
        try:
            v = float(retry_after)
            if math.isfinite(v) and v > 0.0:
                return min(60.0, v)
        except (TypeError, ValueError):
            pass
    base = 3.0 if status == 418 else 1.5
    return min(30.0, base * (2 ** attempt))


def _http_get_with_backoff(
    url: str,
    params: dict[str, Any] | None = None,
    timeout_sec: int = 20,
    max_retries: int = 4,
    http_get=None,
    sleep_fn=time.sleep,
) -> tuple[Any | None, int]:
    """
    Executes GET with clean exponential backoff on HTTP 429, 418, and 5xx.
    Returns (response, status_code). Returns (None, 404) on 404 without retrying.
    """
    getter = http_get or requests.get
    last_status = 0
    for attempt in range(max(1, int(max_retries))):
        try:
            resp = getter(url, params=params, timeout=timeout_sec)
            status = int(getattr(resp, "status_code", 200))
            last_status = status
            if status == 404:
                return None, 404
            if status in (429, 418) or status >= 500:
                if attempt + 1 < max_retries:
                    sleep_fn(_retry_delay_sec(resp, attempt, status))
                    continue
                return None, status
            if status >= 400:
                return None, status
            return resp, status
        except Exception:
            last_status = 0
            if attempt + 1 < max_retries:
                sleep_fn(min(15.0, 1.5 * (2 ** attempt)))
                continue
            return None, 0
    return None, last_status


def fetch_archive_day(
    symbol: str,
    date_str: str,
    raw_dir: str,
    timeout_sec: int = 20,
    max_retries: int = 4,
    force: bool = False,
    http_get=None,
    sleep_fn=time.sleep,
) -> tuple[str, pd.DataFrame | None]:
    """
    Downloads (or loads from cache) one day of `data.binance.vision` 5m metrics zip.
    Returns (status, df_or_none) where status in {"cached", "fetched", "not_found", "error"}.
    """
    bsym = _to_binance_symbol(symbol)
    sym_dir = os.path.join(raw_dir, bsym)
    os.makedirs(sym_dir, exist_ok=True)
    csv_path = os.path.join(sym_dir, f"{date_str}.csv")
    miss_path = os.path.join(sym_dir, f"{date_str}.404")

    if not force:
        if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0:
            try:
                return "cached", parse_metrics_csv(open(csv_path, "rb").read(), symbol=bsym)
            except Exception:
                pass
        if os.path.isfile(miss_path):
            return "not_found", None

    url = f"{ARCHIVE_BASE_URL}/{bsym}/{bsym}-metrics-{date_str}.zip"
    resp, status = _http_get_with_backoff(
        url,
        params=None,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        http_get=http_get,
        sleep_fn=sleep_fn,
    )
    if status == 404:
        try:
            with open(miss_path, "w", encoding="utf-8") as f:
                f.write("404\n")
        except OSError:
            pass
        return "not_found", None
    if resp is None:
        return "error", None

    try:
        content = resp.content
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not names:
                return "error", None
            raw_csv = zf.read(names[0])
        df = parse_metrics_csv(raw_csv, symbol=bsym)
        if df.empty:
            return "error", None
        df.to_csv(csv_path, index=False)
        if os.path.isfile(miss_path):
            try:
                os.remove(miss_path)
            except OSError:
                pass
        return "fetched", df
    except Exception:
        return "error", None


def fetch_symbol_archive(
    symbol: str,
    days: int = 365,
    out_dir: str = DEFAULT_OUT_DIR,
    max_workers: int = 6,
    end_days_ago: int = 2,
    force: bool = False,
    now_utc: datetime | None = None,
    http_get=None,
    sleep_fn=time.sleep,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Downloads daily archive zip metrics across `[-days, -end_days_ago]` with thread pooling."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    end_day = now.date() - timedelta(days=max(0, int(end_days_ago)))
    start_day = now.date() - timedelta(days=max(1, int(days)))
    if start_day > end_day:
        start_day = end_day

    dates: list[str] = []
    cur = start_day
    while cur <= end_day:
        dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    raw_dir = os.path.join(out_dir, "raw")
    frames: list[pd.DataFrame] = []
    stats = {"fetched": 0, "cached": 0, "not_found": 0, "error": 0}

    workers = max(1, min(int(max_workers), len(dates)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                fetch_archive_day,
                symbol,
                d_str,
                raw_dir,
                force=force,
                http_get=http_get,
                sleep_fn=sleep_fn,
            )
            for d_str in dates
        ]
        for fut in as_completed(futs):
            st, df_day = fut.result()
            stats[st] = stats.get(st, 0) + 1
            if df_day is not None and not df_day.empty:
                frames.append(df_day)

    if not frames:
        return _empty_metrics_df(), stats
    merged = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["ts"], keep="last")
        .sort_values("ts")
        .reset_index(drop=True)
    )
    return merged, stats


def fetch_recent_binance_derivatives(
    symbol: str,
    period: str = "15m",
    limit: int = 200,
    timeout_sec: int = 10,
    max_retries: int = 3,
    http_get=None,
    sleep_fn=time.sleep,
) -> pd.DataFrame:
    """
    Fetches recent derivatives metrics from Binance's 5 public USDS-M REST endpoints.
    Never exceeds `limit=200`. Backs off cleanly on HTTP 429, 418, and 5xx.
    """
    bsym = _to_binance_symbol(symbol)
    safe_limit = max(1, min(200, int(limit)))
    per = str(period or "15m").strip()
    params = {"symbol": bsym, "period": per, "limit": safe_limit}

    merged: pd.DataFrame | None = None
    for endpoint, col_map in _REST_SPECS:
        url = f"{REST_BASE_URL}/{endpoint}"
        resp, _ = _http_get_with_backoff(
            url,
            params=params,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            http_get=http_get,
            sleep_fn=sleep_fn,
        )
        if resp is None:
            continue
        try:
            payload = resp.json()
        except Exception:
            continue
        if not isinstance(payload, list) or not payload:
            continue

        rows: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict) or item.get("timestamp") is None:
                continue
            try:
                ts_val = int(float(item["timestamp"]))
            except (TypeError, ValueError):
                continue
            rec: dict[str, Any] = {"ts": ts_val}
            for src_k, dst_k in col_map.items():
                raw_v = item.get(src_k)
                try:
                    fv = float(raw_v)
                    rec[dst_k] = fv if math.isfinite(fv) else np.nan
                except (TypeError, ValueError):
                    rec[dst_k] = np.nan
            rows.append(rec)
        if not rows:
            continue
        part = pd.DataFrame(rows).drop_duplicates(subset=["ts"], keep="last")
        merged = part if merged is None else pd.merge(merged, part, on="ts", how="outer")

    if merged is None or merged.empty:
        return _empty_metrics_df()

    merged["ts"] = pd.to_numeric(merged["ts"], errors="coerce")
    merged = merged.dropna(subset=["ts"]).copy()
    merged["ts"] = merged["ts"].astype(np.int64)
    merged["symbol"] = bsym
    for col in NUMERIC_METRICS_COLS:
        if col not in merged.columns:
            merged[col] = np.nan
        else:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").astype(np.float64)

    return merged[list(METRICS_COLS)].drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)


def stitch_archive_and_recent(df_archive: pd.DataFrame | None, df_recent: pd.DataFrame | None) -> pd.DataFrame:
    """
    Stitches recent REST rows strictly AFTER the latest archive timestamp,
    deduplicates on `ts`, and sorts ascending.
    """
    a_ok = df_archive is not None and not df_archive.empty
    r_ok = df_recent is not None and not df_recent.empty
    if not a_ok and not r_ok:
        return _empty_metrics_df()
    if a_ok and not r_ok:
        return df_archive[list(METRICS_COLS)].drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)
    if r_ok and not a_ok:
        return df_recent[list(METRICS_COLS)].drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)

    assert df_archive is not None and df_recent is not None
    arch = df_archive[list(METRICS_COLS)].copy()
    arch["ts"] = pd.to_numeric(arch["ts"], errors="coerce")
    arch = arch.dropna(subset=["ts"])
    arch["ts"] = arch["ts"].astype(np.int64)

    rec = df_recent[list(METRICS_COLS)].copy()
    rec["ts"] = pd.to_numeric(rec["ts"], errors="coerce")
    rec = rec.dropna(subset=["ts"])
    rec["ts"] = rec["ts"].astype(np.int64)

    if not arch.empty:
        max_arch_ts = int(arch["ts"].max())
        rec = rec[rec["ts"] > max_arch_ts]

    combined = pd.concat([arch, rec], ignore_index=True) if not rec.empty else arch
    return combined.drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)


def fetch_basket_derivatives(
    symbols: list[str] | tuple[str, ...] | None = None,
    days: int = 365,
    out_dir: str = DEFAULT_OUT_DIR,
    max_workers: int = 6,
    period: str = "15m",
    limit: int = 200,
    include_recent: bool = True,
    force: bool = False,
    http_get=None,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    """Downloads 365d archive + recent REST gap-fill for a symbol basket."""
    os.makedirs(out_dir, exist_ok=True)
    sym_list = [str(s).upper().strip() for s in (symbols or fetch_mimir_klines.DEFAULT_BASKET) if str(s).strip()]
    summary: dict[str, Any] = {"saved": [], "empty": [], "stats": {}}

    for sym in sym_list:
        df_arch, stats = fetch_symbol_archive(
            sym,
            days=days,
            out_dir=out_dir,
            max_workers=max_workers,
            force=force,
            http_get=http_get,
            sleep_fn=sleep_fn,
        )
        df_rec = None
        if include_recent:
            df_rec = fetch_recent_binance_derivatives(
                sym,
                period=period,
                limit=min(200, max(1, int(limit))),
                http_get=http_get,
                sleep_fn=sleep_fn,
            )
        merged = stitch_archive_and_recent(df_arch, df_rec)
        summary["stats"][sym] = stats
        if merged.empty:
            summary["empty"].append(sym)
            continue
        out_path = os.path.join(out_dir, f"{sym}_metrics_365d.csv")
        merged.to_csv(out_path, index=False)
        summary["saved"].append({
            "symbol": sym,
            "rows": int(len(merged)),
            "archive_rows": int(len(df_arch)),
            "recent_rows": int(len(df_rec)) if df_rec is not None else 0,
            "path": out_path,
        })
        print(f"[SAVED DERIVATIVES] {out_path} ({len(merged)} rows | arch={stats['fetched']}+{stats['cached']}c/{stats['not_found']}x404/{stats['error']}err)")
    return summary


def _compute_oi_delta_1h_pct(df_metrics: pd.DataFrame | None, eval_ts_ms: int | None = None) -> float | None:
    if df_metrics is None or df_metrics.empty or "sum_open_interest" not in df_metrics.columns:
        return None
    df = df_metrics
    if eval_ts_ms is not None and "ts" in df.columns:
        df = df[df["ts"] <= int(eval_ts_ms)]
    if len(df) < 2:
        return None
    df_s = df.sort_values("ts")
    cur_ts = int(df_s["ts"].iloc[-1])
    cur_oi = float(df_s["sum_open_interest"].iloc[-1])
    if not (math.isfinite(cur_oi) and cur_oi > 0.0):
        return None
    target_ts = cur_ts - 3_600_000
    prev_rows = df_s[df_s["ts"] <= target_ts]
    if prev_rows.empty:
        return None
    prev_oi = float(prev_rows["sum_open_interest"].iloc[-1])
    if not (math.isfinite(prev_oi) and prev_oi > 0.0):
        return None
    return round(((cur_oi / prev_oi) - 1.0) * 100.0, 4)


def get_live_derivatives_context(
    symbol: str,
    ttl_sec: int = 300,
    timeout_sec: int = 5,
    period: str = "15m",
    limit: int = 200,
    eval_ts_ms: int | None = None,
    now_ms: int | None = None,
    http_get=None,
) -> dict[str, Any]:
    """
    Fail-open TTL-cached live derivatives helper for Oracle VM inference parity.

    Applies the exact `ts <= eval_ts_ms` cutoff when `eval_ts_ms` is supplied.
    Returns `{"ok": False, "df_metrics": None, "oi_delta": None, ...}` on timeout/error.
    """
    sym_u = str(symbol or "").upper().strip()
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    cached = _LIVE_CACHE.get(sym_u)
    if cached and (ref_ms - int(cached.get("fetched_ts_ms", 0))) <= max(0, int(ttl_sec)) * 1000:
        df_c = cached.get("df_metrics")
        if df_c is not None and not df_c.empty and eval_ts_ms is not None:
            df_c = df_c[df_c["ts"] <= int(eval_ts_ms)].reset_index(drop=True)
        return {
            "ok": bool(cached.get("ok", False)),
            "df_metrics": df_c,
            "oi_delta": _compute_oi_delta_1h_pct(df_c, eval_ts_ms=eval_ts_ms),
            "fetched_ts_ms": int(cached.get("fetched_ts_ms", ref_ms)),
        }

    try:
        safe_limit = max(1, min(200, int(limit)))
        df = fetch_recent_binance_derivatives(
            sym_u,
            period=period,
            limit=safe_limit,
            timeout_sec=timeout_sec,
            max_retries=2,
            http_get=http_get,
        )
        ok = df is not None and not df.empty
        entry = {
            "ok": ok,
            "df_metrics": df if ok else None,
            "fetched_ts_ms": ref_ms,
        }
        _LIVE_CACHE[sym_u] = entry
        df_out = entry["df_metrics"]
        if df_out is not None and eval_ts_ms is not None:
            df_out = df_out[df_out["ts"] <= int(eval_ts_ms)].reset_index(drop=True)
        return {
            "ok": ok,
            "df_metrics": df_out,
            "oi_delta": _compute_oi_delta_1h_pct(df_out, eval_ts_ms=eval_ts_ms),
            "fetched_ts_ms": ref_ms,
        }
    except Exception:
        return {
            "ok": False,
            "df_metrics": None,
            "oi_delta": None,
            "fetched_ts_ms": ref_ms,
        }


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mimir v2.5 — 365-Day Binance USDS-M Derivatives Fetcher")
    p.add_argument("--symbols", default=",".join(fetch_mimir_klines.DEFAULT_BASKET), help="Comma-separated symbols")
    p.add_argument("--days", type=int, default=365, help="Archive lookback days (default: 365)")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory (default: .cache/derivatives)")
    p.add_argument("--max-workers", type=int, default=6, help="ThreadPoolExecutor workers (default: 6)")
    p.add_argument("--period", default="15m", help="REST gap-fill period (default: 15m)")
    p.add_argument("--limit", type=int, default=200, help="REST gap-fill limit (capped at 200)")
    p.add_argument("--no-recent", action="store_true", help="Skip Binance public REST gap-fill")
    p.add_argument("--force", action="store_true", help="Re-download cached archive dates")
    return p


if __name__ == "__main__":
    args = _build_cli().parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    res = fetch_basket_derivatives(
        symbols=syms,
        days=args.days,
        out_dir=args.out_dir,
        max_workers=args.max_workers,
        period=args.period,
        limit=min(200, max(1, int(args.limit))),
        include_recent=(not args.no_recent),
        force=args.force,
    )
    print(json.dumps({
        "saved_count": len(res["saved"]),
        "empty": res["empty"],
        "saved": res["saved"],
    }, indent=2))

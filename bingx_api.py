import os
import time
import numpy as np
import pandas as pd
import requests
_INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KLINE_DISK_CACHE_DIR = os.path.join(BASE_DIR, ".cache", "klines")
BINANCE_SYMBOL_MAP = {
    "HYPE-USDT": "HYPEUSDT",
    "1000PEPE-USDT": "1000PEPEUSDT",
    "1000BONK-USDT": "1000BONKUSDT",
    "1000SHIB-USDT": "1000SHIBUSDT",
    "1000FLOKI-USDT": "1000FLOKIUSDT",
}


def _to_binance_symbol(symbol: str) -> str:
    sym_u = str(symbol or "").upper().strip()
    return BINANCE_SYMBOL_MAP.get(sym_u, sym_u.replace("-", ""))


def fetch_klines(
    symbol: str,
    interval: str,
    limit: int = 350,
    api_cfg: dict | None = None,
) -> pd.DataFrame:
    cfg = api_cfg or {}
    base_url = cfg.get("bingx_base_url", "https://open-api.bingx.com")
    max_retries = cfg.get("max_retries", 4)
    timeout_sec = cfg.get("timeout_sec", 15)

    url = f"{base_url}/openApi/swap/v3/quote/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}

    df = pd.DataFrame()
    total_attempts = max(1, int(max_retries))
    transient_backoffs = (1.5, 3.0)
    for attempt in range(total_attempts):
        backoff = transient_backoffs[attempt] if attempt < len(transient_backoffs) else float(min(6.0, 2 * (attempt + 1)))
        try:
            r = requests.get(url, params=params, timeout=timeout_sec)
            r.raise_for_status()
            j = r.json()
            code = int(j.get("code", 0) or 0)
            if code != 0:
                tag = "transient 109500" if code == 109500 else f"code={code}"
                print(f"[BINGX KLINES ERR] {symbol} {interval} attempt {attempt + 1}/{total_attempts} ({tag}) msg={j.get('msg')}")
                if attempt + 1 < total_attempts:
                    time.sleep(backoff)
                continue
            raw = j.get("data", [])
            if isinstance(raw, list) and raw:
                df_cand = _parse_kline_rows(raw)
                if not df_cand.empty:
                    df = df_cand
                    break
            print(f"[BINGX KLINES ERR] {symbol} {interval} attempt {attempt + 1}/{total_attempts}: empty or malformed data")
        except Exception as e:
            print(f"[BINGX KLINES ERR] {symbol} {interval} attempt {attempt + 1}/{total_attempts}: {e}")
        if attempt + 1 < total_attempts:
            time.sleep(backoff)

    if df.empty:
        raise ValueError(f"Empty or malformed klines returned for {symbol} {interval}")

    df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    # Drop the currently forming candle only if its bar window has not elapsed yet
    bar_ms = _INTERVAL_MS.get(interval, 900_000)
    now_ms = int(time.time() * 1000)
    if not df.empty and (now_ms - int(df["ts"].iloc[-1])) < bar_ms:
        df = df.iloc[:-1].reset_index(drop=True)
    return df

def fetch_live_ticker(symbol: str = "SOL-USDT", timeout: int = 8, exec_cfg: dict | None = None) -> dict:
    """Fetches live perp last price, 24h % change, mark price, and funding rate."""
    out = {"price": None, "change_pct": None, "mark_price": None, "funding_rate": None}
    mode = (exec_cfg or {}).get("mode", "live").lower()
    base = "https://open-api-vst.bingx.com" if mode == "vst" else "https://open-api.bingx.com"
    try:
        r1 = requests.get(f"{base}/openApi/swap/v2/quote/ticker", params={"symbol": symbol}, timeout=timeout)
        if r1.ok:
            j = r1.json()
            if j.get("code", 0) == 0:
                d = j.get("data", {})
                if isinstance(d, list) and d:
                    d = d[0]
                out["price"] = float(d.get("lastPrice", 0) or 0) or None
                out["change_pct"] = float(d.get("priceChangePercent", 0) or 0)
    except Exception as e:
        print(f"[BINGX TICKER ERR] {e}")

    try:
        r2 = requests.get(f"{base}/openApi/swap/v2/quote/premiumIndex", params={"symbol": symbol}, timeout=timeout)
        if r2.ok:
            j = r2.json()
            if j.get("code", 0) == 0:
                d = j.get("data", {})
                if isinstance(d, list) and d:
                    d = d[0]
                out["mark_price"] = float(d.get("markPrice", 0) or 0) or None
                fr = d.get("lastFundingRate")
                if fr is not None:
                    out["funding_rate"] = float(fr) * 100.0
    except Exception as e:
        print(f"[BINGX FUNDING ERR] {e}")

    return out


_OI_CACHE: dict[str, float] = {}


def _public_base(exec_cfg: dict | None = None) -> str:
    mode = (exec_cfg or {}).get("mode", "live").lower()
    return "https://open-api-vst.bingx.com" if mode == "vst" else "https://open-api.bingx.com"


def _parse_premium_item(d: dict, now_ms: int) -> dict:
    sym = str(d.get("symbol", "")).upper()
    fr = d.get("lastFundingRate")
    next_ms = int(float(d.get("nextFundingTime") or 0))
    mins_to_funding = round((next_ms - now_ms) / 60_000.0, 1) if next_ms > 0 else None
    return {
        "symbol": sym,
        "mark_price": float(d.get("markPrice") or 0) or None,
        "index_price": float(d.get("indexPrice") or 0) or None,
        "funding_rate": round(float(fr) * 100.0, 5) if fr is not None else None,
        "next_funding_ts_ms": next_ms,
        "mins_to_funding": mins_to_funding,
    }


def fetch_premium_index(
    symbol: str | None = None,
    timeout: int = 8,
    exec_cfg: dict | None = None,
) -> dict:
    """Fetches BingX swap premiumIndex (live funding rate, mark price, mins_to_funding)."""
    base = _public_base(exec_cfg)
    params = {"symbol": symbol.upper()} if symbol else {}
    try:
        r = requests.get(f"{base}/openApi/swap/v2/quote/premiumIndex", params=params, timeout=timeout)
        r.raise_for_status()
        j = r.json()
        if int(j.get("code", -1) or 0) != 0:
            return {"ok": False, "code": j.get("code"), "msg": j.get("msg", "")}
        raw = j.get("data")
        now_ms = int(time.time() * 1000)
        if symbol:
            item = raw[0] if (isinstance(raw, list) and raw) else (raw if isinstance(raw, dict) else None)
            if not item:
                return {"ok": False, "code": -1, "msg": "Empty premiumIndex"}
            parsed = _parse_premium_item(item, now_ms)
            parsed["ok"] = True
            return parsed
        items_list = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        items = {}
        for row in items_list:
            if isinstance(row, dict) and row.get("symbol"):
                p = _parse_premium_item(row, now_ms)
                items[p["symbol"]] = p
        return {"ok": True, "items": items}
    except Exception as e:
        return {"ok": False, "code": -2, "msg": str(e)}


def fetch_open_interest(
    symbol: str,
    timeout: int = 8,
    exec_cfg: dict | None = None,
    oi_cache: dict[str, float] | None = None,
) -> dict:
    """Fetches current BingX openInterest and computes rolling delta % against cached prior value."""
    base = _public_base(exec_cfg)
    sym_u = symbol.upper()
    cache = oi_cache if oi_cache is not None else _OI_CACHE
    try:
        r = requests.get(f"{base}/openApi/swap/v2/quote/openInterest", params={"symbol": sym_u}, timeout=timeout)
        r.raise_for_status()
        j = r.json()
        if int(j.get("code", -1) or 0) != 0:
            return {"ok": False, "code": j.get("code"), "msg": j.get("msg", "")}
        d = j.get("data") or {}
        if isinstance(d, list) and d:
            d = d[0]
        oi_val = float(d.get("openInterest") or 0.0)
        prev = cache.get(sym_u)
        delta_pct = round(((oi_val - prev) / prev) * 100.0, 3) if (prev and prev > 0) else None
        if oi_val > 0:
            cache[sym_u] = oi_val
        return {"ok": True, "symbol": sym_u, "open_interest": oi_val, "oi_delta_pct": delta_pct}
    except Exception as e:
        return {"ok": False, "code": -2, "msg": str(e)}


def fetch_book_ticker(
    symbol: str,
    timeout: int = 8,
    exec_cfg: dict | None = None,
) -> dict:
    """Fetches best bid/ask from BingX bookTicker and computes live spread_bps."""
    base = _public_base(exec_cfg)
    sym_u = symbol.upper()
    try:
        r = requests.get(f"{base}/openApi/swap/v2/quote/bookTicker", params={"symbol": sym_u}, timeout=timeout)
        r.raise_for_status()
        j = r.json()
        if int(j.get("code", -1) or 0) != 0:
            return {"ok": False, "code": j.get("code"), "msg": j.get("msg", "")}
        raw = j.get("data") or {}
        bt = raw.get("book_ticker", raw) if isinstance(raw, dict) else (raw[0] if isinstance(raw, list) and raw else {})
        bid = float(bt.get("bid_price") if bt.get("bid_price") is not None else (bt.get("bidPrice") or 0.0))
        ask = float(bt.get("ask_price") if bt.get("ask_price") is not None else (bt.get("askPrice") or 0.0))
        mid = (bid + ask) / 2.0
        spread_bps = ((ask - bid) / mid * 10_000.0) if (bid > 0 and ask >= bid and mid > 0) else None
        return {
            "ok": True,
            "symbol": sym_u,
            "bid": bid,
            "ask": ask,
            "spread_bps": round(spread_bps, 2) if spread_bps is not None else None,
        }
    except Exception as e:
        return {"ok": False, "code": -2, "msg": str(e)}


def fetch_universe_tickers(timeout: int = 10, exec_cfg: dict | None = None) -> dict:
    """Fetches all perpetual swap 24h tickers in one public request (symbol omitted)."""
    base = _public_base(exec_cfg)
    try:
        r = requests.get(f"{base}/openApi/swap/v2/quote/ticker", timeout=timeout)
        r.raise_for_status()
        j = r.json()
        if int(j.get("code", -1) or 0) != 0 or not isinstance(j.get("data"), list):
            return {"ok": False, "code": j.get("code", -1), "msg": str(j.get("msg") or "Invalid ticker list")}
        tickers: dict[str, dict] = {}
        for d in j["data"]:
            if not isinstance(d, dict):
                continue
            sym = str(d.get("symbol", "")).upper()
            if not sym:
                continue
            last_px = float(d.get("lastPrice") or 0.0)
            bid = float(d.get("bidPrice") or d.get("bid_price") or 0.0)
            ask = float(d.get("askPrice") or d.get("ask_price") or 0.0)
            mid = (bid + ask) / 2.0
            spread_bps = ((ask - bid) / mid * 10_000.0) if (bid > 0 and ask >= bid and mid > 0) else None
            tickers[sym] = {
                "symbol": sym,
                "last_price": last_px,
                "change_pct": float(d.get("priceChangePercent") or 0.0),
                "quote_volume": float(d.get("quoteVolume") or 0.0),
                "bid": bid,
                "ask": ask,
                "spread_bps": round(spread_bps, 2) if spread_bps is not None else None,
            }
        return {"ok": True, "tickers": tickers}
    except Exception as e:
        return {"ok": False, "code": -2, "msg": str(e)}


def fetch_symbol_derivatives_snapshot(symbol: str, exec_cfg: dict | None = None) -> dict:
    """Combines premiumIndex, bookTicker, and openInterest for a single symbol cleanly."""
    sym_u = symbol.upper()
    prem = fetch_premium_index(sym_u, exec_cfg=exec_cfg)
    time.sleep(0.05)
    book = fetch_book_ticker(sym_u, exec_cfg=exec_cfg)
    time.sleep(0.05)
    oi = fetch_open_interest(sym_u, exec_cfg=exec_cfg)
    return {
        "symbol": sym_u,
        "mark_price": prem.get("mark_price") if prem.get("ok") else None,
        "funding_rate": prem.get("funding_rate") if prem.get("ok") else None,
        "mins_to_funding": prem.get("mins_to_funding") if prem.get("ok") else None,
        "spread_bps": book.get("spread_bps") if book.get("ok") else None,
        "bid": book.get("bid") if book.get("ok") else None,
        "ask": book.get("ask") if book.get("ok") else None,
        "open_interest": oi.get("open_interest") if oi.get("ok") else None,
        "oi_delta_pct": oi.get("oi_delta_pct") if oi.get("ok") else None,
    }


_REQUIRED_KLINE_COLS = ("ts", "open", "high", "low", "close", "volume")


def _parse_kline_rows(raw: list) -> pd.DataFrame:
    if not isinstance(raw, list) or not raw:
        return pd.DataFrame(columns=list(_REQUIRED_KLINE_COLS))
    if isinstance(raw[0], dict):
        dict_rows = [row for row in raw if isinstance(row, dict)]
        if not dict_rows:
            raise ValueError("Malformed kline payload: no dict rows")
        df = pd.DataFrame(dict_rows).rename(columns={"time": "ts"})
    elif isinstance(raw[0], (list, tuple)):
        seq_rows = [list(row[:6]) for row in raw if isinstance(row, (list, tuple)) and len(row) >= 6]
        if not seq_rows:
            raise ValueError("Malformed kline payload: list rows shorter than 6 columns")
        df = pd.DataFrame(seq_rows, columns=list(_REQUIRED_KLINE_COLS))
    else:
        raise ValueError(f"Malformed kline row type: {type(raw[0]).__name__}")

    missing = [col for col in _REQUIRED_KLINE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Malformed kline payload: missing columns {missing}")

    df = df[list(_REQUIRED_KLINE_COLS)].copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df = df.dropna(subset=list(_REQUIRED_KLINE_COLS))
    if df.empty:
        raise ValueError("Malformed kline payload: no valid numeric rows")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["ts"] = df["ts"].astype(np.int64)
    return df[list(_REQUIRED_KLINE_COLS)].reset_index(drop=True)


def _backfill_binance_klines(
    symbol: str,
    interval: str,
    end_ts: int,
    needed_bars: int,
    spacing: float,
    timeout: int,
) -> list[pd.DataFrame]:
    """Backfills older bars (< end_ts) from Binance USDS-M Futures when BingX runs out of older history."""
    b_sym = _to_binance_symbol(symbol)
    url = "https://fapi.binance.com/fapi/v1/klines"
    chunks: list[pd.DataFrame] = []
    seen_ts: set[int] = set()
    cur_end = end_ts
    while len(seen_ts) < needed_bars:
        batch = min(1500, needed_bars - len(seen_ts) + 10)
        try:
            r = requests.get(
                url,
                params={"symbol": b_sym, "interval": interval, "limit": batch, "endTime": cur_end},
                timeout=timeout,
            )
            if not r.ok:
                break
            raw = r.json()
            if not isinstance(raw, list) or not raw:
                break
            df_b = _parse_kline_rows(raw)
            df_b = df_b[df_b["ts"] <= cur_end].sort_values("ts")
            if df_b.empty:
                break
            new_ts = [int(t) for t in df_b["ts"] if int(t) not in seen_ts]
            if not new_ts:
                break
            seen_ts.update(new_ts)
            chunks.append(df_b)
            earliest = int(df_b["ts"].iloc[0])
            if earliest >= cur_end:
                break
            cur_end = earliest - 1
            time.sleep(min(spacing, 0.25))
        except Exception as e:
            print(f"[BINANCE BACKFILL ERR] {symbol} {interval}: {e}")
            break
    return chunks


def fetch_klines_paginated(
    symbol: str,
    interval: str,
    total_bars: int = 3000,
    api_cfg: dict | None = None,
    use_disk_cache: bool = False,
    cache_ttl_sec: int = 21600,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Chains BingX kline calls backwards via endTime (limit=1440, >=1.05s default pacing),
    stitches strictly older bars from Binance USDS-M Futures when BingX runs out of history,
    deduplicates on open timestamp, validates stitch coherence, and drops forming bars.
    """
    api_cfg = api_cfg or {}
    base = api_cfg.get("bingx_base_url", "https://open-api.bingx.com")
    spacing = float(api_cfg.get("request_spacing_sec", 1.05))
    timeout = int(api_cfg.get("timeout_sec", 15))
    max_retries = int(api_cfg.get("max_retries", 4))

    cache_path = os.path.join(
        KLINE_DISK_CACHE_DIR,
        f"{symbol.upper().replace('/', '-')}_{interval}_{int(total_bars)}.csv",
    )
    if use_disk_cache and not refresh and os.path.exists(cache_path):
        age_sec = time.time() - os.path.getmtime(cache_path)
        if age_sec < cache_ttl_sec:
            try:
                cached = pd.read_csv(cache_path)
                if not cached.empty and set(_REQUIRED_KLINE_COLS).issubset(cached.columns):
                    cached["ts"] = cached["ts"].astype(np.int64)
                    for col in ("open", "high", "low", "close", "volume"):
                        cached[col] = cached[col].astype(float)
                    return cached[list(_REQUIRED_KLINE_COLS)].reset_index(drop=True)
            except Exception:
                pass

    chunks: list[pd.DataFrame] = []
    seen_ts: set[int] = set()
    end_ts: int | None = None
    target_bars = total_bars + 1  # +1 so dropping forming bar still yields total_bars

    while len(seen_ts) < target_bars:
        batch = min(1440, max(100, target_bars - len(seen_ts)))
        params = {"symbol": symbol, "interval": interval, "limit": batch}
        if end_ts is not None:
            params["endTime"] = end_ts

        df_c = pd.DataFrame()
        for attempt in range(max_retries):
            try:
                r = requests.get(f"{base}/openApi/swap/v3/quote/klines", params=params, timeout=timeout)
                r.raise_for_status()
                j = r.json()
                if int(j.get("code", 0) or 0) != 0:
                    raise RuntimeError(f"BingX code {j.get('code')}: {j.get('msg')}")
                raw = j.get("data", [])
                if not raw:
                    break
                df_c = _parse_kline_rows(raw)
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"[BINGX PAGINATE ERR] {e}")
                else:
                    time.sleep(1.5 * (attempt + 1))

        if df_c.empty:
            break

        df_c = df_c.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
        if end_ts is not None:
            df_c = df_c[df_c["ts"] <= end_ts].reset_index(drop=True)
        if df_c.empty:
            break

        earliest = int(df_c["ts"].iloc[0])

        new_ts = [int(t) for t in df_c["ts"] if int(t) not in seen_ts]
        if not new_ts:
            break

        seen_ts.update(new_ts)
        chunks.append(df_c)
        if end_ts is not None and earliest >= end_ts:
            break
        end_ts = earliest - 1
        if len(seen_ts) < target_bars:
            time.sleep(spacing)

    if not chunks:
        return fetch_klines(symbol, interval, min(total_bars, 1000), api_cfg)

    # Whenever BingX stops short of target_bars (whether at ~8,900 / 93d or ~9,600 / 100d),
    # backfill strictly older bars from Binance USDS-M Futures.
    if (
        len(seen_ts) < target_bars
        and end_ts is not None
        and api_cfg.get("backfill_binance", True)
        and "bingx.com" in base
    ):
        bingx_df = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["ts"]).sort_values("ts")
        bingx_first_open = float(bingx_df["open"].iloc[0]) if not bingx_df.empty else 0.0
        bf_chunks = _backfill_binance_klines(symbol, interval, end_ts, target_bars - len(seen_ts), spacing, timeout)
        if bf_chunks:
            bf_df = pd.concat(bf_chunks, ignore_index=True).drop_duplicates(subset=["ts"]).sort_values("ts")
            bf_df = bf_df[bf_df["ts"] <= end_ts]
            if not bf_df.empty and bingx_first_open > 0:
                ratio = float(bf_df["close"].iloc[-1]) / bingx_first_open
                if 0.25 <= ratio <= 4.0:
                    chunks.append(bf_df)
                else:
                    print(f"[BACKFILL WARN] {symbol} {interval} stitch price mismatch (ratio={ratio:.2f}) — skipping Binance stitch")

    df = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    bar_ms = _INTERVAL_MS.get(interval, 900_000)
    now_ms = int(time.time() * 1000)
    if not df.empty and (now_ms - int(df["ts"].iloc[-1])) < bar_ms:
        df = df.iloc[:-1].reset_index(drop=True)
    out = df.iloc[-total_bars:].reset_index(drop=True)
    if use_disk_cache and not out.empty:
        os.makedirs(KLINE_DISK_CACHE_DIR, exist_ok=True)
        out.to_csv(cache_path, index=False)
    return out
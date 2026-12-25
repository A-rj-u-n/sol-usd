import time
import numpy as np
import pandas as pd
import requests
_INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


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

    raw = []
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params, timeout=timeout_sec)
            r.raise_for_status()
            j = r.json()
            if int(j.get("code", 0) or 0) != 0:
                print(f"[BINGX KLINES ERR] {symbol} {interval} code={j.get('code')} msg={j.get('msg')}")
                time.sleep(2 * (attempt + 1))
                continue
            raw = j.get("data", [])
            if isinstance(raw, list) and raw:
                break
        except Exception as e:
            print(f"[BINGX KLINES ERR] {symbol} {interval} attempt {attempt + 1}: {e}")
        time.sleep(2 * (attempt + 1))

    if not raw:
        raise ValueError(f"Empty klines returned for {symbol} {interval}")

    if isinstance(raw[0], dict):
        df = pd.DataFrame(raw).rename(columns={"time": "ts"})
    else:
        df = pd.DataFrame(
            raw, columns=["ts", "open", "high", "low", "close", "volume", "close_time"]
        )

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["ts"] = df["ts"].astype(np.int64)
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


def fetch_klines_paginated(symbol: str, interval: str, total_bars: int = 3000, api_cfg: dict | None = None) -> pd.DataFrame:
    """Chains BingX kline calls backwards via endTime with retries, dropping any incomplete live bar."""
    api_cfg = api_cfg or {}
    base = api_cfg.get("bingx_base_url", "https://open-api.bingx.com")
    spacing = float(api_cfg.get("request_spacing_sec", 1.1))
    timeout = int(api_cfg.get("timeout_sec", 15))
    max_retries = int(api_cfg.get("max_retries", 4))

    chunks = []
    end_ts = None
    remaining = total_bars + 1  # +1 so dropping forming bar still yields total_bars
    while remaining > 0:
        batch = min(1000, remaining)
        params = {"symbol": symbol, "interval": interval, "limit": batch}
        if end_ts is not None:
            params["endTime"] = end_ts

        raw = None
        for attempt in range(max_retries):
            try:
                r = requests.get(f"{base}/openApi/swap/v3/quote/klines", params=params, timeout=timeout)
                r.raise_for_status()
                j = r.json()
                if j.get("code", 0) != 0:
                    raise RuntimeError(f"BingX code {j.get('code')}: {j.get('msg')}")
                raw = j.get("data", [])
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"[BINGX PAGINATE ERR] {e}")
                else:
                    time.sleep(1.5 * (attempt + 1))

        if not raw:
            break
        df_c = pd.DataFrame([
            {
                "ts": int(x["time"]),
                "open": float(x["open"]),
                "high": float(x["high"]),
                "low": float(x["low"]),
                "close": float(x["close"]),
                "volume": float(x["volume"]),
            }
            for x in raw
        ]).sort_values("ts")
        chunks.append(df_c)
        earliest = int(df_c["ts"].iloc[0])
        if end_ts is not None and earliest >= end_ts:
            break
        end_ts = earliest - 1
        remaining -= len(df_c)
        time.sleep(spacing)
        if len(df_c) < batch:
            break

    if not chunks:
        return fetch_klines(symbol, interval, min(total_bars, 1000), api_cfg)

    df = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    bar_ms = _INTERVAL_MS.get(interval, 900_000)
    now_ms = int(time.time() * 1000)
    if not df.empty and (now_ms - int(df["ts"].iloc[-1])) < bar_ms:
        df = df.iloc[:-1].reset_index(drop=True)
    return df.iloc[-total_bars:].reset_index(drop=True)
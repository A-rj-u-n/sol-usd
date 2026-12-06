import time
import numpy as np
import pandas as pd
import requests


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
            raw = r.json().get("data", [])
            if raw:
                break
        except Exception:
            pass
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
    df = df.sort_values("ts").reset_index(drop=True)

    # Drop the currently forming candle so signals only evaluate on CLOSED bars
    return df.iloc[:-1].reset_index(drop=True)
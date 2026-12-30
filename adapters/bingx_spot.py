"""BingX Spot read/spec MarketAdapter (VIP-0 0.10%/0.10% fees; execution deferred to v8.0 Phase 4)."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import requests

import bingx_api
from adapters.base import IPRateLimiter, MarketAdapter, SHARED_BINGX_LIMITER, register_adapter

SPOT_EXECUTION_ERROR = "BingX Spot OCO execution lands in v8.0 Phase 4 — use SHADOW mode for spot research"


def _norm_spot_symbol(raw: str) -> str:
    s = str(raw or "").upper().strip().replace("/", "-").replace("_", "-")
    if not s:
        return ""
    if "-" in s:
        parts = [p for p in s.split("-") if p]
        return f"{parts[0]}-{parts[1]}" if len(parts) == 2 else s
    if s.endswith("USDT") and len(s) > 4:
        return f"{s[:-4]}-USDT"
    return f"{s}-USDT"


class BingXSpotAdapter(MarketAdapter):
    venue = "bingx"
    market = "spot"
    maker_fee_pct = 0.10
    taker_fee_pct = 0.10
    max_kline_limit = 1440
    min_notional_usdt = 5.0

    def __init__(self, cfg: dict | None = None, limiter: IPRateLimiter | None = None) -> None:
        super().__init__(cfg=cfg, limiter=limiter or SHARED_BINGX_LIMITER)
        api_cfg = self.cfg.get("api") or {}
        self.base_url = str(api_cfg.get("bingx_base_url", "https://open-api.bingx.com")).rstrip("/")
        self.timeout_sec = int(api_cfg.get("timeout_sec", 15))

    def normalize_symbol(self, raw: str) -> str:
        return _norm_spot_symbol(raw)

    def get_contract_specs(self, symbol: str, refresh: bool = False) -> dict[str, Any]:
        sym_u = self.normalize_symbol(symbol)
        self.limiter.acquire(endpoint_key="bingx_spot_specs", min_interval_sec=0.1)
        default_spec = {
            "symbol": sym_u,
            "market": "spot",
            "mintick": 0.0001,
            "min_qty": 0.001,
            "min_usdt": self.min_notional_usdt,
            "maker_fee_pct": self.maker_fee_pct,
            "taker_fee_pct": self.taker_fee_pct,
            "price_prec": 4,
            "qty_prec": 3,
        }
        try:
            r = requests.get(
                f"{self.base_url}/openApi/spot/v1/common/symbols",
                params={"symbol": sym_u},
                timeout=self.timeout_sec,
            )
            r.raise_for_status()
            j = r.json()
            if int(j.get("code", -1) or 0) != 0:
                return default_spec
            syms = ((j.get("data") or {}).get("symbols")) or []
            item = next((s for s in syms if str(s.get("symbol", "")).upper() == sym_u), syms[0] if syms else None)
            if not isinstance(item, dict):
                return default_spec
            tick = float(item.get("tickSize") or default_spec["mintick"])
            step = float(item.get("stepSize") or default_spec["min_qty"])
            min_notional = max(self.min_notional_usdt, float(item.get("minNotional") or self.min_notional_usdt))
            return {
                "symbol": sym_u,
                "market": "spot",
                "mintick": tick,
                "min_qty": step,
                "min_usdt": min_notional,
                "maker_fee_pct": self.maker_fee_pct,
                "taker_fee_pct": self.taker_fee_pct,
                "status": item.get("status", 1),
            }
        except Exception:
            return default_spec

    def fetch_klines(
        self,
        symbol: str,
        tf: str,
        limit: int = 350,
        end_ms: int | None = None,
    ) -> pd.DataFrame:
        sym_u = self.normalize_symbol(symbol)
        lim = min(max(1, int(limit)), self.max_kline_limit)
        params: dict[str, Any] = {"symbol": sym_u, "interval": tf, "limit": lim}
        if end_ms is not None:
            params["endTime"] = int(end_ms)
        self.limiter.acquire(endpoint_key="bingx_spot_klines", min_interval_sec=0.2)
        r = requests.get(f"{self.base_url}/openApi/spot/v1/market/kline", params=params, timeout=self.timeout_sec)
        r.raise_for_status()
        j = r.json()
        if int(j.get("code", -1) or 0) != 0:
            raise ValueError(f"BingX Spot klines error {j.get('code')}: {j.get('msg')}")
        raw = j.get("data") or []
        rows = []
        for row in raw:
            if isinstance(row, (list, tuple)) and len(row) >= 6:
                rows.append({
                    "ts": int(row[0]),
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                })
            elif isinstance(row, dict) and "close" in row:
                rows.append({
                    "ts": int(row.get("time") or row.get("ts") or 0),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row.get("volume") or 0.0),
                })
        if not rows:
            raise ValueError(f"Empty BingX Spot klines for {sym_u} {tf}")
        df = pd.DataFrame(rows).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
        bar_ms = bingx_api._INTERVAL_MS.get(tf, 900_000)
        now_ms = int(time.time() * 1000)
        if not df.empty and (now_ms - int(df["ts"].iloc[-1])) < bar_ms:
            df = df.iloc[:-1].reset_index(drop=True)
        return df

    def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        sym_u = self.normalize_symbol(symbol)
        self.limiter.acquire(endpoint_key="bingx_spot_ticker", min_interval_sec=0.1)
        out: dict[str, Any] = {
            "symbol": sym_u,
            "price": None,
            "change_pct": None,
            "quote_volume_usd": None,
            "funding_rate": 0.0,
        }
        try:
            r = requests.get(
                f"{self.base_url}/openApi/spot/v1/ticker/24hr",
                params={"symbol": sym_u},
                timeout=self.timeout_sec,
            )
            r.raise_for_status()
            j = r.json()
            if int(j.get("code", -1) or 0) == 0:
                d = j.get("data")
                item = d[0] if (isinstance(d, list) and d) else (d if isinstance(d, dict) else {})
                if item:
                    out["price"] = float(item.get("lastPrice") or 0) or None
                    chg_raw = item.get("priceChangePercent")
                    if chg_raw is not None:
                        s_chg = str(chg_raw).replace("%", "").strip()
                        out["change_pct"] = float(s_chg) if s_chg else None
                    out["quote_volume_usd"] = float(item.get("quoteVolume") or 0) or None
        except Exception as e:
            out["error"] = str(e)
        return out

    def fetch_book_ticker(self, symbol: str) -> dict[str, Any]:
        sym_u = self.normalize_symbol(symbol)
        self.limiter.acquire(endpoint_key="bingx_spot_book", min_interval_sec=0.1)
        try:
            r = requests.get(
                f"{self.base_url}/openApi/spot/v1/ticker/bookTicker",
                params={"symbol": sym_u},
                timeout=self.timeout_sec,
            )
            r.raise_for_status()
            j = r.json()
            if int(j.get("code", -1) or 0) != 0:
                return {"ok": False, "code": j.get("code"), "msg": j.get("msg", "")}
            d = j.get("data")
            item = d[0] if (isinstance(d, list) and d) else (d if isinstance(d, dict) else None)
            if not item:
                return {"ok": False, "code": -1, "msg": "Empty spot bookTicker"}
            bid = float(item.get("bidPrice") or 0)
            ask = float(item.get("askPrice") or 0)
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else 0.0
            spread_bps = ((ask - bid) / mid * 10_000.0) if mid > 0 else 999.0
            return {"ok": True, "symbol": sym_u, "bid": bid, "ask": ask, "spread_bps": round(spread_bps, 2)}
        except Exception as e:
            return {"ok": False, "code": -2, "msg": str(e)}

    def place_bracket(self, symbol: str, sig: dict[str, Any], cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError(SPOT_EXECUTION_ERROR)

    def reconcile_fills(self, symbol: str, cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError(SPOT_EXECUTION_ERROR)


register_adapter("bingx", "spot", BingXSpotAdapter)

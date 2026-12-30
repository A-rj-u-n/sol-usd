"""BingX Perpetual Swap MarketAdapter wrapping bingx_api, market_specs, and execution."""

from __future__ import annotations

from typing import Any

import pandas as pd

import bingx_api
import execution
import market_specs
from adapters.base import IPRateLimiter, MarketAdapter, SHARED_BINGX_LIMITER, register_adapter


def _norm_perp_symbol(raw: str) -> str:
    s = str(raw or "").upper().strip().replace("/", "-").replace("_", "-")
    if not s:
        return ""
    if "-" in s:
        parts = [p for p in s.split("-") if p]
        return f"{parts[0]}-{parts[1]}" if len(parts) == 2 else s
    if s.endswith("USDT") and len(s) > 4:
        return f"{s[:-4]}-USDT"
    return f"{s}-USDT"


class BingXPerpAdapter(MarketAdapter):
    venue = "bingx"
    market = "perp"
    maker_fee_pct = 0.02
    taker_fee_pct = 0.05
    max_kline_limit = 1440

    def __init__(self, cfg: dict | None = None, limiter: IPRateLimiter | None = None) -> None:
        super().__init__(cfg=cfg, limiter=limiter or SHARED_BINGX_LIMITER)

    def normalize_symbol(self, raw: str) -> str:
        return _norm_perp_symbol(raw)

    def get_contract_specs(self, symbol: str, refresh: bool = False) -> dict[str, Any]:
        sym_u = self.normalize_symbol(symbol)
        self.limiter.acquire(endpoint_key="bingx_perp_specs", min_interval_sec=0.05)
        spec = dict(market_specs.get_contract_spec(sym_u, refresh=refresh) or {})
        spec.setdefault("symbol", sym_u)
        spec.setdefault("market", "perp")
        spec.setdefault("maker_fee_pct", self.maker_fee_pct)
        spec.setdefault("taker_fee_pct", self.taker_fee_pct)
        spec.setdefault("min_usdt", 5.0)
        return spec

    def fetch_klines(
        self,
        symbol: str,
        tf: str,
        limit: int = 350,
        end_ms: int | None = None,
    ) -> pd.DataFrame:
        sym_u = self.normalize_symbol(symbol)
        lim = min(int(limit), self.max_kline_limit)
        api_cfg = dict(self.cfg.get("api") or {})
        self.limiter.acquire(endpoint_key="bingx_perp_klines", min_interval_sec=1.05)
        if end_ms is not None or int(limit) > self.max_kline_limit:
            return bingx_api.fetch_klines_paginated(sym_u, tf, int(limit), api_cfg=api_cfg, use_disk_cache=True)
        return bingx_api.fetch_klines(sym_u, tf, lim, api_cfg=api_cfg)

    def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        sym_u = self.normalize_symbol(symbol)
        self.limiter.acquire(endpoint_key="bingx_perp_ticker", min_interval_sec=1.05)
        tk = dict(bingx_api.fetch_live_ticker(sym_u, exec_cfg={"mode": "live"}) or {})
        tk.setdefault("symbol", sym_u)
        if tk.get("quote_volume_usd") is None:
            try:
                import requests
                r = requests.get(
                    "https://open-api.bingx.com/openApi/swap/v2/quote/ticker",
                    params={"symbol": sym_u},
                    timeout=8,
                )
                if r.ok:
                    j = r.json()
                    if int(j.get("code", -1) or 0) == 0:
                        d = j.get("data")
                        item = d[0] if (isinstance(d, list) and d) else (d if isinstance(d, dict) else {})
                        qv = float(item.get("quoteVolume") or 0.0)
                        if qv > 0:
                            tk["quote_volume_usd"] = qv
            except Exception:
                pass
        tk.setdefault("quote_volume_usd", None)
        return tk

    def fetch_book_ticker(self, symbol: str) -> dict[str, Any]:
        sym_u = self.normalize_symbol(symbol)
        exec_cfg = self.cfg.get("execution") or {}
        self.limiter.acquire(endpoint_key="bingx_perp_book", min_interval_sec=0.1)
        return bingx_api.fetch_book_ticker(sym_u, exec_cfg=exec_cfg)

    def place_bracket(self, symbol: str, sig: dict[str, Any], cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        sym_u = self.normalize_symbol(symbol)
        return execution.place_bracket_order(sym_u, sig, cfg, **kwargs)

    def reconcile_fills(self, symbol: str, cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        sym_u = self.normalize_symbol(symbol)
        exec_cfg = cfg.get("execution") or {}
        pos = execution.get_open_positions(sym_u, exec_cfg)
        ords = execution.get_all_orders(sym_u, limit=int(kwargs.get("limit", 25)), exec_cfg=exec_cfg)
        return {"ok": bool(pos.get("ok")), "positions": pos, "orders": ords}


register_adapter("bingx", "perp", BingXPerpAdapter)

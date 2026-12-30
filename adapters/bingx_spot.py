"""BingX Spot read/spec MarketAdapter (VIP-0 0.10%/0.10% fees; execution deferred to v8.0 Phase 4)."""

from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
import hashlib
import hmac
import os
import time
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import requests

import bingx_api
from adapters.base import IPRateLimiter, MarketAdapter, SHARED_BINGX_LIMITER, register_adapter

SPOT_VST_ERROR = "BingX Spot has no VST mode — use SHADOW for paper testing or explicit LIVE"


def _round_down_step(val: float, step: float) -> float:
    d_val = Decimal(str(max(0.0, float(val))))
    d_step = Decimal(str(max(1e-12, float(step))))
    return float((d_val / d_step).to_integral_value(rounding=ROUND_DOWN) * d_step)


def _spot_credentials() -> tuple[str, str]:
    k = os.getenv("BINGX_LIVE_API_KEY") or os.getenv("BINGX_API_KEY", "")
    s = os.getenv("BINGX_LIVE_SECRET_KEY") or os.getenv("BINGX_SECRET_KEY", "")
    return k.strip(), s.strip()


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

    def _signed_spot_request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        timeout: int = 12,
    ) -> dict[str, Any]:
        api_key, secret = _spot_credentials()
        if not api_key or not secret:
            return {"ok": False, "code": -1, "msg": "Missing BINGX_LIVE_API_KEY / BINGX_LIVE_SECRET_KEY", "data": None}
        p = {k: v for k, v in (params or {}).items() if v is not None}
        p["recvWindow"] = 5000
        p["timestamp"] = int(time.time() * 1000)
        sorted_items = sorted(p.items(), key=lambda x: x[0])
        raw_query = "&".join(f"{k}={v}" for k, v in sorted_items)
        sig = hmac.new(secret.encode("utf-8"), raw_query.encode("utf-8"), hashlib.sha256).hexdigest()
        url = f"{self.base_url}{path}?{urlencode(sorted_items)}&signature={sig}"
        try:
            r = requests.request(method.upper(), url, headers={"X-BX-APIKEY": api_key}, timeout=timeout)
            body = r.json()
            if int(body.get("code", -1)) == 0:
                return {"ok": True, "code": 0, "msg": "ok", "data": body.get("data")}
            return {"ok": False, "code": body.get("code"), "msg": str(body.get("msg") or ""), "data": body.get("data")}
        except Exception as e:
            return {"ok": False, "code": -2, "msg": str(e), "data": None}

    @staticmethod
    def _assert_not_vst(cfg: dict[str, Any] | None) -> None:
        exec_mode = str(((cfg or {}).get("execution") or {}).get("mode", "live")).lower()
        if exec_mode == "vst":
            raise ValueError(SPOT_VST_ERROR)

    def place_bracket(self, symbol: str, sig: dict[str, Any], cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """
        Places a BingX Spot BUY entry followed by an OCO SELL exit bracket (TP limit + SL stop-limit).
        Strict safety guard: rejects mode='vst' because BingX Spot has no demo environment.
        Computes net received base qty after 0.10% fee rounded DOWN to stepSize.
        """
        self._assert_not_vst(cfg)
        sym_u = self.normalize_symbol(symbol)
        spec = self.get_contract_specs(sym_u)
        tick = float(spec.get("mintick", 0.0001))
        step = float(spec.get("min_qty", 0.001))
        min_notional = max(self.min_notional_usdt, float(spec.get("min_usdt", self.min_notional_usdt)))

        entry_px = float(sig.get("entry") or 0.0)
        tp_px = float(sig.get("tp2") or sig.get("tp1") or 0.0)
        sl_px = float(sig.get("sl") or 0.0)
        raw_qty = float(sig.get("qty") or 0.0)
        e_mode = str(sig.get("entry_mode", "taker")).lower()
        ord_type = "LIMIT" if e_mode == "maker_retest" else "MARKET"

        qty = _round_down_step(raw_qty, step)
        notional = qty * entry_px
        if qty <= 0.0 or notional < min_notional:
            return {
                "ok": False,
                "code": -10,
                "msg": f"Spot order notional ${notional:.2f} below minimum ${min_notional:.2f}",
                "data": None,
            }

        entry_params: dict[str, Any] = {
            "symbol": sym_u,
            "side": "BUY",
            "type": ord_type,
            "quantity": qty,
        }
        if ord_type == "LIMIT":
            entry_params["price"] = _round_down_step(float(sig.get("limit_px") or entry_px), tick)
        entry_res = self._signed_spot_request("POST", "/openApi/spot/v1/trade/order", params=entry_params)
        if not entry_res.get("ok"):
            return entry_res

        ent_data = entry_res.get("data") or {}
        exec_qty = float(ent_data.get("executedQty") or qty)
        fee_rate = float(kwargs.get("fee_rate", self.taker_fee_pct / 100.0))
        # Net received base asset after BingX base-asset spot fee, rounded DOWN to stepSize
        net_qty = _round_down_step(exec_qty * (1.0 - fee_rate), step)
        if net_qty <= 0.0:
            return {
                "ok": False,
                "code": -11,
                "msg": f"Net received base qty after {fee_rate * 100:.2f}% fee is zero",
                "entry": ent_data,
            }

        tp_round = _round_down_step(tp_px, tick)
        sl_trig = _round_down_step(sl_px, tick)
        sl_buf_pct = float(kwargs.get("sl_limit_slip_pct", 0.3))
        sl_ord_px = _round_down_step(sl_trig * (1.0 - sl_buf_pct / 100.0), tick)

        oco_params = {
            "symbol": sym_u,
            "side": "SELL",
            "quantity": net_qty,
            "limitPrice": tp_round,
            "triggerPrice": sl_trig,
            "orderPrice": sl_ord_px,
        }
        oco_res = self._signed_spot_request("POST", "/openApi/spot/v1/oco/order", params=oco_params)
        return {
            "ok": bool(oco_res.get("ok")),
            "code": oco_res.get("code"),
            "msg": oco_res.get("msg", ""),
            "market": "spot",
            "symbol": sym_u,
            "executed_qty": exec_qty,
            "net_qty": net_qty,
            "fee_rate": fee_rate,
            "entry_order": ent_data,
            "oco_order": oco_res.get("data"),
            "oco_submitted": oco_params,
        }

    def reconcile_fills(self, symbol: str, cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Reconciles Spot open orders and recent closed history orders (rejects mode='vst')."""
        self._assert_not_vst(cfg)
        sym_u = self.normalize_symbol(symbol)
        limit = max(1, min(100, int(kwargs.get("limit", 50))))
        open_res = self._signed_spot_request("GET", "/openApi/spot/v1/trade/openOrders", params={"symbol": sym_u})
        hist_res = self._signed_spot_request("GET", "/openApi/spot/v1/trade/historyOrders", params={"symbol": sym_u, "limit": limit})
        open_list = open_res.get("data") if isinstance(open_res.get("data"), list) else (
            (open_res.get("data") or {}).get("orders", []) if isinstance(open_res.get("data"), dict) else []
        )
        hist_list = hist_res.get("data") if isinstance(hist_res.get("data"), list) else (
            (hist_res.get("data") or {}).get("orders", []) if isinstance(hist_res.get("data"), dict) else []
        )
        return {
            "ok": bool(open_res.get("ok") and hist_res.get("ok")),
            "symbol": sym_u,
            "open_orders": open_list,
            "history_orders": hist_list,
            "open_ok": bool(open_res.get("ok")),
            "history_ok": bool(hist_res.get("ok")),
        }


register_adapter("bingx", "spot", BingXSpotAdapter)

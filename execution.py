import hashlib
import hmac
import json
import math
import os
import time
from urllib.parse import urlencode
import requests

import ai_analyst

ai_analyst.load_dotenv()

VST_BASE_URL = "https://open-api-vst.bingx.com"
LIVE_BASE_URL = "https://open-api.bingx.com"

_PRECISION_CACHE: dict[str, dict] = {}


def _base_url(exec_cfg: dict | None = None) -> str:
    mode = (exec_cfg or {}).get("mode", "vst").lower()
    return LIVE_BASE_URL if mode == "live" else VST_BASE_URL


def _credentials(exec_cfg: dict | None = None) -> tuple[str, str]:
    ai_analyst.load_dotenv()
    mode = (exec_cfg or {}).get("mode", "vst").lower()
    if mode == "live":
        k = os.getenv("BINGX_LIVE_API_KEY") or os.getenv("BINGX_API_KEY", "")
        s = os.getenv("BINGX_LIVE_SECRET_KEY") or os.getenv("BINGX_SECRET_KEY", "")
    else:
        k = os.getenv("BINGX_VST_API_KEY") or os.getenv("BINGX_API_KEY", "")
        s = os.getenv("BINGX_VST_SECRET_KEY") or os.getenv("BINGX_SECRET_KEY", "")
    return k.strip(), s.strip()


def _signed_request(
    method: str,
    path: str,
    params: dict | None = None,
    exec_cfg: dict | None = None,
    timeout: int = 12,
) -> dict:
    api_key, secret = _credentials(exec_cfg)
    if not api_key or not secret:
        return {"ok": False, "code": -1, "msg": "Missing BINGX_API_KEY / BINGX_SECRET_KEY in .env", "data": None}

    p = {k: v for k, v in (params or {}).items() if v is not None}
    p["recvWindow"] = 5000
    p["timestamp"] = int(time.time() * 1000)

    sorted_items = sorted(p.items(), key=lambda x: x[0])
    raw_query = "&".join(f"{k}={v}" for k, v in sorted_items)
    encoded_query = urlencode(sorted_items)
    sig = hmac.new(secret.encode("utf-8"), raw_query.encode("utf-8"), hashlib.sha256).hexdigest()

    url = f"{_base_url(exec_cfg)}{path}?{encoded_query}&signature={sig}"
    headers = {"X-BX-APIKEY": api_key}

    try:
        r = requests.request(method.upper(), url, headers=headers, timeout=timeout)
        j = r.json()
        ok = r.ok and j.get("code", -1) == 0
        return {"ok": ok, "code": j.get("code", r.status_code), "msg": j.get("msg", ""), "data": j.get("data")}
    except Exception as e:
        return {"ok": False, "code": -2, "msg": str(e), "data": None}


def get_contract_precision(symbol: str = "SOL-USDT", exec_cfg: dict | None = None) -> dict:
    """Fetches and caches quantityPrecision, pricePrecision, and tradeMinQuantity."""
    if symbol in _PRECISION_CACHE:
        return _PRECISION_CACHE[symbol]

    default = {"price_prec": 3, "qty_prec": 2, "min_qty": 0.04}
    try:
        r = requests.get(f"{_base_url(exec_cfg)}/openApi/swap/v2/quote/contracts", timeout=10)
        if r.ok and r.json().get("code") == 0:
            for c in r.json().get("data", []):
                if c.get("symbol") == symbol:
                    info = {
                        "price_prec": int(c.get("pricePrecision", 3)),
                        "qty_prec": int(c.get("quantityPrecision", 2)),
                        "min_qty": float(c.get("tradeMinQuantity", 0.04)),
                    }
                    _PRECISION_CACHE[symbol] = info
                    return info
    except Exception as e:
        print(f"[EXEC PRECISION ERR] {e}")
    return default


def _round_floor(val: float, prec: int) -> float:
    factor = 10 ** prec
    return math.floor(val * factor) / factor


def get_balance(exec_cfg: dict | None = None) -> dict:
    """Returns USDT / VST perpetual swap balance (v3 endpoint)."""
    return _signed_request("GET", "/openApi/swap/v3/user/balance", {}, exec_cfg)


def get_balance_summary(exec_cfg: dict | None = None) -> dict:
    """Normalizes BingX v2/v3 balance payloads into a single summary dict."""
    res = get_balance(exec_cfg)
    if not res.get("ok"):
        return res
    raw = res.get("data")
    item = None
    if isinstance(raw, list) and raw:
        item = raw[0]
    elif isinstance(raw, dict):
        item = raw.get("balance", raw)
    if not isinstance(item, dict):
        return {"ok": False, "code": -4, "msg": "Unexpected balance payload", "data": raw}
    return {
        "ok": True,
        "code": 0,
        "msg": "",
        "data": {
            "asset": item.get("asset", "VST"),
            "balance": float(item.get("balance", 0) or 0),
            "equity": float(item.get("equity", 0) or 0),
            "available": float(item.get("availableMargin", 0) or 0),
            "used": float(item.get("usedMargin", 0) or 0),
            "upnl": float(item.get("unrealizedProfit", 0) or 0),
        },
    }


def get_open_positions(symbol: str | None = None, exec_cfg: dict | None = None) -> dict:
    """Returns currently open perpetual swap positions."""
    params = {"symbol": symbol} if symbol else {}
    return _signed_request("GET", "/openApi/swap/v2/user/positions", params, exec_cfg)


def get_order(symbol: str, order_id: str | int, exec_cfg: dict | None = None) -> dict:
    """Queries a single order by orderId to fetch exact avgPrice and executedQty."""
    return _signed_request(
        "GET",
        "/openApi/swap/v2/trade/order",
        {"symbol": symbol, "orderId": str(order_id)},
        exec_cfg,
    )


def get_open_orders(symbol: str, exec_cfg: dict | None = None) -> dict:
    """Returns currently open orders (including pending SL/TP) for a symbol."""
    return _signed_request("GET", "/openApi/swap/v2/trade/openOrders", {"symbol": symbol}, exec_cfg)


def get_all_orders(symbol: str, limit: int = 25, exec_cfg: dict | None = None) -> dict:
    """Returns recent order history to classify SL vs TP vs manual closes."""
    return _signed_request(
        "GET",
        "/openApi/swap/v2/trade/allOrders",
        {"symbol": symbol, "limit": int(limit)},
        exec_cfg,
    )


def get_position_history(symbol: str, limit: int = 15, exec_cfg: dict | None = None) -> dict:
    """Returns recently closed Hedge Mode positions with realized PnL and close price."""
    return _signed_request(
        "GET",
        "/openApi/swap/v2/trade/positionHistory",
        {"symbol": symbol, "limit": int(limit)},
        exec_cfg,
    )


def cancel_side_orders(symbol: str, pos_side: str, exec_cfg: dict | None = None) -> list[dict]:
    """Cancels leftover open orders (e.g., orphan SL/TP) for one Hedge Mode side only."""
    side_u = pos_side.upper()
    open_res = get_open_orders(symbol, exec_cfg)
    if not open_res.get("ok"):
        return [open_res]
    raw = open_res.get("data")
    orders = raw.get("orders", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    results = []
    for o in orders:
        if isinstance(o, dict) and str(o.get("positionSide", "")).upper() == side_u and o.get("orderId"):
            results.append(
                _signed_request(
                    "DELETE",
                    "/openApi/swap/v2/trade/order",
                    {"symbol": symbol, "orderId": str(o["orderId"])},
                    exec_cfg,
                )
            )
    return results


def close_position_side(symbol: str, pos_side: str, qty: float, exec_cfg: dict | None = None) -> dict:
    """Closes a single Hedge Mode side (LONG or SHORT) at market and clears its open orders."""
    side_u = pos_side.upper()
    close_side = "SELL" if side_u == "LONG" else "BUY"
    prec = get_contract_precision(symbol, exec_cfg)
    q = _round_floor(float(qty), prec["qty_prec"])
    if q < prec["min_qty"]:
        return {"ok": False, "code": -3, "msg": f"Close qty {q} below min {prec['min_qty']}", "data": None}
    cancel_side_orders(symbol, side_u, exec_cfg)
    return _signed_request(
        "POST",
        "/openApi/swap/v2/trade/order",
        {
            "symbol": symbol,
            "side": close_side,
            "positionSide": side_u,
            "type": "MARKET",
            "quantity": q,
        },
        exec_cfg,
    )


def ensure_margin_and_leverage(symbol: str, leverage: int, side: str, exec_cfg: dict | None = None) -> dict:
    """Enforces ISOLATED margin and syncs Hedge Mode leverage for LONG/SHORT."""
    m_res = _signed_request(
        "POST",
        "/openApi/swap/v2/trade/marginType",
        {"symbol": symbol, "marginType": "ISOLATED"},
        exec_cfg,
    )
    l_res = _signed_request(
        "POST",
        "/openApi/swap/v2/trade/leverage",
        {"symbol": symbol, "side": side.upper(), "leverage": int(leverage)},
        exec_cfg,
    )
    return {"margin": m_res, "leverage": l_res}


def place_bracket_order(
    symbol: str,
    sig: dict,
    config: dict,
    test_only: bool = False,
) -> dict:
    """
    Places a Hedge Mode MARKET entry with attached STOP_MARKET (SL) and TAKE_PROFIT_MARKET (TP).
    Uses /order/test when test_only=True to validate payload & signature without executing.
    """
    exec_cfg = config.get("execution", {})
    risk_cfg = config.get("risk", {})
    leverage = int(risk_cfg.get("leverage", 10))

    maker_tp = bool(risk_cfg.get("maker_tp", False))
    pos_side = sig["side"].upper()  # "LONG" or "SHORT"
    order_side = "BUY" if pos_side == "LONG" else "SELL"

    prec = get_contract_precision(symbol, exec_cfg)
    qty = _round_floor(float(sig["qty"]), prec["qty_prec"])
    if qty < prec["min_qty"]:
        return {"ok": False, "code": -3, "msg": f"Qty {qty} below BingX min {prec['min_qty']}", "data": None}

    sl_px = round(float(sig["sl"]), prec["price_prec"])
    tp_px = round(float(sig["tp2"] if sig.get("exit_mode") == "Fixed R:R" else sig["tp1"]), prec["price_prec"])

    if not test_only:
        ensure_margin_and_leverage(symbol, leverage, pos_side, exec_cfg)

    sl_obj = {
        "type": "STOP_MARKET",
        "stopPrice": sl_px,
        "price": sl_px,
        "workingType": "MARK_PRICE",
    }
    tp_obj = {
        "type": "TAKE_PROFIT" if maker_tp else "TAKE_PROFIT_MARKET",
        "stopPrice": tp_px,
        "price": tp_px,
        "workingType": "MARK_PRICE",
    }

    params = {
        "symbol": symbol,
        "side": order_side,
        "positionSide": pos_side,
        "type": "MARKET",
        "quantity": qty,
        "stopLoss": json.dumps(sl_obj, separators=(",", ":")),
        "takeProfit": json.dumps(tp_obj, separators=(",", ":")),
    }

    endpoint = "/openApi/swap/v2/trade/order/test" if test_only else "/openApi/swap/v2/trade/order"
    res = _signed_request("POST", endpoint, params, exec_cfg)
    res["submitted"] = {
        "symbol": symbol,
        "side": order_side,
        "positionSide": pos_side,
        "qty": qty,
        "sl": sl_px,
        "tp": tp_px,
    }
    return res


def panic_close_all(symbol: str = "SOL-USDT", exec_cfg: dict | None = None) -> dict:
    """Cancels all open orders and market-closes all open positions on symbol."""
    cancel_res = _signed_request("DELETE", "/openApi/swap/v2/trade/allOpenOrders", {"symbol": symbol}, exec_cfg)
    close_res = _signed_request("POST", "/openApi/swap/v2/trade/closeAllPositions", {"symbol": symbol}, exec_cfg)
    return {"cancel": cancel_res, "close": close_res}


if __name__ == "__main__":
    print("=== BingX VST Execution Self-Test (Hedge Mode) ===")
    cfg = {"execution": {"mode": "vst"}, "risk": {"leverage": 10}}

    prec = get_contract_precision("SOL-USDT", cfg["execution"])
    print("1. Contract Precision:", prec)

    bal = get_balance_summary(cfg["execution"])
    print("2. VST Balance:", bal)

    pos = get_open_positions("SOL-USDT", cfg["execution"])
    print("3. Open Positions:", pos)

    sample_sig = {
        "side": "LONG",
        "qty": 1.0,
        "sl": 50.0,
        "tp1": 70.0,
        "tp2": 70.0,
        "exit_mode": "Fixed R:R",
    }
    test_res = place_bracket_order("SOL-USDT", sample_sig, cfg, test_only=True)
    print("4. Bracket Order Dry-Run (/order/test):", test_res)
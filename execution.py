from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import hashlib
import hmac
import json
import os
import re
import time
from urllib.parse import urlencode
import requests

import ai_analyst
import bingx_api

ai_analyst.load_dotenv()

VST_BASE_URL = "https://open-api-vst.bingx.com"
LIVE_BASE_URL = "https://open-api.bingx.com"

_PRECISION_CACHE: dict[str, dict] = {}
_TRANSIENT_CODES = {109500, 109421, 100410, 100413, 100421, -2}
_TRANSIENT_HTTP = {429, 500, 502, 503, 504}
_OPEN_ORDER_STATUSES = {"NEW", "PARTIALLY_FILLED", "OPEN", "PENDING", ""}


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


def make_client_order_id(signal_id: str, suffix: str = "") -> str:
    """Builds a deterministic lowercased BingX clientOrderID: strictly [a-z0-9_], max 32 chars."""
    raw = f"{signal_id}_{suffix}" if suffix else str(signal_id)
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_").lower()
    if not cleaned:
        cleaned = "ord"
    if len(cleaned) <= 32:
        return cleaned
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8].lower()
    if suffix:
        suf_c = re.sub(r"[^A-Za-z0-9_]+", "", suffix)[:4].lower()
        head_len = 32 - 1 - len(digest) - (len(suf_c) + 1 if suf_c else 0)
        head = cleaned[: max(1, head_len)].rstrip("_")
        cid = f"{head}_{digest}_{suf_c}" if suf_c else f"{head}_{digest}"
    else:
        head = cleaned[: 32 - 1 - len(digest)].rstrip("_")
        cid = f"{head}_{digest}"
    return cid[:32].lower()


def _signed_request(
    method: str,
    path: str,
    params: dict | None = None,
    exec_cfg: dict | None = None,
    timeout: int = 12,
    retry_safe: bool | None = None,
    max_retries: int = 3,
) -> dict:
    api_key, secret = _credentials(exec_cfg)
    if not api_key or not secret:
        return {"ok": False, "code": -1, "msg": "Missing BINGX_API_KEY / BINGX_SECRET_KEY in .env", "data": None}

    method_u = method.upper()
    allow_retry = (method_u == "GET") if retry_safe is None else bool(retry_safe)
    attempts = max(1, int(max_retries)) if allow_retry else 1

    last_out = {"ok": False, "code": -2, "msg": "No attempt made", "data": None}
    for attempt in range(attempts):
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
            r = requests.request(method_u, url, headers=headers, timeout=timeout)
            try:
                j = r.json()
                if not isinstance(j, dict):
                    j = {"code": r.status_code if not r.ok else -2, "msg": f"Non-dict JSON payload: {str(j)[:120]}", "data": None}
            except Exception:
                j = {"code": r.status_code if not r.ok else -2, "msg": f"Non-JSON HTTP {r.status_code}: {r.text[:160]}", "data": None}

            code = j.get("code", -1 if not r.ok else 0)
            try:
                code_int = int(code)
            except Exception:
                code_int = -1
            ok = r.ok and code_int == 0
            last_out = {"ok": ok, "code": code_int, "msg": j.get("msg", ""), "data": j.get("data")}
            if ok:
                return last_out

            is_transient = (r.status_code in _TRANSIENT_HTTP) or (code_int in _TRANSIENT_CODES)
            if not (allow_retry and is_transient and attempt < attempts - 1):
                return last_out
        except Exception as e:
            last_out = {"ok": False, "code": -2, "msg": str(e), "data": None}
            if not (allow_retry and attempt < attempts - 1):
                return last_out

        time.sleep(0.5 * (2 ** attempt))

    return last_out


def get_contract_precision(symbol: str = "SOL-USDT", exec_cfg: dict | None = None, ttl_sec: int = 3600) -> dict:
    """Fetches and caches (with TTL) quantityPrecision, pricePrecision, tradeMinQuantity, and tradeMinUSDT."""
    mode = (exec_cfg or {}).get("mode", "vst").lower()
    cache_key = f"{mode}:{symbol.upper()}"
    cached = _PRECISION_CACHE.get(cache_key)
    if cached and (time.time() - float(cached.get("ts", 0))) < ttl_sec:
        return cached

    default = {"price_prec": 3, "qty_prec": 2, "min_qty": 0.04, "min_usdt": 2.0, "ts": 0.0}
    try:
        r = requests.get(f"{_base_url(exec_cfg)}/openApi/swap/v2/quote/contracts", timeout=10)
        j = r.json() if r.ok else {}
        if r.ok and int(j.get("code", -1)) == 0:
            for c in (j.get("data") or []):
                if str(c.get("symbol", "")).upper() == symbol.upper():
                    info = {
                        "price_prec": int(c.get("pricePrecision", 3)),
                        "qty_prec": int(c.get("quantityPrecision", 2)),
                        "min_qty": float(c.get("tradeMinQuantity", 0.04)),
                        "min_usdt": float(c.get("tradeMinUSDT", 2.0) or 2.0),
                        "ts": time.time(),
                    }
                    _PRECISION_CACHE[cache_key] = info
                    return info
    except Exception as e:
        print(f"[EXEC PRECISION ERR] {e}")
    return cached or default


def _round_floor(val: float, prec: int) -> float:
    q = Decimal(10) ** (-max(0, int(prec)))
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_DOWN))


def _round_price(val: float, prec: int) -> float:
    q = Decimal(10) ** (-max(0, int(prec)))
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def extract_orders_list(res: dict | None) -> list[dict]:
    """Normalizes BingX openOrders / allOrders response data into a list of order dicts."""
    if not isinstance(res, dict) or not res.get("ok"):
        return []
    raw = res.get("data")
    if isinstance(raw, dict):
        items = raw.get("orders", [])
        return [o for o in items if isinstance(o, dict)] if isinstance(items, list) else []
    if isinstance(raw, list):
        return [o for o in raw if isinstance(o, dict)]
    return []


def find_bracket_orders(orders: list[dict], pos_side: str) -> dict:
    """Finds active SL and TP conditional orders for a single Hedge Mode positionSide."""
    side_u = pos_side.upper()
    sl_orders: list[dict] = []
    tp_orders: list[dict] = []
    for o in orders:
        if not isinstance(o, dict):
            continue
        if str(o.get("positionSide", "")).upper() != side_u:
            continue
        st = str(o.get("status", "")).upper()
        if st not in _OPEN_ORDER_STATUSES:
            continue
        otype = str(o.get("type") or o.get("origType") or "").upper()
        if "STOP" in otype and "TAKE_PROFIT" not in otype:
            sl_orders.append(o)
        elif "TAKE_PROFIT" in otype:
            tp_orders.append(o)
    return {"sl_orders": sl_orders, "tp_orders": tp_orders}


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


def get_position_history(
    symbol: str,
    limit: int = 20,
    exec_cfg: dict | None = None,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
) -> dict:
    """Returns recently closed Hedge Mode positions; always sends integer ms startTime & endTime."""
    end_ms = int(end_time_ms) if end_time_ms is not None else int(time.time() * 1000)
    start_ms = int(start_time_ms) if start_time_ms is not None else max(0, end_ms - 7 * 86_400_000)
    if start_ms >= end_ms:
        start_ms = max(0, end_ms - 60_000)
    return _signed_request(
        "GET",
        "/openApi/swap/v2/trade/positionHistory",
        {
            "symbol": symbol,
            "limit": int(limit),
            "startTime": start_ms,
            "endTime": end_ms,
        },
        exec_cfg,
    )


def cancel_order_by_id(symbol: str, order_id: str | int, exec_cfg: dict | None = None) -> dict:
    """Cancels a single specific order by orderId."""
    oid = str(order_id or "").strip()
    if not oid:
        return {"ok": False, "code": -3, "msg": "Empty orderId", "data": None}
    return _signed_request(
        "DELETE",
        "/openApi/swap/v2/trade/order",
        {"symbol": symbol, "orderId": oid},
        exec_cfg,
        retry_safe=True,
    )


def cancel_tracked_orders(symbol: str, order_ids: list[str] | tuple[str, ...], exec_cfg: dict | None = None) -> list[dict]:
    """Cancels only the specified tracked order IDs (never touches unrelated orders)."""
    seen: set[str] = set()
    results: list[dict] = []
    for raw_id in order_ids:
        oid = str(raw_id or "").strip()
        if not oid or oid in seen:
            continue
        seen.add(oid)
        results.append(cancel_order_by_id(symbol, oid, exec_cfg))
    return results


def cancel_side_orders(symbol: str, pos_side: str, exec_cfg: dict | None = None) -> list[dict]:
    """Cancels leftover open orders for one Hedge Mode side only (explicit cleanup/panic helper)."""
    side_u = pos_side.upper()
    open_res = get_open_orders(symbol, exec_cfg)
    if not open_res.get("ok"):
        return [open_res]
    orders = extract_orders_list(open_res)
    results = []
    for o in orders:
        if str(o.get("positionSide", "")).upper() == side_u and o.get("orderId"):
            results.append(cancel_order_by_id(symbol, o["orderId"], exec_cfg))
    return results


def close_position_side(
    symbol: str,
    pos_side: str,
    qty: float,
    exec_cfg: dict | None = None,
    tracked_order_ids: list[str] | None = None,
    client_order_id: str | None = None,
) -> dict:
    """
    Safely closes a single Hedge Mode side (LONG or SHORT) at market.
    Submits MARKET close FIRST (no reduceOnly in Hedge Mode). Only cancels tracked
    leftover orders AFTER the close succeeds, so a failed close never leaves a position naked.
    """
    side_u = pos_side.upper()
    close_side = "SELL" if side_u == "LONG" else "BUY"
    prec = get_contract_precision(symbol, exec_cfg)
    q = _round_floor(float(qty), prec["qty_prec"])
    if q < prec["min_qty"]:
        return {"ok": False, "code": -3, "msg": f"Close qty {q} below min {prec['min_qty']}", "data": None}

    params = {
        "symbol": symbol,
        "side": close_side,
        "positionSide": side_u,
        "type": "MARKET",
        "quantity": q,
    }
    if client_order_id:
        params["clientOrderID"] = make_client_order_id(client_order_id)

    close_res = _signed_request(
        "POST",
        "/openApi/swap/v2/trade/order",
        params,
        exec_cfg,
        retry_safe=bool(client_order_id),
    )
    if close_res.get("ok") and tracked_order_ids:
        close_res["cancelled_orders"] = cancel_tracked_orders(symbol, tracked_order_ids, exec_cfg)
    return close_res


def _is_noop_margin_or_lev(res: dict) -> bool:
    if res.get("ok"):
        return True
    code = res.get("code")
    msg = str(res.get("msg", "")).lower()
    if code in (80012, 100412):
        return True
    return any(tok in msg for tok in ("already", "no need", "not modified", "same margin", "unchanged"))


def ensure_margin_and_leverage(symbol: str, leverage: int, side: str, exec_cfg: dict | None = None) -> dict:
    """Enforces ISOLATED margin and syncs Hedge Mode leverage for LONG/SHORT."""
    m_res = _signed_request(
        "POST",
        "/openApi/swap/v2/trade/marginType",
        {"symbol": symbol, "marginType": "ISOLATED"},
        exec_cfg,
        retry_safe=True,
    )
    l_res = _signed_request(
        "POST",
        "/openApi/swap/v2/trade/leverage",
        {"symbol": symbol, "side": side.upper(), "leverage": int(leverage)},
        exec_cfg,
        retry_safe=True,
    )
    ok = _is_noop_margin_or_lev(m_res) and _is_noop_margin_or_lev(l_res)
    return {"ok": ok, "margin": m_res, "leverage": l_res}


def place_standalone_sl(
    symbol: str,
    pos_side: str,
    qty: float,
    sl_px: float,
    exec_cfg: dict | None = None,
    working_type: str = "CONTRACT_PRICE",
    client_order_id: str | None = None,
) -> dict:
    """
    Places a standalone Hedge Mode STOP_MARKET SL order (no reduceOnly in Hedge Mode,
    no 'price' field on STOP_MARKET).
    """
    side_u = pos_side.upper()
    close_side = "SELL" if side_u == "LONG" else "BUY"
    prec = get_contract_precision(symbol, exec_cfg)
    q = _round_floor(float(qty), prec["qty_prec"])
    stop_p = _round_price(float(sl_px), prec["price_prec"])
    if q < prec["min_qty"]:
        return {"ok": False, "code": -3, "msg": f"SL qty {q} below min {prec['min_qty']}", "data": None}

    params = {
        "symbol": symbol,
        "side": close_side,
        "positionSide": side_u,
        "type": "STOP_MARKET",
        "stopPrice": stop_p,
        "quantity": q,
        "workingType": working_type or "CONTRACT_PRICE",
    }
    if client_order_id:
        params["clientOrderID"] = make_client_order_id(client_order_id)

    res = _signed_request(
        "POST",
        "/openApi/swap/v2/trade/order",
        params,
        exec_cfg,
        retry_safe=bool(client_order_id),
    )
    res["submitted"] = params
    return res


def place_standalone_tp(
    symbol: str,
    pos_side: str,
    qty: float,
    tp_px: float,
    maker_tp: bool = True,
    exec_cfg: dict | None = None,
    working_type: str = "CONTRACT_PRICE",
    client_order_id: str | None = None,
) -> dict:
    """
    Places a standalone Hedge Mode TAKE_PROFIT / TAKE_PROFIT_MARKET TP order
    (no reduceOnly in Hedge Mode; 'price' sent only for limit TAKE_PROFIT).
    """
    side_u = pos_side.upper()
    close_side = "SELL" if side_u == "LONG" else "BUY"
    prec = get_contract_precision(symbol, exec_cfg)
    q = _round_floor(float(qty), prec["qty_prec"])
    tp_p = _round_price(float(tp_px), prec["price_prec"])
    if q < prec["min_qty"]:
        return {"ok": False, "code": -3, "msg": f"TP qty {q} below min {prec['min_qty']}", "data": None}

    params = {
        "symbol": symbol,
        "side": close_side,
        "positionSide": side_u,
        "type": "TAKE_PROFIT" if maker_tp else "TAKE_PROFIT_MARKET",
        "stopPrice": tp_p,
        "quantity": q,
        "workingType": working_type or "CONTRACT_PRICE",
    }
    if maker_tp:
        params["price"] = tp_p
    if client_order_id:
        params["clientOrderID"] = make_client_order_id(client_order_id)

    res = _signed_request(
        "POST",
        "/openApi/swap/v2/trade/order",
        params,
        exec_cfg,
        retry_safe=bool(client_order_id),
    )
    res["submitted"] = params
    return res


def _extract_active_side_positions(pos_res: dict, symbol: str) -> dict[str, dict]:
    active: dict[str, dict] = {}
    data = pos_res.get("data")
    if not isinstance(data, list):
        return active
    for p in data:
        if isinstance(p, dict) and str(p.get("symbol", "")).upper() == symbol.upper():
            amt = abs(float(p.get("positionAmt") or 0))
            if amt > 0:
                active[str(p.get("positionSide", "")).upper()] = p
    return active


def place_bracket_order(
    symbol: str,
    sig: dict,
    config: dict,
    test_only: bool = False,
    client_order_id: str | None = None,
) -> dict:
    """
    Places a Hedge Mode MARKET entry with atomic inline STOP_MARKET (SL) and
    TAKE_PROFIT / TAKE_PROFIT_MARKET (TP).
    Uses /order/test when test_only=True to validate payload & signature without executing.
    """
    exec_cfg = config.get("execution", {})
    risk_cfg = config.get("risk", {})
    leverage = int(risk_cfg.get("leverage", 10))
    maker_tp = bool(risk_cfg.get("maker_tp", False))
    sl_working_type = str(exec_cfg.get("sl_working_type", "CONTRACT_PRICE") or "CONTRACT_PRICE")
    tp_working_type = str(exec_cfg.get("tp_working_type", "CONTRACT_PRICE") or "CONTRACT_PRICE")

    pos_side = sig["side"].upper()  # "LONG" or "SHORT"
    order_side = "BUY" if pos_side == "LONG" else "SELL"

    prec = get_contract_precision(symbol, exec_cfg)
    qty = _round_floor(float(sig["qty"]), prec["qty_prec"])
    if qty < prec["min_qty"]:
        return {"ok": False, "code": -3, "msg": f"Qty {qty} below BingX min {prec['min_qty']}", "data": None}

    entry_ref = float(sig.get("entry") or 0.0)
    min_usdt = float(prec.get("min_usdt", 2.0))
    if entry_ref > 0 and (qty * entry_ref) < min_usdt:
        return {"ok": False, "code": -3, "msg": f"Notional ${qty * entry_ref:.2f} below BingX min ${min_usdt:.2f}", "data": None}

    entry_mode = str(sig.get("entry_mode", "taker") or "taker").lower()
    is_limit_entry = entry_mode == "maker_retest" and float(sig.get("limit_px") or sig.get("entry") or 0.0) > 0.0
    limit_px = _round_price(float(sig.get("limit_px") or entry_ref), prec["price_prec"]) if is_limit_entry else 0.0
    limit_tif = str(sig.get("limit_tif") or exec_cfg.get("limit_tif") or "PostOnly").strip() or "PostOnly"

    sl_px = _round_price(float(sig["sl"]), prec["price_prec"])
    tp_raw = float(sig["tp2"] if sig.get("exit_mode", "Fixed R:R") == "Fixed R:R" else sig["tp1"])
    tp_px = _round_price(tp_raw, prec["price_prec"])

    if not test_only:
        ml_res = ensure_margin_and_leverage(symbol, leverage, pos_side, exec_cfg)
        if not ml_res.get("ok"):
            return {
                "ok": False,
                "code": -5,
                "msg": f"Margin/leverage setup failed: margin={ml_res['margin'].get('msg')} lev={ml_res['leverage'].get('msg')}",
                "data": ml_res,
            }

        # Pre-flight live position check prevents duplicate same-side Hedge Mode entries
        pos_res = get_open_positions(symbol, exec_cfg)
        if not pos_res.get("ok") or not isinstance(pos_res.get("data"), list):
            return {
                "ok": False,
                "code": pos_res.get("code", -6),
                "msg": f"Pre-flight positions check failed: {pos_res.get('msg')}",
                "data": pos_res,
            }
        active_sides = _extract_active_side_positions(pos_res, symbol)
        if pos_side in active_sides:
            return {
                "ok": False,
                "code": -10,
                "msg": f"Same-side {pos_side} position already open on BingX ({active_sides[pos_side].get('positionAmt')})",
                "data": active_sides[pos_side],
            }

        # Pre-flight validate SL/TP against live ticker (or limit entry + SL clearance for maker_retest)
        tk = bingx_api.fetch_live_ticker(symbol, exec_cfg=exec_cfg)
        ref_px = float(tk.get("price") or entry_ref or 0.0)
        bracket_ref = limit_px if is_limit_entry else ref_px
        if bracket_ref > 0:
            if pos_side == "LONG" and (not (sl_px < bracket_ref < tp_px) or (is_limit_entry and ref_px > 0 and sl_px >= ref_px)):
                return {
                    "ok": False,
                    "code": -7,
                    "msg": f"Invalid LONG bracket vs ref {bracket_ref} (live {ref_px}): SL={sl_px}, TP={tp_px}",
                    "data": None,
                }
            if pos_side == "SHORT" and (not (tp_px < bracket_ref < sl_px) or (is_limit_entry and ref_px > 0 and sl_px <= ref_px)):
                return {
                    "ok": False,
                    "code": -7,
                    "msg": f"Invalid SHORT bracket vs ref {bracket_ref} (live {ref_px}): SL={sl_px}, TP={tp_px}",
                    "data": None,
                }

    # STOP_MARKET must NOT include 'price'; TAKE_PROFIT limit includes 'price' only when maker_tp=True
    sl_obj = {
        "type": "STOP_MARKET",
        "stopPrice": sl_px,
        "workingType": sl_working_type,
    }
    tp_obj = {
        "type": "TAKE_PROFIT" if maker_tp else "TAKE_PROFIT_MARKET",
        "stopPrice": tp_px,
        "workingType": tp_working_type,
    }
    if maker_tp:
        tp_obj["price"] = tp_px

    cid = make_client_order_id(client_order_id) if client_order_id else (
        make_client_order_id(sig["signal_id"]) if sig.get("signal_id") else None
    )

    params = {
        "symbol": symbol,
        "side": order_side,
        "positionSide": pos_side,
        "type": "LIMIT" if is_limit_entry else "MARKET",
        "quantity": qty,
        "stopLoss": json.dumps(sl_obj, separators=(",", ":")),
        "takeProfit": json.dumps(tp_obj, separators=(",", ":")),
    }
    if is_limit_entry:
        params["price"] = limit_px
        params["timeInForce"] = limit_tif
    if cid:
        params["clientOrderID"] = cid

    endpoint = "/openApi/swap/v2/trade/order/test" if test_only else "/openApi/swap/v2/trade/order"
    res = _signed_request("POST", endpoint, params, exec_cfg, retry_safe=bool(cid))

    # Detect immediate PostOnly rejection/cancellation when price already crossed limit_px
    postonly_rejected = False
    if is_limit_entry and limit_tif.lower().replace("-", "") == "postonly" and not test_only:
        msg_low = str(res.get("msg") or "").lower()
        raw_d = res.get("data") or {}
        ord_d = raw_d.get("order", raw_d) if isinstance(raw_d, dict) else {}
        ord_st = str(ord_d.get("status") or "").upper() if isinstance(ord_d, dict) else ""
        ord_eq = float(ord_d.get("executedQty") or 0.0) if isinstance(ord_d, dict) else 0.0
        reject_tokens = ("postonly", "post only", "post-only", "immediately match", "would cross", "maker")
        if (not res.get("ok") and any(tok in msg_low for tok in reject_tokens)) or (
            res.get("ok") and ord_st in ("CANCELED", "CANCELLED", "EXPIRED", "REJECTED") and ord_eq <= 0.0
        ):
            postonly_rejected = True
            res["ok"] = False
            if not res.get("msg"):
                res["msg"] = f"PostOnly order {ord_st or 'rejected'} (price crossed limit {limit_px})"
    res["postonly_rejected"] = postonly_rejected

    submitted = {
        "symbol": symbol,
        "side": order_side,
        "positionSide": pos_side,
        "qty": qty,
        "sl": sl_px,
        "tp": tp_px,
        "sl_obj": sl_obj,
        "tp_obj": tp_obj,
        "sl_working_type": sl_working_type,
        "tp_working_type": tp_working_type,
        "maker_tp": maker_tp,
        "clientOrderID": cid,
    }
    if is_limit_entry:
        submitted["entry_mode"] = "maker_retest"
        submitted["limit_px"] = limit_px
        submitted["limit_tif"] = limit_tif
    res["submitted"] = submitted
    return res


def panic_close_all(symbol: str = "SOL-USDT", exec_cfg: dict | None = None) -> dict:
    """Cancels all open orders and market-closes all open positions on symbol."""
    cancel_res = _signed_request("DELETE", "/openApi/swap/v2/trade/allOpenOrders", {"symbol": symbol}, exec_cfg, retry_safe=True)
    close_res = _signed_request("POST", "/openApi/swap/v2/trade/closeAllPositions", {"symbol": symbol}, exec_cfg)
    return {"cancel": cancel_res, "close": close_res}


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cfg_path = os.path.join(base_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    pairs = cfg.get("pairs") if isinstance(cfg.get("pairs"), dict) and cfg.get("pairs") else None
    sym = next(iter(pairs), "SOL-USDT") if pairs else (cfg.get("symbols", ["SOL-USDT"])[0])
    exec_cfg = cfg.get("execution", {})
    risk_cfg = cfg.get("risk", {})
    print(f"=== BingX Execution Self-Test (config.json | mode={exec_cfg.get('mode')} | maker_tp={risk_cfg.get('maker_tp')}) ===")

    prec = get_contract_precision(sym, exec_cfg)
    print("1. Contract Precision:", prec)

    bal = get_balance_summary(exec_cfg)
    print("2. Balance Summary:", bal)

    pos = get_open_positions(sym, exec_cfg)
    print("3. Open Positions:", pos)

    tk = bingx_api.fetch_live_ticker(sym, exec_cfg=exec_cfg)
    ref_px = float(tk.get("price") or 60.0)
    sample_sig = {
        "signal_id": f"{sym}_{int(time.time() * 1000)}_SELFTEST",
        "side": "LONG",
        "qty": max(float(prec.get("min_qty", 0.04)), round(10.0 / ref_px, prec.get("qty_prec", 2))),
        "entry": ref_px,
        "sl": round(ref_px * 0.95, prec.get("price_prec", 3)),
        "tp1": round(ref_px * 1.10, prec.get("price_prec", 3)),
        "tp2": round(ref_px * 1.10, prec.get("price_prec", 3)),
        "exit_mode": risk_cfg.get("exit_mode", "Fixed R:R"),
    }
    test_res = place_bracket_order(sym, sample_sig, cfg, test_only=True)
    print(f"4a. {sym} MARKET Bracket Dry-Run (/order/test):", test_res)
    sub = test_res.get("submitted", {})
    print("   - sl_obj (must omit 'price'):", sub.get("sl_obj"))
    print("   - tp_obj (maker_tp=" + str(sub.get("maker_tp")) + "):", sub.get("tp_obj"))
    print("   - clientOrderID:", sub.get("clientOrderID"), f"(len={len(sub.get('clientOrderID') or '')})")

    # 4b. HYPE-USDT LIMIT PostOnly + inline STOP_MARKET / TAKE_PROFIT /order/test
    hype_sym = "HYPE-USDT"
    hype_prec = get_contract_precision(hype_sym, exec_cfg)
    hype_tk = bingx_api.fetch_live_ticker(hype_sym, exec_cfg=exec_cfg)
    hype_ref = float(hype_tk.get("price") or 25.0)
    hype_lim = _round_price(hype_ref * 0.99, hype_prec.get("price_prec", 3))
    hype_sig = {
        "signal_id": f"{hype_sym}_{int(time.time() * 1000)}_SELFTEST_PO",
        "side": "LONG",
        "qty": max(float(hype_prec.get("min_qty", 0.1)), round(10.0 / hype_lim, hype_prec.get("qty_prec", 2))),
        "entry": hype_lim,
        "limit_px": hype_lim,
        "entry_mode": "maker_retest",
        "limit_tif": "PostOnly",
        "sl": round(hype_lim * 0.98, hype_prec.get("price_prec", 3)),
        "tp1": round(hype_lim * 1.032, hype_prec.get("price_prec", 3)),
        "tp2": round(hype_lim * 1.032, hype_prec.get("price_prec", 3)),
        "exit_mode": "Fixed R:R",
    }
    hype_res = place_bracket_order(hype_sym, hype_sig, cfg, test_only=True)
    print(f"4b. {hype_sym} LIMIT PostOnly Bracket Dry-Run (/order/test):", hype_res)
    hsub = hype_res.get("submitted", {})
    print("   - limit_px / limit_tif:", hsub.get("limit_px"), hsub.get("limit_tif"))
    print("   - sl_obj / tp_obj:", hsub.get("sl_obj"), hsub.get("tp_obj"))
    print("   - clientOrderID:", hsub.get("clientOrderID"), f"(len={len(hsub.get('clientOrderID') or '')})")

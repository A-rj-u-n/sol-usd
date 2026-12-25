import hashlib
import hmac
import json
import os
import time
from urllib.parse import urlencode
import requests

import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "bt_cache")
LIVE_BASE = "https://open-api.bingx.com"
VST_BASE = "https://open-api-vst.bingx.com"


def _load_env_fallback() -> None:
    env_path = os.path.join(BASE_DIR, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_env_fallback()


def _get_keys(mode: str = "live") -> tuple[str, str]:
    m = (mode or "live").lower()
    if m == "vst":
        k = os.getenv("BINGX_VST_API_KEY") or os.getenv("BINGX_API_KEY", "")
        s = os.getenv("BINGX_VST_SECRET_KEY") or os.getenv("BINGX_SECRET_KEY", "")
        return k.strip(), s.strip()
    k = os.getenv("BINGX_LIVE_API_KEY") or os.getenv("BINGX_API_KEY", "")
    s = os.getenv("BINGX_LIVE_SECRET_KEY") or os.getenv("BINGX_SECRET_KEY", "")
    return k.strip(), s.strip()


def _signed_get(path: str, params: dict | None = None, mode: str = "live", timeout: int = 12) -> dict:
    api_key, secret = _get_keys(mode)
    if not api_key or not secret:
        return {"ok": False, "msg": "Missing BingX API keys in .env"}

    p = dict(params or {})
    p["recvWindow"] = "5000"
    p["timestamp"] = str(int(time.time() * 1000))
    sorted_items = sorted((str(k), str(v)) for k, v in p.items())
    # BingX HMAC invariant: sign raw unencoded sorted query, transmit URL-encoded query
    raw_query = "&".join(f"{k}={v}" for k, v in sorted_items)
    sig = hmac.new(secret.encode("utf-8"), raw_query.encode("utf-8"), hashlib.sha256).hexdigest()
    base = VST_BASE if (mode or "").lower() == "vst" else LIVE_BASE
    url = f"{base}{path}?{urlencode(sorted_items)}&signature={sig}"

    try:
        r = requests.get(url, headers={"X-BX-APIKEY": api_key}, timeout=timeout)
        body = r.json()
        if int(body.get("code", -1)) == 0:
            return {"ok": True, "data": body.get("data")}
        return {"ok": False, "code": body.get("code"), "msg": body.get("msg", r.text[:200])}
    except Exception as e:
        return {"ok": False, "msg": str(e)}


def get_live_commission_rates(mode: str = "live", refresh: bool = False) -> dict:
    """
    Fetches live account taker & maker fee % from GET /openApi/swap/v2/user/commissionRate.
    Cached 24h in bt_cache/. Falls back to VIP-0 defaults (0.05% / 0.02%) if keys are absent.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    m = (mode or "live").lower()
    cache_path = os.path.join(CACHE_DIR, f"commission_{m}.json")

    if not refresh and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if time.time() - float(cached.get("ts", 0)) < 86_400:
                return cached
        except Exception:
            pass

    res = _signed_get("/openApi/swap/v2/user/commissionRate", mode=m)
    if res.get("ok") and isinstance(res.get("data"), dict):
        comm = res["data"].get("commission", res["data"])
        taker_pct = round(float(comm.get("takerCommissionRate") or 0.0005) * 100.0, 5)
        maker_pct = round(float(comm.get("makerCommissionRate") or 0.0002) * 100.0, 5)
        out = {
            "ts": time.time(),
            "taker_pct": taker_pct,
            "maker_pct": maker_pct,
            "source": f"bingx_api_{m}",
        }
        state_io.atomic_write_json(cache_path, out)
        return out

    return {
        "ts": time.time(),
        "taker_pct": 0.05,
        "maker_pct": 0.02,
        "source": f"fallback ({res.get('msg', 'no_keys')})",
    }


def _parse_contract_item(item: dict) -> dict:
    sym = str(item.get("symbol", "")).upper()
    p_prec = int(item.get("pricePrecision", 3))
    q_prec = int(item.get("quantityPrecision", 2))
    return {
        "symbol": sym,
        "price_prec": p_prec,
        "qty_prec": q_prec,
        "mintick": round(10.0 ** (-p_prec), p_prec + 2),
        "min_qty": float(item.get("tradeMinQuantity") or 0.01),
        "min_usdt": float(item.get("tradeMinUSDT") or 2.0),
    }


def validate_bingx_contract(symbol: str, base_url: str = LIVE_BASE, timeout: int = 12) -> dict:
    """
    Validates a symbol live against GET /openApi/swap/v2/quote/contracts.
    Rejects unlisted, offline, or API-disabled symbols cleanly and caches valid specs.
    """
    sym_u = str(symbol or "").upper().strip()
    if not sym_u:
        return {"ok": False, "code": 109418, "msg": "Empty symbol"}

    try:
        r = requests.get(f"{base_url}/openApi/swap/v2/quote/contracts", timeout=timeout)
        r.raise_for_status()
        body = r.json()
    except Exception as e:
        return {"ok": False, "code": -2, "msg": f"BingX contracts fetch failed: {e}"}

    code = int(body.get("code", -1) or 0)
    if code != 0 or not isinstance(body.get("data"), list):
        return {"ok": False, "code": code, "msg": str(body.get("msg") or "Invalid contracts response")}

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, "contracts_cache.json")
    contracts: dict[str, dict] = {}
    matched_raw = None
    for item in body["data"]:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol", "")).upper()
        if not sym:
            continue
        contracts[sym] = _parse_contract_item(item)
        if sym == sym_u:
            matched_raw = item

    if contracts:
        state_io.atomic_write_json(cache_path, {"ts": time.time(), "contracts": contracts})

    if matched_raw is None:
        return {"ok": False, "code": 109418, "msg": f"Symbol {sym_u} not listed on BingX Perpetual Swap"}

    status = matched_raw.get("status", 1)
    api_open = str(matched_raw.get("apiStateOpen", "true")).lower()
    if int(status if status is not None else 1) != 1 or api_open == "false":
        return {"ok": False, "code": 109419, "msg": f"Symbol {sym_u} is offline or disabled for API trading"}

    return {"ok": True, "code": 0, "spec": contracts[sym_u]}


def get_contract_spec(symbol: str, refresh: bool = False) -> dict:
    """
    Fetches live BingX contract mintick, quantity precision, and min order size
    from GET /openApi/swap/v2/quote/contracts (cached 24h).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, "contracts_cache.json")
    contracts: dict[str, dict] = {}

    if not refresh and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if time.time() - float(payload.get("ts", 0)) < 86_400:
                contracts = payload.get("contracts", {})
        except Exception:
            contracts = {}

    if not contracts:
        try:
            r = requests.get(f"{LIVE_BASE}/openApi/swap/v2/quote/contracts", timeout=15)
            r.raise_for_status()
            body = r.json()
            if int(body.get("code", -1)) == 0 and isinstance(body.get("data"), list):
                for item in body["data"]:
                    sym = str(item.get("symbol", "")).upper()
                    if not sym:
                        continue
                    p_prec = int(item.get("pricePrecision", 3))
                    q_prec = int(item.get("quantityPrecision", 2))
                    contracts[sym] = {
                        "symbol": sym,
                        "price_prec": p_prec,
                        "qty_prec": q_prec,
                        "mintick": round(10.0 ** (-p_prec), p_prec + 2),
                        "min_qty": float(item.get("tradeMinQuantity") or 0.01),
                        "min_usdt": float(item.get("tradeMinUSDT") or 2.0),
                    }
                state_io.atomic_write_json(cache_path, {"ts": time.time(), "contracts": contracts})
        except Exception as e:
            print(f"[SPECS WARN] BingX contracts fetch failed ({e}); using default.")

    sym_u = symbol.upper()
    return contracts.get(
        sym_u,
        {"symbol": sym_u, "price_prec": 3, "qty_prec": 2, "mintick": 0.001, "min_qty": 0.04, "min_usdt": 2.0},
    )


def fetch_trade_realized_fees(symbol: str, start_ms: int, end_ms: int, mode: str = "live") -> dict:
    """
    Stage 2 helper: queries GET /openApi/swap/v2/user/income over a closed trade's
    lifetime to sum exact TRADING_FEE, FUNDING_FEE, and REALIZED_PNL in USDT.
    """
    res = _signed_get(
        "/openApi/swap/v2/user/income",
        params={"symbol": symbol.upper(), "startTime": start_ms, "endTime": end_ms, "limit": 200},
        mode=mode,
    )
    if not res.get("ok") or not isinstance(res.get("data"), list):
        return {"ok": False, "fee_usd": 0.0, "funding_usd": 0.0, "realized_pnl_usd": 0.0}

    fee_usd = 0.0
    funding_usd = 0.0
    realized_pnl_usd = 0.0
    for row in res["data"]:
        itype = str(row.get("incomeType", "")).upper()
        amt = float(row.get("income") or 0.0)
        if itype == "TRADING_FEE":
            fee_usd += amt
        elif itype == "FUNDING_FEE":
            funding_usd += amt
        elif itype == "REALIZED_PNL":
            realized_pnl_usd += amt

    return {
        "ok": True,
        "fee_usd": round(fee_usd, 6),
        "funding_usd": round(funding_usd, 6),
        "realized_pnl_usd": round(realized_pnl_usd, 6),
        "net_usd": round(realized_pnl_usd + fee_usd + funding_usd, 6),
    }
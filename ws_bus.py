"""
Resilient, Non-Blocking BingX Swap WebSocket Bus.

Optional dependency: `websocket-client` (imported lazily).
If not installed OR config['ws_bus']['enabled'] is False, fails open cleanly to REST polling.

Protocol invariants:
  - Public endpoint:  wss://open-api-swap.bingx.com/swap-market
  - Private endpoint: wss://open-api-swap.bingx.com/swap-market?listenKey={listenKey}
  - GZIP-decompresses all binary frames automatically.
  - Replies immediately to server 'Ping' (case-insensitive) with text 'Pong'.
  - ListenKey lifecycle: POST create, PUT extend every 30 min (before 60m expiry), DELETE on shutdown.
  - Bounded exponential reconnect backoff: 2s -> 5s -> 15s -> 30s.
"""

from __future__ import annotations

import gzip
import json
import os
import queue
import threading
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests

PUBLIC_WS_URL = "wss://open-api-swap.bingx.com/swap-market"
PRIVATE_WS_URL_FMT = "wss://open-api-swap.bingx.com/swap-market?listenKey={listen_key}"
LISTEN_KEY_PATH = "/openApi/user/auth/userDataStream"
BACKOFF_SCHEDULE = (2, 5, 15, 30)


def decompress_frame(raw: bytes | str) -> str:
    """Decompresses BingX GZIP binary WS frames into UTF-8 text."""
    if isinstance(raw, (bytes, bytearray)):
        try:
            return gzip.decompress(raw).decode("utf-8", errors="replace")
        except Exception:
            return raw.decode("utf-8", errors="replace")
    return str(raw or "")


def _is_ping_frame(text: str) -> tuple[bool, str]:
    t = str(text or "").strip()
    if t.lower() == "ping":
        return True, "Pong"
    if t.startswith("{") and '"ping"' in t.lower():
        try:
            obj = json.loads(t)
            if isinstance(obj, dict) and "ping" in {k.lower() for k in obj.keys()}:
                return True, "Pong"
        except Exception:
            pass
    return False, ""


def _rest_base_for_mode(cfg: dict[str, Any] | None) -> str:
    mode = str(((cfg or {}).get("execution") or {}).get("mode", "vst")).lower()
    return "https://open-api.bingx.com" if mode == "live" else "https://open-api-vst.bingx.com"


def _api_key_for_mode(cfg: dict[str, Any] | None) -> str:
    mode = str(((cfg or {}).get("execution") or {}).get("mode", "vst")).lower()
    if mode == "live":
        return (os.getenv("BINGX_LIVE_API_KEY") or os.getenv("BINGX_API_KEY", "")).strip()
    return (os.getenv("BINGX_VST_API_KEY") or os.getenv("BINGX_API_KEY", "")).strip()


class BingXWebSocketBus:
    """Thread-safe public/private BingX Swap WS bus with clean REST fallback."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or {}
        ws_cfg = self.cfg.get("ws_bus") or {}
        self.enabled = bool(ws_cfg.get("enabled", False))
        self.listen_key_renew_min = max(5.0, min(50.0, float(ws_cfg.get("listen_key_renew_min", 30.0))))
        self.reconnect_max_sec = max(2.0, float(ws_cfg.get("reconnect_max_sec", 30.0)))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._connected = False
        self._listen_key: str | None = None
        self._listen_key_ts: float = 0.0
        self._reconnect_attempts = 0

        # Thread-safe kline cache: (SYMBOL, tf) -> {"rows": {ts_ms: dict}, "updated_ts": float}
        self._kline_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._subscriptions: list[tuple[str, str]] = []
        self._fill_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=200)
        self._fill_callbacks: list[Callable[[dict[str, Any]], Any]] = []
        self._pub_thread: threading.Thread | None = None
        self._priv_thread: threading.Thread | None = None
        self._pub_ws: Any = None
        self._priv_ws: Any = None

    def register_fill_callback(self, cb: Callable[[dict[str, Any]], Any]) -> None:
        with self._lock:
            self._fill_callbacks.append(cb)

    def next_backoff_sec(self) -> float:
        idx = min(self._reconnect_attempts, len(BACKOFF_SCHEDULE) - 1)
        val = float(BACKOFF_SCHEDULE[idx])
        self._reconnect_attempts += 1
        return min(val, self.reconnect_max_sec)

    def reset_backoff(self) -> None:
        self._reconnect_attempts = 0

    def is_connected(self) -> bool:
        with self._lock:
            return bool(self._connected)

    # --- ListenKey Lifecycle (POST create / PUT extend / DELETE close) ---

    def create_listen_key(self, now_ts: float | None = None) -> str | None:
        api_key = _api_key_for_mode(self.cfg)
        if not api_key:
            return None
        url = f"{_rest_base_for_mode(self.cfg)}{LISTEN_KEY_PATH}"
        try:
            r = requests.post(url, headers={"X-BX-APIKEY": api_key}, timeout=10)
            if not r.ok:
                return None
            j = r.json()
            lk = str((j or {}).get("listenKey") or ((j.get("data") or {}).get("listenKey") if isinstance(j.get("data"), dict) else "") or "").strip()
            if lk:
                with self._lock:
                    self._listen_key = lk
                    self._listen_key_ts = float(now_ts if now_ts is not None else time.time())
                return lk
        except Exception:
            pass
        return None

    def should_renew_listen_key(self, now_ts: float | None = None) -> bool:
        with self._lock:
            if not self._listen_key:
                return False
            now = float(now_ts if now_ts is not None else time.time())
            return (now - self._listen_key_ts) >= (self.listen_key_renew_min * 60.0)

    def extend_listen_key(self, now_ts: float | None = None) -> bool:
        api_key = _api_key_for_mode(self.cfg)
        with self._lock:
            lk = self._listen_key
        if not api_key or not lk:
            return False
        url = f"{_rest_base_for_mode(self.cfg)}{LISTEN_KEY_PATH}"
        try:
            r = requests.put(url, params={"listenKey": lk}, headers={"X-BX-APIKEY": api_key}, timeout=10)
            if r.ok:
                with self._lock:
                    self._listen_key_ts = float(now_ts if now_ts is not None else time.time())
                return True
        except Exception:
            pass
        return False

    def delete_listen_key(self) -> bool:
        api_key = _api_key_for_mode(self.cfg)
        with self._lock:
            lk = self._listen_key
            self._listen_key = None
            self._listen_key_ts = 0.0
        if not api_key or not lk:
            return False
        url = f"{_rest_base_for_mode(self.cfg)}{LISTEN_KEY_PATH}"
        try:
            r = requests.delete(url, params={"listenKey": lk}, headers={"X-BX-APIKEY": api_key}, timeout=10)
            return bool(r.ok)
        except Exception:
            return False

    def private_ws_url(self) -> str | None:
        with self._lock:
            lk = self._listen_key
        return PRIVATE_WS_URL_FMT.format(listen_key=lk) if lk else None

    # --- Frame Processing (GZIP + Ping/Pong + Kline Cache + Order Fill Events) ---

    def handle_ws_message(
        self,
        raw: bytes | str,
        send_fn: Callable[[str], Any] | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Processes a single raw WS frame (bytes/GZIP or str)."""
        text = decompress_frame(raw)
        is_ping, reply = _is_ping_frame(text)
        if is_ping:
            if send_fn is not None:
                send_fn(reply)
            return {"type": "ping", "replied": reply}

        try:
            msg = json.loads(text)
        except Exception:
            return {"type": "unknown", "raw": text[:120]}

        if not isinstance(msg, dict):
            return {"type": "unknown"}

        now = float(now_ts if now_ts is not None else time.time())

        # Private order / account fill updates
        ev_type = str(msg.get("e") or "").upper()
        if ev_type in ("ORDER_TRADE_UPDATE", "ACCOUNT_UPDATE"):
            self._enqueue_fill_event(msg)
            return {"type": ev_type, "event": msg}

        # Public kline channel update: dataType like "SOL-USDT@kline_15m"
        dtype = str(msg.get("dataType") or "")
        if "@kline_" in dtype:
            sym_part, tf_part = dtype.split("@kline_", 1)
            sym_u = sym_part.upper().strip()
            tf_l = tf_part.lower().strip()
            raw_d = msg.get("data")
            items = raw_d if isinstance(raw_d, list) else ([raw_d] if isinstance(raw_d, dict) else [])
            added = 0
            for k in items:
                if not isinstance(k, dict):
                    continue
                try:
                    bar = {
                        "ts": int(k.get("T") or k.get("t") or k.get("time") or 0),
                        "open": float(k.get("o") if k.get("o") is not None else k.get("open", 0)),
                        "high": float(k.get("h") if k.get("h") is not None else k.get("high", 0)),
                        "low": float(k.get("l") if k.get("l") is not None else k.get("low", 0)),
                        "close": float(k.get("c") if k.get("c") is not None else k.get("close", 0)),
                        "volume": float(k.get("v") if k.get("v") is not None else k.get("volume", 0)),
                    }
                    if bar["ts"] <= 0:
                        continue
                    with self._lock:
                        bucket = self._kline_cache.setdefault((sym_u, tf_l), {"rows": {}, "updated_ts": now})
                        bucket["rows"][bar["ts"]] = bar
                        bucket["updated_ts"] = now
                        if len(bucket["rows"]) > 500:
                            oldest_keys = sorted(bucket["rows"].keys())[:-500]
                            for ok_ts in oldest_keys:
                                bucket["rows"].pop(ok_ts, None)
                    added += 1
                except Exception:
                    continue
            return {"type": "kline", "symbol": sym_u, "tf": tf_l, "bars_updated": added}

        return {"type": "other", "keys": list(msg.keys())[:5]}

    def _enqueue_fill_event(self, event: dict[str, Any]) -> None:
        try:
            self._fill_queue.put_nowait(event)
        except queue.Full:
            pass
        with self._lock:
            cbs = list(self._fill_callbacks)
        for cb in cbs:
            try:
                cb(event)
            except Exception:
                pass

    def pop_fill_events(self, max_items: int = 20) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(max_items):
            try:
                out.append(self._fill_queue.get_nowait())
            except queue.Empty:
                break
        return out

    def get_cached_klines(
        self,
        symbol: str,
        tf: str,
        min_bars: int = 1,
        max_age_sec: float = 120.0,
        now_ts: float | None = None,
    ) -> pd.DataFrame | None:
        """Returns cached WS DataFrame when fresh and sufficient; else None (caller falls back to REST)."""
        sym_u = str(symbol or "").upper().strip()
        tf_l = str(tf or "").lower().strip()
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            bucket = self._kline_cache.get((sym_u, tf_l))
            if not bucket:
                return None
            if (now - float(bucket.get("updated_ts", 0.0))) > max_age_sec:
                return None
            rows = list(bucket["rows"].values())
        if len(rows) < min_bars:
            return None
        df = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
        df["ts"] = df["ts"].astype(np.int64)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = df[col].astype(float)
        return df

    def build_subscribe_payloads(self, subscriptions: list[tuple[str, str]] | None = None) -> list[dict[str, str]]:
        subs = subscriptions if subscriptions is not None else self._subscriptions
        return [
            {
                "id": f"sub_{sym}_{tf}",
                "reqType": "sub",
                "dataType": f"{str(sym).upper()}@kline_{str(tf).lower()}",
            }
            for sym, tf in subs
        ]

    # --- Optional Background Loop (requires websocket-client; fails open cleanly if absent) ---

    def start(self, subscriptions: list[tuple[str, str]] | None = None) -> bool:
        if not self.enabled:
            return False
        try:
            import websocket  # type: ignore
        except ImportError:
            print("[WS BUS] Optional dependency 'websocket-client' not installed; continuing with REST fallback.")
            return False

        self._subscriptions = list(subscriptions or [])
        self._stop_event.clear()

        def _run_public() -> None:
            while not self._stop_event.is_set():
                try:
                    def _on_open(ws):
                        with self._lock:
                            self._connected = True
                        self.reset_backoff()
                        for payload in self.build_subscribe_payloads():
                            ws.send(json.dumps(payload))

                    def _on_msg(ws, msg):
                        self.handle_ws_message(msg, send_fn=lambda txt: ws.send(txt))

                    def _on_close(ws, *a):
                        with self._lock:
                            self._connected = False

                    ws = websocket.WebSocketApp(
                        PUBLIC_WS_URL,
                        on_open=_on_open,
                        on_message=_on_msg,
                        on_close=_on_close,
                    )
                    self._pub_ws = ws
                    ws.run_forever()
                except Exception as e:
                    print(f"[WS BUS PUB ERR] {e}")
                with self._lock:
                    self._connected = False
                if not self._stop_event.is_set():
                    time.sleep(self.next_backoff_sec())

        def _run_private() -> None:
            while not self._stop_event.is_set():
                lk = self.create_listen_key()
                if not lk:
                    time.sleep(self.next_backoff_sec())
                    continue
                url = self.private_ws_url()
                if not url:
                    continue
                try:
                    ws = websocket.WebSocketApp(
                        url,
                        on_message=lambda ws, msg: self.handle_ws_message(msg, send_fn=lambda txt: ws.send(txt)),
                    )
                    self._priv_ws = ws
                    ws.run_forever()
                except Exception as e:
                    print(f"[WS BUS PRIV ERR] {e}")
                if not self._stop_event.is_set():
                    time.sleep(self.next_backoff_sec())

        self._pub_thread = threading.Thread(target=_run_public, daemon=True)
        self._pub_thread.start()
        if _api_key_for_mode(self.cfg):
            self._priv_thread = threading.Thread(target=_run_private, daemon=True)
            self._priv_thread.start()
        return True

    def maybe_renew_listen_key(self, now_ts: float | None = None) -> bool:
        if not self.enabled:
            return False
        if self.should_renew_listen_key(now_ts=now_ts):
            return self.extend_listen_key(now_ts=now_ts)
        return False

    def stop(self) -> None:
        self._stop_event.set()
        for ws in (self._pub_ws, self._priv_ws):
            try:
                if ws is not None:
                    ws.close()
            except Exception:
                pass
        with self._lock:
            self._connected = False
        self.delete_listen_key()

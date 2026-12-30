"""Abstract MarketAdapter interface, thread-safe IPRateLimiter, and adapter factory."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Any

import pandas as pd


class IPRateLimiter:
    """
    Thread-safe sliding-window IP quota limiter + optional per-endpoint pacing.

    BingX shares a 500 req / 10s IP quota across public endpoints; defaulting to
    400 req / 10s preserves a 100-req safety buffer. Swap market-data endpoints
    can pass min_interval_sec=1.05 via acquire(endpoint_key=...).
    """

    def __init__(
        self,
        max_requests: int = 400,
        window_sec: float = 10.0,
        default_min_interval_sec: float = 0.0,
    ) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_sec = max(0.1, float(window_sec))
        self.default_min_interval_sec = max(0.0, float(default_min_interval_sec))
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()
        self._last_endpoint_ts: dict[str, float] = {}

    def acquire(self, endpoint_key: str = "", min_interval_sec: float | None = None) -> float:
        """Blocks until request is permitted. Returns total seconds slept."""
        slept = 0.0
        min_gap = self.default_min_interval_sec if min_interval_sec is None else max(0.0, float(min_interval_sec))
        while True:
            wait = 0.0
            with self._lock:
                now = time.monotonic()
                cutoff = now - self.window_sec
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

                if len(self._timestamps) >= self.max_requests:
                    wait = max(wait, (self._timestamps[0] + self.window_sec) - now)

                if endpoint_key and min_gap > 0.0:
                    last_ep = self._last_endpoint_ts.get(endpoint_key, 0.0)
                    ep_wait = (last_ep + min_gap) - now
                    if ep_wait > 0.0:
                        wait = max(wait, ep_wait)

                if wait <= 0.0:
                    self._timestamps.append(now)
                    if endpoint_key:
                        self._last_endpoint_ts[endpoint_key] = now
                    return slept

            time.sleep(min(wait, self.window_sec))
            slept += min(wait, self.window_sec)

    def current_window_count(self) -> int:
        with self._lock:
            now = time.monotonic()
            cutoff = now - self.window_sec
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            return len(self._timestamps)


SHARED_BINGX_LIMITER = IPRateLimiter(max_requests=400, window_sec=10.0, default_min_interval_sec=0.0)


class MarketAdapter(ABC):
    """Unified venue/market abstraction for klines, specs, quotes, and execution hooks."""

    venue: str = "generic"
    market: str = "perp"
    maker_fee_pct: float = 0.02
    taker_fee_pct: float = 0.05
    max_kline_limit: int = 1000

    def __init__(self, cfg: dict | None = None, limiter: IPRateLimiter | None = None) -> None:
        self.cfg = dict(cfg or {})
        self.limiter = limiter or SHARED_BINGX_LIMITER

    @abstractmethod
    def normalize_symbol(self, raw: str) -> str:
        """Normalizes user shorthand into canonical venue symbol (e.g. 'btc' -> 'BTC-USDT')."""

    @abstractmethod
    def get_contract_specs(self, symbol: str, refresh: bool = False) -> dict[str, Any]:
        """Returns normalized spec dict: mintick, min_qty, min_usdt, maker_fee_pct, taker_fee_pct."""

    @abstractmethod
    def fetch_klines(
        self,
        symbol: str,
        tf: str,
        limit: int = 350,
        end_ms: int | None = None,
    ) -> pd.DataFrame:
        """Returns closed OHLCV DataFrame with columns [ts, open, high, low, close, volume]."""

    @abstractmethod
    def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        """Returns dict with price, change_pct, quote_volume_usd, funding_rate."""

    @abstractmethod
    def fetch_book_ticker(self, symbol: str) -> dict[str, Any]:
        """Returns dict with ok, bid, ask, spread_bps."""

    @abstractmethod
    def place_bracket(self, symbol: str, sig: dict[str, Any], cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Places a bracket order (entry + SL + TP) or raises NotImplementedError for read-only markets."""

    @abstractmethod
    def reconcile_fills(self, symbol: str, cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Queries exchange positions/orders for fill reconciliation or raises NotImplementedError."""


_ADAPTER_REGISTRY: dict[tuple[str, str], type[MarketAdapter]] = {}


def register_adapter(venue: str, market: str, cls: type[MarketAdapter]) -> None:
    _ADAPTER_REGISTRY[(str(venue).lower().strip(), str(market).lower().strip())] = cls


def get_adapter(
    venue: str = "bingx",
    market: str = "perp",
    cfg: dict | None = None,
    limiter: IPRateLimiter | None = None,
) -> MarketAdapter:
    """Instantiates a registered MarketAdapter for (venue, market)."""
    v = str(venue or "bingx").lower().strip()
    m = str(market or "perp").lower().strip()
    key = (v, m)
    if key not in _ADAPTER_REGISTRY:
        raise ValueError(f"Unsupported adapter ({v}, {m}). Available: {sorted(_ADAPTER_REGISTRY.keys())}")
    return _ADAPTER_REGISTRY[key](cfg=cfg, limiter=limiter)

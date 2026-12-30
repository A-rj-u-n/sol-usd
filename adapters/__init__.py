"""Format-agnostic MarketAdapter layer for multi-venue / multi-market research & execution."""

from adapters.base import (
    IPRateLimiter,
    MarketAdapter,
    get_adapter,
    register_adapter,
    SHARED_BINGX_LIMITER,
)
from adapters.bingx_perp import BingXPerpAdapter
from adapters.bingx_spot import BingXSpotAdapter

__all__ = [
    "IPRateLimiter",
    "MarketAdapter",
    "BingXPerpAdapter",
    "BingXSpotAdapter",
    "SHARED_BINGX_LIMITER",
    "get_adapter",
    "register_adapter",
]

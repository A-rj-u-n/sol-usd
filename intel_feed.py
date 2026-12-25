"""
Multi-source zero-paid-API market intelligence aggregator cached to intel_cache.json.

Layers:
  1. Direct RSS feeds (CoinDesk, Cointelegraph, Decrypt, The Block) — < 6h, deduped, risk-tagged.
  2. cryptocurrency.cv anonymous JSON endpoints (/api/breaking, /api/fear-greed, /api/trending).
  3. Macro Event Shield countdown & in_blast_radius (-30m to +30m) via ai_analyst.check_macro_defense.
"""

from email.utils import parsedate_to_datetime
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import requests

import ai_analyst
import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTEL_CACHE_FILE = os.path.join(BASE_DIR, "intel_cache.json")

RSS_FEEDS: list[tuple[str, str]] = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("The Block", "https://www.theblock.co/rss.xml"),
]

CRYPTO_CV_BASE = "https://cryptocurrency.cv"

RISK_KEYWORDS = (
    "hack", "exploit", "halt", "outage", "sec", "etf",
    "depeg", "delist", "unlock", "liquidation",
)

SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "BTC": ("btc", "bitcoin"),
    "ETH": ("eth", "ethereum"),
    "SOL": ("sol", "solana"),
    "HYPE": ("hype", "hyperliquid"),
    "SUI": ("sui",),
    "XRP": ("xrp", "ripple"),
    "BNB": ("bnb", "binance"),
    "DOGE": ("doge", "dogecoin"),
    "AVAX": ("avax", "avalanche"),
    "LINK": ("link", "chainlink"),
}

_INTEL_REFRESH_LOCK = threading.Lock()


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _norm_url(url: str) -> str:
    return (url or "").split("?", 1)[0].rstrip("/").lower()


def _parse_pub_ts(raw_dt: str | None) -> float | None:
    s = (raw_dt or "").strip()
    if not s:
        return None
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _tag_symbols_and_risk(text: str, active_symbols: list[str] | None = None) -> tuple[list[str], list[str]]:
    low = (text or "").lower()
    words = set(re.findall(r"[a-z0-9]+", low))

    bases: set[str] = {"BTC", "ETH", "SOL", "HYPE"}
    for s in (active_symbols or []):
        b = str(s).upper().split("-")[0].strip()
        if b:
            bases.add(b)

    matched_syms: list[str] = []
    for base in sorted(bases):
        aliases = SYMBOL_ALIASES.get(base, (base.lower(),))
        if any((a in words) or (len(a) > 4 and a in low) for a in aliases):
            matched_syms.append(base)

    risk_flags = [kw for kw in RISK_KEYWORDS if kw in words or (len(kw) >= 5 and kw in low)]
    return matched_syms, risk_flags


def fetch_rss_articles(
    active_symbols: list[str] | None = None,
    max_age_hours: float = 6.0,
    timeout: float = 8.0,
    now_ts: float | None = None,
) -> list[dict]:
    """Fetches & parses CoinDesk, Cointelegraph, Decrypt, and The Block RSS feeds."""
    now = now_ts if now_ts is not None else time.time()
    cutoff = now - max_age_hours * 3600.0
    articles: list[dict] = []
    seen_titles: set[str] = set()
    seen_urls: set[str] = set()

    for source, url in RSS_FEEDS:
        try:
            r = requests.get(url, timeout=min(timeout, 8.0), headers={"User-Agent": "sol-bot/6.1"})
            if not r.ok:
                continue
            root = ET.fromstring(r.content)
            items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
            for item in items:
                title = (
                    item.findtext("title")
                    or item.findtext("{http://www.w3.org/2005/Atom}title")
                    or ""
                ).strip()
                link = (item.findtext("link") or "").strip()
                if not link:
                    atom_link = item.find("{http://www.w3.org/2005/Atom}link")
                    if atom_link is not None:
                        link = str(atom_link.attrib.get("href", "")).strip()
                raw_pub = (
                    item.findtext("pubDate")
                    or item.findtext("published")
                    or item.findtext("updated")
                    or item.findtext("{http://www.w3.org/2005/Atom}updated")
                )
                pub_ts = _parse_pub_ts(raw_pub)
                if pub_ts is not None and pub_ts < cutoff:
                    continue

                nt = _norm_title(title)
                nu = _norm_url(link)
                if not nt or nt in seen_titles or (nu and nu in seen_urls):
                    continue
                seen_titles.add(nt)
                if nu:
                    seen_urls.add(nu)

                syms, rflags = _tag_symbols_and_risk(title, active_symbols)
                articles.append({
                    "source": source,
                    "title": title,
                    "url": link,
                    "pub_ts": pub_ts or now,
                    "symbols": syms,
                    "risk_flags": rflags,
                })
        except Exception:
            continue

    articles.sort(key=lambda x: float(x.get("pub_ts") or 0.0), reverse=True)
    return articles


def fetch_cryptocurrency_cv(
    active_symbols: list[str] | None = None,
    timeout: float = 6.0,
) -> dict:
    """Fetches anonymous JSON endpoints (/api/breaking, /api/fear-greed, /api/trending) gracefully."""
    out: dict = {"ok": False, "breaking": [], "fear_greed": {}, "trending": []}
    headers = {"User-Agent": "sol-bot/6.1"}

    try:
        r = requests.get(f"{CRYPTO_CV_BASE}/api/breaking", timeout=timeout, headers=headers)
        if r.ok:
            j = r.json()
            arts = j.get("articles") if isinstance(j, dict) else (j if isinstance(j, list) else [])
            if isinstance(arts, list):
                now = time.time()
                for a in arts[:20]:
                    if not isinstance(a, dict):
                        continue
                    title = str(a.get("title") or "").strip()
                    if not title:
                        continue
                    link = str(a.get("link") or a.get("url") or "").strip()
                    syms, rflags = _tag_symbols_and_risk(f"{title} {a.get('description', '')}", active_symbols)
                    out["breaking"].append({
                        "source": "cryptocurrency.cv/breaking",
                        "title": title,
                        "url": link,
                        "pub_ts": _parse_pub_ts(a.get("pubDate") or a.get("publishedAt")) or now,
                        "symbols": syms,
                        "risk_flags": rflags,
                    })
                out["ok"] = True
    except Exception:
        pass

    try:
        r = requests.get(f"{CRYPTO_CV_BASE}/api/fear-greed", timeout=timeout, headers=headers)
        if r.ok:
            j = r.json()
            cur = j.get("current", j) if isinstance(j, dict) else {}
            if isinstance(cur, dict) and cur.get("value") is not None:
                out["fear_greed"] = {
                    "value": int(cur["value"]),
                    "classification": str(cur.get("valueClassification") or cur.get("classification") or ""),
                }
                out["ok"] = True
    except Exception:
        pass

    try:
        r = requests.get(f"{CRYPTO_CV_BASE}/api/trending", timeout=timeout, headers=headers)
        if r.ok:
            j = r.json()
            tr_list = j.get("trending") if isinstance(j, dict) else (j if isinstance(j, list) else [])
            if isinstance(tr_list, list):
                for t in tr_list[:15]:
                    if not isinstance(t, dict):
                        continue
                    topic = str(t.get("topic") or t.get("name") or "").strip()
                    if topic:
                        out["trending"].append({
                            "topic": topic,
                            "count": int(t.get("count") or 0),
                            "sentiment": str(t.get("sentiment") or ""),
                        })
                out["ok"] = True
    except Exception:
        pass

    return out


def refresh_intel_cache(
    active_symbols: list[str] | None = None,
    config: dict | None = None,
    force: bool = False,
    ttl_sec: int = 600,
    cache_path: str = INTEL_CACHE_FILE,
) -> dict:
    """Refreshes RSS + cryptocurrency.cv + Macro Shield into intel_cache.json with TTL caching."""
    now = time.time()
    if not force and os.path.exists(cache_path):
        cached = state_io.load_json_safe(cache_path, {})
        if cached and (now - float(cached.get("ts", 0))) < ttl_sec:
            return cached

    rss_articles = fetch_rss_articles(active_symbols=active_symbols, max_age_hours=6.0, now_ts=now)
    cv_data = fetch_cryptocurrency_cv(active_symbols=active_symbols)

    # Deduplicate & merge breaking articles + RSS
    merged: list[dict] = []
    seen_t: set[str] = set()
    seen_u: set[str] = set()
    for art in (cv_data.get("breaking", []) + rss_articles):
        nt = _norm_title(art.get("title", ""))
        nu = _norm_url(art.get("url", ""))
        if not nt or nt in seen_t or (nu and nu in seen_u):
            continue
        seen_t.add(nt)
        if nu:
            seen_u.add(nu)
        merged.append(art)

    macro = ai_analyst.check_macro_defense(config or {})
    snapshot = {
        "ts": now,
        "articles": merged[:40],
        "fear_greed": cv_data.get("fear_greed", {}),
        "trending": cv_data.get("trending", []),
        "cv_ok": bool(cv_data.get("ok", False)),
        "macro": {
            "active": bool(macro.get("active")),
            "warning": bool(macro.get("warning")),
            "in_blast_radius": bool(macro.get("in_blast_radius")),
            "mins_to_event": macro.get("mins_to_event"),
            "next_high_impact": macro.get("next_high_impact"),
        },
    }
    state_io.atomic_write_json(cache_path, snapshot)
    return snapshot


def load_cached_intel(cache_path: str = INTEL_CACHE_FILE) -> dict:
    if not os.path.exists(cache_path):
        return {}
    return state_io.load_json_safe(cache_path, {})


def maybe_refresh_intel_async(
    active_symbols: list[str] | None = None,
    config: dict | None = None,
    ttl_sec: int = 600,
    cache_path: str = INTEL_CACHE_FILE,
) -> bool:
    """Triggers a non-blocking daemon refresh if intel_cache.json is missing or stale."""
    cached = load_cached_intel(cache_path)
    if cached and (time.time() - float(cached.get("ts", 0))) < ttl_sec:
        return False
    if not _INTEL_REFRESH_LOCK.acquire(blocking=False):
        return False

    def _bg():
        try:
            refresh_intel_cache(active_symbols=active_symbols, config=config, force=True, ttl_sec=ttl_sec, cache_path=cache_path)
        except Exception as e:
            print(f"[INTEL REFRESH ERR] {e}")
        finally:
            _INTEL_REFRESH_LOCK.release()

    threading.Thread(target=_bg, daemon=True).start()
    return True

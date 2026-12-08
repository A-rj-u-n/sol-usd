import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_CACHE_FILE = os.path.join(BASE_DIR, "macro_cache.json")
MACRO_FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

RSS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://news.google.com/rss/search?q=Solana+OR+Bitcoin+OR+CPI+OR+FOMC+crypto&hl=en-US&gl=US&ceid=US:en",
]


def load_dotenv(path: str | None = None) -> None:
    """Zero-dependency .env loader anchored to the project directory."""
    if path is None:
        path = os.path.join(BASE_DIR, ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except Exception:
        pass

def fetch_recent_headlines(limit: int = 8) -> list[str]:
    headlines = []
    for url in RSS_FEEDS:
        try:
            r = requests.get(url, timeout=6, headers={"User-Agent": "sol-bot/5.3"})
            if not r.ok:
                continue
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:4]:
                title = (item.findtext("title") or "").strip()
                if title and title not in headlines:
                    headlines.append(title)
                if len(headlines) >= limit:
                    return headlines
        except Exception:
            continue
    return headlines[:limit]


def fetch_auto_macro_events(force: bool = False) -> list[dict]:
    """Fetches weekly High-Impact USD macro events (CPI, FOMC, NFP, etc.) with a 6h disk cache."""
    now_ts = time.time()
    if not force and os.path.exists(MACRO_CACHE_FILE):
        try:
            with open(MACRO_CACHE_FILE, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (now_ts - float(cached.get("ts", 0))) < 21600:
                return cached.get("events", [])
        except Exception:
            pass

    events = []
    try:
        r = requests.get(MACRO_FEED_URL, timeout=10, headers={"User-Agent": "sol-bot/5.3"})
        if r.ok:
            data = r.json()
            if not isinstance(data, list):
                raise ValueError("Unexpected non-list macro feed response")
            for item in data:
                if not isinstance(item, dict) or item.get("country") != "USD" or item.get("impact") != "High":
                    continue
                raw_dt = (item.get("date") or "").replace("Z", "+00:00")
                if not raw_dt:
                    continue

                try:
                    dt_utc = datetime.fromisoformat(raw_dt).astimezone(timezone.utc)
                    ts_str = dt_utc.strftime("%Y-%m-%d %H:%M")
                    title = (item.get("title") or "USD High-Impact").strip()
                    events.append({"utc": ts_str, "title": title, "label": f"{ts_str} UTC — {title}"})
                except Exception:
                    continue
            with open(MACRO_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump({"ts": now_ts, "events": events}, f, indent=2)
            return events
    except Exception as e:
        print(f"[MACRO FEED ERR] {e}")

    # Fall back to stale disk cache if feed temporarily failed
    if os.path.exists(MACRO_CACHE_FILE):
        try:
            with open(MACRO_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f).get("events", [])
        except Exception:
            pass
    return events


def check_macro_defense(config: dict) -> dict:
    """Evaluates Auto USD High-Impact events + manual macro_events_utc against current UTC time."""
    cfg = config.get("shock_and_ai", {})
    before_m = int(cfg.get("macro_defense_min_before", 15))
    after_m = int(cfg.get("macro_defense_min_after", 15))
    now = datetime.now(timezone.utc)

    combined: list[dict] = []
    if cfg.get("auto_macro_calendar", True):
        combined.extend(fetch_auto_macro_events(force=False))
    for ev_str in cfg.get("macro_events_utc", []):
        s = ev_str.strip()
        if s:
            combined.append({"utc": s, "title": "Manual Shield", "label": f"{s} UTC — Manual"})

    active_ev, warn_ev, upcoming = None, None, []
    for ev in combined:
        try:
            ev_dt = datetime.strptime(ev["utc"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            diff_min = (ev_dt - now).total_seconds() / 60.0
            if diff_min >= -after_m:
                upcoming.append({"utc": ev["utc"], "label": ev["label"], "mins": round(diff_min, 1)})
            if -after_m <= diff_min <= before_m and active_ev is None:
                active_ev = (ev["label"], round(diff_min, 1))
            elif before_m < diff_min <= before_m + 30 and warn_ev is None:
                warn_ev = (ev["label"], round(diff_min, 1))
        except Exception:
            continue

    upcoming.sort(key=lambda x: x["mins"])
    if active_ev:
        return {"active": True, "warning": False, "event": active_ev[0], "mins_to_event": active_ev[1], "upcoming": upcoming[:6]}
    if warn_ev:
        return {"active": False, "warning": True, "event": warn_ev[0], "mins_to_event": warn_ev[1], "upcoming": upcoming[:6]}
    return {"active": False, "warning": False, "event": None, "mins_to_event": None, "upcoming": upcoming[:6]}


def _extract_json_text(resp_json: dict) -> str:
    parts = resp_json.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
    text = "\n".join(chunks).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    return text


def analyze_market_with_gemini(
    symbol: str,
    candle: dict,
    funding_rate: float | None,
    config: dict,
    is_shock: bool = True,
) -> dict:
    """Calls Gemini REST API for shock triage (is_shock=True) or calm /news brief (is_shock=False)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    headlines = fetch_recent_headlines(limit=8)

    fallback = {
        "available": False,
        "classification": "UNCLEAR" if is_shock else "NEUTRAL",
        "trigger": "STAND_DOWN" if is_shock else "NEUTRAL",
        "confidence": 0,
        "summary": "GEMINI_API_KEY not configured; defaulting to safe STAND_DOWN.",
        "headlines": headlines[:5],
    }
    if not api_key:
        return fallback

    model = config.get("shock_and_ai", {}).get("gemini_model", "gemini-3.5-flash-lite")
    candle_dir = "GREEN" if candle["close"] >= candle["open"] else "RED"
    body = abs(candle["close"] - candle["open"])
    rng = max(candle["high"] - candle["low"], 1e-6)
    wick_ratio = round((rng - body) / rng, 2)
    hl_block = "\n".join(f"- {h}" for h in headlines) if headlines else "- No fresh headlines found"

    if is_shock:
        prompt = f"""You are a fast, disciplined crypto futures risk analyst for {symbol} (15m chart).
A volatility shock just occurred. Analyze the candle and latest headlines and return ONLY valid JSON.

Candle Data:
- Direction: {candle_dir} | Open: {candle['open']} | High: {candle['high']} | Low: {candle['low']} | Close: {candle['close']}
- Range / ATR: {candle.get('range_atr', 0):.2f}x | Volume / VolMA: {candle.get('vol_mult', 0):.2f}x | Wick Ratio: {wick_ratio}
- Funding Rate: {funding_rate if funding_rate is not None else 'N/A'}%

Latest Headlines:
{hl_block}

Rules:
1. Only emit NC_LONG if headlines show a clear bullish catalyst AND candle is GREEN.
2. Only emit NC_SHORT if headlines show a clear bearish catalyst AND candle is RED.
3. Emit SW_LONG or SW_SHORT (fade) ONLY if no major catalyst explains the move AND wick_ratio >= 0.55.
4. If headline conflicts with candle direction or news is unclear, emit STAND_DOWN.

Return JSON:
{{"classification": "REAL_CATALYST" | "LIQUIDATION_SWEEP" | "CHAOTIC", "trigger": "NC_LONG" | "NC_SHORT" | "SW_LONG" | "SW_SHORT" | "STAND_DOWN", "confidence": 0-100, "summary": "1-2 concise sentences."}}"""
    else:
        prompt = f"""You are a crypto futures market analyst for {symbol}. Summarize current headline sentiment and positioning (no shock occurred). Return ONLY valid JSON.

Snapshot:
- Price: {candle['close']} | Last 15m Range/ATR: {candle.get('range_atr', 1):.2f}x | Vol/MA: {candle.get('vol_mult', 1):.2f}x | Funding: {funding_rate if funding_rate is not None else 'N/A'}%

Latest Headlines:
{hl_block}

Return JSON:
{{"classification": "BULLISH_NEWS" | "BEARISH_NEWS" | "NEUTRAL" | "MIXED", "trigger": "LONG_BIAS" | "SHORT_BIAS" | "NEUTRAL", "confidence": 0-100, "summary": "2 concise sentences on key drivers and funding risk."}}"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    try:
        r = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            json=payload,
            timeout=12,
        )
        if not r.ok:
            fallback["summary"] = f"Gemini HTTP {r.status_code}: {r.text[:140]}"
            return fallback
        parsed = json.loads(_extract_json_text(r.json()))
        parsed["available"] = True
        parsed["headlines"] = headlines[:5]
        return parsed
    except Exception as e:
        fallback["summary"] = f"Gemini error: {e}"
        return fallback
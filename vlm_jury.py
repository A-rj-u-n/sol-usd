"""
Phase 3 — Visual Chart-Reading Jury (Multimodal VLM Grader).

Sends rendered dark-theme PNG chart bytes to a vision LLM strictly off the hot execution path
(daemon background thread) and correlates A+/A/B/C structural grades against realized outcomes.
Always fail-open on missing/empty PNG, timeout, API error, or malformed JSON.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

import requests

import ai_analyst

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VLM_CSV = os.path.join(BASE_DIR, "vlm_grades.csv")
VLM_COLUMNS = [
    "ts",
    "symbol",
    "timeframe",
    "strategy",
    "side",
    "grade",
    "structure_quality",
    "notes",
    "trap_score",
    "trap_verdict",
]
_VALID_GRADES = ("A+", "A", "B", "C")
_VALID_QUALITY = ("CLEAN", "CHOPPY", "EXHAUSTED")
_CSV_LOCK = threading.Lock()


def get_vlm_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("ai_meta_layer") or {}
    return {
        "enabled": bool(raw.get("vlm_jury_enabled", True)),
        "timeout_sec": max(1.0, float(raw.get("vlm_timeout_sec", 10.0) or 10.0)),
    }


def _to_png_bytes(png_bytes: Any) -> bytes:
    if png_bytes is None:
        return b""
    if isinstance(png_bytes, (bytes, bytearray)):
        return bytes(png_bytes)
    if isinstance(png_bytes, io.BytesIO):
        return png_bytes.getvalue()
    if hasattr(png_bytes, "getvalue"):
        return bytes(png_bytes.getvalue())
    return b""


def _build_caption(meta: dict[str, Any]) -> str:
    sym = str(meta.get("symbol") or "UNKNOWN")
    side = str(meta.get("side") or "")
    ent = meta.get("entry_px", "")
    sl = meta.get("sl_px", "")
    tp = meta.get("tp_px", "")
    return f"{sym} {side} | Entry: {ent}\nSL: {sl} | TP: {tp}"


def _validate_grade(raw_obj: Any) -> dict[str, str] | None:
    if isinstance(raw_obj, str):
        try:
            raw_obj = json.loads(raw_obj)
        except Exception:
            return None
    if not isinstance(raw_obj, dict):
        return None
    grade = str(raw_obj.get("grade") or "").upper().strip()
    qual = str(raw_obj.get("structure_quality") or "").upper().strip()
    if grade not in _VALID_GRADES or qual not in _VALID_QUALITY:
        return None
    notes = ai_analyst.trim_summary(str(raw_obj.get("notes") or ""), max_len=200)
    return {"grade": grade, "structure_quality": qual, "notes": notes}


def _fallback_grade(reason: str) -> dict[str, Any]:
    return {
        "ok": False,
        "grade": "B",
        "structure_quality": "CHOPPY",
        "notes": ai_analyst.trim_summary(reason, 200),
        "error": reason,
    }


def grade_chart_png(
    png_bytes: bytes | bytearray | io.BytesIO | None,
    meta: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    llm_client: Callable[[bytes, str, float], Any] | None = None,
) -> dict[str, Any]:
    """Grades a rendered chart PNG for market structure quality; strictly fail-open."""
    vcfg = get_vlm_cfg(cfg)
    raw_png = _to_png_bytes(png_bytes)
    if not raw_png:
        return _fallback_grade("empty_png")
    if not vcfg["enabled"]:
        return _fallback_grade("vlm_disabled")

    caption = _build_caption(meta or {})
    timeout_sec = vcfg["timeout_sec"]
    try:
        if llm_client is not None:
            raw = llm_client(raw_png, caption, timeout_sec)
            val = _validate_grade(raw)
            return ({**val, "ok": True} if val is not None else _fallback_grade("invalid_vlm_json"))

        ai_analyst.load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return _fallback_grade("no_api_key")

        model = ((cfg or {}).get("shock_and_ai") or {}).get("gemini_model", "gemini-3.5-flash-lite")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        prompt = (
            "You are a chart-reading trade quality jury. Grade the setup structure shown in this dark-theme "
            "candlestick chart (EMAs, liquidity sweeps, entry/SL/TP lines).\n"
            f"{caption}\n\n"
            'Return ONLY strict JSON: {"grade": "A+"|"A"|"B"|"C", '
            '"structure_quality": "CLEAN"|"CHOPPY"|"EXHAUSTED", "notes": "<=200 chars"}'
        )
        schema = {
            "type": "OBJECT",
            "properties": {
                "grade": {"type": "STRING", "enum": list(_VALID_GRADES)},
                "structure_quality": {"type": "STRING", "enum": list(_VALID_QUALITY)},
                "notes": {"type": "STRING"},
            },
            "required": ["grade", "structure_quality", "notes"],
        }
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(raw_png).decode("ascii")}},
                ]
            }],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": schema,
                "maxOutputTokens": 256,
            },
        }
        r = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            json=payload,
            timeout=timeout_sec,
        )
        if not r.ok:
            return _fallback_grade(f"http_{r.status_code}")
        text = ai_analyst._extract_json_text(r.json())
        val = _validate_grade(text)
        return ({**val, "ok": True} if val is not None else _fallback_grade("invalid_vlm_json"))
    except Exception as e:
        return _fallback_grade(f"vlm_error: {type(e).__name__}")


def _append_vlm_row(csv_path: str, row: dict[str, Any]) -> None:
    with _CSV_LOCK:
        parent = os.path.dirname(os.path.abspath(csv_path)) or "."
        os.makedirs(parent, exist_ok=True)
        need_header = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=VLM_COLUMNS, extrasaction="ignore")
            if need_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in VLM_COLUMNS})
            f.flush()


def grade_setup_async(
    png_bytes: bytes | bytearray | io.BytesIO | None,
    meta: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    csv_path: str = "vlm_grades.csv",
    llm_client: Callable[[bytes, str, float], Any] | None = None,
) -> threading.Thread:
    """Runs grade_chart_png in a daemon background thread and appends to vlm_grades.csv."""
    raw_png = _to_png_bytes(png_bytes)
    meta_copy = dict(meta or {})

    def _worker() -> None:
        res = grade_chart_png(raw_png, meta_copy, cfg=cfg, llm_client=llm_client)
        row = {
            "ts": meta_copy.get("ts") or int(time.time() * 1000),
            "symbol": str(meta_copy.get("symbol") or "").upper(),
            "timeframe": str(meta_copy.get("timeframe") or "15m").lower(),
            "strategy": str(meta_copy.get("strategy") or "v6.1"),
            "side": str(meta_copy.get("side") or "").upper(),
            "grade": res.get("grade", "B"),
            "structure_quality": res.get("structure_quality", "CHOPPY"),
            "notes": res.get("notes", ""),
            "trap_score": meta_copy.get("trap_score", 0),
            "trap_verdict": meta_copy.get("trap_verdict", ""),
        }
        try:
            _append_vlm_row(csv_path, row)
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t


def _parse_ts_sec(val: Any) -> float | None:
    if val in (None, ""):
        return None
    try:
        v = float(val)
        return (v / 1000.0) if v > 1e11 else v
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(str(val).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def summarize_vlm_grades(
    vlm_csv: str = "vlm_grades.csv",
    trades_csv: str = "trades.csv",
    shadow_csv: str = "shadow_signals.csv",
    days: int = 30,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Pure-Python aggregation of VLM grade counts, TRAP_WARN counts, and outcome correlations."""
    now = float(now_ts if now_ts is not None else time.time())
    cutoff = now - max(1, int(days)) * 86_400.0
    grade_counts = {g: 0 for g in _VALID_GRADES}
    empty = {
        "days": int(days),
        "total_grades": 0,
        "grade_counts": grade_counts,
        "trap_warn_count": 0,
        "correlations": {},
    }
    if not vlm_csv or not os.path.exists(vlm_csv):
        return empty

    # Load realized trade outcomes keyed by (symbol, side) for lightweight correlation
    outcomes: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for p in (trades_csv, shadow_csv):
        if not p or not os.path.exists(p):
            continue
        try:
            with open(p, "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    sym = str(r.get("symbol") or "").upper()
                    side = str(r.get("side") or "").upper()
                    if not sym or not side:
                        continue
                    try:
                        r_val = float(r.get("net_r") if r.get("net_r") not in (None, "") else (r.get("r_multiple") or 0.0))
                    except ValueError:
                        continue
                    st_u = str(r.get("status") or r.get("outcome") or "").upper()
                    if st_u in ("OPEN", "PENDING_LIMIT", "TTL_EXPIRED", "POSTONLY_REJECTED", ""):
                        continue
                    ts_s = _parse_ts_sec(r.get("opened_ts") or r.get("timestamp_utc") or r.get("closed_ts")) or 0.0
                    outcomes.setdefault((sym, side), []).append((ts_s, r_val))
        except Exception:
            continue

    total = 0
    trap_warns = 0
    corr_acc: dict[str, dict[str, Any]] = {}

    try:
        with open(vlm_csv, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ts_s = _parse_ts_sec(r.get("ts"))
                if ts_s is not None and ts_s < cutoff:
                    continue
                g = str(r.get("grade") or "").upper().strip()
                if g not in grade_counts:
                    continue
                grade_counts[g] += 1
                total += 1
                if str(r.get("trap_verdict") or "").upper() == "TRAP_WARN":
                    trap_warns += 1

                acc = corr_acc.setdefault(g, {"count": 0, "matched": 0, "wins": 0, "r_sum": 0.0})
                acc["count"] += 1
                sym = str(r.get("symbol") or "").upper()
                side = str(r.get("side") or "").upper()
                cands = outcomes.get((sym, side)) or []
                if cands:
                    # Match closest recorded outcome within 6h if timestamps present, else latest
                    best_r = None
                    if ts_s:
                        near = [rv for ct, rv in cands if ct > 0 and abs(ct - ts_s) <= 21_600]
                        if near:
                            best_r = near[0]
                    if best_r is None and cands:
                        best_r = cands[-1][1]
                    if best_r is not None:
                        acc["matched"] += 1
                        acc["r_sum"] += best_r
                        if best_r > 0:
                            acc["wins"] += 1
    except Exception:
        return empty

    correlations = {}
    for g in _VALID_GRADES:
        a = corr_acc.get(g)
        if not a:
            continue
        m = int(a["matched"])
        correlations[g] = {
            "count": a["count"],
            "matched": m,
            "wins": a["wins"],
            "win_rate": round((a["wins"] / m * 100.0), 1) if m > 0 else 0.0,
            "avg_net_r": round((a["r_sum"] / m), 2) if m > 0 else 0.0,
        }

    return {
        "days": int(days),
        "total_grades": total,
        "grade_counts": grade_counts,
        "trap_warn_count": trap_warns,
        "correlations": correlations,
    }


def format_vlm_audit_html(summary: dict[str, Any]) -> str:
    days = int(summary.get("days", 30))
    total = int(summary.get("total_grades", 0))
    lines = [f"\n\n⚖️ <b>Prosecutor &amp; 🎨 VLM Jury (Last {days}d)</b>"]
    if total == 0:
        lines.append("• <i>No VLM chart grades or Prosecutor warns recorded yet.</i>")
        return "\n".join(lines)

    gc = summary.get("grade_counts") or {}
    g_str = " | ".join(f"{html.escape(k)}: <b>{gc.get(k, 0)}</b>" for k in _VALID_GRADES)
    lines.append(f"• Grades ({total}): {g_str}")
    lines.append(f"• Prosecutor <code>TRAP_WARN</code>: <b>{int(summary.get('trap_warn_count', 0))}</b>")
    for g, c in (summary.get("correlations") or {}).items():
        if c.get("matched", 0) > 0:
            lines.append(
                f"  - <code>{html.escape(g)}</code>: {c['matched']} matched | "
                f"WR <b>{c['win_rate']:.1f}%</b> | Avg <b>{c['avg_net_r']:+.2f}R</b>"
            )
    return "\n".join(lines)

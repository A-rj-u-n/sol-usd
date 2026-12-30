"""
Nightly 1GB Oracle VM Auto-Hygiene (pure stdlib os/shutil).

Safely trims:
  1) .cache/klines/ files older than cache_max_age_hours (default 48h) and enforces
     hard cache_max_mb cap (default 50 MB, deleting oldest files first).
  2) Runtime JSON state buffers (anomaly_state.json, news_sentinel_state.json,
     alert_router_state.json, tactical_proposals.json) to their entry caps.
  3) config_backups/ strictly to the latest max_config_backups (default 5) snapshots.
"""

from __future__ import annotations

import os
import shutil
import time
from datetime import datetime, timezone
from typing import Any

import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HYGIENE_STATE_FILE = os.path.join(BASE_DIR, "vm_hygiene_state.json")


def _trim_dir_cache(cache_dir: str, max_age_hours: float, max_mb: float, now_ts: float) -> tuple[int, float]:
    if not os.path.isdir(cache_dir):
        return 0, 0.0
    max_age_sec = max(1.0, float(max_age_hours)) * 3600.0
    max_bytes = max(1.0, float(max_mb)) * 1024.0 * 1024.0
    trimmed = 0

    files: list[tuple[str, float, int]] = []
    for name in os.listdir(cache_dir):
        fp = os.path.join(cache_dir, name)
        if not os.path.isfile(fp):
            continue
        try:
            st = os.stat(fp)
            if (now_ts - st.st_mtime) > max_age_sec:
                os.remove(fp)
                trimmed += 1
            else:
                files.append((fp, st.st_mtime, st.st_size))
        except OSError:
            continue

    # Enforce hard total MB cap by deleting oldest files first
    files.sort(key=lambda x: x[1])
    total_bytes = sum(x[2] for x in files)
    idx = 0
    while total_bytes > max_bytes and idx < len(files):
        fp, _, sz = files[idx]
        idx += 1
        try:
            os.remove(fp)
            total_bytes -= sz
            trimmed += 1
        except OSError:
            continue

    return trimmed, round(max(0, total_bytes) / (1024.0 * 1024.0), 2)


def _trim_json_buffers(base_dir: str) -> int:
    trimmed = 0
    rules = [
        ("anomaly_state.json", [("snapshots", 36), ("recent_alerts", 20)]),
        ("news_sentinel_state.json", [("seen_ids", 200), ("recent_events", 30)]),
        ("alert_router_state.json", [("p2_batch", 100)]),
        ("tactical_proposals.json", [("proposals", 10)]),
    ]
    for fname, caps in rules:
        path = os.path.join(base_dir, fname)
        if not os.path.exists(path):
            continue
        try:
            obj = state_io.load_json_safe(path, {})
            if not isinstance(obj, dict):
                continue
            changed = False
            for key, cap in caps:
                val = obj.get(key)
                if isinstance(val, list) and len(val) > cap:
                    trimmed += len(val) - cap
                    obj[key] = val[-cap:]
                    changed = True
            if changed:
                state_io.atomic_write_json(path, obj)
        except Exception:
            continue
    return trimmed


def _trim_config_backups(base_dir: str, keep: int = 5) -> int:
    bak_dir = os.path.join(base_dir, "config_backups")
    if not os.path.isdir(bak_dir):
        return 0
    files = []
    for name in os.listdir(bak_dir):
        fp = os.path.join(bak_dir, name)
        if os.path.isfile(fp) and name.endswith(".json"):
            files.append((fp, name))
    files.sort(key=lambda x: x[1])
    removed = 0
    keep_n = max(1, int(keep))
    while len(files) > keep_n:
        fp, _ = files.pop(0)
        try:
            os.remove(fp)
            removed += 1
        except OSError:
            continue
    return removed


def run_nightly_hygiene(
    base_dir: str | None = None,
    cfg: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Runs safe 1GB VM disk/cache/buffer hygiene and returns lightweight telemetry."""
    root = os.path.abspath(base_dir or BASE_DIR)
    h_cfg = ((cfg or {}).get("vm_hygiene") or {})
    max_age_h = float(h_cfg.get("cache_max_age_hours", 48.0))
    max_mb = float(h_cfg.get("cache_max_mb", 50.0))
    max_bak = int(h_cfg.get("max_config_backups", 5))
    now = float(now_ts if now_ts is not None else time.time())

    cache_dir = os.path.join(root, ".cache", "klines")
    cache_trimmed, cache_mb = _trim_dir_cache(cache_dir, max_age_h, max_mb, now)
    buf_trimmed = _trim_json_buffers(root)
    bak_trimmed = _trim_config_backups(root, keep=max_bak)

    try:
        usage = shutil.disk_usage(root)
        disk_free_mb = round(usage.free / (1024.0 * 1024.0), 1)
    except Exception:
        disk_free_mb = -1.0

    return {
        "cache_mb": cache_mb,
        "disk_free_mb": disk_free_mb,
        "files_trimmed": cache_trimmed + bak_trimmed,
        "cache_trimmed": cache_trimmed,
        "backups_trimmed": bak_trimmed,
        "buffers_trimmed": buf_trimmed,
    }


def should_run_nightly_hygiene(now_utc: datetime | None = None, state_path: str | None = None) -> bool:
    """True once per UTC day after 00:05 UTC."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if now.hour == 0 and now.minute < 5:
        return False
    day_key = now.strftime("%Y-%m-%d")
    path = state_path or HYGIENE_STATE_FILE
    st = state_io.load_json_safe(path, {"last_day": ""})
    if st.get("last_day") == day_key:
        return False
    st["last_day"] = day_key
    state_io.atomic_write_json(path, st)
    return True


def format_hygiene_line(stats: dict[str, Any]) -> str:
    return (
        f"🧹 VM Hygiene: cache {stats.get('cache_mb', 0):.1f}MB | "
        f"free {stats.get('disk_free_mb', 0):.0f}MB | "
        f"trimmed {stats.get('files_trimmed', 0)} file(s) / {stats.get('buffers_trimmed', 0)} buf entries"
    )

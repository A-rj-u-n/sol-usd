"""
Mimir Phase 1 (v2.2) — Unified SQLite Telemetry Store (`mimir_telemetry.db`).

Self-contained stdlib sqlite3 module capturing BOTH live fills (`is_ghost=0`)
and shadow/vetoed counterfactuals (`is_ghost=1`) in a single WAL-mode table so
`/audit` can verify `VETO < FULL_RISK` before any ACTIVE promotion.

Strictly fail-open: logging/resolving/querying errors never raise into live trading.
"""

from __future__ import annotations

import html
import json
import math
import os
import sqlite3
import time
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "mimir_telemetry.db")

SCHEMA_VERSION = 1
VALID_EXECUTION_MODES = ("SHADOW", "ACTIVE")
VALID_DECISIONS = ("FULL_RISK", "HALF_RISK", "VETO", "ABSTAIN")

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS mimir_events (
    event_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL DEFAULT 1,
    ts_open_ms INTEGER NOT NULL,
    ts_close_ms INTEGER,
    symbol TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    regime_id TEXT NOT NULL,
    side_flag INTEGER NOT NULL,
    execution_mode TEXT NOT NULL,
    decision TEXT NOT NULL,
    is_ghost INTEGER NOT NULL,
    mimir_score REAL NOT NULL,
    model_version TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL,
    mfe_r REAL,
    mae_r REAL,
    slippage_bps REAL,
    funding_z REAL,
    oi_delta REAL,
    realized_r REAL,
    exit_reason TEXT,
    abstention_reason TEXT,
    features_json TEXT NOT NULL
);
"""

_CREATE_INDEXES_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_mimir_events_ts_open ON mimir_events (ts_open_ms);",
    "CREATE INDEX IF NOT EXISTS idx_mimir_events_strat_dec_close ON mimir_events (strategy_id, decision, ts_close_ms);",
)


def make_event_id(symbol: str, strategy_id: str, ts_open_ms: int) -> str:
    """Deterministic primary key: `{symbol}_{strategy_id}_{ts_open_ms}`."""
    sym_u = str(symbol or "").upper().strip()
    strat = str(strategy_id or "").strip()
    return f"{sym_u}_{strat}_{int(ts_open_ms)}"


def _connect(db_path: str) -> sqlite3.Connection:
    abs_path = os.path.abspath(db_path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(abs_path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initializes `mimir_events` table and indexes with WAL pragmas."""
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(_CREATE_TABLE_SQL)
            for sql in _CREATE_INDEXES_SQL:
                conn.execute(sql)
    finally:
        conn.close()


def _sanitize_json_value(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    try:
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return str(obj)


def _serialize_features(raw: Any) -> str:
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return "{}"
        try:
            parsed = json.loads(s)
            return json.dumps(_sanitize_json_value(parsed), sort_keys=True, separators=(",", ":"), allow_nan=False)
        except Exception:
            return json.dumps({"raw": s}, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if raw is None:
        return "{}"
    return json.dumps(_sanitize_json_value(raw), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _req_float(val: Any, default: float = 0.0) -> float:
    fv = _opt_float(val)
    return default if fv is None else fv


def log_signal_event(db_path: str, event_dict: dict[str, Any]) -> str | None:
    """
    Idempotently upserts a signal event into `mimir_events`.

    Preserves existing resolved outcome columns on conflict so re-logging an open
    signal never overwrites a previously resolved trade/ghost. Fail-open on error.
    """
    try:
        if not isinstance(event_dict, dict):
            raise ValueError("event_dict must be a dict")
        symbol = str(event_dict.get("symbol") or "").upper().strip()
        strategy_id = str(event_dict.get("strategy_id") or "").strip()
        ts_open_ms = int(event_dict["ts_open_ms"])
        if not symbol or not strategy_id:
            raise ValueError("symbol and strategy_id are required")

        event_id = str(event_dict.get("event_id") or make_event_id(symbol, strategy_id, ts_open_ms)).strip()
        schema_version = int(event_dict.get("schema_version", SCHEMA_VERSION))
        regime_id = str(event_dict.get("regime_id") or "UNKNOWN").upper().strip()

        raw_side = int(event_dict["side_flag"])
        side_flag = 1 if raw_side >= 0 else -1

        exec_mode = str(event_dict.get("execution_mode") or "SHADOW").upper().strip()
        if exec_mode not in VALID_EXECUTION_MODES:
            exec_mode = "SHADOW"

        decision = str(event_dict.get("decision") or "ABSTAIN").upper().strip()
        if decision not in VALID_DECISIONS:
            decision = "ABSTAIN"

        is_ghost = 1 if int(event_dict.get("is_ghost", 1)) != 0 else 0
        mimir_score = _req_float(event_dict.get("mimir_score"), 0.0)
        model_version = str(event_dict.get("model_version") or "unknown").strip()
        entry_price = _req_float(event_dict.get("entry_price"), 0.0)

        ts_close_raw = event_dict.get("ts_close_ms")
        ts_close_ms = int(ts_close_raw) if ts_close_raw not in (None, "") else None
        exit_price = _opt_float(event_dict.get("exit_price"))
        mfe_r = _opt_float(event_dict.get("mfe_r"))
        mae_r = _opt_float(event_dict.get("mae_r"))
        slippage_bps = _opt_float(event_dict.get("slippage_bps"))
        funding_z = _opt_float(event_dict.get("funding_z"))
        oi_delta = _opt_float(event_dict.get("oi_delta"))
        realized_r = _opt_float(event_dict.get("realized_r"))
        exit_reason = str(event_dict["exit_reason"]).strip() if event_dict.get("exit_reason") not in (None, "") else None
        abstention_reason = (
            str(event_dict["abstention_reason"]).strip()
            if event_dict.get("abstention_reason") not in (None, "")
            else None
        )

        feats_raw = event_dict.get("features_json") if "features_json" in event_dict else event_dict.get("features")
        features_json = _serialize_features(feats_raw)

        init_db(db_path)
        conn = _connect(db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO mimir_events (
                        event_id, schema_version, ts_open_ms, ts_close_ms,
                        symbol, strategy_id, regime_id, side_flag,
                        execution_mode, decision, is_ghost, mimir_score,
                        model_version, entry_price, exit_price, mfe_r, mae_r,
                        slippage_bps, funding_z, oi_delta, realized_r,
                        exit_reason, abstention_reason, features_json
                    ) VALUES (
                        ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?
                    )
                    ON CONFLICT(event_id) DO UPDATE SET
                        schema_version = excluded.schema_version,
                        regime_id = excluded.regime_id,
                        side_flag = excluded.side_flag,
                        execution_mode = excluded.execution_mode,
                        decision = excluded.decision,
                        is_ghost = excluded.is_ghost,
                        mimir_score = excluded.mimir_score,
                        model_version = excluded.model_version,
                        entry_price = excluded.entry_price,
                        ts_close_ms = COALESCE(mimir_events.ts_close_ms, excluded.ts_close_ms),
                        exit_price = COALESCE(mimir_events.exit_price, excluded.exit_price),
                        mfe_r = COALESCE(mimir_events.mfe_r, excluded.mfe_r),
                        mae_r = COALESCE(mimir_events.mae_r, excluded.mae_r),
                        slippage_bps = COALESCE(mimir_events.slippage_bps, excluded.slippage_bps),
                        funding_z = COALESCE(excluded.funding_z, mimir_events.funding_z),
                        oi_delta = COALESCE(excluded.oi_delta, mimir_events.oi_delta),
                        realized_r = COALESCE(mimir_events.realized_r, excluded.realized_r),
                        exit_reason = COALESCE(mimir_events.exit_reason, excluded.exit_reason),
                        abstention_reason = COALESCE(excluded.abstention_reason, mimir_events.abstention_reason),
                        features_json = excluded.features_json
                    """,
                    (
                        event_id, schema_version, ts_open_ms, ts_close_ms,
                        symbol, strategy_id, regime_id, side_flag,
                        exec_mode, decision, is_ghost, mimir_score,
                        model_version, entry_price, exit_price, mfe_r, mae_r,
                        slippage_bps, funding_z, oi_delta, realized_r,
                        exit_reason, abstention_reason, features_json,
                    ),
                )
        finally:
            conn.close()
        return event_id
    except Exception as exc:
        print(f"[MIMIR TELEMETRY WARN] log_signal_event failed (fail-open): {exc}")
        return None


def resolve_event(
    db_path: str,
    event_id: str,
    ts_close_ms: int,
    exit_price: float,
    mfe_r: float | None,
    mae_r: float | None,
    realized_r: float,
    exit_reason: str,
    slippage_bps: float = 0.0,
) -> bool:
    """Updates a logged event with its realized or counterfactual close outcome (fail-open)."""
    try:
        if not event_id or not db_path or not os.path.exists(db_path):
            return False
        conn = _connect(db_path)
        try:
            with conn:
                cur = conn.execute(
                    """
                    UPDATE mimir_events
                    SET ts_close_ms = ?,
                        exit_price = ?,
                        mfe_r = ?,
                        mae_r = ?,
                        realized_r = ?,
                        exit_reason = ?,
                        slippage_bps = ?
                    WHERE event_id = ?
                    """,
                    (
                        int(ts_close_ms),
                        _opt_float(exit_price),
                        _opt_float(mfe_r),
                        _opt_float(mae_r),
                        _opt_float(realized_r),
                        str(exit_reason or "").strip(),
                        _opt_float(slippage_bps),
                        str(event_id).strip(),
                    ),
                )
                return cur.rowcount > 0
        finally:
            conn.close()
    except Exception as exc:
        print(f"[MIMIR TELEMETRY WARN] resolve_event failed (fail-open): {exc}")
        return False


def _empty_bucket() -> dict[str, Any]:
    return {
        "count": 0,
        "win_rate": 0.0,
        "avg_realized_r": 0.0,
        "avg_mfe_r": 0.0,
        "avg_mae_r": 0.0,
    }


def _empty_summary(strategy_id: str | None, lookback_days: int) -> dict[str, Any]:
    return {
        "lookback_days": int(lookback_days),
        "strategy_id": strategy_id,
        "total": 0,
        "decisions": {
            d: {"live": _empty_bucket(), "ghost": _empty_bucket()}
            for d in VALID_DECISIONS
        },
        "veto_edge_positive": False,
    }


def get_audit_summary(
    db_path: str,
    strategy_id: str | None = None,
    lookback_days: int = 30,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """
    Returns per-decision (`FULL_RISK`, `HALF_RISK`, `VETO`, `ABSTAIN`) metrics split
    into `live` (`is_ghost=0`) and `ghost` (`is_ghost=1`), plus `veto_edge_positive`
    (`veto_avg_r < full_risk_avg_r` when both buckets have resolved samples).
    """
    days = max(1, int(lookback_days))
    summary = _empty_summary(strategy_id=strategy_id, lookback_days=days)
    if not db_path or not os.path.exists(db_path):
        return summary

    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    cutoff_ms = ref_ms - days * 86_400_000

    try:
        conn = _connect(db_path)
        try:
            params: list[Any] = [cutoff_ms]
            where = "ts_close_ms IS NOT NULL AND realized_r IS NOT NULL AND ts_close_ms >= ?"
            if strategy_id:
                where += " AND strategy_id = ?"
                params.append(str(strategy_id).strip())

            rows = conn.execute(
                f"""
                SELECT decision, is_ghost, realized_r, mfe_r, mae_r
                FROM mimir_events
                WHERE {where}
                """,
                params,
            ).fetchall()
        finally:
            conn.close()

        acc: dict[str, dict[str, dict[str, Any]]] = {
            d: {
                lbl: {"n": 0, "wins": 0, "r_sum": 0.0, "mfe_sum": 0.0, "mfe_n": 0, "mae_sum": 0.0, "mae_n": 0}
                for lbl in ("live", "ghost")
            }
            for d in VALID_DECISIONS
        }

        total = 0
        for row in rows:
            dec = str(row["decision"] or "").upper().strip()
            if dec not in acc:
                continue
            lbl = "ghost" if int(row["is_ghost"]) != 0 else "live"
            r_val = _opt_float(row["realized_r"])
            if r_val is None:
                continue
            b = acc[dec][lbl]
            b["n"] += 1
            b["r_sum"] += r_val
            if r_val > 0.0:
                b["wins"] += 1
            mfe_val = _opt_float(row["mfe_r"])
            if mfe_val is not None:
                b["mfe_sum"] += mfe_val
                b["mfe_n"] += 1
            mae_val = _opt_float(row["mae_r"])
            if mae_val is not None:
                b["mae_sum"] += mae_val
                b["mae_n"] += 1
            total += 1

        decisions_out: dict[str, dict[str, dict[str, Any]]] = {}
        pooled_r: dict[str, tuple[int, float]] = {}
        for dec in VALID_DECISIONS:
            decisions_out[dec] = {}
            p_n = 0
            p_sum = 0.0
            for lbl in ("live", "ghost"):
                b = acc[dec][lbl]
                n = b["n"]
                p_n += n
                p_sum += b["r_sum"]
                decisions_out[dec][lbl] = {
                    "count": n,
                    "win_rate": round((b["wins"] / n) * 100.0, 1) if n > 0 else 0.0,
                    "avg_realized_r": round(b["r_sum"] / n, 4) if n > 0 else 0.0,
                    "avg_mfe_r": round(b["mfe_sum"] / b["mfe_n"], 4) if b["mfe_n"] > 0 else 0.0,
                    "avg_mae_r": round(b["mae_sum"] / b["mae_n"], 4) if b["mae_n"] > 0 else 0.0,
                }
            pooled_r[dec] = (p_n, p_sum)

        veto_n, veto_sum = pooled_r["VETO"]
        full_n, full_sum = pooled_r["FULL_RISK"]
        veto_edge_positive = bool(
            veto_n > 0 and full_n > 0 and ((veto_sum / veto_n) < (full_sum / full_n))
        )

        return {
            "lookback_days": days,
            "strategy_id": strategy_id,
            "total": total,
            "decisions": decisions_out,
            "veto_edge_positive": veto_edge_positive,
        }
    except Exception as exc:
        print(f"[MIMIR TELEMETRY WARN] get_audit_summary failed (fail-open): {exc}")
        return summary


def get_phase3_audit_summary(
    db_path: str,
    lookback_days: int = 30,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Reads optional Phase 3 metadata from `features_json['_mimir_v3']` without altering schema."""
    days = max(1, int(lookback_days))
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    cutoff_ms = ref_ms - days * 86_400_000
    out: dict[str, Any] = {
        "n_events": 0,
        "ood_abstain_count": 0,
        "avg_ood_score": 0.0,
        "avg_expected_net_r": 0.0,
        "specialists": {},
    }
    if not db_path or not os.path.exists(db_path):
        return out
    try:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                "SELECT decision, is_ghost, realized_r, features_json FROM mimir_events WHERE ts_open_ms >= ?",
                (cutoff_ms,),
            ).fetchall()
        finally:
            conn.close()
        ood_vals: list[float] = []
        ev_vals: list[float] = []
        specs: dict[str, dict[str, Any]] = {}
        for r in rows:
            try:
                fj = json.loads(r["features_json"] or "{}")
            except Exception:
                continue
            v3 = fj.get("_mimir_v3") if isinstance(fj, dict) else None
            if not isinstance(v3, dict):
                continue
            out["n_events"] += 1
            if str(r["decision"] or "").upper() == "ABSTAIN" and str(v3.get("ood_status") or "") == "ABSTAIN":
                out["ood_abstain_count"] += 1
            os_val = _opt_float(v3.get("ood_score"))
            if os_val is not None:
                ood_vals.append(os_val)
            ev_val = _opt_float(v3.get("expected_net_r"))
            if ev_val is not None:
                ev_vals.append(ev_val)
            sp = str(v3.get("specialist_id") or "")
            if sp:
                entry = specs.setdefault(sp, {"count": 0, "last_health_status": "ACTIVE", "last_health_mult": 1.0})
                entry["count"] += 1
                if v3.get("health_status"):
                    entry["last_health_status"] = str(v3["health_status"])
                hm = _opt_float(v3.get("health_mult"))
                if hm is not None:
                    entry["last_health_mult"] = hm
        out["avg_ood_score"] = round(sum(ood_vals) / len(ood_vals), 3) if ood_vals else 0.0
        out["avg_expected_net_r"] = round(sum(ev_vals) / len(ev_vals), 4) if ev_vals else 0.0
        out["specialists"] = specs
    except Exception as exc:
        print(f"[MIMIR TELEMETRY WARN] get_phase3_audit_summary failed (fail-open): {exc}")
    return out


def format_telemetry_audit_html(summary: dict[str, Any]) -> str:
    """Renders compact Telegram HTML block for `/audit`."""
    days = int(summary.get("lookback_days", 30))
    total = int(summary.get("total", 0))
    lines = [f"\n\n🗄️ <b>Mimir SQLite Telemetry (Last {days}d)</b>"]
    if total == 0:
        lines.append("• <i>No resolved telemetry events yet.</i>")
        return "\n".join(lines)
    decisions = summary.get("decisions") or {}
    for dec in VALID_DECISIONS:
        pair = decisions.get(dec) or {}
        for lbl, tag in (("live", "LIVE"), ("ghost", "GHOST")):
            b = pair.get(lbl) or _empty_bucket()
            if int(b.get("count", 0)) == 0:
                continue
            lines.append(
                f"• <code>{html.escape(dec)}</code> [{tag}]: N=<b>{b['count']}</b> | "
                f"WR <b>{b['win_rate']:.1f}%</b> | R <b>{b['avg_realized_r']:+.2f}</b> "
                f"(MFE {b['avg_mfe_r']:.2f} / MAE {b['avg_mae_r']:.2f})"
            )
    edge_flag = "✅ YES" if summary.get("veto_edge_positive") else "⏳ Pending/No"
    lines.append(f"• VETO &lt; FULL_RISK edge: <b>{edge_flag}</b>")
    return "\n".join(lines)

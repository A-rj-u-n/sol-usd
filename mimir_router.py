"""
Mimir Phase 3 (v3.0) — Autonomous EV-Priority MoE Router, Edge-Decay Quarantine,
and 2-Phase Macro & Liquidity-Shock Circuit Breaker.

Shared orchestrator used identically by both `causal_replay.py` and `main.py`
(strictly SHADOW-safe: live execution stays clamped by `mode_ceiling="SHADOW"`).
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
import sqlite3
from typing import Any

import numpy as np

DEFAULT_SPECIALIST_MAP: dict[str, tuple[list[str], str]] = {
    "donchian_1h": (["donchian_trend"], "1h"),
    "pullback_15m": (["v6.1", "early_ifvg"], "15m"),
}

DEFAULT_HALF_RISK_MIN_EV = 0.08
DEFAULT_FULL_RISK_MIN_EV = 0.15
DEFAULT_MAX_CONCURRENT = 3
DEFAULT_MAX_SAME_SIDE = 2
DEFAULT_SHOCK_THRESHOLD = 3.0
DEFAULT_SHOCK_COOLDOWN_BARS = 12


class SpecialistHealthTracker:
    """
    Strictly causal rolling edge-decay tracker & automatic ghost-recovery quarantine.

    Tracks resolved outcomes per `(specialist_id, side_flag)` strictly filtering
    `ts_close_ms <= eval_ts_ms` so open or future trades never leak.
      - Default: `health_mult = 1.0` (`ACTIVE`)
      - `n >= 20` and rolling mean `realized_r < -0.15` -> `0.5` (`DEGRADED`)
      - `n >= 30` and rolling mean `realized_r < -0.30` -> `0.0` (`QUARANTINED`)
      - Auto-recovery from `QUARANTINED`: latest `15` resolved ghosts (`is_ghost=1`)
        average `realized_r > +0.05` -> restores `0.5` (`DEGRADED`).
    """

    def __init__(
        self,
        window: int = 30,
        recovery_window: int = 15,
        degraded_min_n: int = 20,
        degraded_mean_r: float = -0.15,
        quarantine_min_n: int = 30,
        quarantine_mean_r: float = -0.30,
        recovery_mean_r: float = 0.05,
    ) -> None:
        self.window = max(5, int(window))
        self.recovery_window = max(3, int(recovery_window))
        self.degraded_min_n = int(degraded_min_n)
        self.degraded_mean_r = float(degraded_mean_r)
        self.quarantine_min_n = int(quarantine_min_n)
        self.quarantine_mean_r = float(quarantine_mean_r)
        self.recovery_mean_r = float(recovery_mean_r)
        # Stored per (specialist_id, side_flag): list of (ts_close_ms, realized_r, is_ghost)
        self._history: dict[tuple[str, int], list[tuple[int, float, int]]] = defaultdict(list)
        self._last_status: dict[tuple[str, int], str] = {}
        self.transitions: list[dict[str, Any]] = []

    def record_outcome(
        self,
        specialist_id: str,
        side_flag: int,
        ts_close_ms: int,
        realized_r: float,
        is_ghost: int = 0,
    ) -> None:
        if not math.isfinite(float(realized_r)):
            return
        key = (str(specialist_id).strip(), 1 if int(side_flag) >= 0 else -1)
        self._history[key].append((int(ts_close_ms), float(realized_r), 1 if int(is_ghost) != 0 else 0))

    def get_health(self, specialist_id: str, side_flag: int, eval_ts_ms: int) -> dict[str, Any]:
        """Strictly causal health evaluation filtering `ts_close_ms <= eval_ts_ms`."""
        key = (str(specialist_id).strip(), 1 if int(side_flag) >= 0 else -1)
        rows = [r for r in self._history.get(key, []) if r[0] <= int(eval_ts_ms)]
        rows.sort(key=lambda r: r[0])

        live_rows = [r for r in rows if r[2] == 0]
        ghost_rows = [r for r in rows if r[2] == 1]

        recent_live = live_rows[-self.window :]
        n_live = len(recent_live)
        live_mean = float(np.mean([r[1] for r in recent_live])) if n_live else 0.0

        recent_ghost = ghost_rows[-self.recovery_window :]
        n_ghost = len(recent_ghost)
        ghost_mean = float(np.mean([r[1] for r in recent_ghost])) if n_ghost else 0.0

        status = "ACTIVE"
        mult = 1.0
        if n_live >= self.quarantine_min_n and live_mean < self.quarantine_mean_r:
            if n_ghost >= self.recovery_window and ghost_mean > self.recovery_mean_r:
                status = "DEGRADED"
                mult = 0.5
            else:
                status = "QUARANTINED"
                mult = 0.0
        elif n_live >= self.degraded_min_n and live_mean < self.degraded_mean_r:
            status = "DEGRADED"
            mult = 0.5

        prev_st = self._last_status.get(key)
        if prev_st is not None and prev_st != status:
            self.transitions.append({
                "specialist_id": key[0],
                "side_flag": key[1],
                "ts_ms": int(eval_ts_ms),
                "from": prev_st,
                "to": status,
                "health_mult": mult,
                "n_live": n_live,
                "live_mean_r": round(live_mean, 4),
                "n_ghost": n_ghost,
                "ghost_mean_r": round(ghost_mean, 4),
            })
        self._last_status[key] = status

        return {
            "status": status,
            "health_mult": mult,
            "n_live": n_live,
            "live_mean_r": round(live_mean, 4),
            "n_ghost": n_ghost,
            "ghost_mean_r": round(ghost_mean, 4),
        }

    def snapshot_all(self, eval_ts_ms: int) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for spec_id, sf in sorted(self._history.keys()):
            lbl = f"{spec_id}:{'LONG' if sf > 0 else 'SHORT'}"
            out[lbl] = self.get_health(spec_id, sf, eval_ts_ms)
        return out

    @classmethod
    def load_from_telemetry_db(cls, db_path: str, eval_ts_ms: int) -> "SpecialistHealthTracker":
        tracker = cls()
        if not db_path or not os.path.isfile(db_path):
            return tracker
        try:
            conn = sqlite3.connect(os.path.abspath(db_path), timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            try:
                rows = conn.execute(
                    """
                    SELECT strategy_id, side_flag, ts_close_ms, realized_r, is_ghost, features_json
                    FROM mimir_events
                    WHERE ts_close_ms IS NOT NULL
                      AND realized_r IS NOT NULL
                      AND ts_close_ms <= ?
                    ORDER BY ts_close_ms ASC
                    """,
                    (int(eval_ts_ms),),
                ).fetchall()
            finally:
                conn.close()
            for r in rows:
                spec_id = str(r["strategy_id"] or "")
                try:
                    fj = json.loads(r["features_json"] or "{}")
                    v3 = fj.get("_mimir_v3") if isinstance(fj, dict) else None
                    if isinstance(v3, dict) and v3.get("specialist_id"):
                        spec_id = str(v3["specialist_id"])
                except Exception:
                    pass
                tracker.record_outcome(
                    specialist_id=spec_id,
                    side_flag=int(r["side_flag"]),
                    ts_close_ms=int(r["ts_close_ms"]),
                    realized_r=float(r["realized_r"]),
                    is_ghost=int(r["is_ghost"]),
                )
        except Exception:
            pass
        return tracker


def evaluate_macro_shock(
    atr_ratio: float | None,
    basket_funding_dispersion: float | None = None,
    state: dict[str, Any] | None = None,
    bar_ts_ms: int = 0,
    shock_threshold: float = DEFAULT_SHOCK_THRESHOLD,
    cooldown_bars: int = DEFAULT_SHOCK_COOLDOWN_BARS,
    bar_ms: int = 900_000,
) -> dict[str, Any]:
    """
    2-Phase Macro & Liquidity-Shock Circuit Breaker:
      - Phase 1 (`SHOCK_ACTIVE`): `atr_ratio >= shock_threshold` opens cooldown window,
        returns `shock_mult=0.0` (`ABSTAIN`).
      - Phase 2 (`POST_SHOCK_COOLDOWN`): after vol compresses below threshold while
        `bar_ts_ms < cooldown_until_ms`, returns `shock_mult=0.5`.
      - Normal (`NORMAL`): `shock_mult=1.0`.
    """
    st = state if isinstance(state, dict) else {}
    cooldown_until = int(st.get("cooldown_until_ms", 0) or 0)
    ar = float(atr_ratio) if (atr_ratio is not None and math.isfinite(float(atr_ratio))) else 1.0
    fd = (
        float(basket_funding_dispersion)
        if (basket_funding_dispersion is not None and math.isfinite(float(basket_funding_dispersion)))
        else 0.0
    )

    if ar >= float(shock_threshold):
        cooldown_until = int(bar_ts_ms) + max(1, int(cooldown_bars)) * int(bar_ms)
        st["cooldown_until_ms"] = cooldown_until
        return {
            "phase": "SHOCK_ACTIVE",
            "shock_mult": 0.0,
            "abstain": True,
            "cooldown_until_ms": cooldown_until,
            "atr_ratio": round(ar, 4),
            "funding_dispersion": round(fd, 6),
        }

    if cooldown_until > 0 and int(bar_ts_ms) < cooldown_until:
        return {
            "phase": "POST_SHOCK_COOLDOWN",
            "shock_mult": 0.5,
            "abstain": False,
            "cooldown_until_ms": cooldown_until,
            "atr_ratio": round(ar, 4),
            "funding_dispersion": round(fd, 6),
        }

    return {
        "phase": "NORMAL",
        "shock_mult": 1.0,
        "abstain": False,
        "cooldown_until_ms": cooldown_until,
        "atr_ratio": round(ar, 4),
        "funding_dispersion": round(fd, 6),
    }


def route_candidates(
    candidates: list[dict[str, Any]],
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    max_same_side: int = DEFAULT_MAX_SAME_SIDE,
    half_risk_min_ev: float = DEFAULT_HALF_RISK_MIN_EV,
    full_risk_min_ev: float = DEFAULT_FULL_RISK_MIN_EV,
    full_risk_only: bool = False,
    health_tracker: SpecialistHealthTracker | None = None,
    enable_ood: bool = True,
    enable_edge_decay: bool = True,
    enable_macro_breaker: bool = True,
    shock_threshold: float = DEFAULT_SHOCK_THRESHOLD,
    shock_cooldown_bars: int = DEFAULT_SHOCK_COOLDOWN_BARS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Autonomous EV-Priority MoE Router.

    Returns `(taken_trades, annotated_candidates, transitions)`.
    """
    if not candidates:
        return [], [], []

    eff_half_min = float(full_risk_min_ev if full_risk_only else half_risk_min_ev)
    eff_full_min = float(full_risk_min_ev)
    ht = health_tracker if health_tracker is not None else SpecialistHealthTracker()
    macro_state: dict[str, Any] = {}

    # Group candidates by exact entry timestamp for fair EV-priority slot allocation
    by_ts: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for tr in candidates:
        by_ts[int(tr["ts_open_ms"])].append(dict(tr))

    active: list[tuple[int, str, int]] = []  # (ts_close_ms, symbol, side_flag)
    taken: list[dict[str, Any]] = []
    annotated: list[dict[str, Any]] = []

    for t_open in sorted(by_ts.keys()):
        # Release closed positions strictly at or before new entry
        active = [(t_c, s, sf) for (t_c, s, sf) in active if t_c > t_open]
        batch = by_ts[t_open]

        # Score OOD, Macro Shock, Health, and EV tier for each candidate in this timestamp batch
        for tr in batch:
            spec_id = str(tr.get("specialist_id") or tr.get("cohort") or tr.get("strategy_id") or "default")
            sf = 1 if int(tr.get("side_flag", 1)) >= 0 else -1
            ev_raw = tr.get("expected_net_r")
            prob = float(tr.get("mimir_prob", 0.5))

            if ev_raw is not None and math.isfinite(float(ev_raw)):
                ev_val = float(ev_raw)
                if ev_val < eff_half_min:
                    dec, mult = "VETO", 0.0
                elif ev_val < eff_full_min:
                    dec, mult = "HALF_RISK", 0.5
                else:
                    dec, mult = "FULL_RISK", 1.0
            else:
                dec = str(tr.get("decision") or "VETO").upper()
                mult = float(tr.get("size_mult", 0.0))
                if full_risk_only and dec == "HALF_RISK":
                    dec, mult = "VETO", 0.0

            # OOD gate
            ood_status = str(tr.get("ood_status") or "NO_PROFILE")
            if enable_ood:
                if tr.get("ood_abstain") or ood_status == "ABSTAIN":
                    dec, mult = "ABSTAIN", 0.0
                elif tr.get("ood_caution") or ood_status == "CAUTION":
                    mult = min(mult, 0.5)
                    if dec == "FULL_RISK":
                        dec = "HALF_RISK"

            # Macro shock 2-phase breaker
            macro_phase = "NORMAL"
            if enable_macro_breaker:
                ms = evaluate_macro_shock(
                    atr_ratio=tr.get("atr_14_to_100_ratio"),
                    basket_funding_dispersion=tr.get("basket_funding_dispersion"),
                    state=macro_state,
                    bar_ts_ms=t_open,
                    shock_threshold=shock_threshold,
                    cooldown_bars=shock_cooldown_bars,
                )
                macro_phase = ms["phase"]
                if ms["abstain"]:
                    dec, mult = "ABSTAIN", 0.0
                elif ms["shock_mult"] < 1.0 and mult > ms["shock_mult"]:
                    mult = min(mult, ms["shock_mult"])
                    if dec == "FULL_RISK":
                        dec = "HALF_RISK"

            # Rolling edge-decay self-quarantine
            health_status = "ACTIVE"
            health_mult = 1.0
            if enable_edge_decay:
                h_info = ht.get_health(spec_id, sf, eval_ts_ms=t_open)
                health_status = h_info["status"]
                health_mult = float(h_info["health_mult"])
                if health_mult <= 0.0 and dec != "VETO":
                    dec, mult = "ABSTAIN", 0.0
                elif health_mult < 1.0:
                    mult = min(mult, health_mult)
                    if dec == "FULL_RISK":
                        dec = "HALF_RISK"

            tr["decision"] = dec
            tr["size_mult"] = mult
            tr["health_status"] = health_status
            tr["health_mult"] = health_mult
            tr["macro_shock_phase"] = macro_phase
            tr["_sort_ev"] = float(ev_raw) if (ev_raw is not None and math.isfinite(float(ev_raw))) else (prob - 0.5)

        # EV-PRIORITY sorting: strictly descending expected_net_r, tie-break by health_mult then prob
        batch.sort(
            key=lambda tr: (float(tr["_sort_ev"]), float(tr["health_mult"]), float(tr.get("mimir_prob", 0.0))),
            reverse=True,
        )

        cap = max(1, int(max_concurrent))
        side_cap = max(1, int(max_same_side))

        for tr in batch:
            spec_id = str(tr.get("specialist_id") or tr.get("cohort") or tr.get("strategy_id") or "default")
            sf = 1 if int(tr.get("side_flag", 1)) >= 0 else -1
            sym = str(tr["symbol"])
            mult = float(tr["size_mult"])
            dec = str(tr["decision"])
            t_close = int(tr["ts_close_ms"])

            took = False
            if mult > 0.0 and dec in ("FULL_RISK", "HALF_RISK"):
                same_sym = any(s == sym for (_, s, _) in active)
                same_side_cnt = sum(1 for (_, _, asf) in active if asf == sf)
                if (not same_sym) and len(active) < cap and same_side_cnt < side_cap:
                    active.append((t_close, sym, sf))
                    rec = {k: v for k, v in tr.items() if k != "_sort_ev"}
                    rec["applied_mult"] = mult
                    rec["scaled_net_r"] = float(tr["net_r"]) * mult
                    rec["scaled_fee_r"] = float(tr["fee_r"]) * mult
                    rec["scaled_funding_r"] = float(tr["funding_r"]) * mult
                    taken.append(rec)
                    took = True

            # Record outcome strictly causally (ts_close_ms) into health tracker for future entries
            if enable_edge_decay:
                ht.record_outcome(
                    specialist_id=spec_id,
                    side_flag=sf,
                    ts_close_ms=t_close,
                    realized_r=float(tr["net_r"]),
                    is_ghost=(0 if took else 1),
                )

            annotated.append({k: v for k, v in tr.items() if k != "_sort_ev"})

    return taken, annotated, list(ht.transitions)

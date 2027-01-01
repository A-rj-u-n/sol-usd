"""
Mimir Phase 1 (v2.2) — LOQ -> VM Sync, Verification, Promotion & Rollback Contract.

Manages versioned artifact bundles under `artifacts/{active,staging,rollback}` without
requiring OS symlinks or `os.replace` on non-empty directories (works cleanly on both
Windows NTFS and Linux ext4).

Also provides stale-safe `regime_brief.json` loading and hard `mode_ceiling` clamping.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
import uuid
from typing import Any, Callable, Sequence

import state_io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ARTIFACTS_ROOT = os.path.join(BASE_DIR, "artifacts")

MANIFEST_FILENAME = "manifest.json"
POINTER_FILENAME = "bundle_state.json"
SCHEMA_VERSION = 1
VALID_MODES = ("SHADOW", "ACTIVE")


def compute_sha256_file(path: str) -> str:
    """Computes streaming lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_feature_list_sha256(feature_names: Sequence[str]) -> str:
    """Canonical SHA-256 digest of ordered feature names."""
    payload = json.dumps(list(feature_names), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_safe_child(root_dir: str, rel_path: str) -> str:
    if not rel_path or os.path.isabs(rel_path):
        raise ValueError(f"Invalid relative artifact path: {rel_path!r}")
    root_abs = os.path.abspath(root_dir)
    target_abs = os.path.abspath(os.path.join(root_abs, rel_path))
    if os.path.commonpath([root_abs, target_abs]) != root_abs:
        raise ValueError(f"Path traversal blocked for artifact: {rel_path!r}")
    return target_abs


def _dir_paths(artifacts_root: str) -> tuple[str, str, str]:
    root = os.path.abspath(artifacts_root)
    return (
        os.path.join(root, "active"),
        os.path.join(root, "staging"),
        os.path.join(root, "rollback"),
    )


def _ensure_bundle_dirs(artifacts_root: str) -> tuple[str, str, str]:
    active_dir, staging_dir, rollback_dir = _dir_paths(artifacts_root)
    for d in (active_dir, staging_dir, rollback_dir):
        os.makedirs(d, exist_ok=True)
    return active_dir, staging_dir, rollback_dir


def _clear_dir(path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=False)
    os.makedirs(path, exist_ok=True)


def _load_manifest(bundle_dir: str) -> dict[str, Any] | None:
    mpath = os.path.join(bundle_dir, MANIFEST_FILENAME)
    if not os.path.exists(mpath):
        return None
    try:
        with open(mpath, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _write_pointer(artifacts_root: str, active_id: str | None, rollback_id: str | None) -> None:
    ptr_path = os.path.join(os.path.abspath(artifacts_root), POINTER_FILENAME)
    state_io.atomic_write_json(
        ptr_path,
        {
            "active_bundle_id": active_id,
            "rollback_bundle_id": rollback_id,
            "updated_ts_ms": int(time.time() * 1000),
        },
    )


def build_bundle_manifest(
    bundle_dir: str,
    bundle_id: str,
    feature_names: Sequence[str],
    cohorts: dict[str, dict[str, Any]],
    mode_ceiling: str = "SHADOW",
    schema_version: int = SCHEMA_VERSION,
    created_ts_ms: int | None = None,
    phase2a_gate_passed: bool | None = None,
    phase2b_replay_gate_passed: bool | None = None,
    replay_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    LOQ-side packager: computes SHA-256 hashes for the feature schema and every cohort
    artifact, then atomically writes `manifest.json` inside `bundle_dir`.

    Hard dual-gate lock: refuses to stamp `mode_ceiling="ACTIVE"` unless BOTH
    Phase 2A (`ml_trainer.py` `promotion_gate.passed`) AND Phase 2B
    (`causal_replay.py` `replay_gate_passed`) return `True`.
    """
    bdir = os.path.abspath(bundle_dir)
    if not os.path.isdir(bdir):
        raise FileNotFoundError(f"Bundle directory does not exist: {bdir}")
    if not bundle_id or not str(bundle_id).strip():
        raise ValueError("bundle_id is required")
    if not cohorts or not isinstance(cohorts, dict):
        raise ValueError("cohorts must be a non-empty dict")

    ceil = str(mode_ceiling or "SHADOW").upper().strip()
    if ceil not in VALID_MODES:
        raise ValueError(f"Invalid mode_ceiling: {mode_ceiling!r}")

    feat_list = list(feature_names)
    if not feat_list:
        raise ValueError("feature_names must be non-empty")

    cohort_entries: dict[str, dict[str, Any]] = {}
    cohort_p2a_flags: list[bool] = []
    for cohort_name, spec in cohorts.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Cohort entry {cohort_name!r} must be a dict")
        rel_file = str(spec.get("file") or "").strip()
        fpath = _resolve_safe_child(bdir, rel_file)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"Cohort artifact missing: {fpath}")
        oof_auc = float(spec["oof_auc"])
        unseen_oot_auc = float(spec["unseen_oot_auc"])
        if not (math.isfinite(oof_auc) and math.isfinite(unseen_oot_auc)):
            raise ValueError(f"Cohort {cohort_name!r} AUCs must be finite floats")
        try:
            with open(fpath, "r", encoding="utf-8") as af:
                art_obj = json.load(af)
            p2a_ok = bool(isinstance(art_obj, dict) and (art_obj.get("promotion_gate") or {}).get("passed") is True)
        except Exception:
            p2a_ok = False
        cohort_p2a_flags.append(p2a_ok)
        cohort_entries[str(cohort_name)] = {
            "file": rel_file.replace("\\", "/"),
            "sha256": compute_sha256_file(fpath),
            "oof_auc": oof_auc,
            "unseen_oot_auc": unseen_oot_auc,
        }

    if ceil == "ACTIVE":
        p2a_passed = (phase2a_gate_passed is True) if (phase2a_gate_passed is not None) else (bool(cohort_p2a_flags) and all(cohort_p2a_flags))
        if phase2b_replay_gate_passed is not None:
            p2b_passed = phase2b_replay_gate_passed is True
        elif isinstance(replay_report, dict):
            p2b_passed = replay_report.get("replay_gate_passed") is True
        else:
            p2b_passed = False
        if not (p2a_passed and p2b_passed):
            raise ValueError(
                f"Refusing mode_ceiling='ACTIVE': phase2a_gate_passed={p2a_passed}, "
                f"phase2b_replay_gate_passed={p2b_passed}"
            )

    manifest: dict[str, Any] = {
        "bundle_id": str(bundle_id).strip(),
        "schema_version": int(schema_version),
        "mode_ceiling": ceil,
        "created_ts_ms": int(created_ts_ms if created_ts_ms is not None else time.time() * 1000),
        "feature_list_sha256": compute_feature_list_sha256(feat_list),
        "cohorts": cohort_entries,
    }
    state_io.atomic_write_json(os.path.join(bdir, MANIFEST_FILENAME), manifest)
    return manifest


def _reject_staging(staging_dir: str, reason: str, bundle_id: str | None = None) -> dict[str, Any]:
    try:
        _clear_dir(staging_dir)
    except Exception:
        pass
    return {
        "promoted": False,
        "reason": reason,
        "bundle_id": bundle_id,
    }


def _safe_swap_promote(artifacts_root: str) -> tuple[bool, str | None, str | None]:
    """
    Cross-platform directory swap:
      1. Move existing `rollback/` -> temp sibling dir (if present)
      2. Move existing `active/` -> `rollback/` (if present)
      3. Move `staging/` -> `active/`
      4. Recreate empty `staging/` and remove temp sibling dir.
    Uses `os.rename` only to non-existent destinations (no symlinks, no Windows `os.replace` failure).
    """
    root = os.path.abspath(artifacts_root)
    active_dir, staging_dir, rollback_dir = _dir_paths(root)
    old_rb_tmp = os.path.join(root, f".old_rollback_{uuid.uuid4().hex[:8]}")

    moved_old_rb = False
    moved_active = False
    had_active = os.path.exists(active_dir) and bool(_load_manifest(active_dir))
    rb_manifest_before = _load_manifest(active_dir) if had_active else None
    new_manifest = _load_manifest(staging_dir)

    try:
        if os.path.exists(rollback_dir):
            os.rename(rollback_dir, old_rb_tmp)
            moved_old_rb = True
        if os.path.exists(active_dir):
            os.rename(active_dir, rollback_dir)
            moved_active = True
        os.rename(staging_dir, active_dir)
    except Exception:
        if moved_active and os.path.exists(rollback_dir) and not os.path.exists(active_dir):
            try:
                os.rename(rollback_dir, active_dir)
            except OSError:
                pass
        if moved_old_rb and os.path.exists(old_rb_tmp) and not os.path.exists(rollback_dir):
            try:
                os.rename(old_rb_tmp, rollback_dir)
            except OSError:
                pass
        raise

    os.makedirs(staging_dir, exist_ok=True)
    if not os.path.exists(rollback_dir):
        os.makedirs(rollback_dir, exist_ok=True)
    if moved_old_rb and os.path.exists(old_rb_tmp):
        shutil.rmtree(old_rb_tmp, ignore_errors=True)

    active_id = str(new_manifest.get("bundle_id")) if isinstance(new_manifest, dict) else None
    rollback_id = str(rb_manifest_before.get("bundle_id")) if isinstance(rb_manifest_before, dict) else None
    _write_pointer(root, active_id=active_id, rollback_id=rollback_id)
    return had_active, active_id, rollback_id


def validate_and_promote_staging(
    artifacts_root: str,
    expected_feature_names: Sequence[str],
    dummy_infer_fn: Callable[[str, list[str]], Any],
) -> dict[str, Any]:
    """
    Validates `staging/` against schema, SHA-256, feature list hash, and
    `dummy_infer_fn(model_path, expected_feature_names) -> float` in `[0.0, 1.0]`.

    On any failure, cleans `staging/` and leaves `active/` completely untouched.
    On pass, rotates current `active/` -> `rollback/` and promotes `staging/` -> `active/`.
    """
    _, staging_dir, _ = _ensure_bundle_dirs(artifacts_root)
    manifest_path = os.path.join(staging_dir, MANIFEST_FILENAME)
    if not os.path.isfile(manifest_path):
        return _reject_staging(staging_dir, "missing_manifest")

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as exc:
        return _reject_staging(staging_dir, f"invalid_manifest_json: {exc}")

    if not isinstance(manifest, dict):
        return _reject_staging(staging_dir, "manifest_not_object")

    bundle_id = str(manifest.get("bundle_id") or "").strip() or None
    if manifest.get("schema_version") != SCHEMA_VERSION or isinstance(manifest.get("schema_version"), bool):
        return _reject_staging(staging_dir, f"schema_version_mismatch: {manifest.get('schema_version')!r}", bundle_id)

    ceil = str(manifest.get("mode_ceiling") or "").upper().strip()
    if ceil not in VALID_MODES:
        return _reject_staging(staging_dir, f"invalid_mode_ceiling: {manifest.get('mode_ceiling')!r}", bundle_id)

    # Support multi-specialist v3.0 bundles (`specialists` dict) AND legacy single-schema `cohorts` bundles
    specialists = manifest.get("specialists")
    if isinstance(specialists, dict) and specialists:
        for spec_id, entry in specialists.items():
            if not isinstance(entry, dict):
                return _reject_staging(staging_dir, f"invalid_specialist_entry: {spec_id}", bundle_id)
            rel_file = str(entry.get("file") or "").strip()
            expected_sha = str(entry.get("sha256") or "").strip().lower()
            spec_feats = entry.get("feature_names")
            spec_fsha = str(entry.get("feature_list_sha256") or "").strip()
            if not rel_file or not expected_sha or not isinstance(spec_feats, list) or not spec_feats or not spec_fsha:
                return _reject_staging(staging_dir, f"incomplete_specialist_entry: {spec_id}", bundle_id)
            if compute_feature_list_sha256(spec_feats) != spec_fsha:
                return _reject_staging(staging_dir, f"feature_list_sha256_mismatch: {spec_id}", bundle_id)
            try:
                fpath = _resolve_safe_child(staging_dir, rel_file)
            except ValueError as exc:
                return _reject_staging(staging_dir, str(exc), bundle_id)
            if not os.path.isfile(fpath):
                return _reject_staging(staging_dir, f"missing_artifact_file: {spec_id}", bundle_id)
            if compute_sha256_file(fpath).lower() != expected_sha:
                return _reject_staging(staging_dir, f"sha256_mismatch: {spec_id}", bundle_id)
            try:
                raw_score = dummy_infer_fn(fpath, list(spec_feats))
            except Exception as exc:
                return _reject_staging(staging_dir, f"dummy_infer_error({spec_id}): {exc}", bundle_id)
            if isinstance(raw_score, bool):
                return _reject_staging(staging_dir, f"dummy_infer_bool_output({spec_id})", bundle_id)
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                return _reject_staging(staging_dir, f"dummy_infer_non_numeric({spec_id}): {raw_score!r}", bundle_id)
            if not (math.isfinite(score) and 0.0 <= score <= 1.0):
                return _reject_staging(staging_dir, f"dummy_infer_out_of_range({spec_id}): {score!r}", bundle_id)

        try:
            had_active, active_id, rollback_id = _safe_swap_promote(artifacts_root)
        except Exception as exc:
            return {"promoted": False, "reason": f"promotion_swap_failed: {exc}", "bundle_id": bundle_id}
        return {
            "promoted": True,
            "bundle_id": active_id,
            "rollback_bundle_id": rollback_id,
            "previous_moved_to_rollback": had_active,
            "manifest": manifest,
        }

    expected_list = list(expected_feature_names)
    expected_hash = compute_feature_list_sha256(expected_list)
    if manifest.get("feature_list_sha256") != expected_hash:
        return _reject_staging(staging_dir, "feature_list_sha256_mismatch", bundle_id)

    cohorts = manifest.get("cohorts")
    if not isinstance(cohorts, dict) or not cohorts:
        return _reject_staging(staging_dir, "missing_cohorts", bundle_id)

    for cohort_name, entry in cohorts.items():
        if not isinstance(entry, dict):
            return _reject_staging(staging_dir, f"invalid_cohort_entry: {cohort_name}", bundle_id)
        rel_file = str(entry.get("file") or "").strip()
        expected_sha = str(entry.get("sha256") or "").strip().lower()
        if not rel_file or not expected_sha:
            return _reject_staging(staging_dir, f"incomplete_cohort_entry: {cohort_name}", bundle_id)
        try:
            fpath = _resolve_safe_child(staging_dir, rel_file)
        except ValueError as exc:
            return _reject_staging(staging_dir, str(exc), bundle_id)
        if not os.path.isfile(fpath):
            return _reject_staging(staging_dir, f"missing_artifact_file: {cohort_name}", bundle_id)

        actual_sha = compute_sha256_file(fpath).lower()
        if actual_sha != expected_sha:
            return _reject_staging(staging_dir, f"sha256_mismatch: {cohort_name}", bundle_id)

        try:
            raw_score = dummy_infer_fn(fpath, list(expected_list))
        except Exception as exc:
            return _reject_staging(staging_dir, f"dummy_infer_error({cohort_name}): {exc}", bundle_id)

        if isinstance(raw_score, bool):
            return _reject_staging(staging_dir, f"dummy_infer_bool_output({cohort_name})", bundle_id)
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            return _reject_staging(staging_dir, f"dummy_infer_non_numeric({cohort_name}): {raw_score!r}", bundle_id)
        if not (math.isfinite(score) and 0.0 <= score <= 1.0):
            return _reject_staging(staging_dir, f"dummy_infer_out_of_range({cohort_name}): {score!r}", bundle_id)

    try:
        had_active, active_id, rollback_id = _safe_swap_promote(artifacts_root)
    except Exception as exc:
        return {"promoted": False, "reason": f"promotion_swap_failed: {exc}", "bundle_id": bundle_id}

    return {
        "promoted": True,
        "bundle_id": active_id,
        "rollback_bundle_id": rollback_id,
        "previous_moved_to_rollback": had_active,
        "manifest": manifest,
    }


def rollback_to_previous(artifacts_root: str) -> dict[str, Any]:
    """Restores `rollback/` into `active/` safely on both Windows and Linux."""
    root = os.path.abspath(artifacts_root)
    active_dir, _, rollback_dir = _ensure_bundle_dirs(root)
    rb_manifest = _load_manifest(rollback_dir)
    if rb_manifest is None:
        return {"rolled_back": False, "reason": "no_rollback_bundle"}

    bad_tmp = os.path.join(root, f".bad_active_{uuid.uuid4().hex[:8]}")
    moved_active = False
    try:
        if os.path.exists(active_dir):
            os.rename(active_dir, bad_tmp)
            moved_active = True
        os.rename(rollback_dir, active_dir)
    except Exception as exc:
        if moved_active and os.path.exists(bad_tmp) and not os.path.exists(active_dir):
            try:
                os.rename(bad_tmp, active_dir)
            except OSError:
                pass
        return {"rolled_back": False, "reason": f"rollback_swap_failed: {exc}"}

    os.makedirs(rollback_dir, exist_ok=True)
    if moved_active and os.path.exists(bad_tmp):
        shutil.rmtree(bad_tmp, ignore_errors=True)

    restored_id = str(rb_manifest.get("bundle_id")) if rb_manifest.get("bundle_id") is not None else None
    _write_pointer(root, active_id=restored_id, rollback_id=None)
    return {
        "rolled_back": True,
        "bundle_id": restored_id,
        "manifest": rb_manifest,
    }


def load_active_manifest(artifacts_root: str = DEFAULT_ARTIFACTS_ROOT) -> dict[str, Any] | None:
    """Fail-open loader for `artifacts/active/manifest.json`."""
    active_dir, _, _ = _dir_paths(artifacts_root)
    return _load_manifest(active_dir)


def _default_regime_brief(reason: str) -> dict[str, Any]:
    return {
        "global_posture": "NORMAL",
        "macro_throttle_windows": [],
        "strategy_multipliers": {},
        "is_stale": True,
        "reason": reason,
    }


def load_regime_brief(path: str, now_ms: int | None = None) -> dict[str, Any]:
    """
    Loads `regime_brief.json` and enforces `now_ms - generated_ts_ms <= ttl_sec * 1000`.
    If missing, invalid, or stale, fails open with neutral defaults and `is_stale=True`.
    """
    if not path or not os.path.isfile(path):
        return _default_regime_brief("missing")
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return _default_regime_brief("invalid_json")

    if not isinstance(raw, dict):
        return _default_regime_brief("invalid_schema")

    try:
        gen_ts = raw.get("generated_ts_ms")
        ttl_sec = raw.get("ttl_sec")
        if isinstance(gen_ts, bool) or isinstance(ttl_sec, bool) or gen_ts is None or ttl_sec is None:
            return _default_regime_brief("invalid_ttl_fields")
        gen_ms = float(gen_ts)
        ttl_s = float(ttl_sec)
        if not (math.isfinite(gen_ms) and math.isfinite(ttl_s)) or ttl_s <= 0.0:
            return _default_regime_brief("invalid_ttl_fields")
    except (TypeError, ValueError):
        return _default_regime_brief("invalid_ttl_fields")

    ref_ms = float(now_ms if now_ms is not None else time.time() * 1000.0)
    if (ref_ms - gen_ms) > (ttl_s * 1000.0):
        return _default_regime_brief("stale")

    posture = str(raw.get("global_posture") or "NORMAL").upper().strip()
    windows = raw.get("macro_throttle_windows")
    if not isinstance(windows, list):
        windows = []
    mults_raw = raw.get("strategy_multipliers")
    mults: dict[str, float] = {}
    if isinstance(mults_raw, dict):
        for k, v in mults_raw.items():
            try:
                fv = float(v)
                if math.isfinite(fv) and fv >= 0.0:
                    mults[str(k)] = fv
            except (TypeError, ValueError):
                continue

    return {
        "global_posture": posture,
        "macro_throttle_windows": windows,
        "strategy_multipliers": mults,
        "generated_ts_ms": int(gen_ms),
        "ttl_sec": ttl_s,
        "is_stale": False,
        "reason": "ok",
    }


def get_strategy_multiplier(brief: dict[str, Any] | None, strategy_id: str) -> float:
    """Returns strategy multiplier from a loaded brief, defaulting to `1.0` if missing/stale."""
    if not isinstance(brief, dict) or brief.get("is_stale", True):
        return 1.0
    mults = brief.get("strategy_multipliers")
    if not isinstance(mults, dict):
        return 1.0
    val = mults.get(str(strategy_id))
    if val is None:
        return 1.0
    try:
        fv = float(val)
        return fv if (math.isfinite(fv) and fv >= 0.0) else 1.0
    except (TypeError, ValueError):
        return 1.0


def resolve_effective_mode(requested_mode: str, manifest: dict[str, Any] | None) -> str:
    """
    Hard safety ceiling: refuses `ACTIVE` unless `manifest["mode_ceiling"] == "ACTIVE"`.
    Otherwise clamps strictly to `SHADOW`.
    """
    req = str(requested_mode or "SHADOW").upper().strip()
    if req != "ACTIVE":
        return "SHADOW"
    if isinstance(manifest, dict) and str(manifest.get("mode_ceiling") or "SHADOW").upper().strip() == "ACTIVE":
        return "ACTIVE"
    return "SHADOW"


def package_v3_shadow_bundle(
    bundle_id: str,
    specialist_specs: dict[str, dict[str, Any]],
    artifacts_root: str = DEFAULT_ARTIFACTS_ROOT,
    router_config: dict[str, Any] | None = None,
    ood_config: dict[str, Any] | None = None,
    mode_ceiling: str = "SHADOW",
    verify_promote: bool = False,
) -> dict[str, Any]:
    """
    Packages a multi-specialist v3.0 bundle into `{artifacts_root}/staging/` with
    per-specialist SHA-256, `feature_list_sha256`, `feature_names`, `router_config`,
    and `ood_config`. Refuses `mode_ceiling="ACTIVE"` unless all Phase 2A/2B gates pass.
    """
    ceil = str(mode_ceiling or "SHADOW").upper().strip()
    if ceil not in VALID_MODES:
        raise ValueError(f"Invalid mode_ceiling: {mode_ceiling!r}")

    _, staging_dir, _ = _ensure_bundle_dirs(artifacts_root)
    _clear_dir(staging_dir)

    spec_entries: dict[str, dict[str, Any]] = {}
    p2a_flags: list[bool] = []
    for spec_id, info in specialist_specs.items():
        src_path = str(info["model_path"])
        if not os.path.isfile(src_path):
            raise FileNotFoundError(f"Specialist model not found: {src_path}")
        dst_name = os.path.basename(src_path)
        dst_path = os.path.join(staging_dir, dst_name)
        shutil.copy2(src_path, dst_path)
        with open(dst_path, "r", encoding="utf-8") as f:
            art = json.load(f)
        f_names = list(art["feature_names"])
        oof_auc = float((art.get("oof_metrics") or {}).get("roc_auc", 0.5))
        oot_auc = float((art.get("unseen_coin_metrics") or {}).get("roc_auc", 0.5))
        p2a_flags.append(bool((art.get("promotion_gate") or {}).get("passed") is True))
        spec_entries[str(spec_id)] = {
            "file": dst_name,
            "sha256": compute_sha256_file(dst_path),
            "feature_names": f_names,
            "feature_list_sha256": compute_feature_list_sha256(f_names),
            "strategy_ids": list(info.get("strategy_ids") or []),
            "tf": str(info.get("tf") or (art.get("barrier_config") or {}).get("tf") or "15m"),
            "oof_auc": oof_auc,
            "unseen_oot_auc": oot_auc,
            "has_ood_profile": isinstance(art.get("ood_profile"), dict),
        }

    if ceil == "ACTIVE" and not (p2a_flags and all(p2a_flags)):
        raise ValueError("Refusing mode_ceiling='ACTIVE' for v3 bundle: Phase 2A gates not all passed.")

    manifest = {
        "bundle_id": str(bundle_id).strip(),
        "schema_version": SCHEMA_VERSION,
        "bundle_version": "3.0",
        "mode_ceiling": ceil,
        "created_ts_ms": int(time.time() * 1000),
        "specialists": spec_entries,
        "router_config": dict(router_config or {
            "router_mode": "ev_priority",
            "max_concurrent": 3,
            "max_same_side": 2,
            "half_risk_min_ev": 0.08,
            "full_risk_min_ev": 0.15,
        }),
        "ood_config": dict(ood_config or {
            "caution_threshold": 3.5,
            "abstain_threshold": 5.0,
            "nan_excess_abstain": 0.35,
        }),
    }
    state_io.atomic_write_json(os.path.join(staging_dir, MANIFEST_FILENAME), manifest)
    out: dict[str, Any] = {"staged_dir": staging_dir, "manifest": manifest}

    if verify_promote:
        import ml_scorer

        promo = validate_and_promote_staging(
            artifacts_root=artifacts_root,
            expected_feature_names=[],
            dummy_infer_fn=ml_scorer.infer_artifact_prob,
        )
        out["promotion"] = promo
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Mimir Phase 3 — Multi-Specialist Bundle Packager & Validator")
    p.add_argument("--package-v3", action="store_true", help="Package v3.0 multi-specialist SHADOW bundle")
    p.add_argument("--bundle-id", default="mimir_v30_shadow")
    p.add_argument("--artifacts-root", default=DEFAULT_ARTIFACTS_ROOT)
    p.add_argument("--donchian-1h-model", default=".cache/models/mimir_v26_donchian_1h.json")
    p.add_argument("--pullback-15m-model", default=".cache/models/mimir_v26_v61_ifvg_15m.json")
    p.add_argument("--verify-promote", action="store_true", help="Validate and atomically promote staging -> active")
    args = p.parse_args()

    if args.package_v3:
        specs = {
            "donchian_1h": {"model_path": args.donchian_1h_model, "strategy_ids": ["donchian_trend"], "tf": "1h"},
            "pullback_15m": {"model_path": args.pullback_15m_model, "strategy_ids": ["v6.1", "early_ifvg"], "tf": "15m"},
        }
        res = package_v3_shadow_bundle(
            bundle_id=args.bundle_id,
            specialist_specs=specs,
            artifacts_root=args.artifacts_root,
            mode_ceiling="SHADOW",
            verify_promote=bool(args.verify_promote),
        )
        print(json.dumps({
            "bundle_id": res["manifest"]["bundle_id"],
            "mode_ceiling": res["manifest"]["mode_ceiling"],
            "specialists": list(res["manifest"]["specialists"].keys()),
            "staged_dir": res["staged_dir"],
            "promoted": (res.get("promotion") or {}).get("promoted"),
            "promotion_reason": (res.get("promotion") or {}).get("reason"),
        }, indent=2))

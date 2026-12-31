import copy
import csv
import json
import os
import tempfile
import time
from datetime import datetime, timezone

try:
    import msvcrt
except ImportError:
    msvcrt = None

try:
    import fcntl
except ImportError:
    fcntl = None


DEFAULT_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot_state.json")


def load_state(path: str | None = None, default: dict | None = None) -> dict:
    """Loads bot_state.json safely."""
    return load_json_safe(path or DEFAULT_STATE_FILE, default if isinstance(default, dict) else {})


def save_state(state: dict, path: str | None = None) -> None:
    """Atomically persists bot_state.json via temp file + fsync + os.replace."""
    atomic_write_json(path or DEFAULT_STATE_FILE, state)


def atomic_write_json(path: str, data: dict) -> None:
    """Atomically writes JSON via temp file + fsync + os.replace."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    """Atomically writes CSV via temp file + fsync + os.replace."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def load_json_safe(path: str, default: dict) -> dict:
    """Loads JSON; backs up corrupt files instead of crashing permanently."""
    if not os.path.exists(path):
        return dict(default)
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            raise ValueError("Expected JSON object at root")
        return obj
    except Exception as e:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bak_path = f"{path}.corrupt.{ts}"
        try:
            os.replace(path, bak_path)
            print(f"[STATE WARN] Corrupt JSON at {path} ({e}); backed up to {bak_path}")
        except OSError:
            print(f"[STATE WARN] Corrupt JSON at {path} ({e}); using default")
        return dict(default)


class ProcessLock:
    """Cross-platform non-blocking single-instance lockfile (.bot.lock)."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self._fh = None
        self.acquired = False

    def acquire(self) -> bool:
        if self.acquired:
            return True
        parent = os.path.dirname(self.path) or "."
        os.makedirs(parent, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")
        try:
            fh.seek(0)
            if msvcrt is not None:
                # Write a byte if empty so locking 1 byte works reliably on Windows
                if os.fstat(fh.fileno()).st_size == 0:
                    fh.write(" ")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            elif fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                # Best-effort fallback
                fh.close()
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                fh = os.fdopen(fd, "w+", encoding="utf-8")

            fh.seek(0)
            fh.truncate()
            fh.write(f"{os.getpid()} {int(time.time())}\n")
            fh.flush()
            self._fh = fh
            self.acquired = True
            return True
        except (OSError, IOError):
            try:
                fh.close()
            except Exception:
                pass
            return False

    def release(self) -> None:
        if not self._fh:
            self.acquired = False
            return
        fh = self._fh
        self._fh = None
        self.acquired = False
        try:
            fh.seek(0)
            if msvcrt is not None:
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            elif fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            fh.close()
        except Exception:
            pass

    def __enter__(self) -> "ProcessLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def _deep_merge_missing(target: dict, template: dict, prefix: str = "") -> list[str]:
    """Recursively adds ONLY keys missing in target from template. Never overwrites existing values."""
    added: list[str] = []
    for k, v in template.items():
        path_k = f"{prefix}.{k}" if prefix else str(k)
        if k not in target:
            target[k] = copy.deepcopy(v)
            added.append(path_k)
        elif isinstance(target[k], dict) and isinstance(v, dict):
            # Never auto-inject template pairs into an existing live pairs registry
            if path_k == "pairs":
                continue
            added.extend(_deep_merge_missing(target[k], v, path_k))
    return added


def load_and_merge_config(config_path: str, example_path: str) -> tuple[dict, list[str]]:
    """
    Bootstraps config.json from config.example.json if missing; otherwise recursively
    fills ONLY missing keys without overwriting live values or pairs, saving atomically
    only when new keys were added (or on initial bootstrap).
    """
    example = load_json_safe(example_path, {}) if os.path.exists(example_path) else {}
    if not os.path.exists(config_path):
        boot = copy.deepcopy(example)
        if boot:
            atomic_write_json(config_path, boot)
        return boot, ["<bootstrapped>"]

    live = load_json_safe(config_path, {})
    added = _deep_merge_missing(live, example) if example else []
    # Ensure existing pair entries have market & exec_tf defaults without overwriting custom values
    if isinstance(live.get("pairs"), dict):
        for sym, p_cfg in live["pairs"].items():
            if isinstance(p_cfg, dict):
                if "market" not in p_cfg:
                    p_cfg["market"] = "perp"
                    added.append(f"pairs.{sym}.market")
                if "exec_tf" not in p_cfg:
                    p_cfg["exec_tf"] = "15m"
                    added.append(f"pairs.{sym}.exec_tf")
    if added:
        atomic_write_json(config_path, live)
    return live, added


CONFIG_BACKUP_DIR_NAME = "config_backups"
MAX_CONFIG_BACKUPS = 5


def _backup_dir(config_path: str) -> str:
    parent = os.path.dirname(os.path.abspath(config_path)) or "."
    return os.path.join(parent, CONFIG_BACKUP_DIR_NAME)


def save_config_snapshot(config_path: str, data: dict | None = None, reason: str = "mutation") -> str | None:
    """Saves a timestamped snapshot of config.json into config_backups/ keeping strictly the latest 5."""
    try:
        if data is None:
            if not os.path.exists(config_path):
                return None
            with open(config_path, "r", encoding="utf-8") as f:
                snap = json.load(f)
        else:
            snap = copy.deepcopy(data)
        bdir = _backup_dir(config_path)
        os.makedirs(bdir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        safe_reason = "".join(c for c in str(reason) if c.isalnum() or c in ("_", "-"))[:24] or "cfg"
        snap_path = os.path.join(bdir, f"config_{ts}_{safe_reason}.json")
        atomic_write_json(snap_path, snap)

        snaps = sorted(
            [os.path.join(bdir, fn) for fn in os.listdir(bdir) if fn.startswith("config_") and fn.endswith(".json")],
            key=lambda p: (os.path.basename(p), os.path.getmtime(p)),
        )
        while len(snaps) > MAX_CONFIG_BACKUPS:
            old = snaps.pop(0)
            try:
                os.remove(old)
            except OSError:
                pass
        return snap_path
    except Exception as e:
        print(f"[CONFIG SNAPSHOT ERR] {e}")
        return None


def list_config_snapshots(config_path: str) -> list[str]:
    bdir = _backup_dir(config_path)
    if not os.path.isdir(bdir):
        return []
    return sorted(
        [os.path.join(bdir, fn) for fn in os.listdir(bdir) if fn.startswith("config_") and fn.endswith(".json")],
        key=lambda p: (os.path.basename(p), os.path.getmtime(p)),
        reverse=True,
    )


def _flat_diff(old: dict, new: dict, prefix: str = "") -> list[str]:
    diffs: list[str] = []
    all_keys = sorted(set(old.keys()) | set(new.keys()))
    for k in all_keys:
        pk = f"{prefix}.{k}" if prefix else str(k)
        ov = old.get(k, "<missing>")
        nv = new.get(k, "<missing>")
        if isinstance(ov, dict) and isinstance(nv, dict):
            diffs.extend(_flat_diff(ov, nv, pk))
        elif ov != nv:
            diffs.append(f"{pk}: {ov} -> {nv}")
    return diffs


def restore_latest_config_snapshot(config_path: str, current_cfg: dict | None = None) -> tuple[bool, dict | None, list[str], str]:
    """
    Atomically restores the most recent snapshot from config_backups/ and removes that consumed snapshot.
    Returns (ok, restored_cfg, diff_lines, msg).
    """
    snaps = list_config_snapshots(config_path)
    if not snaps:
        return False, None, [], "No config backups available to restore."
    latest = snaps[0]
    try:
        with open(latest, "r", encoding="utf-8") as f:
            restored = json.load(f)
        if not isinstance(restored, dict):
            return False, None, [], f"Corrupt backup file: {os.path.basename(latest)}"
    except Exception as e:
        return False, None, [], f"Failed reading backup {os.path.basename(latest)}: {e}"

    cur = current_cfg if isinstance(current_cfg, dict) else load_json_safe(config_path, {})
    diffs = _flat_diff(cur, restored)
    atomic_write_json(config_path, restored)
    try:
        os.remove(latest)
    except OSError:
        pass
    return True, restored, diffs, os.path.basename(latest)

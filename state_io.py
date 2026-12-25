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

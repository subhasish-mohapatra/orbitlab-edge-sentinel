"""Layer 5 atomic JSON writer and crash-resilient JSONL checkpointer."""

from __future__ import annotations

from dataclasses import asdict
import errno
import json
import logging
import os
from pathlib import Path
import stat
import tempfile
from typing import Any

from src.schemas import CheckpointEntry, require_instance, require_str

logger = logging.getLogger(__name__)


def _fsync_dir(dir_path: Path) -> None:
    dir_fd = os.open(dir_path, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
    finally:
        os.close(dir_fd)


def canonical_json(payload: Any) -> str:
    """Serialize payload deterministically without NaN/Inf constants."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_write_json(target_path: Path | str, payload: dict[str, Any]) -> int:
    """Atomically write deterministic JSON via sibling temp file + fsync + replace."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    dest = Path(target_path)
    if dest.is_symlink():
        raise OSError(errno.ELOOP, "Refusing to overwrite symlink destination", str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = canonical_json(payload)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, dest)
        _fsync_dir(dest.parent)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError as cleanup_exc:
                logger.warning("Failed removing temp file '%s': %s", tmp_path, cleanup_exc)
        raise

    return int(dest.stat().st_size)


class AtomicCheckpointer:
    """Crash-safe append-only JSONL progress checkpointer with fsync."""

    def __init__(self, output_dir: str | Path, filename: str = "checkpoint.jsonl") -> None:
        require_str(filename, "filename")
        if Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError(f"Invalid checkpoint filename: {filename!r}")
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._output_dir / filename

    @property
    def path(self) -> Path:
        """Full path to the checkpoint JSONL file."""
        return self._path

    def _open_regular(self, flags: int, mode: int = 0o644) -> int:
        fd = os.open(self._path, flags | os.O_NOFOLLOW, mode)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                err = errno.EISDIR if stat.S_ISDIR(st.st_mode) else errno.EINVAL
                raise OSError(err, "Checkpoint path is not a regular file", str(self._path))
            return fd
        except Exception:
            os.close(fd)
            raise

    def _parse_checkpoint_line(self, raw_bytes: bytes, line_no: int) -> str | None:
        if not raw_bytes.strip():
            return None
        try:
            text = raw_bytes.decode("utf-8")
            if "\x00" in text:
                raise ValueError("NUL byte present")
            record = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Skipping corrupt checkpoint line %d in '%s': %s", line_no, self._path, exc)
            return None
        if not isinstance(record, dict):
            logger.warning("Skipping malformed checkpoint record on line %d in '%s'", line_no, self._path)
            return None
        if record.get("status") == "weight_corruption_abort":
            return None
        frame_id = record.get("frame_id")
        if not isinstance(frame_id, str) or not frame_id.strip():
            logger.warning("Skipping malformed checkpoint record on line %d in '%s'", line_no, self._path)
            return None
        return frame_id

    def load_completed_frame_ids(self) -> set[str]:
        """Load completed frame_ids, skipping non-UTF8, NUL, truncated, and abort lines."""
        try:
            fd = self._open_regular(os.O_RDONLY)
        except FileNotFoundError:
            return set()
        with os.fdopen(fd, "rb") as handle:
            parsed = (
                self._parse_checkpoint_line(raw_bytes, line_no)
                for line_no, raw_bytes in enumerate(handle, start=1)
            )
            return {frame_id for frame_id in parsed if frame_id is not None}

    def append(self, entry: CheckpointEntry) -> int:
        """Append a single CheckpointEntry line safely with O_NOFOLLOW + fsync."""
        require_instance(entry, CheckpointEntry, "entry")
        existed = os.path.lexists(self._path)
        fd = self._open_regular(os.O_RDWR | os.O_CREAT)
        try:
            size = int(os.fstat(fd).st_size)
            prefix = b""
            if size > 0:
                os.lseek(fd, size - 1, os.SEEK_SET)
                if os.read(fd, 1) != b"\n":
                    prefix = b"\n"
            os.lseek(fd, 0, os.SEEK_END)
            payload = prefix + (canonical_json(asdict(entry)) + "\n").encode("utf-8")
            view = memoryview(payload)
            written = 0
            while written < len(payload):
                chunk = os.write(fd, view[written:])
                if chunk <= 0:
                    raise OSError(errno.EIO, "Short write on checkpoint", str(self._path))
                written += chunk
            os.fsync(fd)
        finally:
            os.close(fd)
        if not existed:
            _fsync_dir(self._path.parent)
        return len(payload)

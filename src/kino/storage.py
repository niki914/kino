from __future__ import annotations

import json
import shutil
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from kino.config import ensure_home, kino_home


@runtime_checkable
class RetentionPolicy(Protocol):
    """Hook to plug in LRU/limit cleanup later. Called after each append."""

    def apply(self, recordings_dir: Path, index_path: Path) -> None: ...


class NoOpRetentionPolicy:
    def apply(self, recordings_dir: Path, index_path: Path) -> None:
        pass


def _wav_duration_s(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            return wf.getnframes() / rate if rate else None
    except Exception:
        return None


class RecordingStore:
    def __init__(self, home: Path | None = None, retention: RetentionPolicy | None = None):
        self.home = home or kino_home()
        self.retention: RetentionPolicy = retention or NoOpRetentionPolicy()

    @property
    def recordings_dir(self) -> Path:
        return self.home / "recordings"

    @property
    def index_path(self) -> Path:
        return self.recordings_dir / "index.jsonl"

    def ensure(self) -> Path:
        ensure_home(self.home)
        return self.recordings_dir

    def store(
        self,
        source_path: str | Path,
        text: str = "",
        engine: str = "",
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"recording source not found: {src}")
        self.ensure()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        rec_id = f"{stamp}_{uuid.uuid4().hex[:6]}"
        dest = self.recordings_dir / f"{rec_id}{src.suffix or '.wav'}"
        shutil.copy2(src, dest)
        entry: dict[str, Any] = {
            "id": rec_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
            "duration_s": duration_s if duration_s is not None else _wav_duration_s(dest),
            "text": text,
            "engine": engine,
        }
        with self.index_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.retention.apply(self.recordings_dir, self.index_path)
        return entry

    add = store

    def entries(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

try:
    from kino import __version__ as VERSION
except Exception:  # pragma: no cover
    VERSION = "0.1.0"


def resolve_socket_path(home: Path) -> Path:
    """Real path is home/run/kino.sock; macOS sun_path caps at ~104 bytes, so long
    homes (e.g. pytest tmp) fall back to a short /tmp symlink to the real run dir."""
    real = Path(home) / "run" / "kino.sock"
    if len(os.fsencode(real)) < 100:
        return real
    real.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(real).encode()).hexdigest()[:12]
    link_dir = Path(tempfile.gettempdir()) / f"kino-{digest}"
    try:
        if link_dir.is_symlink() or link_dir.exists():
            if link_dir.resolve() != real.parent.resolve():
                link_dir.unlink()
                link_dir.symlink_to(real.parent, target_is_directory=True)
        else:
            link_dir.symlink_to(real.parent, target_is_directory=True)
    except (FileExistsError, OSError):
        pass
    return link_dir / "kino.sock"


def encode_message(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def decode_message(data: bytes | str) -> dict[str, Any]:
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    line = data.strip().splitlines()[0] if data.strip() else ""
    obj = json.loads(line)
    if not isinstance(obj, dict):
        raise ValueError("protocol message must be a JSON object")
    return obj


def error_response(message: str) -> dict[str, Any]:
    return {"ok": False, "error": message}

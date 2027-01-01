from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

from kino.config import kino_home
from kino.daemon.protocol import decode_message, encode_message, resolve_socket_path


class KinoClient:
    def __init__(
        self,
        home: Path | str | None = None,
        socket_path: Path | str | None = None,
        timeout: float = 30.0,
    ):
        self.home = Path(home) if home else None
        self._socket_path = Path(socket_path) if socket_path else None
        self.timeout = timeout

    @property
    def socket_path(self) -> Path:
        if self._socket_path is not None:
            return self._socket_path
        return resolve_socket_path(self.home or kino_home())

    def _request(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout if timeout is not None else self.timeout)
            sock.connect(str(self.socket_path))
            sock.sendall(encode_message(payload))
            data = b""
            while b"\n" not in data:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                data += chunk
        if not data.strip():
            raise ConnectionError("kino daemon closed connection without response")
        return decode_message(data)

    def ping(self) -> dict[str, Any]:
        return self._request({"op": "ping"}, timeout=min(self.timeout, 5.0))

    def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None,
        hotwords: list[str] | None = None,
        prompt: str | None = None,
        save_recording: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "transcribe",
            "audio_path": str(Path(audio_path)),
            "language": language,
            "hotwords": hotwords or [],
            "prompt": prompt,
        }
        if save_recording is not None:
            payload["save_recording"] = save_recording
        return self._request(payload, timeout=max(self.timeout, 600.0))

    def shutdown(self) -> dict[str, Any]:
        return self._request({"op": "shutdown"})

    def is_running(self) -> bool:
        try:
            return bool(self.ping().get("ok"))
        except OSError:
            return False

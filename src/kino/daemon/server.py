from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kino.config import ensure_home, kino_home, load_config
from kino.core.pipeline import ASRPipeline
from kino.core.types import AudioClip, TranscribeRequest
from kino.daemon.protocol import VERSION, decode_message, encode_message, error_response, resolve_socket_path
from kino.engines.registry import create_engine
from kino.interceptors.loader import load_interceptors
from kino.storage import RecordingStore


class KinoDaemon:
    def __init__(
        self,
        home: Path | str | None = None,
        engine_name: str | None = None,
        engine: Any = None,
    ):
        self.home = Path(home) if home else kino_home()
        self.engine_name = engine_name
        self._engine = engine
        self.engine: Any = None
        self.pipeline: ASRPipeline | None = None
        self.loaded = False
        self._shutdown = threading.Event()
        self._server: socket.socket | None = None

    @property
    def socket_path(self) -> Path:
        return resolve_socket_path(self.home)

    @property
    def pid_path(self) -> Path:
        return self.home / "run" / "daemon.pid"

    @property
    def log_path(self) -> Path:
        return self.home / "logs" / "transcriptions.jsonl"

    def _log(self, message: str) -> None:
        try:
            with (self.home / "logs" / "daemon.log").open("a", encoding="utf-8") as f:
                f.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
        except Exception:
            pass

    def _log_transcription(self, record: dict[str, Any]) -> None:
        self.home.joinpath("logs").mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _prepare(self) -> None:
        ensure_home(self.home)
        if self.engine is None:
            config = load_config(self.home)
            self.engine_name = self.engine_name or config.get("engine", {}).get("name", "dummy")
            engine_config = config.get("engines", {}).get(self.engine_name)
            self.engine = self._engine or create_engine(self.engine_name, engine_config)
            audio_interceptors, text_interceptors = load_interceptors(config, self.home)
        else:
            config = load_config(self.home)
            self.engine_name = self.engine_name or self.engine.capabilities().name
            audio_interceptors, text_interceptors = load_interceptors(config, self.home)
        self.pipeline = ASRPipeline(
            self.engine,
            audio_interceptors=audio_interceptors,
            text_interceptors=text_interceptors,
        )
        self.engine.load()
        self.loaded = True

    def _check_stale_socket(self) -> None:
        if not self.socket_path.exists():
            return
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            probe.connect(str(self.socket_path))
        except OSError:
            probe.close()
            self.socket_path.unlink(missing_ok=True)
            return
        probe.close()
        raise RuntimeError(f"kino daemon already running at {self.socket_path}")

    def serve(self) -> None:
        self._prepare()
        self._check_stale_socket()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server = server
        server.bind(str(self.socket_path))
        server.listen(16)
        server.settimeout(0.5)
        self.pid_path.write_text(str(os.getpid()) + "\n", encoding="utf-8")
        self._log(f"started pid={os.getpid()} engine={self.engine_name}")
        try:
            signal.signal(signal.SIGTERM, lambda *_: self._shutdown.set())
            signal.signal(signal.SIGINT, lambda *_: self._shutdown.set())
        except (ValueError, OSError):
            pass  # not main thread (tests)
        try:
            while not self._shutdown.is_set():
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                conn.settimeout(30.0)
                with conn:
                    if self._handle_conn(conn):
                        break
        finally:
            server.close()
            self.socket_path.unlink(missing_ok=True)
            try:
                if self.pid_path.read_text().strip() == str(os.getpid()):
                    self.pid_path.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
            if self.engine is not None:
                try:
                    self.engine.unload()
                except Exception:
                    pass
            self.loaded = False
            self._log("stopped")

    run = serve

    def _handle_conn(self, conn: socket.socket) -> bool:
        """Handle one NDJSON request; return True if daemon should stop."""
        try:
            data = b""
            while b"\n" not in data and len(data) < 1_048_576:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            if not data.strip():
                return False
            request = decode_message(data)
            response, should_stop = self._dispatch(request)
        except Exception as exc:
            response, should_stop = error_response(str(exc)), False
        try:
            conn.sendall(encode_message(response))
        except OSError:
            pass
        return should_stop

    def _dispatch(self, request: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        op = request.get("op")
        if op == "ping":
            return {
                "ok": True,
                "version": VERSION,
                "engine": self.engine_name,
                "loaded": self.loaded,
                "pid": os.getpid(),
            }, False
        if op == "shutdown":
            self._shutdown.set()
            return {"ok": True}, True
        if op == "transcribe":
            return self._transcribe(request), False
        return error_response(f"unknown op: {op!r}"), False

    def _transcribe(self, request: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        audio_path = request.get("audio_path")
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "engine": self.engine_name,
            "audio_path": audio_path,
        }
        try:
            if not audio_path or not Path(audio_path).is_file():
                raise FileNotFoundError(f"audio file not found: {audio_path}")
            config = load_config(self.home)
            save_value = request.get("save_recording")
            if save_value is None:
                save_value = config.get("storage", {}).get("save_recordings", True)
            save = bool(save_value)
            req = TranscribeRequest(
                audio=AudioClip(path=Path(audio_path)),
                language=request.get("language"),
                hotwords=request.get("hotwords") or [],
                prompt=request.get("prompt"),
            )
            assert self.pipeline is not None
            result = self.pipeline.run(req)
            timings = dict(result.timings_ms)
            timings.setdefault("total_ms", (time.perf_counter() - started) * 1000.0)
            recording_path: str | None = None
            if save:
                try:
                    entry = RecordingStore(self.home).store(
                        Path(audio_path), text=result.text, engine=self.engine_name or ""
                    )
                    recording_path = entry["path"]
                except Exception as exc:
                    self._log(f"warning: failed to store recording: {exc}")
                    recording_path = None
            record.update(
                text=result.text, language=result.language, timings_ms=timings,
                recording_path=recording_path,
            )
            try:
                self._log_transcription(record)
            except Exception as exc:
                self._log(f"warning: failed to log transcription: {exc}")
            return {
                "ok": True, "text": result.text, "language": result.language,
                "timings_ms": timings, "recording_path": recording_path,
            }
        except Exception as exc:
            record["error"] = str(exc)
            try:
                self._log_transcription(record)
            except Exception:
                pass
            self._log(f"transcribe error: {exc}")
            return error_response(str(exc))


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="kino-daemon")
    parser.add_argument("--engine", default=None)
    args = parser.parse_args(argv)
    KinoDaemon(engine_name=args.engine).serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from kino.config import config_path, ensure_home, kino_home, load_config
from kino.core.pipeline import ASRPipeline
from kino.core.types import AudioClip, TranscribeRequest
from kino.daemon.client import KinoClient
from kino.engines.registry import create_engine
from kino.interceptors.loader import load_interceptors
from kino.storage import RecordingStore


def _standalone_transcribe(args) -> dict:
    home = ensure_home()
    config = load_config(home)
    engine_name = args.engine or config.get("engine", {}).get("name", "dummy")
    engine = create_engine(engine_name, config.get("engines", {}).get(engine_name))
    try:
        engine.load()
        audio_i, text_i = load_interceptors(config, home)
        pipeline = ASRPipeline(engine, audio_interceptors=audio_i, text_interceptors=text_i)
        started = time.perf_counter()
        result = pipeline.run(
            TranscribeRequest(
                audio=AudioClip(path=Path(args.audio_path)), language=args.language
            )
        )
        timings = dict(result.timings_ms)
        timings.setdefault("total_ms", (time.perf_counter() - started) * 1000.0)
        recording_path = None
        if config.get("storage", {}).get("save_recordings", True):
            recording_path = RecordingStore(home).store(
                args.audio_path, text=result.text, engine=engine_name
            )["path"]
        return {
            "ok": True, "text": result.text, "language": result.language,
            "timings_ms": timings, "recording_path": recording_path,
        }
    finally:
        try:
            engine.unload()
        except Exception:
            pass


def _daemon_start(args) -> int:
    home = ensure_home()
    if args.foreground:
        from kino.daemon.server import KinoDaemon

        try:
            KinoDaemon(home=home, engine_name=args.engine).serve()
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0
    client = KinoClient(home=home)
    if client.is_running():
        print(f"kino daemon already running (pid={client.ping().get('pid')})")
        return 0
    src = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    cmd = [sys.executable, "-m", "kino.cli.main", "daemon", "start", "--foreground"]
    if args.engine:
        cmd += ["--engine", args.engine]
    log = (home / "logs" / "daemon.log").open("a", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True)
    deadline = time.time() + 10
    while time.time() < deadline and proc.poll() is None:
        if client.is_running():
            break
        time.sleep(0.1)
    if proc.poll() is not None:
        print(f"error: daemon exited early (code {proc.returncode}); see {home}/logs/daemon.log",
              file=sys.stderr)
        return 1
    print(f"kino daemon started (pid={proc.pid})")
    return 0


def _daemon_status() -> int:
    try:
        info = KinoClient().ping()
    except OSError:
        print("kino daemon not running")
        return 1
    if not info.get("ok"):
        print("kino daemon not running")
        return 1
    print(
        f"running pid={info.get('pid')} engine={info.get('engine')} "
        f"version={info.get('version')} loaded={info.get('loaded')}"
    )
    return 0


def _daemon_stop() -> int:
    try:
        resp = KinoClient().shutdown()
    except OSError as exc:
        print(f"error: kino daemon not running ({exc})", file=sys.stderr)
        return 1
    if not resp.get("ok"):
        print(f"error: {resp.get('error', 'shutdown failed')}", file=sys.stderr)
        return 1
    print("kino daemon stopped")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kino")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("transcribe")
    p.add_argument("audio_path")
    p.add_argument("--language", default=None)
    p.add_argument("--standalone", action="store_true")
    p.add_argument("--engine", default=None)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("daemon")
    dsub = p.add_subparsers(dest="daemon_command", required=True)
    sp = dsub.add_parser("start")
    sp.add_argument("--foreground", action="store_true")
    sp.add_argument("--engine", default=None)
    dsub.add_parser("status")
    dsub.add_parser("stop")

    p = sub.add_parser("config")
    csub = p.add_subparsers(dest="config_command", required=True)
    for name in ("path", "init", "show"):
        csub.add_parser(name)

    args = parser.parse_args(argv)

    if args.command == "transcribe":
        if not Path(args.audio_path).is_file():
            print(f"error: audio file not found: {args.audio_path}", file=sys.stderr)
            return 1
        result = None
        if not args.standalone:
            client = KinoClient()
            try:
                if client.ping().get("ok"):
                    if args.engine:
                        print("warning: --engine ignored while transcribing via running daemon", file=sys.stderr)
                    result = client.transcribe(args.audio_path, language=args.language)
            except OSError:
                result = None
        if result is None:
            try:
                result = _standalone_transcribe(args)
            except Exception as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
        if not result.get("ok"):
            print(f"error: {result.get('error', 'transcription failed')}", file=sys.stderr)
            return 1
        print(json.dumps(result, ensure_ascii=False) if args.json else result.get("text", ""))
        return 0

    if args.command == "daemon":
        if args.daemon_command == "start":
            return _daemon_start(args)
        if args.daemon_command == "status":
            return _daemon_status()
        if args.daemon_command == "stop":
            return _daemon_stop()

    if args.command == "config":
        home = ensure_home()
        if args.config_command in ("path", "init"):
            print(config_path(home))
        elif args.config_command == "show":
            print(config_path(home).read_text(encoding="utf-8"), end="")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

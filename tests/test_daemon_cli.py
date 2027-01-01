import json
import threading
import time
import wave
from pathlib import Path

from kino.cli.main import main
from kino.daemon.client import KinoClient
from kino.daemon.protocol import decode_message, encode_message
from kino.daemon.server import KinoDaemon


def make_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return path


def test_protocol_roundtrip():
    payload = {"op": "ping"}
    assert decode_message(encode_message(payload)) == payload
    assert encode_message(payload).endswith(b"\n")


def test_daemon_roundtrip(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("KINO_HOME", str(home))
    wav = make_wav(tmp_path / "clip.wav")

    daemon = KinoDaemon(home=home, engine_name="dummy")
    thread = threading.Thread(target=daemon.serve, daemon=True)
    thread.start()
    client = KinoClient(home=home, timeout=5)
    try:
        deadline = time.time() + 5
        ping = None
        while time.time() < deadline:
            try:
                ping = client.ping()
                break
            except OSError:
                time.sleep(0.05)
        assert ping and ping["ok"] is True
        assert ping["engine"] == "dummy" and ping["loaded"] is True and ping["pid"] > 0
        assert ping["version"] == "0.1.0"
        assert daemon.socket_path.exists() and daemon.pid_path.exists()

        resp = client.transcribe(wav)
        assert resp["ok"] is True
        assert resp["text"] == "clip"
        assert "total_ms" in resp["timings_ms"]
        assert resp["recording_path"] and Path(resp["recording_path"]).is_file()
        assert Path(resp["recording_path"]).parent == home / "recordings"

        entries = [json.loads(l) for l in (home / "recordings" / "index.jsonl").read_text().splitlines() if l.strip()]
        assert entries and entries[-1]["text"] == "clip" and entries[-1]["engine"] == "dummy"

        logs = [json.loads(l) for l in (home / "logs" / "transcriptions.jsonl").read_text().splitlines() if l.strip()]
        assert logs and logs[-1]["text"] == "clip" and "total_ms" in logs[-1]["timings_ms"]

        assert client.transcribe(tmp_path / "missing.wav")["ok"] is False
        assert client.shutdown() == {"ok": True}
    finally:
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert not daemon.socket_path.exists()


def test_daemon_save_recordings_false(tmp_path, monkeypatch):
    from kino.config import config_path, ensure_home

    home = tmp_path / "home-norec"
    monkeypatch.setenv("KINO_HOME", str(home))
    ensure_home(home)
    cfg = config_path(home)
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("save_recordings = true", "save_recordings = false"), encoding="utf-8")
    wav = make_wav(tmp_path / "clip.wav")

    daemon = KinoDaemon(home=home, engine_name="dummy")
    thread = threading.Thread(target=daemon.serve, daemon=True)
    thread.start()
    client = KinoClient(home=home, timeout=5)
    try:
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                if client.ping().get("ok"):
                    break
            except OSError:
                pass
            time.sleep(0.05)
        resp = client.transcribe(wav)  # no save_recording override -> daemon config governs
        assert resp["ok"] is True and resp["text"] == "clip"
        assert resp["recording_path"] is None
        entries = [l for l in (home / "recordings" / "index.jsonl").read_text().splitlines() if l.strip()]
        assert entries == []
        assert client.shutdown() == {"ok": True}
    finally:
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_cli_smoke(tmp_path, monkeypatch, capsys):
    home = tmp_path / "cli-home"
    monkeypatch.setenv("KINO_HOME", str(home))
    wav = make_wav(tmp_path / "hello.wav")

    assert main(["config", "init"]) == 0
    assert str(home / "config.toml") in capsys.readouterr().out
    assert main(["config", "path"]) == 0
    assert str(home / "config.toml") in capsys.readouterr().out
    assert main(["config", "show"]) == 0
    assert "[engine]" in capsys.readouterr().out

    # Standalone path (dummy engine, interceptors from config).
    assert main(["transcribe", str(wav), "--standalone", "--engine", "dummy"]) == 0
    assert capsys.readouterr().out.strip() == "hello"
    assert main(["transcribe", str(wav), "--standalone", "--engine", "dummy", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "hello"

    assert main(["daemon", "status"]) == 1
    capsys.readouterr()
    assert main(["daemon", "start", "--engine", "dummy"]) == 0
    capsys.readouterr()
    client = KinoClient(home=home, timeout=5)
    try:
        assert client.ping()["engine"] == "dummy"
        assert main(["daemon", "status"]) == 0
        assert "running" in capsys.readouterr().out

        # Via daemon when reachable.
        assert main(["transcribe", str(wav)]) == 0
        assert capsys.readouterr().out.strip() == "hello"
        assert main(["transcribe", str(wav), "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True and out["text"] == "hello"
    finally:
        assert main(["daemon", "stop"]) == 0
        capsys.readouterr()
    assert main(["daemon", "status"]) == 1
    capsys.readouterr()
    assert main(["transcribe", str(tmp_path / "nope.wav"), "--standalone", "--engine", "dummy"]) == 1
    capsys.readouterr()

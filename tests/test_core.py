import json
import sys
import tomllib
import wave
from pathlib import Path

import pytest

from kino.config import config_path, ensure_home, kino_home, load_config
from kino.core.pipeline import ASRPipeline, AudioInterceptorChain, TextInterceptorChain
from kino.core.types import (
    AudioClip,
    EngineCapabilities,
    TextContext,
    TranscribeRequest,
    TranscriptResult,
)
from kino.storage import RecordingStore


def make_wav(path: Path, frames: int = 1600) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * frames)
    return path


class StubEngine:
    name = "stub"

    def load(self): pass
    def unload(self): pass
    def capabilities(self): return EngineCapabilities(name="stub")
    def transcribe(self, req):
        return TranscriptResult(text="hello", language=req.language)


def test_onion_ordering_mutation_and_short_circuit():
    events = []

    class AudioA:
        name = "A"
        def intercept(self, ctx, call_next):
            events.append("A-pre")
            ctx.request.language = "zh"  # mutate request
            out = call_next(ctx)
            events.append("A-post")
            return out

    class AudioB:
        name = "B"
        def intercept(self, ctx, call_next):
            events.append("B-pre")
            out = call_next(ctx)
            events.append("B-post")
            return out

    class TextA:
        name = "TA"
        def intercept(self, ctx, call_next):
            events.append("TA-pre")
            out = call_next(ctx)
            events.append("TA-post")
            out.result.text = out.result.text.upper()  # mutate result
            return out

    class TextB:
        name = "TB"
        def intercept(self, ctx, call_next):
            events.append("TB-pre")
            out = call_next(ctx)
            events.append("TB-post")
            return out

    pipe = ASRPipeline(StubEngine(), [AudioA(), AudioB()], [TextA(), TextB()])
    result = pipe.run(TranscribeRequest(audio=AudioClip(path=Path("x.wav"))))
    assert events == ["A-pre", "B-pre", "B-post", "A-post",
                      "TA-pre", "TB-pre", "TB-post", "TA-post"]
    assert result.text == "HELLO"
    assert result.language == "zh"  # audio mutation reached engine

    # Short-circuit: text interceptor returns without calling next.
    reached = []
    class Stop:
        name = "stop"
        def intercept(self, ctx, call_next):
            ctx.result.text = "stopped"
            return ctx
    class Never:
        name = "never"
        def intercept(self, ctx, call_next):
            reached.append(True)
            return call_next(ctx)

    pipe2 = ASRPipeline(StubEngine(), text_interceptors=[Stop(), Never()])
    r2 = pipe2.run(TranscribeRequest(audio=AudioClip(path=Path("x.wav"))))
    assert r2.text == "stopped"
    assert reached == []

    # Chains are usable directly.
    ctx = TextContext(request=TranscribeRequest(audio=AudioClip()), result=TranscriptResult(text="a"))
    assert TextInterceptorChain([Stop()]).proceed(ctx).result.text == "stopped"
    from kino.core.types import AudioContext
    assert AudioInterceptorChain([]).proceed(AudioContext(request=TranscribeRequest(audio=AudioClip()))).request is not None


def test_config_bootstrap_and_kino_home_isolation(tmp_path, monkeypatch):
    home = tmp_path / "kino-home"
    monkeypatch.setenv("KINO_HOME", str(home))
    assert kino_home() == home
    ensure_home()
    for d in ("recordings", "interceptors", "logs", "run"):
        assert (home / d).is_dir()
    cfg = load_config()
    assert cfg["engine"]["name"] == "qwen3_asr_mlx"
    assert cfg["interceptors"] == {"audio": [], "text": []}
    assert (home / "recordings" / "index.jsonl").exists()

    # User edits are not clobbered on re-bootstrap.
    edited = config_path().read_text()
    config_path().write_text(edited.replace('name = "qwen3_asr_mlx"', 'name = "dummy"'))
    ensure_home()
    assert load_config()["engine"]["name"] == "dummy"


def test_recording_store_index_and_retention_hook(tmp_path):
    calls = []
    class Policy:
        def apply(self, recordings_dir, index_path):
            calls.append((recordings_dir, index_path))

    store = RecordingStore(home=tmp_path, retention=Policy())
    src = make_wav(tmp_path / "clip one.wav")
    e1 = store.store(src, text="hi", engine="dummy")
    e2 = store.store(src, text="hi2", engine="dummy")

    assert Path(e1["path"]).is_file()
    assert e1["size_bytes"] == src.stat().st_size
    assert e1["duration_s"] == pytest.approx(0.1)
    assert e1["text"] == "hi" and e1["engine"] == "dummy" and e1["id"] and e1["timestamp"]
    lines = (tmp_path / "recordings" / "index.jsonl").read_text().splitlines()
    assert [json.loads(l)["id"] for l in lines] == [e1["id"], e2["id"]]
    assert len(store.entries()) == 2
    assert len(calls) == 2  # retention hook invoked per append


def test_interceptor_loader_from_kino_home(tmp_path):
    home = ensure_home(tmp_path)
    (home / "interceptors" / "mine.py").write_text(
        "from kino.core.types import TranscriptResult\n"
        "class MyAudio:\n"
        "    name='my-audio'\n"
        "    def intercept(self, ctx, call_next):\n"
        "        ctx.request.extra['seen'] = True\n"
        "        return call_next(ctx)\n"
        "class MyText:\n"
        "    name='my-text'\n"
        "    def intercept(self, ctx, call_next):\n"
        "        out = call_next(ctx)\n"
        "        out.result.text += '!'\n"
        "        return out\n"
    )
    from kino.interceptors.loader import load_interceptors

    config = {"interceptors": {"audio": ["mine:MyAudio"], "text": ["mine.MyText"]}}
    audio, text = load_interceptors(config, home)
    assert [i.name for i in audio] == ["my-audio"]
    assert [i.name for i in text] == ["my-text"]

    req = TranscribeRequest(audio=AudioClip(path=Path("x.wav")))
    result = ASRPipeline(StubEngine(), audio, text).run(req)
    assert result.text == "hello!"
    assert req.extra.get("seen") is True


def test_registry_lazy_and_dummy():
    from kino.engines.registry import available_engines, create_engine, engine_spec

    assert available_engines() == ["dummy", "qwen3_asr_mlx"]
    assert engine_spec("qwen3_asr_mlx") == "kino.engines.qwen3_asr_mlx:Qwen3ASRMLXEngine"
    assert "kino.engines.qwen3_asr_mlx" not in sys.modules

    engine = create_engine("dummy")
    engine.load()
    assert engine.capabilities().name == "dummy"
    req = TranscribeRequest(audio=AudioClip(path=Path("/tmp/hello-world.wav")))
    r1 = engine.transcribe(req)
    r2 = engine.transcribe(req)
    assert r1.text == r2.text == "hello-world"  # deterministic
    assert "kino.engines.qwen3_asr_mlx" not in sys.modules

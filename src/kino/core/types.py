from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable


@dataclass
class AudioClip:
    """Normalized audio container passed through AudioInterceptors and ASREngine.

    Either ``path`` or ``samples`` (or both) must be populated.
    Standard format is 16 kHz mono PCM (float32 in [-1, 1] when in-memory).
    """

    path: Path | None = None
    samples: Any = None  # np.ndarray | None, kept Any to avoid hard numpy import in lightweight callers
    sample_rate: int = 16000
    channels: int = 1
    duration_s: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TranscribeRequest:
    audio: AudioClip
    language: str | None = None
    hotwords: list[str] = field(default_factory=list)
    prompt: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TranscriptResult:
    text: str
    language: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EngineCapabilities:
    name: str
    supports_streaming: bool = False
    supports_hotwords: bool = False
    supports_prompt: bool = False
    native_sample_rate: int = 16000


@runtime_checkable
class ASREngine(Protocol):
    def load(self) -> None: ...
    def transcribe(self, req: TranscribeRequest) -> TranscriptResult: ...
    def capabilities(self) -> EngineCapabilities: ...
    def unload(self) -> None: ...


@dataclass
class AudioContext:
    request: TranscribeRequest
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TextContext:
    request: TranscribeRequest
    result: TranscriptResult
    metadata: dict[str, Any] = field(default_factory=dict)


AudioNext = Callable[[AudioContext], AudioContext]
TextNext = Callable[[TextContext], TextContext]


@runtime_checkable
class AudioInterceptor(Protocol):
    name: str

    def intercept(self, ctx: AudioContext, call_next: AudioNext) -> AudioContext: ...


@runtime_checkable
class TextInterceptor(Protocol):
    name: str

    def intercept(self, ctx: TextContext, call_next: TextNext) -> TextContext: ...

from __future__ import annotations

import time
from typing import Any

from kino.core.types import EngineCapabilities, TranscribeRequest, TranscriptResult


class DummyASREngine:
    """Deterministic zero-dependency engine for tests: text is the audio file stem."""

    def __init__(self, config: Any = None, **_kwargs: Any):
        self.config = config
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(name="dummy", native_sample_rate=16000)

    def transcribe(self, req: TranscribeRequest) -> TranscriptResult:
        start = time.perf_counter()
        if req.audio.path is not None:
            from pathlib import Path

            text = Path(req.audio.path).stem
        elif req.audio.samples is not None:
            text = "dummy transcription"
        else:
            text = "dummy transcription"
        return TranscriptResult(
            text=text,
            language=req.language,
            timings_ms={"total_ms": (time.perf_counter() - start) * 1000.0},
            meta={"engine": "dummy"},
        )

"""Deterministic per-stage timing for the MLX engine.

Every measured stage is bracketed by ``mx.synchronize()`` so async Metal
dispatch cannot leak one stage's GPU work into the next stage's wall time.
Peak memory is MLX's own counter (``mx.get_peak_memory``), reset per call.
"""

from __future__ import annotations

import time
from typing import Callable, TypeVar

import mlx.core as mx

T = TypeVar("T")


def synchronize() -> None:
    mx.synchronize()


class StageProfiler:
    """Accumulates stage durations (ms) across chunks of one transcription."""

    def __init__(self) -> None:
        self.stages_ms: dict[str, float] = {}

    def reset(self) -> None:
        self.stages_ms.clear()

    def measure(self, name: str, fn: Callable[[], T]) -> T:
        mx.synchronize()
        start = time.perf_counter()
        result = fn()
        mx.synchronize()
        self.stages_ms[name] = self.stages_ms.get(name, 0.0) + (time.perf_counter() - start) * 1000.0
        return result

    @staticmethod
    def reset_peak_memory() -> None:
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

    @staticmethod
    def peak_memory_mb() -> float:
        mx.synchronize()
        return float(mx.get_peak_memory()) / 1_000_000.0

    @staticmethod
    def active_memory_mb() -> float:
        return float(mx.get_active_memory()) / 1_000_000.0

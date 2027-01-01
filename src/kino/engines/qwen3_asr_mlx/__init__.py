"""Qwen3-ASR MLX engine adapter (lazy registry entry: ``kino.engines.qwen3_asr_mlx:Qwen3ASRMLXEngine``).

DFlash2 symbols are exported lazily so importing the engine package does
not pull in ``mlx_qwen3_asr`` internals until a draft is actually used.
"""

from typing import Any

from kino.engines.qwen3_asr_mlx.engine import DEFAULT_MODEL_ID, Qwen3ASRMLXEngine

__all__ = [
    "Qwen3ASRMLXEngine",
    "DEFAULT_MODEL_ID",
    "DFlash2Config",
    "DFlash2DraftModel",
    "load_dflash2_draft",
    "translate_aux_layer_ids",
]

_LAZY = {"DFlash2Config", "DFlash2DraftModel", "load_dflash2_draft", "translate_aux_layer_ids"}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        from kino.engines.qwen3_asr_mlx import dflash2

        return getattr(dflash2, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

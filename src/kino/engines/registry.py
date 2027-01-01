from __future__ import annotations

import importlib
from typing import Any, Callable

# Lazy specs: importing this module must not import MLX/Qwen (or dummy).
_REGISTRY: dict[str, str | Callable[..., Any]] = {
    "dummy": "kino.engines.dummy:DummyASREngine",
    "qwen3_asr_mlx": "kino.engines.qwen3_asr_mlx:Qwen3ASRMLXEngine",
}


def register(name: str, factory: str | Callable[..., Any]) -> None:
    _REGISTRY[name] = factory


def available_engines() -> list[str]:
    return sorted(_REGISTRY)


list_engines = available_engines


def engine_spec(name: str) -> str | Callable[..., Any]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown engine {name!r}; available: {available_engines()}") from None


def get_engine_class(name: str) -> Any:
    spec = engine_spec(name)
    if callable(spec):
        return spec
    mod_name, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod_name), attr)


def create_engine(name: str, config: Any = None, **kwargs: Any) -> Any:
    cls = get_engine_class(name)
    if kwargs:
        try:
            return cls(**kwargs)
        except TypeError:
            pass
    if config is not None:
        for make in (lambda: cls(config=config), lambda: cls(config), lambda: cls()):
            try:
                return make()
            except TypeError:
                continue
    return cls()


get_engine = create_engine

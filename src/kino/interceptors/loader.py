from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from kino.config import ensure_home, kino_home, load_config


def _split_spec(spec: str) -> tuple[str, str | None]:
    if ":" in spec:
        mod, _, attr = spec.partition(":")
        return mod, attr or None
    if "." in spec:
        mod, _, attr = spec.rpartition(".")
        return mod, attr
    return spec, None


def _instantiate(obj: Any, kind: str | None) -> Any:
    if isinstance(obj, type):
        return obj()
    if callable(obj):
        return obj()
    return obj


_CANDIDATES = {
    "audio": ("AudioInterceptor", "Audio", "Interceptor", "create", "factory"),
    "text": ("TextInterceptor", "Text", "Interceptor", "create", "factory"),
}


def load_interceptor(
    spec: str | Any,
    interceptors_dir: Path | None = None,
    kind: str | None = None,
):
    """Load one interceptor from 'pkg.mod:Class', 'pkg.mod.Class', or 'mod' (kind-based lookup)."""
    if not isinstance(spec, str):
        return spec
    if interceptors_dir is not None:
        d = str(interceptors_dir)
        if d not in sys.path:
            sys.path.insert(0, d)
    mod_name, attr = _split_spec(spec)
    module = importlib.import_module(mod_name)
    if attr:
        obj = getattr(module, attr)
    else:
        obj = None
        for name in _CANDIDATES.get(kind or "", ()):
            if hasattr(module, name):
                obj = getattr(module, name)
                break
        if obj is None:
            raise ImportError(f"no interceptor class found in {spec!r} for kind={kind!r}")
    return _instantiate(obj, kind)


def load_interceptors(
    config: dict[str, Any] | None = None,
    home: Path | None = None,
) -> tuple[list[Any], list[Any]]:
    """Return (audio, text) interceptors configured in [interceptors], loaded from home/interceptors/."""
    home = ensure_home(home) if home is not None or config is None else kino_home()
    if config is None:
        config = load_config(home)
    section = config.get("interceptors", {}) if isinstance(config, dict) else {}
    directory = home / "interceptors"
    audio = [load_interceptor(s, directory, "audio") for s in section.get("audio", [])]
    text = [load_interceptor(s, directory, "text") for s in section.get("text", [])]
    return audio, text

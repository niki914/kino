from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_TEXT = '''\
[engine]
name = "qwen3_asr_mlx"

[engines.qwen3_asr_mlx]
model = "moona3k/mlx-qwen3-asr-1.7b-8bit"
dtype = "float16"
language = ""
dflash2_model = ""
dflash2_bits = 4
dflash2_block_size = 8

[interceptors]
audio = []
text = []

[storage]
save_recordings = true
max_recordings_mb = 500
max_recordings_count = 500

[hotkey]
key_code = 61
key_name = "right_option"
mode = "hold"
'''

_DIRS = ("recordings", "interceptors", "logs", "run")


def kino_home() -> Path:
    env = os.environ.get("KINO_HOME")
    return Path(env).expanduser() if env else Path.home() / ".kino"


def config_path(home: Path | None = None) -> Path:
    return (home or kino_home()) / "config.toml"


def ensure_home(home: Path | None = None) -> Path:
    """Create ~/.kino layout + default config.toml if absent (never clobbers edits)."""
    home = home or kino_home()
    for name in _DIRS:
        (home / name).mkdir(parents=True, exist_ok=True)
    index = home / "recordings" / "index.jsonl"
    index.touch(exist_ok=True)
    cfg = config_path(home)
    if not cfg.exists():
        cfg.write_text(DEFAULT_CONFIG_TEXT, encoding="utf-8")
    return home


def load_config(home: Path | None = None) -> dict[str, Any]:
    home = ensure_home(home)
    with config_path(home).open("rb") as f:
        return tomllib.load(f)

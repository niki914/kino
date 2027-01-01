"""Task 2A tests: DFlash2 draft (pure MLX) + greedy parity on clip 01."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / ".tmp" / "hf_cache"))
os.environ.pop("HF_TOKEN", None)

# NOTE: kino.engines.qwen3_asr_mlx is imported lazily inside each test so
# collection of this module does not break test_core's registry-laziness
# assertion (package must stay out of sys.modules until explicitly used).

DRAFT_DIR = ROOT / ".tmp" / "hf_cache" / "dflash2"
TARGET_4BIT = ROOT / ".tmp" / "hf_cache" / "hub" / "models--moona3k--mlx-qwen3-asr-1.7b-4bit"


def tiny_config():
    from kino.engines.qwen3_asr_mlx.dflash2 import DFlash2Config

    return DFlash2Config(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        vocab_size=100,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        block_size=8,
        aux_hidden_state_layer_ids=(2, 14, 25),
        mask_token_id=99,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
        layer_types=("sliding_attention", "sliding_attention"),
        sliding_window=2048,
        sliding_window_non_causal=True,
    )


def test_translate_aux_layer_ids_speculators_convention():
    from kino.engines.qwen3_asr_mlx.dflash2 import translate_aux_layer_ids

    # HF hidden_states indices -> decoder block outputs (id-1), for 28 layers.
    assert translate_aux_layer_ids([2, 14, 25], 28) == [1, 13, 24]
    assert translate_aux_layer_ids([0, 1, 28], 28) == [-1, 0, 27]
    with pytest.raises(ValueError):
        translate_aux_layer_ids([29], 28)


def test_grouped_dynamic_conv_shape_and_causality():
    from kino.engines.qwen3_asr_mlx.dflash2 import GroupedDynamicCausalConv, _grouped_dynamic_convolve

    conv = GroupedDynamicCausalConv(hidden_size=32, kernel_size=2, group_size=8)
    x = mx.random.normal((1, 5, 32)).astype(mx.float16)
    prepared, kernel = conv.prepare(x)
    assert prepared.shape == x.shape
    assert kernel.shape == (1, 5, 2, 4)  # groups = 32 // 8
    assert conv.finish(prepared, kernel).shape == x.shape

    # Causality: changing position t must not affect outputs at positions < t.
    base = mx.concatenate([mx.ones((1, 32)) * 0.5, mx.ones((1, 32)) * 0.25], axis=0)
    dynamic = mx.random.normal((1, 5, 2, 4)).astype(mx.float16) * 0.1
    y1 = _grouped_dynamic_convolve(x, dynamic, base.astype(mx.float16), group_size=8)
    x2 = mx.array(x)
    x2[0, -1] = mx.array([9.0] * 32, dtype=mx.float16)
    y2 = _grouped_dynamic_convolve(x2, dynamic, base.astype(mx.float16), group_size=8)
    mx.eval(y1, y2)
    assert mx.allclose(y1[:, :-1], y2[:, :-1]).item()
    assert not mx.allclose(y1[:, -1], y2[:, -1]).item()


def test_candidate_selector_greedy_path():
    from kino.engines.qwen3_asr_mlx.dflash2 import CandidateSelector

    sel = CandidateSelector(vocab_size=20, hidden_size=8, rank=4, top_k=3)
    # Zero codebooks/projection -> edge scores vanish -> plain per-position argmax.
    sel.predecessor_codebook.weight = mx.zeros_like(sel.predecessor_codebook.weight)
    sel.successor_codebook.weight = mx.zeros_like(sel.successor_codebook.weight)
    sel.hidden_projection.weight = mx.zeros_like(sel.hidden_projection.weight)
    hidden = mx.random.normal((1, 4, 8))
    logits = mx.random.normal((1, 4, 20))
    tokens, candidates = sel.select(hidden, logits, mx.array([5]))
    mx.eval(tokens, candidates)
    assert tokens.shape == (1, 4)
    assert candidates.shape == (1, 4, 3)
    assert tokens.tolist() == mx.argmax(logits, axis=-1).tolist()


def test_draft_forward_shapes_cache_and_bind():
    from kino.engines.qwen3_asr_mlx.dflash2 import DFlash2DraftModel

    draft = DFlash2DraftModel(tiny_config())
    fake_target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=nn.Embedding(100, 64)),
        lm_head=nn.Linear(64, 100, bias=False),
    )
    draft.bind(fake_target)
    cache = draft.make_cache()
    block = mx.array([[3] + [99] * 7])
    ctx1 = mx.random.normal((1, 10, 3 * 64))
    tokens, _cand = draft.propose(block, ctx1, cache)
    mx.eval(tokens)
    assert tokens.shape == (1, 7)
    assert all(0 <= t < 100 for t in tokens[0].tolist())
    assert cache[0].ctx_len == 10

    # Second round appends only the new committed ctx chunk.
    ctx2 = mx.random.normal((1, 3, 3 * 64))
    tokens2, _ = draft.propose(mx.array([[tokens[0, -1].item()] + [99] * 3]), ctx2, cache)
    mx.eval(tokens2)
    assert tokens2.shape == (1, 3)
    assert cache[0].ctx_len == 13


def test_quantize_scope_only_fc_attn_mlp():
    from kino.engines.qwen3_asr_mlx.dflash2 import DFlash2DraftModel, quantize_draft

    draft = DFlash2DraftModel(tiny_config())
    quantize_draft(draft, bits=4)
    assert isinstance(draft.fc, nn.QuantizedLinear)
    assert isinstance(draft.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    assert isinstance(draft.layers[0].mlp.gate_proj, nn.QuantizedLinear)
    assert isinstance(draft.layers[0].mlp.down_proj, nn.QuantizedLinear)
    # Convs, selector and norms stay unquantized fp32/fp16.
    assert type(draft.layers[0].attention_conv.kernel_projection) is nn.Linear
    assert type(draft.layers[0].mlp_conv.kernel_projection) is nn.Linear
    assert type(draft.candidate_selector.hidden_projection) is nn.Linear
    assert type(draft.candidate_selector.predecessor_codebook) is nn.Embedding


@pytest.mark.skipif(not (DRAFT_DIR / "config.json").exists(), reason="dflash2 checkpoint not present")
def test_checkpoint_loading_strict_keys():
    from kino.engines.qwen3_asr_mlx.dflash2 import load_dflash2_draft, translate_aux_layer_ids

    draft = load_dflash2_draft(str(DRAFT_DIR), bits=None)
    try:
        cfg = draft.config
        assert cfg.aux_hidden_state_layer_ids == (2, 14, 25)
        assert translate_aux_layer_ids(list(cfg.aux_hidden_state_layer_ids), 28) == [1, 13, 24]
        assert cfg.num_hidden_layers == 5
        assert cfg.conv_kernel_size == 2 and cfg.conv_group_size == 16
        assert cfg.selector_rank == 256 and cfg.selector_top_k == 16
        assert cfg.mask_token_id == 151705
        assert draft.fc.weight.shape == (2048, 6144)
        assert draft.candidate_selector.predecessor_codebook.weight.shape == (151936, 256)
        assert draft.candidate_selector.predecessor_codebook.weight.dtype == mx.float16
    finally:
        del draft
        gc.collect()
        mx.clear_cache()


def _target_present() -> bool:
    return bool(list(TARGET_4BIT.glob("snapshots/*/config.json")))


@pytest.mark.skipif(
    not (DRAFT_DIR / "config.json").exists() or not _target_present(),
    reason="dflash2 checkpoint or 4bit target not cached locally",
)
def test_parity_clip01_baseline_sync_and_dflash2():
    from kino.core.types import AudioClip, TranscribeRequest
    from kino.engines.qwen3_asr_mlx import Qwen3ASRMLXEngine

    req = TranscribeRequest(audio=AudioClip(path=ROOT / "fixtures" / "audio" / "01_short_cn_tech.wav"))
    texts = {}
    for label, kw in (
        ("baseline", dict(sync_opt=False)),
        ("sync", dict(sync_opt=True)),
        ("dflash2", dict(dflash2_model=str(DRAFT_DIR), dflash2_bits=4, dflash2_block_size=8)),
    ):
        engine = Qwen3ASRMLXEngine(
            "moona3k/mlx-qwen3-asr-1.7b-4bit", dtype="float16", profiling=True, **kw
        )
        try:
            engine.load()
            res = engine.transcribe(req)
            texts[label] = res.text
            if label == "dflash2":
                assert res.meta["verify_steps"] > 0
                assert res.meta["mean_accept_len"] > 1.0
        finally:
            engine.unload()
            gc.collect()
            mx.clear_cache()
    assert texts["sync"] == texts["baseline"]
    assert texts["dflash2"] == texts["baseline"]

"""Pure-MLX DFlash2 block-parallel draft for Qwen3-ASR-1.7B (Task 2A).

Port of the official MLX reference (``.tmp/refs/dflash/dflash/model_mlx.py``)
adapted to the pinned ``mlx-qwen3-asr`` target model, with **no** ``mlx_lm``
dependency: only ``mlx.core`` / ``mlx.nn`` plus
``mlx_qwen3_asr.decoder.SwiGLU``.

Checkpoint: ``mattymchen/Qwen3-ASR-1.7B-speculator.dflash2`` (speculators
format, stored by default under ``~/.kino/models/dflash2/``). Its ``config.json`` carries
``aux_hidden_state_layer_ids: [2, 14, 25]`` in **speculators convention**:
those are HF ``output_hidden_states`` indices (0 = embedding output,
id ``N`` = output of decoder block ``N-1``; see speculators
``scripts/sample_layer_candidates.py`` and ``convert/dflash/converter.py``,
which notes z-lab reads ``hidden_states[layer_id + 1]`` while speculators
uses the layer id directly). So for the 28-layer ASR decoder we capture the
outputs of decoder layers **1, 13, 24** (0-indexed) — *not* 2, 14, 25.
The MLX reference ``_patch_model`` patches ``layers[layer_id]`` because it
targets z-lab checkpoints whose ids are 0-indexed block numbers; applying
that here would be off by one. ``translate_aux_layer_ids`` encodes the
speculators -> decoder-layer mapping used below.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_qwen3_asr.decoder import SwiGLU, _create_causal_mask, _create_causal_mask_with_prefix

DEFAULT_DFLASH2_PATH = "~/.kino/models/dflash2"


def translate_aux_layer_ids(aux_ids: list[int] | tuple[int, ...], num_target_layers: int) -> list[int]:
    """Map HF ``output_hidden_states`` indices to decoder layer indices.

    Returns, per aux id, the 0-indexed decoder layer whose *output* must be
    captured (``id - 1``), or ``-1`` for id 0 (embedding output, captured
    before layer 0). Order is preserved for ``fc`` concatenation.
    """
    out: list[int] = []
    for i in aux_ids:
        i = int(i)
        if i < 0 or i > num_target_layers:
            raise ValueError(f"aux hidden-state id {i} out of range [0, {num_target_layers}]")
        out.append(i - 1)
    return out


@dataclass
class DFlash2Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    block_size: int
    aux_hidden_state_layer_ids: tuple[int, ...]
    mask_token_id: int
    num_target_layers: int = 0  # 0 = unknown until bound to a target
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    layer_types: tuple[str, ...] = field(default_factory=tuple)
    sliding_window: int | None = None
    sliding_window_non_causal: bool = True
    is_causal: bool | None = None

    def layer_is_causal(self, layer_idx: int) -> bool:
        """Intra-block causality per speculators training masks.

        Full-attention draft layers are bidirectional inside the block;
        sliding layers follow ``sliding_window_non_causal`` (this DFlash2
        checkpoint: True -> bidirectional). An explicit ``is_causal`` in the
        checkpoint config overrides both.
        """
        if self.is_causal is not None:
            return bool(self.is_causal)
        lt = self.layer_types[layer_idx] if self.layer_types else "full_attention"
        if lt == "sliding_attention":
            return not self.sliding_window_non_causal
        return False

    @classmethod
    def from_checkpoint_config(cls, cfg: dict[str, Any]) -> "DFlash2Config":
        if "dflash_config" in cfg:  # z-lab layout: ids are 0-indexed blocks
            d = cfg["dflash_config"]
            aux = tuple(int(i) + 1 for i in d["target_layer_ids"])
            rope = cfg.get("rope_parameters") or {}
            return cls(
                hidden_size=int(cfg["hidden_size"]),
                num_hidden_layers=int(cfg["num_hidden_layers"]),
                num_attention_heads=int(cfg["num_attention_heads"]),
                num_key_value_heads=int(cfg["num_key_value_heads"]),
                head_dim=int(cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])),
                intermediate_size=int(cfg["intermediate_size"]),
                vocab_size=int(cfg["vocab_size"]),
                rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
                rope_theta=float(cfg.get("rope_theta", rope.get("rope_theta", 10000.0))),
                block_size=int(d.get("block_size", cfg.get("block_size", 8))),
                aux_hidden_state_layer_ids=aux,
                mask_token_id=int(d["mask_token_id"]),
                num_target_layers=int(cfg.get("num_target_layers", 0)),
                conv_kernel_size=int(d.get("conv_kernel_size", 2)),
                conv_group_size=int(d.get("conv_group_size", 16)),
                selector_rank=int(d.get("selector_rank", 256)),
                selector_top_k=int(d.get("selector_top_k", 16)),
                layer_types=tuple(cfg.get("layer_types") or ()),
                sliding_window=cfg.get("sliding_window"),
                sliding_window_non_causal=bool(cfg.get("sliding_window_non_causal", True)),
                is_causal=cfg.get("is_causal"),
            )
        tl = cfg["transformer_layer_config"]  # speculators layout (our checkpoint)
        rope = tl.get("rope_parameters") or {}
        if "sliding_attention" in rope:  # nested per-layer-type rope params
            rope = rope["sliding_attention"]
        return cls(
            hidden_size=int(tl["hidden_size"]),
            num_hidden_layers=int(tl["num_hidden_layers"]),
            num_attention_heads=int(tl["num_attention_heads"]),
            num_key_value_heads=int(tl["num_key_value_heads"]),
            head_dim=int(tl.get("head_dim", tl["hidden_size"] // tl["num_attention_heads"])),
            intermediate_size=int(tl["intermediate_size"]),
            vocab_size=int(tl["vocab_size"]),
            rms_norm_eps=float(tl.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tl.get("rope_theta", rope.get("rope_theta", 1000000.0))),
            block_size=int(cfg.get("block_size", 8)),
            aux_hidden_state_layer_ids=tuple(int(i) for i in cfg["aux_hidden_state_layer_ids"]),
            mask_token_id=int(cfg["mask_token_id"]),
            num_target_layers=int(cfg.get("num_target_layers", tl.get("total_num_hidden_layers", 0)) or 0),
            conv_kernel_size=int(cfg.get("conv_kernel_size", 2)),
            conv_group_size=int(cfg.get("conv_group_size", 16)),
            selector_rank=int(cfg.get("selector_rank", 256)),
            selector_top_k=int(cfg.get("selector_top_k", 16)),
            layer_types=tuple(tl.get("layer_types") or ()),
            sliding_window=tl.get("sliding_window"),
            sliding_window_non_causal=bool(cfg.get("sliding_window_non_causal", True)),
            is_causal=cfg.get("is_causal", tl.get("is_causal")),
        )


class DraftCtxCache:
    """Per-layer draft cache holding only *context* (target-hidden) K/V.

    Block ("prop") K/V are transient per propose() call, mirroring the MLX
    reference: each round appends only the newly committed target-hidden
    chunk, so no rollback/trim of the draft cache is ever needed. Full
    (non-rotating) storage is fine here: prompt + generated positions per
    audio chunk stay far below the 2048 sliding window, and the window is
    still enforced by the attention mask.
    """

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.ctx_len: int = 0

    def append(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys, self.values = k, v
        else:
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
        self.ctx_len += k.shape[2]
        return self.keys, self.values


class DFlashAttention(nn.Module):
    def __init__(self, config: DFlash2Config, layer_idx: int):
        super().__init__()
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = config.head_dim ** -0.5
        lt = config.layer_types[layer_idx] if config.layer_types else "full_attention"
        self.is_sliding = lt == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.is_causal = config.layer_is_causal(layer_idx)
        self.q_proj = nn.Linear(dim, self.n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * config.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array, x_ctx: mx.array, rope: nn.RoPE, cache: DraftCtxCache) -> mx.array:
        B, L, _ = x.shape
        S = x_ctx.shape[1]
        block_start = cache.ctx_len + S  # absolute position of block token 0

        queries = self.q_proj(x).reshape(B, L, self.n_heads, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        ctx_keys = self.k_norm(self.k_proj(x_ctx).reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        ctx_values = self.v_proj(x_ctx).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        prop_keys = self.k_norm(self.k_proj(x).reshape(B, L, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        prop_values = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = rope(queries, offset=block_start)
        ctx_keys = rope(ctx_keys, offset=cache.ctx_len)
        prop_keys = rope(prop_keys, offset=block_start)

        cached_k, cached_v = cache.append(ctx_keys, ctx_values)
        keys = mx.concatenate([cached_k, prop_keys], axis=2)
        values = mx.concatenate([cached_v, prop_values], axis=2)

        # Additive mask over absolute positions: ctx keys are all < block_start.
        total = block_start + L
        qpos = block_start + mx.arange(L)[:, None]
        kpos = mx.arange(total)[None, :]
        visible = kpos < block_start
        block_visible = kpos >= block_start
        if self.is_causal:
            block_visible = block_visible & (kpos <= qpos)
        visible = visible | block_visible
        if self.is_sliding and self.sliding_window is not None:
            visible = visible & ((qpos - kpos) < self.sliding_window)
            if not self.is_causal:
                visible = visible & ((kpos - qpos) < self.sliding_window)
        mask = mx.where(visible, mx.zeros((), dtype=x.dtype), mx.full((), -1e9, dtype=x.dtype))
        mask = mask[None, None, :, :]

        out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


def _grouped_dynamic_convolve(hidden: mx.array, dynamic: mx.array, base: mx.array, group_size: int) -> mx.array:
    # Single-block inference: zero left-padding == training's tap-validity
    # mask (positions restart per block), so no block-boundary term is needed.
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(batch, length, groups, group_size)
    dynamic = dynamic.reshape(batch, length, base.shape[0], groups, 1)
    output = mx.zeros_like(blocks)
    for offset in range(base.shape[0]):
        values = blocks if offset == 0 else mx.concatenate(
            (mx.zeros_like(blocks[:, :offset]), blocks[:, :-offset]), axis=1
        )
        kernel = base[offset].reshape(1, 1, groups, group_size).astype(hidden.dtype)
        output = output + kernel * values + dynamic[:, :, offset] * values
    return output.reshape(hidden.shape)


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, group_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * groups, bias=False)

    def prepare(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        return (
            _grouped_dynamic_convolve(hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size),
            dynamic[..., 1, :, :],
        )

    def finish(self, hidden: mx.array, dynamic: mx.array) -> mx.array:
        return _grouped_dynamic_convolve(hidden, dynamic, self.base_kernel[1], self.group_size)


class DFlash2DecoderLayer(nn.Module):
    def __init__(self, config: DFlash2Config, layer_idx: int):
        super().__init__()
        self.self_attn = DFlashAttention(config, layer_idx)
        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_conv = GroupedDynamicCausalConv(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )
        self.mlp_conv = GroupedDynamicCausalConv(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )

    def __call__(self, x: mx.array, x_ctx: mx.array, rope: nn.RoPE, cache: DraftCtxCache) -> mx.array:
        residual = x
        inp, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        x = residual + self.attention_conv.finish(self.self_attn(inp, x_ctx, rope, cache), kernel)
        residual = x
        inp, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return residual + self.mlp_conv.finish(self.mlp(inp), kernel)


class CandidateSelector(nn.Module):
    """Bilinear predecessor/hidden/candidate reranker (greedy path only)."""

    def __init__(self, vocab_size: int, hidden_size: int, rank: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Embedding(vocab_size, rank)
        self.successor_codebook = nn.Embedding(vocab_size, rank)
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)

    def select(
        self, hidden: mx.array, logits: mx.array, anchor_ids: mx.array, temperature: float = 0.0
    ) -> tuple[mx.array, mx.array]:
        if temperature > 0:
            raise ValueError("CandidateSelector greedy path only (temperature=0)")
        candidates = mx.argpartition(logits, -self.top_k, axis=-1)[..., -self.top_k:]
        unary = mx.take_along_axis(logits, candidates, axis=-1)
        projected = self.hidden_projection(hidden)
        predecessor = anchor_ids
        path: list[mx.array] = []
        for position in range(hidden.shape[1]):
            edges = mx.sum(
                self.predecessor_codebook(predecessor)[:, None]
                * projected[:, position, None]
                * self.successor_codebook(candidates[:, position]),
                axis=-1,
            )
            selected = mx.argmax(unary[:, position] + edges, axis=-1)
            predecessor = mx.take_along_axis(
                candidates[:, position], selected[:, None], axis=-1
            )[:, 0]
            path.append(predecessor)
        return mx.stack(path, axis=1), candidates


class DFlash2DraftModel(nn.Module):
    """5-layer block-parallel draft; embed/lm_head bound from the target."""

    def __init__(self, config: DFlash2Config):
        super().__init__()
        self.config = config
        if not config.layer_types:
            config.layer_types = ("full_attention",) * config.num_hidden_layers
        concat_dim = len(config.aux_hidden_state_layer_ids) * config.hidden_size
        self.fc = nn.Linear(concat_dim, config.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [DFlash2DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rope = nn.RoPE(dims=config.head_dim, traditional=False, base=config.rope_theta)
        self.candidate_selector = CandidateSelector(
            config.vocab_size, config.hidden_size, config.selector_rank, config.selector_top_k
        )
        self.embed_tokens: Any = None
        self.lm_head: Any = None

    def bind(self, target_model: Any) -> "DFlash2DraftModel":
        """Share the target's embed_tokens/lm_head (quantized or not)."""
        self.embed_tokens = target_model.model.embed_tokens
        self.lm_head = target_model.lm_head
        return self

    def make_cache(self) -> list[DraftCtxCache]:
        return [DraftCtxCache() for _ in self.layers]

    def hidden_states(
        self, inputs: mx.array, target_hidden: mx.array, cache: list[DraftCtxCache], logits_start: int = 0
    ) -> mx.array:
        h = self.embed_tokens(inputs)
        h_ctx = self.hidden_norm(self.fc(target_hidden))
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, h_ctx, self.rope, c)
        if logits_start:
            h = h[:, logits_start:]
        return self.norm(h)

    def compute_logits(self, hidden: mx.array) -> mx.array:
        return self.lm_head(hidden)

    def propose(
        self, inputs: mx.array, target_hidden: mx.array, cache: list[DraftCtxCache], temperature: float = 0.0
    ) -> tuple[mx.array, mx.array]:
        """Draft block tokens for slots 1.. (slot 0 is the anchor itself)."""
        hidden = self.hidden_states(inputs, target_hidden, cache, logits_start=1)
        return self.candidate_selector.select(
            hidden, self.compute_logits(hidden), inputs[:, 0], temperature
        )


def _quantize_predicate(path: str, module: nn.Module) -> bool:
    if not isinstance(module, nn.Linear) or isinstance(module, nn.QuantizedLinear):
        return False
    if "_conv" in path or "candidate_selector" in path:
        return False
    return path == "fc" or ".self_attn." in path or ".mlp." in path


def quantize_draft(model: DFlash2DraftModel, bits: int, group_size: int = 64) -> DFlash2DraftModel:
    """Quantize only fc/self_attn/mlp Linears; convs, selector, norms stay fp16."""
    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=_quantize_predicate)
    mx.eval(model.parameters())
    return model


def _resolve_snapshot(path_or_repo: str) -> Path:
    p = Path(path_or_repo)
    if p.is_dir() and (p / "config.json").exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(path_or_repo, allow_patterns=["*.safetensors", "*.json"]))


def load_dflash2_draft(
    path_or_repo: str, *, bits: int | None = None, dtype: mx.Dtype = mx.float16
) -> DFlash2DraftModel:
    """Load the speculators DFlash2 checkpoint with strict key checking."""
    path = _resolve_snapshot(path_or_repo)
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    config = DFlash2Config.from_checkpoint_config(cfg)

    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors in {path}")
    weights: dict[str, mx.array] = {}
    for f in files:
        weights.update(mx.load(str(f)))

    # Speculators stores selector codebooks as bare Parameters (no .weight).
    for name in ("predecessor_codebook", "successor_codebook"):
        key = f"candidate_selector.{name}"
        if key in weights:
            weights[f"{key}.weight"] = weights.pop(key)
    weights = {
        k: (v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v) for k, v in weights.items()
    }

    model = DFlash2DraftModel(config)
    from mlx.utils import tree_flatten

    expected = {k for k, _ in tree_flatten(model.parameters())}
    got = set(weights.keys())
    if expected != got:
        raise ValueError(
            f"DFlash2 checkpoint key mismatch: missing={sorted(expected - got)} "
            f"unexpected={sorted(got - expected)}"
        )
    mx.eval(model.parameters())  # materialize init before overwriting (threadsafety)
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    if bits is not None:
        quantize_draft(model, int(bits))
    return model


# -- target-side capture helpers (pinned mlx-qwen3-asr internals) ------------


def inject_audio_embeds(model: Any, input_ids: mx.array, audio_features: mx.array) -> mx.array:
    """Embed prompt tokens and splice audio features in, without host syncs.

    Same math as ``Qwen3ASRModel._inject_audio_features`` minus its two
    ``scalar_int(mx.max(...))`` bounds-check reductions: the prompt is built
    internally with exactly ``audio_features.shape[1]`` placeholders, so the
    counts are known without querying the device.
    """
    embeds = model.model.embed_tokens(input_ids)
    audio_mask = input_ids == model.audio_token_id
    cum_idx = mx.maximum(mx.cumsum(audio_mask.astype(mx.int32), axis=1) - 1, 0)
    expanded = mx.stack([audio_features[b, cum_idx[b]] for b in range(embeds.shape[0])])
    return mx.where(audio_mask[:, :, None], expanded, embeds)


def run_decoder_with_capture(
    model: Any,
    inputs_embeds: mx.array,
    position_ids: mx.array,
    cache: Any,
    capture_layers: list[int],
) -> tuple[mx.array, mx.array | None]:
    """TextDecoder forward replicating mask logic, capturing layer outputs.

    ``capture_layers`` are decoder layer indices (see
    ``translate_aux_layer_ids``; -1 captures the embedding output). Returns
    (final-normed hidden, concatenated aux hidden or None).
    """
    decoder = model.model
    cos, sin = decoder.rotary_emb(position_ids, dtype=inputs_embeds.dtype)
    L = inputs_embeds.shape[1]
    if cache is not None and cache.offset > 0:
        mask = None if L == 1 else _create_causal_mask_with_prefix(L, cache.offset, inputs_embeds.dtype)
    else:
        mask = _create_causal_mask(L, inputs_embeds.dtype)

    want = set(capture_layers)
    captured: dict[int, mx.array] = {}
    h = inputs_embeds
    if -1 in want:
        captured[-1] = h
    for i, layer in enumerate(decoder.layers):
        h = layer(h, cos, sin, mask=mask, cache=cache, layer_idx=i)
        if i in want:
            captured[i] = h
    aux = mx.concatenate([captured[i] for i in capture_layers], axis=-1) if capture_layers else None
    return decoder.norm(h), aux


def prefill_with_capture(
    model: Any, input_ids: mx.array, audio_features: mx.array, position_ids: mx.array, cache: Any,
    capture_layers: list[int],
) -> tuple[mx.array, mx.array | None]:
    embeds = inject_audio_embeds(model, input_ids, audio_features)
    hidden, aux = run_decoder_with_capture(model, embeds, position_ids, cache, capture_layers)
    return model.lm_head(hidden[:, -1:, :]), aux


def step_many_with_capture(
    model: Any, input_ids: mx.array, position_ids: mx.array, cache: Any, capture_layers: list[int],
) -> tuple[mx.array, mx.array | None]:
    embeds = model.model.embed_tokens(input_ids)
    hidden, aux = run_decoder_with_capture(model, embeds, position_ids, cache, capture_layers)
    return model.lm_head(hidden), aux

"""Qwen3-ASR-1.7B MLX engine adapter conforming to ``kino.core.types.ASREngine``.

Wraps ``moona3k/mlx-qwen3-asr`` (pinned editable install in ``.tmp/venv``).
Weights stay resident in a ``Session`` across calls. Instead of the opaque
``Session.transcribe`` pipeline, the per-chunk path is staged explicitly here
(mel -> encoder -> prefill/TTFT -> autoregressive decode) so each stage can be
timed with ``mx.synchronize()`` boundaries; the decode loop mirrors upstream
``mlx_qwen3_asr.generate.generate_with_info`` (greedy, EOS + repetition stop,
preallocated KV cache, per-step ``validate_input_ids=False``).
"""

from __future__ import annotations

import gc
import time
from typing import Any

import mlx.core as mx
import numpy as np

from kino.core.types import AudioClip, EngineCapabilities, TranscribeRequest, TranscriptResult
from kino.engines.qwen3_asr_mlx.profiler import StageProfiler

DEFAULT_MODEL_ID = "moona3k/mlx-qwen3-asr-1.7b-4bit"
_DTYPE_MAP = {"float16": mx.float16, "float32": mx.float32, "bfloat16": mx.bfloat16}


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


class Qwen3ASRMLXEngine:
    """Persistent-session Qwen3-ASR engine (1.7B checkpoints only by convention)."""

    def __init__(
        self,
        model: str | Any = DEFAULT_MODEL_ID,
        *,
        model_id: str | None = None,
        dtype: str = "float16",
        language: str | None = None,
        profiling: bool = False,
        config: Any = None,
        dflash2_model: str | None = None,
        dflash2_bits: int | None = 4,
        dflash2_block_size: int = 8,
        sync_opt: bool = True,
        **kwargs: Any,
    ) -> None:
        # Registry (Task 1A) may pass a config dict/object positionally or as
        # ``config=`` with the [engines.qwen3_asr_mlx] keys model/dtype/language.
        cfg = config if config is not None else (model if not isinstance(model, str) else None)
        if cfg is not None:
            model = _cfg_get(cfg, "model", None) or _cfg_get(cfg, "model_id", DEFAULT_MODEL_ID)
            dtype = _cfg_get(cfg, "dtype", dtype)
            language = _cfg_get(cfg, "language", language) or language
            profiling = bool(_cfg_get(cfg, "profiling", profiling))
            dflash2_model = _cfg_get(cfg, "dflash2_model", dflash2_model)
            dflash2_bits = _cfg_get(cfg, "dflash2_bits", dflash2_bits)
            dflash2_block_size = _cfg_get(cfg, "dflash2_block_size", dflash2_block_size)
            sync_opt = bool(_cfg_get(cfg, "sync_opt", sync_opt))
        else:
            # Also tolerate a bare string passed positionally as shown above.
            pass
        if dflash2_bits is not None:
            dflash2_bits = int(dflash2_bits) or None  # 0/"" -> None (unquantized)
            if dflash2_bits not in (4, 8):
                raise ValueError(f"dflash2_bits must be None, 4 or 8, got {dflash2_bits!r}")
        dflash2_block_size = int(dflash2_block_size)
        if dflash2_model and dflash2_block_size < 2:
            raise ValueError("dflash2_block_size must be >= 2")
        self.model_id = str(model_id or model or _cfg_get(kwargs.get("config"), "model", DEFAULT_MODEL_ID))
        self.dtype_name = str(dtype)
        self.dtype = _DTYPE_MAP.get(self.dtype_name, mx.float16)
        self.default_language = language or None
        self.profiling = bool(profiling)
        self.dflash2_model = str(dflash2_model) if dflash2_model else None
        self.dflash2_bits = dflash2_bits
        self.dflash2_block_size = dflash2_block_size
        self.sync_opt = bool(sync_opt)
        self._session: Any = None
        self._draft: Any = None
        self._capture_layers: list[int] = []
        self._profiler = StageProfiler()

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> None:
        if self._session is not None:
            return
        from mlx_qwen3_asr.session import Session

        self._session = Session(self.model_id, dtype=self.dtype)
        if self.dflash2_model:
            from kino.engines.qwen3_asr_mlx.dflash2 import (
                load_dflash2_draft,
                translate_aux_layer_ids,
            )

            draft = load_dflash2_draft(
                self.dflash2_model, bits=self.dflash2_bits, dtype=self.dtype
            )
            draft.bind(self._session.model)
            self._draft = draft
            self._capture_layers = translate_aux_layer_ids(
                list(draft.config.aux_hidden_state_layer_ids),
                len(self._session.model.model.layers),
            )

    def unload(self) -> None:
        self._session = None
        self._draft = None
        self._capture_layers = []
        try:
            from mlx_qwen3_asr.load_models import _ModelHolder

            _ModelHolder.clear()
        except Exception:
            pass
        gc.collect()
        clear = getattr(mx, "clear_cache", None)
        if callable(clear):
            clear()

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def enable_profiling(self, enabled: bool = True) -> None:
        self.profiling = enabled

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            name="qwen3_asr_mlx",
            supports_streaming=False,
            supports_hotwords=True,  # mapped to upstream system-prompt `context`
            supports_prompt=True,
            native_sample_rate=16000,
        )

    # -- transcription -----------------------------------------------------
    def transcribe(self, req: TranscribeRequest) -> TranscriptResult:
        if self._session is None:
            self.load()
        from mlx_qwen3_asr.audio import load_audio_np
        from mlx_qwen3_asr.chunking import split_audio_into_chunks

        wall_start = time.perf_counter()
        self._profiler.reset()
        if self.profiling:
            self._profiler.reset_peak_memory()

        audio_np = self._resolve_audio_np(req.audio, load_audio_np)
        duration_s = float(len(audio_np) / 16000) if len(audio_np) else 0.0
        chunks = split_audio_into_chunks(audio_np, sr=16000)
        context = self._context_of(req)
        forced_language = req.language or self.default_language

        texts: list[str] = []
        detected_language: str | None = None
        total_generated = 0
        n_audio_tokens_total = 0
        prompt_tokens_total = 0
        finish_reasons: list[str] = []
        spec_totals = {"verify_steps": 0, "accepted_tokens": 0, "draft_ms": 0.0, "verify_ms": 0.0}

        for chunk_audio, _offset in chunks:
            if self._draft is not None:
                text, language, generated, n_audio, n_prompt, finish, stats = (
                    self._transcribe_chunk_speculative(
                        chunk_audio, context=context, language=forced_language
                    )
                )
                for k in spec_totals:
                    spec_totals[k] += stats[k]
            else:
                text, language, generated, n_audio, n_prompt, finish = self._transcribe_chunk(
                    chunk_audio, context=context, language=forced_language
                )
            texts.append(text)
            detected_language = detected_language or language
            total_generated += generated
            n_audio_tokens_total += n_audio
            prompt_tokens_total += n_prompt
            finish_reasons.append(finish)

        total_ms = (time.perf_counter() - wall_start) * 1000.0
        decode_ms = self._profiler.stages_ms.get("decoder_decode_ms", 0.0)
        timings: dict[str, float] = {"total_ms": total_ms}
        if self.profiling:
            s = self._profiler.stages_ms
            timings.update(
                audio_mel_ms=s.get("audio_mel_ms", 0.0),
                encoder_ms=s.get("encoder_ms", 0.0),
                decoder_ttft_ms=s.get("decoder_ttft_ms", 0.0),
                decoder_decode_ms=decode_ms,
                decode_tok_s=(total_generated / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0,
                rtf=(total_ms / 1000.0 / duration_s) if duration_s > 0 else 0.0,
                peak_mem_mb=self._profiler.peak_memory_mb(),
            )

        from mlx_qwen3_asr.tokenizer import join_text_parts

        return TranscriptResult(
            text=join_text_parts(texts, detected_language),
            language=detected_language,
            timings_ms=timings,
            meta={
                "engine": "qwen3_asr_mlx",
                "model_id": self.model_id,
                "dtype": str(self.dtype),
                "duration_s": duration_s,
                "generated_tokens": total_generated,
                "n_audio_tokens": n_audio_tokens_total,
                "prompt_tokens": prompt_tokens_total,
                "num_chunks": len(chunks),
                "finish_reason": finish_reasons[0] if len(finish_reasons) == 1 else finish_reasons,
                "active_mem_mb": self._profiler.active_memory_mb(),
                **(
                    {
                        "dflash2_model": self.dflash2_model,
                        "dflash2_bits": self.dflash2_bits,
                        "dflash2_block_size": self.dflash2_block_size,
                        "mean_accept_len": (
                            spec_totals["accepted_tokens"] / spec_totals["verify_steps"]
                            if spec_totals["verify_steps"]
                            else 0.0
                        ),
                        "verify_steps": spec_totals["verify_steps"],
                        "accepted_tokens": spec_totals["accepted_tokens"],
                        "draft_ms": spec_totals["draft_ms"],
                        "verify_ms": spec_totals["verify_ms"],
                    }
                    if self._draft is not None
                    else {}
                ),
            },
        )

    def _transcribe_chunk(
        self, chunk_audio: np.ndarray, *, context: str, language: str | None
    ) -> tuple[str, str | None, int, int, int, str]:
        from mlx_qwen3_asr.audio import compute_features
        from mlx_qwen3_asr.generate import (
            GenerationConfig,
            detect_repetition,
            resolve_max_new_tokens,
        )
        from mlx_qwen3_asr.tokenizer import canonicalize_language, parse_asr_output

        model = self._session.model
        tokenizer = self._session.tokenizer
        profiler = self._profiler
        forced_language = canonicalize_language(language)
        chunk_duration_s = float(len(chunk_audio) / 16000)

        mel, feature_lens = profiler.measure("audio_mel_ms", lambda: compute_features(chunk_audio))

        def _encode() -> mx.array:
            feats, _lens = model.audio_tower(mel.astype(self.dtype), feature_lens)
            mx.eval(feats)
            return feats

        audio_features = profiler.measure("encoder_ms", _encode)
        n_audio_tokens = int(audio_features.shape[1])

        max_new_tokens = resolve_max_new_tokens(
            None, audio_duration_sec=chunk_duration_s
        )
        gen_config = GenerationConfig(max_new_tokens=max_new_tokens, temperature=0.0)
        eos_ids = gen_config.eos_token_ids

        def _prefill() -> tuple[mx.array, int, mx.array, Any]:
            prompt_tokens = tokenizer.build_prompt_tokens(
                n_audio_tokens=n_audio_tokens, language=forced_language, context=context
            )
            input_ids = mx.array([prompt_tokens])
            seq_len = int(input_ids.shape[1])
            positions = mx.arange(seq_len)[None, :]
            position_ids = mx.stack([positions, positions, positions], axis=1)
            cache = model.create_cache(max_seq_len=seq_len + max_new_tokens)
            if self.sync_opt:
                # Same math as model.prefill minus its host-sync bounds
                # checks (min/max + audio-count scalar_int reductions).
                from kino.engines.qwen3_asr_mlx.dflash2 import prefill_with_capture

                logits, _aux = prefill_with_capture(
                    model, input_ids, audio_features, position_ids, cache, []
                )
            else:
                logits = model.prefill(
                    input_ids=input_ids,
                    audio_features=audio_features,
                    position_ids=position_ids,
                    cache=cache,
                )
            token = int(mx.argmax(logits.reshape(-1)).item())
            return token, seq_len, position_ids, cache  # type: ignore[return-value]

        def _decode(first_token: int, seq_len: int, position_ids: mx.array, cache: Any) -> list[int]:
            generated = [first_token]
            if max_new_tokens <= 1:
                return generated
            base = mx.arange(seq_len, seq_len + max(max_new_tokens - 1, 0), dtype=position_ids.dtype)
            next_pos = mx.stack([base, base, base], axis=0)[None, :, :]
            token = first_token
            for step in range(1, max_new_tokens):
                if token in eos_ids or detect_repetition(generated):
                    break
                logits = model.step(
                    input_ids=mx.array([[token]]),
                    position_ids=next_pos[:, :, step - 1 : step],
                    cache=cache,
                    validate_input_ids=False,
                )
                token = int(mx.argmax(logits.reshape(-1)).item())
                generated.append(token)
            return generated

        first_token, seq_len, position_ids, cache = profiler.measure("decoder_ttft_ms", _prefill)
        generated = profiler.measure(
            "decoder_decode_ms", lambda: _decode(first_token, seq_len, position_ids, cache)
        )

        finish_reason = (
            "eos"
            if generated and generated[-1] in eos_ids
            else "length"
            if len(generated) >= max_new_tokens
            else "repetition"
            if detect_repetition(generated)
            else "eos"
        )
        if generated and generated[-1] in eos_ids:
            generated = generated[:-1]

        raw_text = tokenizer.decode(generated)
        lang, text = parse_asr_output(raw_text, user_language=forced_language)
        return text, canonicalize_language(lang) or lang, len(generated), n_audio_tokens, seq_len, finish_reason

    def _transcribe_chunk_speculative(
        self, chunk_audio: np.ndarray, *, context: str, language: str | None
    ) -> tuple[str, str | None, int, int, int, str, dict[str, float]]:
        """DFlash2 block-parallel decode with exact greedy parity.

        Each round: draft proposes a block (anchor + mask tokens), the
        target verifies it in one ``step_many`` pass, the longest matching
        prefix plus the target bonus token is committed, rejected target
        KV is trimmed, and the committed aux-hidden slice becomes the
        draft's next context chunk. EOS / repetition / length checks run
        per committed token, mirroring the baseline loop exactly.
        """
        from mlx_qwen3_asr.audio import compute_features
        from mlx_qwen3_asr.generate import (
            GenerationConfig,
            detect_repetition,
            resolve_max_new_tokens,
        )
        from mlx_qwen3_asr.tokenizer import canonicalize_language, parse_asr_output

        from kino.engines.qwen3_asr_mlx.dflash2 import prefill_with_capture, step_many_with_capture

        model = self._session.model
        tokenizer = self._session.tokenizer
        profiler = self._profiler
        draft = self._draft
        forced_language = canonicalize_language(language)
        chunk_duration_s = float(len(chunk_audio) / 16000)
        mask_id = int(draft.config.mask_token_id)

        mel, feature_lens = profiler.measure("audio_mel_ms", lambda: compute_features(chunk_audio))

        def _encode() -> mx.array:
            feats, _lens = model.audio_tower(mel.astype(self.dtype), feature_lens)
            mx.eval(feats)
            return feats

        audio_features = profiler.measure("encoder_ms", _encode)
        n_audio_tokens = int(audio_features.shape[1])

        max_new_tokens = resolve_max_new_tokens(None, audio_duration_sec=chunk_duration_s)
        gen_config = GenerationConfig(max_new_tokens=max_new_tokens, temperature=0.0)
        eos_ids = gen_config.eos_token_ids
        stats: dict[str, float] = {
            "verify_steps": 0,
            "accepted_tokens": 0,
            "draft_ms": 0.0,
            "verify_ms": 0.0,
        }

        def _prefill() -> tuple[int, int, Any, mx.array]:
            prompt_tokens = tokenizer.build_prompt_tokens(
                n_audio_tokens=n_audio_tokens, language=forced_language, context=context
            )
            input_ids = mx.array([prompt_tokens])
            seq_len = int(input_ids.shape[1])
            positions = mx.arange(seq_len)[None, :]
            position_ids = mx.stack([positions, positions, positions], axis=1)
            cache = model.create_cache(max_seq_len=seq_len + max_new_tokens)
            logits, aux = prefill_with_capture(
                model, input_ids, audio_features, position_ids, cache, self._capture_layers
            )
            token = int(mx.argmax(logits.reshape(-1)).item())
            return token, seq_len, cache, aux

        first_token, seq_len, cache, ctx_aux = profiler.measure("decoder_ttft_ms", _prefill)

        def _decode() -> list[int]:
            generated = [first_token]
            draft_cache = draft.make_cache()
            ctx = ctx_aux
            while len(generated) < max_new_tokens:
                if generated[-1] in eos_ids or detect_repetition(generated):
                    break
                remaining = max_new_tokens - len(generated)
                bs = min(self.dflash2_block_size, remaining + 1)
                if bs <= 1:
                    break
                # MLX graphs are lazy: .tolist() is what forces GPU eval,
                # so it must sit inside the timed segment.
                t0 = time.perf_counter()
                block_ids = mx.array([[generated[-1]] + [mask_id] * (bs - 1)])
                draft_tokens_arr, _cand = draft.propose(block_ids, ctx, draft_cache)
                draft_tokens = draft_tokens_arr[0].tolist()
                mx.synchronize()
                stats["draft_ms"] += (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                verify_ids = mx.array([[generated[-1]] + draft_tokens])
                base_pos = seq_len + len(generated) - 1
                vpos = mx.arange(base_pos, base_pos + bs)
                verify_pos = mx.stack([vpos, vpos, vpos], axis=0)[None, :, :]
                verify_logits, aux_block = step_many_with_capture(
                    model, verify_ids, verify_pos, cache, self._capture_layers
                )
                target_tokens = mx.argmax(verify_logits, axis=-1)[0].tolist()
                mx.synchronize()
                stats["verify_ms"] += (time.perf_counter() - t0) * 1000.0

                accepted = next(
                    (i for i in range(len(draft_tokens)) if draft_tokens[i] != target_tokens[i]),
                    len(draft_tokens),
                )
                new_tokens = (draft_tokens[:accepted] + [target_tokens[accepted]])[:remaining]
                stats["verify_steps"] += 1

                committed = 0
                stop = False
                for t in new_tokens:
                    generated.append(t)
                    committed += 1
                    if t in eos_ids or len(generated) >= max_new_tokens or detect_repetition(generated):
                        stop = True
                        break
                stats["accepted_tokens"] += min(accepted, committed)
                if stop:
                    break
                trim = bs - committed
                if trim > 0:
                    cache.trim(trim)
                ctx = aux_block[:, :committed, :]
            return generated

        generated = profiler.measure("decoder_decode_ms", _decode)

        finish_reason = (
            "eos"
            if generated and generated[-1] in eos_ids
            else "length"
            if len(generated) >= max_new_tokens
            else "repetition"
            if detect_repetition(generated)
            else "eos"
        )
        if generated and generated[-1] in eos_ids:
            generated = generated[:-1]

        raw_text = tokenizer.decode(generated)
        lang, text = parse_asr_output(raw_text, user_language=forced_language)
        return (
            text,
            canonicalize_language(lang) or lang,
            len(generated),
            n_audio_tokens,
            seq_len,
            finish_reason,
            stats,
        )

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _context_of(req: TranscribeRequest) -> str:
        parts: list[str] = []
        if req.prompt:
            parts.append(req.prompt)
        if req.hotwords:
            parts.append(" ".join(req.hotwords))
        return " ".join(p.strip() for p in parts if p and p.strip())

    @staticmethod
    def _resolve_audio_np(clip: AudioClip, load_audio_np: Any) -> np.ndarray:
        if clip.samples is not None:
            samples = clip.samples
            if isinstance(samples, mx.array):
                samples = np.array(samples)
            else:
                samples = np.asarray(samples)
            sr = int(clip.sample_rate or 16000)
            return load_audio_np((samples, sr), sr=16000) if sr != 16000 else load_audio_np(samples, sr=16000)
        if clip.path is not None:
            return load_audio_np(str(clip.path), sr=16000)
        raise ValueError("AudioClip must provide either path or samples")

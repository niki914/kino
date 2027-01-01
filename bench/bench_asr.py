#!/usr/bin/env python3
"""Deterministic stage benchmark for Qwen3-ASR-1.7B MLX (8-bit ref vs 4-bit).

1 warmup + N timed runs per clip per checkpoint (default 1 + 5). Stage timings
come from ``Qwen3ASRMLXEngine`` with profiling on (``mx.synchronize()`` around
every stage). Writes ``.tmp/logs/baseline.json`` and ``docs/baseline_report.md``.

Usage (from repo root):
    HF_HOME=~/.kino/models HF_TOKEN= python bench/bench_asr.py
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".tmp" / "hf_cache"))
# Both checkpoints are public; a stale/expired token in the ambient env makes
# snapshot_download fail with 401 (observed with the harness-injected token).
# Drop it for this script only — the engine library itself never touches auth.
os.environ.pop("HF_TOKEN", None)
sys.path.insert(0, str(ROOT / "src"))

from kino.core.types import AudioClip, TranscribeRequest  # noqa: E402
from kino.engines.qwen3_asr_mlx import Qwen3ASRMLXEngine  # noqa: E402

MODELS = ["moona3k/mlx-qwen3-asr-1.7b-8bit", "moona3k/mlx-qwen3-asr-1.7b-4bit"]
REF_MODEL, HYP_MODEL = MODELS[0], MODELS[1]
STAGES = ["audio_mel_ms", "encoder_ms", "decoder_ttft_ms", "decoder_decode_ms",
          "decode_tok_s", "total_ms", "rtf", "peak_mem_mb"]


def median_of(runs: list[dict], key: str) -> float:
    return float(statistics.median(float(r[key]) for r in runs))


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance over Unicode characters (two-row DP)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def host_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0]}
    if sys.platform == "darwin":
        for key, cmd in (("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
                         ("memory_bytes", ["sysctl", "-n", "hw.memsize"])):
            try:
                info[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
            except Exception:
                pass
    return info


def run_bench(models: list[str], clips: list[Path], warmup: int, runs_n: int) -> dict:
    results: dict[str, dict] = {}
    for model_id in models:
        assert "0.6b" not in model_id.lower(), "project scope: 1.7B checkpoints only"
        engine = Qwen3ASRMLXEngine(model_id, dtype="float16", profiling=True)
        t0 = time.perf_counter()
        engine.load()
        load_s = time.perf_counter() - t0
        active_after_load_mb = float(engine._profiler.active_memory_mb())
        print(f"[{model_id}] loaded in {load_s:.1f}s active={active_after_load_mb:.0f}MB", flush=True)
        per_clip: dict[str, dict] = {}
        try:
            for clip in clips:
                req = TranscribeRequest(audio=AudioClip(path=clip))
                for _ in range(warmup):
                    engine.transcribe(req)
                runs, texts = [], []
                for _ in range(runs_n):
                    res = engine.transcribe(req)
                    runs.append({**res.timings_ms,
                                 "generated_tokens": res.meta["generated_tokens"],
                                 "n_audio_tokens": res.meta["n_audio_tokens"],
                                 "prompt_tokens": res.meta["prompt_tokens"],
                                 "num_chunks": res.meta["num_chunks"]})
                    texts.append(res.text)
                median = {k: median_of(runs, k) for k in STAGES}
                median.update(
                    duration_s=0.0,  # filled from the WAV header in main()

                    generated_tokens=int(statistics.median(r["generated_tokens"] for r in runs)),
                    n_audio_tokens=int(statistics.median(r["n_audio_tokens"] for r in runs)),
                    prompt_tokens=int(statistics.median(r["prompt_tokens"] for r in runs)),
                    num_chunks=int(runs[0]["num_chunks"]),
                    text=Counter(texts).most_common(1)[0][0],
                )
                per_clip[clip.name] = {"runs": runs, "median": median, "texts_per_run": texts}
                m = median
                print(f"  {clip.name}: total={m['total_ms']:.0f}ms enc={m['encoder_ms']:.0f}ms "
                      f"ttft={m['decoder_ttft_ms']:.0f}ms dec={m['decoder_decode_ms']:.0f}ms "
                      f"rtf={m['rtf']:.3f}", flush=True)
        finally:
            engine.unload()
        results[model_id] = {"load_time_s": load_s,
                             "active_mem_after_load_mb": active_after_load_mb,
                             "clips": per_clip}
    return results


def summarise(results: dict) -> tuple[dict, dict]:
    summary = {}
    for model_id, data in results.items():
        medians = [c["median"] for c in data["clips"].values()]
        entry = {k: float(statistics.median(m[k] for m in medians)) for k in STAGES}
        entry["load_time_s"] = data["load_time_s"]
        entry["active_mem_after_load_mb"] = data["active_mem_after_load_mb"]
        summary[model_id] = entry
    comparison = {}
    if REF_MODEL in results and HYP_MODEL in results:
        for name, clip in results[REF_MODEL]["clips"].items():
            ref = clip["median"]["text"]
            hyp = results[HYP_MODEL]["clips"][name]["median"]["text"]
            dist = edit_distance(ref, hyp)
            comparison[name] = {
                "ref_model": REF_MODEL, "hyp_model": HYP_MODEL,
                "ref_text": ref, "hyp_text": hyp,
                "ref_len_chars": len(ref), "hyp_len_chars": len(hyp),
                "edit_distance_chars": dist,
                "cer": (dist / len(ref)) if ref else (0.0 if not hyp else 1.0),
                "exact_match": dist == 0,
            }
    return summary, comparison


def stage_shares(m: dict) -> dict[str, float]:
    denom = m["encoder_ms"] + m["decoder_ttft_ms"] + m["decoder_decode_ms"]
    if denom <= 0:
        return {"encoder": 0.0, "prefill": 0.0, "decode": 0.0}
    return {"encoder": 100 * m["encoder_ms"] / denom,
            "prefill": 100 * m["decoder_ttft_ms"] / denom,
            "decode": 100 * m["decoder_decode_ms"] / denom}


FINDINGS_MD = """\
## Architectural findings (code audit of `.tmp/refs/mlx-qwen3-asr`, pinned editable install)

### (a) `float32` promotion in encoder/decoder — mostly fixed upstream, two remnants

- `load_models.py` casts every floating parameter tree leaf to the requested dtype
  (`float16`), including quantized scales/biases, so weights do not silently promote
  activations. Packed quantized weights stay integer.
- The one real historical trap is already patched in `encoder.py`
  (`AudioEncoder._encode_single`): the sinusoidal position table `_pe` is built/stored
  in `float32` and lives outside `model.parameters()`, so the loader cast never touches
  it. It is now explicitly `.astype(x.dtype)` before the add, with an upstream comment
  noting the unconverted add "tripling latency". Audit verdict for the pinned code:
  **no unintended float32 promotion of the encoder activation path remains**.
- Remaining float32 is intentional/transient and off the hot matmul path:
  mel extraction in `audio.py` (STFT/FFT/log-mel are float32 numpy/MLX; the caller then
  casts mel to `float16` before `audio_tower`, exactly as upstream `transcribe.py` does);
  MRoPE in `mrope.py` computes angles in float32 then casts cos/sin to the activation
  dtype; RMSNorm/LayerNorm internals in MLX upcast per-op, which is standard.
- Wave 2 implication: do not chase dtype promotion further; it is not where the time goes
  (see stage shares below).

### (b) Single-token decode skips causal-mask allocation — yes, already

- `decoder.py` `TextDecoder.__call__`: when a KV cache exists (`cache.offset > 0`) and the
  new block is a single token (`L == 1`), `attention_mask` stays `None` — SDPA then attends
  the one query to the full cached prefix, which is exactly correct causal semantics with
  zero mask materialization.
- Prefill (no cache yet) builds a full `(L, L)` causal mask via `_create_causal_mask`,
  cached in a 16-entry LRU keyed by `(seq_len, dtype)`. Multi-token verify steps
  (`step_many`, speculative decoding) build a prefix-aware mask
  (`_create_causal_mask_with_prefix`) so causality is enforced only inside the new block.
- Decode positions are precomputed once per call in `generate.py`
  (`_build_decode_positions`) and sliced per step — no per-token arange/stack allocation.

### (c) Dynamic audio framing — yes, no 30 s zero-padding for short clips

- `audio.py` `compute_features` defaults to `padding="do_not_pad"`: mel length is the
  natural `len(audio)//160` frames. Padding to 3000 frames (30 s, `WHISPER_MAX_FRAMES`)
  happens only under explicit `padding="max_length"`, which the transcribe path never passes.
- The encoder trims mel to `feature_lens`, processes 100-frame chunks (8× conv downsample
  → 13 audio tokens per full chunk), and zero-pads only a tail chunk to a full chunk
  *within the same sample* (to match conv-bias semantics), never to 30 s.
- Audio longer than 30 s is split beforehand by `chunking.split_audio_into_chunks` at a
  low-energy boundary (~30 s chunks); each chunk is then encoded/decoded independently
  and texts are joined. This is active for fixture `04_medium_cn_mixed.wav` (44.6 s → 2 chunks).

### (d) Where a static prompt prefix KV cache can live (Wave 2)

- Prompt layout (`tokenizer.py` `build_prompt_tokens`): `<|im_start|>system\\n{context}
  <|im_end|>\\n<|im_start|>user\\n<|audio_start|>` + N×`<|audio_pad|>` + `<|audio_end|>
  <|im_end|>\\n<|im_start|>assistant` (+ optional `language …<asr_text>`).
- The only cross-call static KV is the short preamble before `<|audio_start|>` plus the
  constant suffix after the audio block. The dominant prefill span — the N audio
  placeholder positions whose embeddings are replaced by encoder features
  (`model.py` `_inject_audio_features`) — is per-clip and **cannot** be prefix-cached
  across clips. Per-clip medians below quantify static vs audio tokens
  (`prompt_tokens - n_audio_tokens` ≈ 9–15 tokens vs 100s of audio tokens).
- Realistic split-prefill design: prefill/cache `[static preamble]` once per
  (model, context, language) into a template KV, `fork()` it per call (the pinned
  `KVCache.fork()` in preallocated mode already copies the live prefix — used by
  `streaming.py` window-prefix reuse), then prefill `[audio block + suffix]`.
  Expected saving is bounded by the static share of prefill positions (single-digit %);
  the bigger Wave-2 lever is decode, not the static prefix.
- Any `context`/`hotwords` change invalidates the cached system span; language forcing
  changes only the tail, so cache key = (model_id, context, language).

## Bottleneck observations for Wave 2 (Prefix KV Cache + DFlash2 MLX feasibility)

Numbers above are the evidence; the structural bottlenecks in the pinned forward path are:

1. **Autoregressive decode is latency-bound, one token at a time.** Every step runs the
   full 28-layer decoder + a `(hidden × 151936)` LM-head matvec for a single position,
   then forces host synchronization twice: `_sample` does `mx.argmax(...).item()`
   (`scalar_int`) per token, and upstream `_periodic_eval(eval_interval=1)` evaluates the
   whole KV cache every step. Python loop + sync overhead is paid per token, so
   `decode_tok_s` is the metric Wave 2 must move; batching the argmax does not apply to
   autoregressive steps, but removing the per-step cache eval and keeping logits on-device
   until EOS checks are needed are cheap wins.
2. **Prefill/TTFT scales with audio-token count, not text length.** TTFT processes the
   whole prompt (audio placeholders dominate) in one parallel pass, plus two host-sync
   `scalar_int(mx.max(...))` reductions inside `_inject_audio_features` that stall the
   queue mid-prefill. Encoder output length (~12.5 audio tokens/sec of audio) is the knob:
   fewer audio tokens (already 8× downsampled) or a fused injection would cut TTFT.
3. **Encoder is a fixed, parallel, one-shot cost** roughly proportional to audio duration
   (conv stem + windowed attention; single-window clips take the dense-mask path, ≥20
   windows switch to segmented per-window layers). It does not scale with output length,
   so it dominates short-output clips and is amortized on long ones.
4. **Prefix KV cache (Wave 2a): feasible but small.** Plumbing exists (`KVCache.fork`,
   preallocated buffers, `cache.offset`, prefix masks for `L>1`). Ceiling is the static
   preamble share quantified in the tables — worth doing only bundled with the
   split-prefill refactor, not as a standalone project.
5. **DFlash2 / speculative decoding (Wave 2b): infrastructure present, draft is the blocker.**
   The pinned code already ships greedy speculative decoding
   (`generate_speculative_with_info`): a draft proposes `num_draft_tokens`, the target
   verifies with one `step_many` pass, and `cache.trim()` rewinds rejects — correctness is
   guaranteed to match greedy target decoding. What is missing for this project is a
   compatible draft: it must share the 151936 vocab and `audio_token_id`, and it currently
   needs its **own** audio-tower encoding + full prompt prefill (no cross-model KV sharing),
   so draft prefill eats part of the gain, especially on short clips. The only in-repo
   draft candidate class is the Qwen3-ASR-0.6B checkpoint, which project scope forbids
   downloading. A DFlash2-style block draft trained/available for Qwen3-ASR-1.7B would make
   this viable; acceptance will likely be high because ASR output is strongly constrained
   by the audio KV prefix, but that is a hypothesis to measure, not a given. Recommendation:
   prototype against the existing speculative path once a legal draft exists; until then,
   spend Wave-2 effort on (1).
"""


def write_report(path: Path, payload: dict, comparison: dict, results: dict) -> None:
    lines = [
        "# Qwen3-ASR-1.7B MLX Baseline Report (Task 1B)",
        "",
        f"Host: {payload['host'].get('chip', '?')} · "
        f"{payload['host'].get('memory_bytes', '?')} bytes RAM · "
        f"{payload['host'].get('platform', '?')} · Python {payload['host'].get('python', '?')}",
        "",
        f"Method: {payload['warmup']} warmup + {payload['runs']} timed runs per clip per checkpoint; "
        "medians per clip; overall = median across the 6 per-clip medians. "
        "Stage boundaries are `mx.synchronize()`-bracketed in the engine profiler; "
        "`decoder_ttft_ms` = prompt build + prefill + first-token argmax; "
        "`decoder_decode_ms` = remaining autoregressive steps; "
        "`decode_tok_s` = generated tokens (EOS excluded) ÷ decode-stage seconds; "
        "`peak_mem_mb` = MLX peak since per-call reset (allocations during transcribe; "
        "resident weights are reported separately as `active_mem_after_load_mb`). "
        "`load_s` brackets `engine.load()` and therefore includes first-time download on a cold cache.",
        "",
        "Models: `moona3k/mlx-qwen3-asr-1.7b-8bit` (reference, lossless) and "
        "`moona3k/mlx-qwen3-asr-1.7b-4bit` (mixed-precision 4-bit decoder + 8-bit encoder), "
        "both `dtype=float16`, greedy decode. No 0.6B weights involved.",
        "",
        "## Overall medians (across 6 clips)",
        "",
        "| model | load_s | enc_ms | ttft_ms | decode_ms | tok/s | total_ms | RTF | peak_mem_mb | active_after_load_mb | enc% | prefill% | decode% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id, s in payload["summary"].items():
        sh = stage_shares(s)
        lines.append(
            f"| {model_id} | {s['load_time_s']:.1f} | {s['encoder_ms']:.1f} | {s['decoder_ttft_ms']:.1f} "
            f"| {s['decoder_decode_ms']:.1f} | {s['decode_tok_s']:.1f} | {s['total_ms']:.1f} "
            f"| {s['rtf']:.4f} | {s['peak_mem_mb']:.0f} | {s['active_mem_after_load_mb']:.0f} "
            f"| {sh['encoder']:.1f} | {sh['prefill']:.1f} | {sh['decode']:.1f} |"
        )
    lines += ["", "## Per-clip medians", ""]
    for model_id, data in results.items():
        lines += [f"### {model_id}", "",
                  "| clip | dur_s | chunks | audio_tok | prompt_tok | mel_ms | enc_ms | ttft_ms | decode_ms | tok/s | total_ms | RTF | peak_mb | enc% | prefill% | decode% |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, clip in data["clips"].items():
            m = clip["median"]
            sh = stage_shares(m)
            lines.append(
                f"| {name} | {m.get('duration_s', 0):.2f} | {m['num_chunks']} | {m['n_audio_tokens']} "
                f"| {m['prompt_tokens']} | {m['audio_mel_ms']:.1f} | {m['encoder_ms']:.1f} "
                f"| {m['decoder_ttft_ms']:.1f} | {m['decoder_decode_ms']:.1f} | {m['decode_tok_s']:.1f} "
                f"| {m['total_ms']:.1f} | {m['rtf']:.4f} | {m['peak_mem_mb']:.0f} "
                f"| {sh['encoder']:.1f} | {sh['prefill']:.1f} | {sh['decode']:.1f} |"
            )
        lines.append("")
    # Memory comparison (explicit, beyond the tables above)
    if len(results) == 2:
        (id_a, a), (id_b, b) = list(results.items())
        sa, sb = payload["summary"][id_a], payload["summary"][id_b]
        lines += ["## Memory comparison", "",
                  f"- Resident after load (`active_mem_after_load_mb`, overall): "
                  f"{id_a.split('/')[-1]} = {sa['active_mem_after_load_mb']:.0f} MB vs "
                  f"{id_b.split('/')[-1]} = {sb['active_mem_after_load_mb']:.0f} MB "
                  f"(delta {sb['active_mem_after_load_mb'] - sa['active_mem_after_load_mb']:+.0f} MB for 4bit − 8bit).",
                  f"- Median per-call peak during transcribe: {sa['peak_mem_mb']:.0f} MB (8bit) vs "
                  f"{sb['peak_mem_mb']:.0f} MB (4bit). Peak-during-call includes transient activations "
                  "and the MLX cache pool, so judge checkpoint size by the resident figure.",
                  ""]
    lines += ["## Transcript comparison: 4bit vs 8bit reference (CER)", "",
              "| clip | exact match | ref chars | hyp chars | edit distance | CER |",
              "|---|---|---:|---:|---:|---:|"]
    for name, c in comparison.items():
        lines.append(f"| {name} | {c['exact_match']} | {c['ref_len_chars']} | {c['hyp_len_chars']} "
                     f"| {c['edit_distance_chars']} | {c['cer']:.4f} |")
    if comparison:
        mean_cer = statistics.mean(c["cer"] for c in comparison.values())
        total_dist = sum(c["edit_distance_chars"] for c in comparison.values())
        total_ref = sum(c["ref_len_chars"] for c in comparison.values())
        lines += ["", f"Mean per-clip CER = {mean_cer:.4f}; corpus CER = {total_dist}/{total_ref} = "
                  f"{(total_dist / total_ref if total_ref else 0):.4f}. "
                  "CER here measures 4bit-vs-8bit drift only (8bit greedy is the reference), not accuracy vs human truth."]
    lines += ["", "### Exact transcript diffs (only clips that differ)", ""]
    diffs = [(n, c) for n, c in comparison.items() if not c["exact_match"]]
    if not diffs:
        lines.append("All 6 clips: 4bit transcripts are character-identical to the 8bit reference.")
    for name, c in diffs:
        ops = difflib.SequenceMatcher(a=c["ref_text"], b=c["hyp_text"]).get_opcodes()
        changes = [f"{tag} ref[{i1}:{i2}]={c['ref_text'][i1:i2]!r} hyp[{j1}:{j2}]={c['hyp_text'][j1:j2]!r}"
                   for tag, i1, i2, j1, j2 in ops if tag != "equal"]
        lines += [f"#### {name}", "", f"- 8bit ref: `{c['ref_text']}`", f"- 4bit hyp: `{c['hyp_text']}`",
                  f"- {len(changes)} differing span(s): " + "; ".join(changes)]
    lines += ["", "### Reference transcripts (8bit greedy, median run)", ""]
    if REF_MODEL in results:
        for name, clip in results[REF_MODEL]["clips"].items():
            lines.append(f"- {name}: `{clip['median']['text']}`")
    lines += ["", FINDINGS_MD]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--clips", nargs="*", default=None, help="clip filenames (default: all fixtures/audio/*.wav)")
    ap.add_argument("--out-json", type=Path, default=ROOT / ".tmp" / "logs" / "baseline.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "docs" / "baseline_report.md")
    args = ap.parse_args()

    clips = sorted((ROOT / "fixtures" / "audio").glob("*.wav"))
    if args.clips:
        wanted = set(args.clips)
        clips = [c for c in clips if c.name in wanted]
    if not clips:
        print("no clips to benchmark", file=sys.stderr)
        return 2

    results = run_bench(args.models, clips, args.warmup, args.runs)
    # Attach clip durations from WAV headers (engine timings carry rtf basis too).
    import wave
    for data in results.values():
        for name, clip in data["clips"].items():
            with wave.open(str(ROOT / "fixtures" / "audio" / name)) as w:
                clip["median"]["duration_s"] = w.getnframes() / w.getframerate()
    summary, comparison = summarise(results)
    payload = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": host_info(),
               "models": args.models, "warmup": args.warmup, "runs": args.runs,
               "clips": [c.name for c in clips], "summary": summary,
               "comparison": comparison, "results": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    args.out_md.write_text("", encoding="utf-8")  # placeholder replaced below
    write_report(args.out_md, payload, comparison, results)
    print(f"wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

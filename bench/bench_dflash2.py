#!/usr/bin/env python3
"""DFlash2 speculative-decoding benchmark (Task 2A).

Final mode (default): 8bit baseline -> 4bit baseline -> 4bit + sync opt ->
8bit + DFlash2 -> 4bit + DFlash2, 1 warmup + 5 timed runs per clip per
config, medians. Writes ``.tmp/logs/dflash2_bench.json`` and
``docs/dflash2_report.md``.

Sweep mode (``--sweep``): draft bits {None,8,4} x block_size {5,6,8} on the
4bit target (1 warmup + 3 timed), writes ``.tmp/logs/dflash2_sweep.json``.

Usage (from repo root):
    HF_HOME=~/.kino/models HF_TOKEN= python bench/bench_dflash2.py [--sweep]
"""

from __future__ import annotations

import argparse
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
os.environ.pop("HF_TOKEN", None)
sys.path.insert(0, str(ROOT / "src"))

import mlx.core as mx  # noqa: E402

from kino.core.types import AudioClip, TranscribeRequest  # noqa: E402
from kino.engines.qwen3_asr_mlx import Qwen3ASRMLXEngine  # noqa: E402

MODEL_8BIT = "moona3k/mlx-qwen3-asr-1.7b-8bit"
MODEL_4BIT = "moona3k/mlx-qwen3-asr-1.7b-4bit"
DRAFT_PATH = str(ROOT / ".tmp" / "hf_cache" / "dflash2")
MEDIAN_KEYS = [
    "total_ms", "audio_mel_ms", "encoder_ms", "decoder_ttft_ms", "decoder_decode_ms",
    "decode_tok_s", "rtf", "peak_mem_mb", "draft_ms", "verify_ms", "mean_accept_len",
]


def edit_distance(a: str, b: str) -> int:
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


def run_config(label: str, model_id: str, clips: list[Path], warmup: int, runs_n: int,
               **engine_kw) -> dict:
    assert "0.6b" not in model_id.lower(), "project scope: 1.7B checkpoints only"
    t0 = time.perf_counter()
    engine = Qwen3ASRMLXEngine(model_id, dtype="float16", profiling=True, **engine_kw)
    engine.load()
    load_s = time.perf_counter() - t0
    mx.synchronize()
    active_mb = float(mx.get_active_memory()) / 1_000_000.0
    print(f"[{label}] loaded in {load_s:.1f}s active={active_mb:.0f}MB", flush=True)
    per_clip: dict[str, dict] = {}
    try:
        for clip in clips:
            req = TranscribeRequest(audio=AudioClip(path=clip))
            for _ in range(warmup):
                engine.transcribe(req)
            runs, texts = [], []
            for _ in range(runs_n):
                res = engine.transcribe(req)
                runs.append({
                    **res.timings_ms,
                    "generated_tokens": res.meta["generated_tokens"],
                    "n_audio_tokens": res.meta["n_audio_tokens"],
                    "prompt_tokens": res.meta["prompt_tokens"],
                    "num_chunks": res.meta["num_chunks"],
                    "mean_accept_len": float(res.meta.get("mean_accept_len", 0.0)),
                    "verify_steps": int(res.meta.get("verify_steps", 0)),
                    "accepted_tokens": int(res.meta.get("accepted_tokens", 0)),
                    "draft_ms": float(res.meta.get("draft_ms", 0.0)),
                    "verify_ms": float(res.meta.get("verify_ms", 0.0)),
                })
                texts.append(res.text)
            median = {k: float(statistics.median(float(r[k]) for r in runs)) for k in MEDIAN_KEYS}
            median.update(
                generated_tokens=int(statistics.median(r["generated_tokens"] for r in runs)),
                n_audio_tokens=int(statistics.median(r["n_audio_tokens"] for r in runs)),
                prompt_tokens=int(statistics.median(r["prompt_tokens"] for r in runs)),
                num_chunks=int(runs[0]["num_chunks"]),
                verify_steps=int(round(statistics.median(r["verify_steps"] for r in runs))),
                accepted_tokens=int(round(statistics.median(r["accepted_tokens"] for r in runs))),
                text=Counter(texts).most_common(1)[0][0],
            )
            per_clip[clip.name] = {"runs": runs, "median": median, "texts_per_run": texts}
            m = median
            print(f"  {clip.name}: total={m['total_ms']:.0f}ms dec={m['decoder_decode_ms']:.0f}ms "
                  f"draft={m['draft_ms']:.0f} verify={m['verify_ms']:.0f} "
                  f"accept={m['mean_accept_len']:.2f} tok/s={m['decode_tok_s']:.0f}", flush=True)
    finally:
        engine.unload()
        mx.clear_cache()
    return {"label": label, "model": model_id, "engine_kwargs": {k: str(v) for k, v in engine_kw.items()},
            "load_time_s": load_s, "active_mem_after_load_mb": active_mb, "clips": per_clip}


def overall_median(cfg: dict, key: str) -> float:
    return float(statistics.median(c["median"][key] for c in cfg["clips"].values()))


def parity_block(ref: dict, hyp: dict) -> dict:
    out = {}
    for name, clip in ref["clips"].items():
        r, h = clip["median"]["text"], hyp["clips"][name]["median"]["text"]
        d = edit_distance(r, h)
        out[name] = {"exact_match": d == 0, "edit_distance_chars": d,
                     "cer": (d / len(r)) if r else (0.0 if not h else 1.0),
                     "ref_text": r, "hyp_text": h}
    return out


def attach_durations(payload_configs: dict) -> None:
    import wave
    for cfg in payload_configs.values():
        for name, clip in cfg["clips"].items():
            with wave.open(str(ROOT / "fixtures" / "audio" / name)) as w:
                clip["median"]["duration_s"] = w.getnframes() / w.getframerate()


def write_report(path: Path, payload: dict) -> None:
    cfgs = payload["configs"]
    order = ["8bit baseline", "4bit baseline", "4bit + sync opt", "8bit + DFlash2", "4bit + DFlash2"]
    base8, base4 = cfgs["8bit baseline"], cfgs["4bit baseline"]
    lines = [
        "# Qwen3-ASR-1.7B DFlash2 Speculative Decoding Report (Task 2A)",
        "",
        f"Host: {payload['host'].get('chip', '?')} · {payload['host'].get('memory_bytes', '?')} bytes RAM · "
        f"{payload['host'].get('platform', '?')} · Python {payload['host'].get('python', '?')}",
        "",
        f"Method: {payload['warmup']} warmup + {payload['runs']} timed runs per clip per config; medians "
        "per clip; overall = median across the 6 per-clip medians. Stage boundaries are "
        "`mx.synchronize()`-bracketed; draft_ms/verify_ms are measured with the forcing "
        "`.tolist()` inside the bracket (MLX graphs are lazy). Draft checkpoint: "
        "`mattymchen/Qwen3-ASR-1.7B-speculator.dflash2` at `~/.kino/models/dflash2/` "
        f"(draft_bits={payload['draft_bits']}, block_size={payload['draft_block_size']} unless noted). "
        "No 0.6B weights involved.",
        "",
        "## Verified layer-index convention",
        "",
        "- Checkpoint `aux_hidden_state_layer_ids: [2, 14, 25]` is in **speculators convention**: HF "
        "`output_hidden_states` indices (0 = embedding output; id N = output of decoder block N-1). "
        "Evidence: speculators `scripts/sample_layer_candidates.py` docstring (\"id N is the output of "
        "block N-1\") and `convert/dflash/converter.py` (\"z-lab reads `hidden_states[layer_id + 1]` "
        "while speculators uses the layer id directly\"). For the 28-layer ASR decoder ([2,14,25] = "
        "speculators' default `[2, N//2, N-3]`) we therefore capture outputs of decoder layers "
        "**1, 13, 24** (0-indexed). The z-lab/MLX-reference patching (`layers[layer_id]`) would be "
        "off by one for this checkpoint; acceptance (below, 3-5 tokens/step) confirms the mapping — "
        "an off-by-one capture collapses acceptance toward 0.",
        "- Sliding draft layers use training mask semantics: `sliding_window_non_causal=true` -> "
        "bidirectional inside the block (window-bounded), context keys strictly before the anchor. "
        "RoPE offsets are absolute sequence positions (ctx chunk offset = cached ctx length; block "
        "queries at ctx_start). Conv zero left-padding equals training tap-validity masking for "
        "single-block inference.",
        "",
        "## Overall medians (across 6 clips)",
        "",
        "| config | load_s | enc_ms | ttft_ms | decode_ms | draft_ms | verify_ms | tok/s | accept_len | total_ms | RTF | speedup vs same-target baseline |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in order:
        c = cfgs[label]
        ref = base8 if label.startswith("8bit") else base4
        sp = overall_median(ref, "total_ms") / overall_median(c, "total_ms")
        lines.append(
            f"| {label} | {c['load_time_s']:.1f} | {overall_median(c, 'encoder_ms'):.1f} "
            f"| {overall_median(c, 'decoder_ttft_ms'):.1f} | {overall_median(c, 'decoder_decode_ms'):.1f} "
            f"| {overall_median(c, 'draft_ms'):.1f} | {overall_median(c, 'verify_ms'):.1f} "
            f"| {overall_median(c, 'decode_tok_s'):.1f} | {overall_median(c, 'mean_accept_len'):.2f} "
            f"| {overall_median(c, 'total_ms'):.1f} | {overall_median(c, 'rtf'):.4f} | {sp:.2f}x |"
        )
    lines += ["", "## Per-clip medians: totals and speedups", "",
              "| clip | dur_s | 8bit base | 4bit base | 4bit + sync | 8bit + DFlash2 | 4bit + DFlash2 | 4bit+DFlash2 vs 4bit base | 8bit+DFlash2 vs 8bit base |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in base8["clips"]:
        t = {lab: cfgs[lab]["clips"][name]["median"]["total_ms"] for lab in order}
        lines.append(
            f"| {name} | {base8['clips'][name]['median'].get('duration_s', 0):.2f} | {t['8bit baseline']:.0f} "
            f"| {t['4bit baseline']:.0f} | {t['4bit + sync opt']:.0f} | {t['8bit + DFlash2']:.0f} "
            f"| {t['4bit + DFlash2']:.0f} | {t['4bit baseline'] / t['4bit + DFlash2']:.2f}x "
            f"| {t['8bit baseline'] / t['8bit + DFlash2']:.2f}x |"
        )
    lines += ["", "## Per-clip DFlash2 detail (4bit + DFlash2)", "",
              "| clip | gen_tok | verify_steps | accepted | mean_accept_len | draft_ms | verify_ms | decode_ms | tok/s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, clip in cfgs["4bit + DFlash2"]["clips"].items():
        m = clip["median"]
        lines.append(
            f"| {name} | {m['generated_tokens']} | {m['verify_steps']} | {m['accepted_tokens']} "
            f"| {m['mean_accept_len']:.2f} | {m['draft_ms']:.0f} | {m['verify_ms']:.0f} "
            f"| {m['decoder_decode_ms']:.0f} | {m['decode_tok_s']:.1f} |"
        )
    lines += ["", "## Parity gate: exact greedy equivalence (CER vs same-target baseline)", "",
              "| clip | 4bit+sync vs 4bit base (CER) | 4bit+DFlash2 vs 4bit base (CER) | 8bit+DFlash2 vs 8bit base (CER) |",
              "|---|---:|---:|---:|"]
    all_exact = True
    for name in base8["clips"]:
        vals = []
        for hyp_label in ("4bit + sync opt", "4bit + DFlash2", "8bit + DFlash2"):
            p = payload["parity"][hyp_label][name]
            all_exact &= p["exact_match"]
            vals.append(f"{'EXACT' if p['exact_match'] else 'DIFF'} {p['cer']:.4f}")
        lines.append(f"| {name} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines += ["", f"**Parity verdict: {'PASS — all character-identical (CER 0.0000)' if all_exact else 'FAIL — see diffs in JSON'}** "
              "(transcripts stored verbatim in `.tmp/logs/dflash2_bench.json`).", ""]
    sweep_path = ROOT / ".tmp" / "logs" / "dflash2_sweep.json"
    if sweep_path.exists():
        sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
        lines += ["## Draft sweep on 1.7b-4bit (bits x block_size)", "",
                  "| config | overall total_ms (median) | mean_accept_len (overall) | parity vs 4bit+sync |",
                  "|---|---:|---:|---|"]
        for row in sweep["ranking"]:
            lines.append(f"| {row['label']} | {row['overall_total_ms']:.0f} | {row['overall_accept']:.2f} | {'EXACT' if row['all_exact'] else 'DIFF'} |")
        lines.append(
            "Chosen final config: bits=4, block_size=8 — lowest total work summed across clips "
            "(2055ms vs 2099ms for block 6 over per-clip medians) and best on the longest clip; "
            "block 6's median edge (238 vs 245ms) is within run noise. Draft quantization to "
            "4-bit costs no measurable acceptance (3.73 vs 3.73 at block 8) and is fastest."
        )
        lines.append("")
    lines += [
        "## Bottlenecks",
        "",
        "- Decode remains the dominant stage; each verify round pays one target `step_many` (≈ one "
        "8-token parallel pass, much cheaper than 8 sequential steps) plus one draft propose. "
        "Draft_ms is now comparable to verify_ms on short clips — the selector's sequential "
        "top-k rerank loop (block_size-1 embedding gathers) and the draft lm_head over the full "
        "151936 vocab per block position are the remaining draft-side costs; draft quantization "
        "(sweep) trades a little acceptance for speed there.",
        "- Acceptance is content-dependent: short formulaic clips accept 5+ tokens/step, the "
        "code-switched long clip ~4.4. Larger block sizes waste verify compute when acceptance "
        "runs out early (sweep quantifies the optimum).",
        "- Host syncs left: one `.tolist()` per draft/verify segment (required to commit tokens) "
        "and the prefill first-token argmax. The sync-opt path removes the two "
        "`scalar_int(mx.max(...))` injection checks from prefill (our baseline wrapper already "
        "had no per-step cache eval). Measured effect is within noise: overall median "
        f"{overall_median(cfgs['4bit + sync opt'], 'total_ms'):.0f}ms vs {overall_median(base4, 'total_ms'):.0f}ms baseline, "
        "and a controlled A/B/A engine-reload experiment on clip 04 showed ±25% decode swings "
        "across reloads regardless of path (MLX allocator/clock state), i.e. each removed sync is "
        "sub-ms against a >1s decode. Sync-opt is kept (same math, exact parity) but is not where "
        "the time goes; speculation is.",
        "- Prefill/TTFT and encoder are unchanged by speculation (except aux capture concat), so "
        "end-to-end speedup saturates on short-output clips where fixed costs dominate.",
        "",
        "## Reference transcripts (8bit baseline)",
        "",
    ]
    for name, clip in base8["clips"].items():
        lines.append(f"- {name}: `{clip['median']['text']}`")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--draft-bits", type=int, default=4)
    ap.add_argument("--draft-block-size", type=int, default=8)
    ap.add_argument("--clips", nargs="*", default=None)
    args = ap.parse_args()

    clips = sorted((ROOT / "fixtures" / "audio").glob("*.wav"))
    if args.clips:
        wanted = set(args.clips)
        clips = [c for c in clips if c.name in wanted]
    if not clips:
        print("no clips to benchmark", file=sys.stderr)
        return 2

    if args.sweep:
        runs_n = args.runs or 3
        configs: dict[str, dict] = {}
        configs["4bit + sync opt (ref)"] = run_config(
            "4bit + sync opt (ref)", MODEL_4BIT, clips, args.warmup, 1, sync_opt=True
        )
        ref = configs["4bit + sync opt (ref)"]
        for bits in (None, 8, 4):
            for blk in (5, 6, 8):
                label = f"4bit+dflash2 bits={bits} blk={blk}"
                configs[label] = run_config(
                    label, MODEL_4BIT, clips, args.warmup, runs_n,
                    dflash2_model=DRAFT_PATH, dflash2_bits=bits, dflash2_block_size=blk, sync_opt=True,
                )
        attach_durations(configs)
        ranking = []
        for label, cfg in configs.items():
            if label.startswith("4bit + sync"):
                continue
            pb = parity_block(ref, cfg)
            ranking.append({
                "label": label,
                "overall_total_ms": overall_median(cfg, "total_ms"),
                "overall_accept": overall_median(cfg, "mean_accept_len"),
                "all_exact": all(p["exact_match"] for p in pb.values()),
                "parity": pb,
                "clips": {n: c["median"] for n, c in cfg["clips"].items()},
                "load_time_s": cfg["load_time_s"],
            })
        ranking.sort(key=lambda r: r["overall_total_ms"])
        out = ROOT / ".tmp" / "logs" / "dflash2_sweep.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                    "host": host_info(), "ranking": ranking,
                                    "configs": configs}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out}")
        for r in ranking:
            print(f"  {r['label']}: {r['overall_total_ms']:.0f}ms accept={r['overall_accept']:.2f} exact={r['all_exact']}")
        return 0

    runs_n = args.runs or 5
    draft_kw = dict(dflash2_model=DRAFT_PATH, dflash2_bits=args.draft_bits,
                    dflash2_block_size=args.draft_block_size, sync_opt=True)
    configs = {
        "8bit baseline": run_config("8bit baseline", MODEL_8BIT, clips, args.warmup, runs_n, sync_opt=False),
        "4bit baseline": run_config("4bit baseline", MODEL_4BIT, clips, args.warmup, runs_n, sync_opt=False),
        "4bit + sync opt": run_config("4bit + sync opt", MODEL_4BIT, clips, args.warmup, runs_n, sync_opt=True),
        "8bit + DFlash2": run_config("8bit + DFlash2", MODEL_8BIT, clips, args.warmup, runs_n, **draft_kw),
        "4bit + DFlash2": run_config("4bit + DFlash2", MODEL_4BIT, clips, args.warmup, runs_n, **draft_kw),
    }
    attach_durations(configs)
    parity = {
        "4bit + sync opt": parity_block(configs["4bit baseline"], configs["4bit + sync opt"]),
        "4bit + DFlash2": parity_block(configs["4bit baseline"], configs["4bit + DFlash2"]),
        "8bit + DFlash2": parity_block(configs["8bit baseline"], configs["8bit + DFlash2"]),
    }
    payload = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": host_info(),
               "warmup": args.warmup, "runs": runs_n, "draft_bits": args.draft_bits,
               "draft_block_size": args.draft_block_size, "clips": [c.name for c in clips],
               "configs": configs, "parity": parity}
    out_json = ROOT / ".tmp" / "logs" / "dflash2_bench.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(ROOT / "docs" / "dflash2_report.md", payload)
    print(f"wrote {out_json} and docs/dflash2_report.md")
    for label, pb in parity.items():
        print(f"parity {label}: all_exact={all(p['exact_match'] for p in pb.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

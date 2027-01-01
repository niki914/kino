# Qwen3-ASR-1.7B DFlash2 Speculative Decoding Report (Task 2A)

Host: Apple M5 · 34359738368 bytes RAM · macOS-27.3-arm64-arm-64bit-Mach-O · Python 3.13.3

Method: 1 warmup + 5 timed runs per clip per config; medians per clip; overall = median across the 6 per-clip medians. Stage boundaries are `mx.synchronize()`-bracketed; draft_ms/verify_ms are measured with the forcing `.tolist()` inside the bracket (MLX graphs are lazy). Draft checkpoint: `mattymchen/Qwen3-ASR-1.7B-speculator.dflash2` at `.tmp/hf_cache/dflash2/` (draft_bits=4, block_size=8 unless noted). No 0.6B weights involved.

## Verified layer-index convention

- Checkpoint `aux_hidden_state_layer_ids: [2, 14, 25]` is in **speculators convention**: HF `output_hidden_states` indices (0 = embedding output; id N = output of decoder block N-1). Evidence: speculators `scripts/sample_layer_candidates.py` docstring ("id N is the output of block N-1") and `convert/dflash/converter.py` ("z-lab reads `hidden_states[layer_id + 1]` while speculators uses the layer id directly"). For the 28-layer ASR decoder ([2,14,25] = speculators' default `[2, N//2, N-3]`) we therefore capture outputs of decoder layers **1, 13, 24** (0-indexed). The z-lab/MLX-reference patching (`layers[layer_id]`) would be off by one for this checkpoint; acceptance (below, 3-5 tokens/step) confirms the mapping — an off-by-one capture collapses acceptance toward 0.
- Sliding draft layers use training mask semantics: `sliding_window_non_causal=true` -> bidirectional inside the block (window-bounded), context keys strictly before the anchor. RoPE offsets are absolute sequence positions (ctx chunk offset = cached ctx length; block queries at ctx_start). Conv zero left-padding equals training tap-validity masking for single-block inference.

## Overall medians (across 6 clips)

| config | load_s | enc_ms | ttft_ms | decode_ms | draft_ms | verify_ms | tok/s | accept_len | total_ms | RTF | speedup vs same-target baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8bit baseline | 1.3 | 43.0 | 72.9 | 646.9 | 0.0 | 0.0 | 47.4 | 0.00 | 764.5 | 0.0572 | 1.00x |
| 4bit baseline | 2.7 | 40.0 | 68.7 | 342.9 | 0.0 | 0.0 | 89.7 | 0.00 | 452.0 | 0.0365 | 1.00x |
| 4bit + sync opt | 1.1 | 41.5 | 72.0 | 370.1 | 0.0 | 0.0 | 84.6 | 0.00 | 484.0 | 0.0384 | 0.93x |
| 8bit + DFlash2 | 2.5 | 41.3 | 72.5 | 164.9 | 46.6 | 117.1 | 186.0 | 4.50 | 279.0 | 0.0223 | 2.74x |
| 4bit + DFlash2 | 1.2 | 45.4 | 76.7 | 166.9 | 53.3 | 113.8 | 200.3 | 3.73 | 289.2 | 0.0193 | 1.56x |

## Per-clip medians: totals and speedups

| clip | dur_s | 8bit base | 4bit base | 4bit + sync | 8bit + DFlash2 | 4bit + DFlash2 | 4bit+DFlash2 vs 4bit base | 8bit+DFlash2 vs 8bit base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_short_cn_tech.wav | 10.26 | 562 | 355 | 362 | 226 | 205 | 1.73x | 2.49x |
| 02_short_cn_daily.wav | 8.47 | 505 | 347 | 334 | 182 | 147 | 2.37x | 2.78x |
| 03_short_en_tech.wav | 16.28 | 642 | 413 | 406 | 271 | 268 | 1.54x | 2.37x |
| 04_medium_cn_mixed.wav | 44.65 | 3036 | 1713 | 2261 | 1011 | 929 | 1.84x | 3.00x |
| 05_medium_en.wav | 28.01 | 1504 | 877 | 1046 | 640 | 525 | 1.67x | 2.35x |
| 06_pause_self_correct.wav | 12.57 | 888 | 491 | 562 | 287 | 310 | 1.58x | 3.09x |

## Per-clip DFlash2 detail (4bit + DFlash2)

| clip | gen_tok | verify_steps | accepted | mean_accept_len | draft_ms | verify_ms | decode_ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_short_cn_tech.wav | 25 | 6 | 19 | 3.17 | 38 | 80 | 119 | 210.0 |
| 02_short_cn_daily.wav | 25 | 4 | 22 | 5.50 | 26 | 53 | 79 | 317.7 |
| 03_short_en_tech.wav | 26 | 6 | 21 | 3.50 | 44 | 95 | 140 | 186.3 |
| 04_medium_cn_mixed.wav | 123 | 23 | 102 | 4.43 | 173 | 394 | 570 | 215.7 |
| 05_medium_en.wav | 58 | 12 | 46 | 3.83 | 93 | 212 | 304 | 190.7 |
| 06_pause_self_correct.wav | 36 | 8 | 29 | 3.62 | 62 | 132 | 194 | 185.3 |

## Parity gate: exact greedy equivalence (CER vs same-target baseline)

| clip | 4bit+sync vs 4bit base (CER) | 4bit+DFlash2 vs 4bit base (CER) | 8bit+DFlash2 vs 8bit base (CER) |
|---|---:|---:|---:|
| 01_short_cn_tech.wav | EXACT 0.0000 | EXACT 0.0000 | EXACT 0.0000 |
| 02_short_cn_daily.wav | EXACT 0.0000 | EXACT 0.0000 | EXACT 0.0000 |
| 03_short_en_tech.wav | EXACT 0.0000 | EXACT 0.0000 | EXACT 0.0000 |
| 04_medium_cn_mixed.wav | EXACT 0.0000 | EXACT 0.0000 | EXACT 0.0000 |
| 05_medium_en.wav | EXACT 0.0000 | EXACT 0.0000 | EXACT 0.0000 |
| 06_pause_self_correct.wav | EXACT 0.0000 | EXACT 0.0000 | EXACT 0.0000 |

**Parity verdict: PASS — all character-identical (CER 0.0000)** (transcripts stored verbatim in `.tmp/logs/dflash2_bench.json`).

## Draft sweep on 1.7b-4bit (bits x block_size)

| config | overall total_ms (median) | mean_accept_len (overall) | parity vs 4bit+sync |
|---|---:|---:|---|
| 4bit+dflash2 bits=4 blk=6 | 238 | 3.70 | EXACT |
| 4bit+dflash2 bits=4 blk=8 | 245 | 3.73 | EXACT |
| 4bit+dflash2 bits=8 blk=8 | 250 | 3.73 | EXACT |
| 4bit+dflash2 bits=4 blk=5 | 252 | 2.99 | EXACT |
| 4bit+dflash2 bits=8 blk=6 | 253 | 3.70 | EXACT |
| 4bit+dflash2 bits=None blk=6 | 259 | 3.70 | EXACT |
| 4bit+dflash2 bits=8 blk=5 | 259 | 2.99 | EXACT |
| 4bit+dflash2 bits=None blk=8 | 261 | 3.73 | EXACT |
| 4bit+dflash2 bits=None blk=5 | 277 | 2.99 | EXACT |
Chosen final config: bits=4, block_size=8 — lowest total work summed across clips (2055ms vs 2099ms for block 6 over per-clip medians) and best on the longest clip; block 6's median edge (238 vs 245ms) is within run noise. Draft quantization to 4-bit costs no measurable acceptance (3.73 vs 3.73 at block 8) and is fastest.

## Bottlenecks

- Decode remains the dominant stage; each verify round pays one target `step_many` (≈ one 8-token parallel pass, much cheaper than 8 sequential steps) plus one draft propose. Draft_ms is now comparable to verify_ms on short clips — the selector's sequential top-k rerank loop (block_size-1 embedding gathers) and the draft lm_head over the full 151936 vocab per block position are the remaining draft-side costs; draft quantization (sweep) trades a little acceptance for speed there.
- Acceptance is content-dependent: short formulaic clips accept 5+ tokens/step, the code-switched long clip ~4.4. Larger block sizes waste verify compute when acceptance runs out early (sweep quantifies the optimum).
- Host syncs left: one `.tolist()` per draft/verify segment (required to commit tokens) and the prefill first-token argmax. The sync-opt path removes the two `scalar_int(mx.max(...))` injection checks from prefill (our baseline wrapper already had no per-step cache eval). Measured effect is within noise: overall median 484ms vs 452ms baseline, and a controlled A/B/A engine-reload experiment on clip 04 showed ±25% decode swings across reloads regardless of path (MLX allocator/clock state), i.e. each removed sync is sub-ms against a >1s decode. Sync-opt is kept (same math, exact parity) but is not where the time goes; speculation is.
- Prefill/TTFT and encoder are unchanged by speculation (except aux capture concat), so end-to-end speedup saturates on short-output clips where fixed costs dominate.

## Reference transcripts (8bit baseline)

- 01_short_cn_tech.wav: `帮我看一下这个 P R 的 diff，重点检查一下 KV cache 回滚和并发锁有没有边界的问题。`
- 02_short_cn_daily.wav: `你把刚刚那个报错日志发我一下，顺便把临时缓存目录给清掉。`
- 03_short_en_tech.wav: `Can you benchmark the four bits decoder against against the eight bit baseline on Apple Silicon and log the median legacy?`
- 04_medium_cn_mixed.wav: `我觉得这个项目没必要做的太重，核心就是一个常驻后台的MLX推理服务，加上类似OKHTTP的拦截器链，音频先进来先切掉，后进跑文。Queen Three A S R One Dot Seven B之后，文本再过一遍，朗读器做点标点规整和热词替换，最后直接上屏，大概控制在两百毫秒以内，体验就非常顺手了。哦，对，配置文件和历史录音统一放到加目录下面，版本以后加 L R U 清理。`
- 05_medium_en.wav: `We want a minimal push to talk tool on macOS. Where holding the Option key records video and releasing it pastes the transcript at the cursor. All configuration, audio history, and legacy logs should live in a single .dot directory so we can easily add cleanup policies later.`
- 06_pause_self_correct.wav: `呃，帮我把那个接口的超时时间改成三秒。啊，不对，改改成五秒吧，免得网络波动到时候频繁重试。`
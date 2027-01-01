# Qwen3-ASR-1.7B MLX Baseline Report (Task 1B)

Host: Apple M5 · 34359738368 bytes RAM · macOS-27.3-arm64-arm-64bit-Mach-O · Python 3.13.3

Method: 1 warmup + 5 timed runs per clip per checkpoint; medians per clip; overall = median across the 6 per-clip medians. Stage boundaries are `mx.synchronize()`-bracketed in the engine profiler; `decoder_ttft_ms` = prompt build + prefill + first-token argmax; `decoder_decode_ms` = remaining autoregressive steps; `decode_tok_s` = generated tokens (EOS excluded) ÷ decode-stage seconds; `peak_mem_mb` = MLX peak since per-call reset (allocations during transcribe; resident weights are reported separately as `active_mem_after_load_mb`). `load_s` brackets `engine.load()` and therefore includes first-time download on a cold cache.

Models: `moona3k/mlx-qwen3-asr-1.7b-8bit` (reference, lossless) and `moona3k/mlx-qwen3-asr-1.7b-4bit` (mixed-precision 4-bit decoder + 8-bit encoder), both `dtype=float16`, greedy decode. No 0.6B weights involved.

## Overall medians (across 6 clips)

| model | load_s | enc_ms | ttft_ms | decode_ms | tok/s | total_ms | RTF | peak_mem_mb | active_after_load_mb | enc% | prefill% | decode% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| moona3k/mlx-qwen3-asr-1.7b-8bit | 363.8 | 39.4 | 66.9 | 610.8 | 56.8 | 702.0 | 0.0544 | 2445 | 2176 | 5.5 | 9.3 | 85.2 |
| moona3k/mlx-qwen3-asr-1.7b-4bit | 1.1 | 41.2 | 66.3 | 335.8 | 92.4 | 443.0 | 0.0367 | 1584 | 1317 | 9.3 | 15.0 | 75.8 |

## Per-clip medians

### moona3k/mlx-qwen3-asr-1.7b-8bit

| clip | dur_s | chunks | audio_tok | prompt_tok | mel_ms | enc_ms | ttft_ms | decode_ms | tok/s | total_ms | RTF | peak_mb | enc% | prefill% | decode% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_short_cn_tech.wav | 10.26 | 1 | 134 | 149 | 0.1 | 29.9 | 52.2 | 460.2 | 58.7 | 542.8 | 0.0529 | 2362 | 5.5 | 9.6 | 84.9 |
| 02_short_cn_daily.wav | 8.47 | 1 | 110 | 125 | 0.1 | 23.8 | 41.0 | 426.0 | 58.7 | 489.2 | 0.0578 | 2366 | 4.9 | 8.4 | 86.8 |
| 03_short_en_tech.wav | 16.28 | 1 | 212 | 227 | 0.1 | 42.6 | 73.4 | 431.0 | 58.0 | 546.6 | 0.0336 | 2456 | 7.8 | 13.4 | 78.8 |
| 04_medium_cn_mixed.wav | 44.65 | 2 | 581 | 611 | 0.3 | 117.9 | 184.2 | 2191.2 | 55.7 | 2496.1 | 0.0559 | 2631 | 4.7 | 7.4 | 87.9 |
| 05_medium_en.wav | 28.01 | 1 | 365 | 380 | 0.1 | 74.0 | 113.6 | 1074.1 | 54.0 | 1260.4 | 0.0450 | 2650 | 5.9 | 9.0 | 85.1 |
| 06_pause_self_correct.wav | 12.57 | 1 | 163 | 178 | 0.1 | 36.2 | 60.3 | 761.3 | 47.3 | 857.3 | 0.0682 | 2434 | 4.2 | 7.0 | 88.8 |

### moona3k/mlx-qwen3-asr-1.7b-4bit

| clip | dur_s | chunks | audio_tok | prompt_tok | mel_ms | enc_ms | ttft_ms | decode_ms | tok/s | total_ms | RTF | peak_mb | enc% | prefill% | decode% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_short_cn_tech.wav | 10.26 | 1 | 134 | 149 | 0.1 | 30.9 | 54.3 | 268.6 | 93.1 | 354.3 | 0.0345 | 1503 | 8.7 | 15.3 | 75.9 |
| 02_short_cn_daily.wav | 8.47 | 1 | 110 | 125 | 0.1 | 24.8 | 41.9 | 260.8 | 95.9 | 328.4 | 0.0388 | 1506 | 7.6 | 12.8 | 79.6 |
| 03_short_en_tech.wav | 16.28 | 1 | 212 | 227 | 0.1 | 44.8 | 76.3 | 280.0 | 92.8 | 402.8 | 0.0247 | 1596 | 11.2 | 19.0 | 69.8 |
| 04_medium_cn_mixed.wav | 44.65 | 2 | 581 | 611 | 0.3 | 125.9 | 193.9 | 1456.3 | 84.5 | 1783.2 | 0.0399 | 1782 | 7.1 | 10.9 | 82.0 |
| 05_medium_en.wav | 28.01 | 1 | 365 | 380 | 0.4 | 75.8 | 116.4 | 786.1 | 73.8 | 980.4 | 0.0350 | 1797 | 7.8 | 11.9 | 80.3 |
| 06_pause_self_correct.wav | 12.57 | 1 | 163 | 178 | 0.1 | 37.5 | 56.2 | 391.6 | 91.9 | 483.2 | 0.0385 | 1573 | 7.7 | 11.6 | 80.7 |

## Memory comparison

- Resident after load (`active_mem_after_load_mb`, overall): mlx-qwen3-asr-1.7b-8bit = 2176 MB vs mlx-qwen3-asr-1.7b-4bit = 1317 MB (delta -859 MB for 4bit − 8bit).
- Median per-call peak during transcribe: 2445 MB (8bit) vs 1584 MB (4bit). Peak-during-call includes transient activations and the MLX cache pool, so judge checkpoint size by the resident figure.

## Transcript comparison: 4bit vs 8bit reference (CER)

| clip | exact match | ref chars | hyp chars | edit distance | CER |
|---|---|---:|---:|---:|---:|
| 01_short_cn_tech.wav | False | 50 | 44 | 7 | 0.1400 |
| 02_short_cn_daily.wav | True | 28 | 28 | 0 | 0.0000 |
| 03_short_en_tech.wav | False | 122 | 125 | 8 | 0.0656 |
| 04_medium_cn_mixed.wav | False | 188 | 189 | 3 | 0.0160 |
| 05_medium_en.wav | False | 276 | 276 | 4 | 0.0145 |
| 06_pause_self_correct.wav | False | 45 | 44 | 3 | 0.0667 |

Mean per-clip CER = 0.0504; corpus CER = 25/709 = 0.0353. CER here measures 4bit-vs-8bit drift only (8bit greedy is the reference), not accuracy vs human truth.

### Exact transcript diffs (only clips that differ)

#### 01_short_cn_tech.wav

- 8bit ref: `帮我看一下这个 P R 的 diff，重点检查一下 KV cache 回滚和并发锁有没有边界的问题。`
- 4bit hyp: `帮我看一下这个PR的diff，重点检查一下KV Cache回滚和并发锁有没有边界的问题。`
- 7 differing span(s): delete ref[7:8]=' ' hyp[7:7]=''; delete ref[9:10]=' ' hyp[8:8]=''; delete ref[11:12]=' ' hyp[9:9]=''; delete ref[13:14]=' ' hyp[10:10]=''; delete ref[25:26]=' ' hyp[21:21]=''; replace ref[29:30]='c' hyp[24:25]='C'; delete ref[34:35]=' ' hyp[29:29]=''
#### 03_short_en_tech.wav

- 8bit ref: `Can you benchmark the four bits decoder against against the eight bit baseline on Apple Silicon and log the median legacy?`
- 4bit hyp: `Can you benchmark the four bits decoder against against the eight bit space light on Apple silicon and log the median legacy?`
- 5 differing span(s): replace ref[70:71]='b' hyp[70:72]='sp'; replace ref[72:73]='s' hyp[73:74]='c'; insert ref[74:74]='' hyp[75:76]=' '; replace ref[76:78]='ne' hyp[78:81]='ght'; replace ref[88:89]='S' hyp[91:92]='s'
#### 04_medium_cn_mixed.wav

- 8bit ref: `我觉得这个项目没必要做的太重，核心就是一个常驻后台的MLX推理服务，加上类似OKHTTP的拦截器链，音频先进来先切掉，后进跑文。Queen Three A S R One Dot Seven B之后，文本再过一遍，朗读器做点标点规整和热词替换，最后直接上屏，大概控制在两百毫秒以内，体验就非常顺手了。哦，对，配置文件和历史录音统一放到加目录下面，版本以后加 L R U 清理。`
- 4bit hyp: `我觉得这个项目没必要做的太重，核心就是一个常驻后台的MLX推理服务，加上类似OKHTTP的拦截器链，音频先进来先切掉，后进跑完。Queen Three A S R One Dot Seven B之后，文本再过一遍，朗读器做点标点规整和热词替换，最后直接上屏，大概控制在两百毫秒以内，体验就非常顺手了。啊，对啊，配置文件和历史录音统一放到加目录下面，版本以后加 L R U 清理。`
- 3 differing span(s): replace ref[62:63]='文' hyp[62:63]='完'; replace ref[150:151]='哦' hyp[150:151]='啊'; insert ref[153:153]='' hyp[153:154]='啊'
#### 05_medium_en.wav

- 8bit ref: `We want a minimal push to talk tool on macOS. Where holding the Option key records video and releasing it pastes the transcript at the cursor. All configuration, audio history, and legacy logs should live in a single .dot directory so we can easily add cleanup policies later.`
- 4bit hyp: `We want a minimal push to talk tool on macOS. Where holding the Option key records video and releasing it, paste the transcript at the cursor. All configuration, audio history, and legacy logs should live in a single dot directory, so we can easily add cleanup policies later.`
- 3 differing span(s): replace ref[105:112]=' pastes' hyp[105:112]=', paste'; insert ref[217:217]='' hyp[217:275]='dot directory, so we can easily add cleanup policies later'; delete ref[218:276]='dot directory so we can easily add cleanup policies later.' hyp[276:276]=''
#### 06_pause_self_correct.wav

- 8bit ref: `呃，帮我把那个接口的超时时间改成三秒。啊，不对，改改成五秒吧，免得网络波动到时候频繁重试。`
- 4bit hyp: `诶，帮我把那个接口的超时时间改成三秒啊？不对，改改成五秒吧，免得网络波动到时候频繁重试。`
- 3 differing span(s): replace ref[0:1]='呃' hyp[0:1]='诶'; delete ref[18:19]='。' hyp[18:18]=''; replace ref[20:21]='，' hyp[19:20]='？'

### Reference transcripts (8bit greedy, median run)

- 01_short_cn_tech.wav: `帮我看一下这个 P R 的 diff，重点检查一下 KV cache 回滚和并发锁有没有边界的问题。`
- 02_short_cn_daily.wav: `你把刚刚那个报错日志发我一下，顺便把临时缓存目录给清掉。`
- 03_short_en_tech.wav: `Can you benchmark the four bits decoder against against the eight bit baseline on Apple Silicon and log the median legacy?`
- 04_medium_cn_mixed.wav: `我觉得这个项目没必要做的太重，核心就是一个常驻后台的MLX推理服务，加上类似OKHTTP的拦截器链，音频先进来先切掉，后进跑文。Queen Three A S R One Dot Seven B之后，文本再过一遍，朗读器做点标点规整和热词替换，最后直接上屏，大概控制在两百毫秒以内，体验就非常顺手了。哦，对，配置文件和历史录音统一放到加目录下面，版本以后加 L R U 清理。`
- 05_medium_en.wav: `We want a minimal push to talk tool on macOS. Where holding the Option key records video and releasing it pastes the transcript at the cursor. All configuration, audio history, and legacy logs should live in a single .dot directory so we can easily add cleanup policies later.`
- 06_pause_self_correct.wav: `呃，帮我把那个接口的超时时间改成三秒。啊，不对，改改成五秒吧，免得网络波动到时候频繁重试。`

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

- Prompt layout (`tokenizer.py` `build_prompt_tokens`): `<|im_start|>system\n{context}
  <|im_end|>\n<|im_start|>user\n<|audio_start|>` + N×`<|audio_pad|>` + `<|audio_end|>
  <|im_end|>\n<|im_start|>assistant` (+ optional `language …<asr_text>`).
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

---
name: cuda-graphs-and-serving
description: Build high-throughput CUDA-graphed inference runners, static KV/state caches, and JIT multi-model OpenAI/OpenCode serving daemons for Water checkpoints on a single 24 GB GPU.
---

# CUDA Graphs and Serving Architecture

## 1. Never Optimize Inside Hugging Face `forward()`

- Hugging Face `transformers` model loops are for **reference parity only**, never for target decode latency. On Qwen4-35B-A3B, HF spent 212 ms/step on CPU Python dispatch for 34 ms of GPU work (9.6 tok/s).
- First try the model as a row of `water/runtime/decoder_layout.py`. Write a runner only for layers the shared decoder lacks, and give it the interface of `PrefixSession` (`prefill`, `decode_step`, `recurrent_state`, `attention_kv`, `reset_state`): it then gets prefix reuse, sampling and cancellation. Capture `decode_step` with `CUDAGraphRunner`.
- Test the path a user runs from the model card, without a drafter too. Qwen4 without one used to run the transformers forward with no cache.

## 2. Bucketless CUDA Graph Engineering Checklist

1. **Zero host-device syncs or dynamic allocations inside the graphed body:**
   - No `.item()`, `.cpu()`, `torch.nonzero()`, `torch.where()`, `torch.arange(...)`, or dense `(L, M_SEQ)` mask creation inside the graph.
   - Preallocate all workspaces, position buffers (`_g_arange_L`, `_g_pos_ids`), write-index tensors, and pinned host staging buffers. Use `torch.add(arange, pos0, out=pos_ids)` before replay instead of allocating fresh `arange` tensors.
   - For CPU-dependent tables (like Qwen4 PLE `ngram_embedding`), run the CPU gather *before* graph replay and `.copy_()` into a static GPU input buffer, then replay the graph.
2. **ONE bucketless CUDA Graph via GPU `int32` scalar parameters (preferred over `M_SEQ` buckets):**
   - Pass dynamic lengths (`pos0`, `n_blocks`, `sealed_end`, `valid_ctx`) as 1-element GPU `int32` tensors updated with `.fill_(val)` before `graph.replay()`.
   - Split-K FlashDecode kernels (`flash_decode_bf16`, `flash_decode_k4v2`) read these GPU scalars and bound their KV loops dynamically, eliminating fixed `M_SEQ` buckets, dense boolean masks, and eager K4V2 verify fallbacks.
   - No model needs bucketed `M_SEQ` graphs any more: `causal_attention` reads the length from the GPU.
3. **Graph every recurring hot path, not just target verify:**
   - Target verify (`B = 8` or `B = 16`, covering both BF16 and K4V2 packed KV)
   - Drafter block/tree forward (`B = block_size`, using `flash_decode_bf16` with `BLK_BASE` and `fused_top3_bf16`)
   - Drafter feature ingest (`B = 8`, covering >95% of speculative steps; cut DFlash-2 ingest from 2.04 ms to 0.40 ms)
4. **Zero-copy in-place KV writes:** Allocate drafter KV buffers as `buf_cap + block_size` and `.copy_()` the draft block into `[buf_cap : buf_cap + L]` instead of `torch.cat([k_ctx, k], dim=2)`.
5. **Snapshot and restore stateful caches around warmup/capture:** Warmup and graph capture mutate KV, conv, and recurrent states. Always reset/restore state after capture and verify graphed output matches eager output token-for-token.

## 3. Long Context, Chunked Prefill, and Multi-Session Prefix Caching on 24 GB GPU

- **Sliding-window ring KV:** For hybrid models (e.g., Muse-Glimmer: 39 sliding layers at `W = 2048`, 13 full layers; Qwen4: 30 linear-attention layers with constant state, 10 full layers), never allocate `max_seq_len` on sliding/linear layers. Cap sliding layers at `W + ring_extra` (`ring_extra = 2048`) using modulo ring indexing (`pos % ring_cap`).
- **Chunked prefill (`2048` tokens):** Always prefill long prompts in `2048`-token chunks and match `mlp_chunk = 2048` so peak activation + K4V2 encoding scratch stays bounded (~0.6-1.0 GiB) regardless of prompt length (up to 1M tokens).
- **Keep `_cached_ids` in strict 1:1 lockstep with `kv.seq_len`:** Extend `_cached_ids` on every committed decode step (tree accept, block accept, and non-speculative step), not only after prefill. If `_cached_ids` lags `kv.seq_len` by even 1 token, multi-turn prefix reuse silently misses and triggers full re-prefill.
- **2-slot CPU-RAM KV snapshot cache (`snapshot_cpu` / `restore_cpu`):** When a new unrelated request arrives (e.g., OpenCode background title/summary calls) and misses active GPU prefix cache, copy only the occupied GPU KV slices (`[:min(seq, cache_len)]`, `[:n_blocks]`, `[:n_rows]`) to CPU RAM (zero extra VRAM) before resetting GPU KV. On returning to the main session, restore in-place (`dst.copy_(src, non_blocking=True)`) so CUDA Graph tensor pointers never change (~20 ms PCIe restore vs ~14,000 ms cold 16K re-prefill).
- **Measure peak VRAM before tuning headroom:** Verify `torch.cuda.max_memory_allocated()` and `torch.cuda.mem_get_info()` under real chunked prefill + decode rather than guessing `HEADROOM_BYTES`. Account for desktop baseline VRAM (~2.0 GiB) in the UI estimator even when swapping from an already-loaded model so modal estimates and runtime checks agree.

## 4. Water JIT Multi-Model Daemon (`scripts/serve_water.py`)

- One persistent HTTP server (`--daemon`, port `8000`) advertising all registered local checkpoints on `GET /v1/models` and `GET /api/v1/models`.
- **Single-resident JIT eviction:** On `POST /v1/chat/completions`, if `body["model"]` differs from the loaded model, `del active_engine; gc.collect(); torch.cuda.empty_cache()` before loading the requested model.
- **OpenAI / OpenCode compatibility:** Support `stream: true` SSE, CORS headers, `reasoning_content` splitting (`<think>...</think>` and `thought\n`), `tools` / `tool_calls` pass-through, and clean model display names (`Water` -> `Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`).
- **Loader key mapping:** Always verify packed manifest prefix (`model.language_model.*` vs `model.*`) and reinitialize any `meta` non-persistent buffers (`rotary_emb.inv_freq`) immediately after `load_trellis2d_into_model`.

## 5. Auto-Optimal KV Planning and OpenCode Streaming Hygiene

- **Never force quantized KV when BF16 fits with CUDA Graphs:** Default `--kv-bits-k` and `--kv-bits-v` to `-1` (auto-optimal). Use `water/planning/kv_math.py:choose_optimal_kv_plan()` as the single source of truth shared by `WaterEngine` and the web pre-load estimator. Prefer BF16 static KV + CUDA Graphs whenever the target context fits VRAM headroom; engage Water `K4V2` packed bit-plane KV (+ bucketless CUDA Graph) automatically when BF16 cannot fit the requested context (or falls below the minimum usable auto context on a tight GPU).
- **Exact layer-type KV accounting:** Always inspect `config.json` `layer_types`. Assign 0 KV cache bytes to `linear_attention` / `gdn` layers, ring-capped bytes to `sliding_attention` layers, and full-context (BF16 or packed) bytes only to `full_attention` layers.
- **Zero-buffer SSE proxy:** When proxying `/v1/chat/completions` to OpenCode or other SWE clients, stream line-by-line (`resp.readline()`, never fixed-size `read(512)` buffering), set `X-Accel-Buffering: no`, support `OPTIONS` CORS preflight, and allow generous timeouts (`600 s`) for long multi-file prefills.

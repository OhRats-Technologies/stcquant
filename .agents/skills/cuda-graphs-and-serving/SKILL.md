---
name: cuda-graphs-and-serving
description: Build high-throughput CUDA-graphed inference runners, static KV/state caches, and JIT multi-model OpenAI/OpenCode serving daemons for Water checkpoints on a single 24 GB GPU.
---

# CUDA Graphs and Serving Architecture

## 1. Never Optimize Inside Hugging Face `forward()`

- Hugging Face `transformers` model loops are for **reference parity only**, never for target decode latency. On Qwen4-35B-A3B, HF spent 212 ms/step on CPU Python dispatch for 34 ms of GPU work (9.6 tok/s).
- As soon as a model loads and passes a 1-step HF sanity check, immediately build a minimal flat-loop fast runner (`MuseTextCausalLM`, `Qwen4FastRunner`) with static preallocated buffers and CUDA Graph capture.

## 2. CUDA Graph Engineering Checklist

1. **Zero host-device syncs or dynamic allocations inside the graphed body:**
   - No `.item()`, `.cpu()`, `torch.nonzero()`, `torch.where()`, or `torch.ones(...)` mask creation inside the graph.
   - Preallocate all workspaces (`ws_streams`, `ws_mixed`, `ws_qout`, `ws_gate`, `ws_conv`, `ws_gdn_o`, attention masks, write-index tensors).
   - For CPU-dependent tables (like Qwen4 PLE `ngram_embedding`), run the CPU gather *before* graph replay and `.copy_()` into a static GPU input buffer, then replay the graph.
2. **Bucketed `M_SEQ` graphs:** Capture separate verify graphs for sequence buckets (e.g., `512, 2048, 8192, ...`) so SDPA scans only up to the active bucket instead of `max_seq_len`.
3. **Graph every recurring hot path, not just target verify:**
   - Target verify (`B = 8` or `B = 16`, per bucket)
   - Drafter block forward (`B = block_size`)
   - Drafter feature ingest (`B = 8`, covering >95% of speculative steps; cut DFlash-2 ingest from 2.04 ms to 0.40 ms)
4. **Zero-copy in-place KV writes:** Allocate drafter KV buffers as `buf_cap + block_size` and `.copy_()` the draft block into `[-block_size:]` instead of `torch.cat([k_ctx, k], dim=2)` (saves ~40 MB/step).
5. **Snapshot and restore stateful caches around warmup/capture:** Warmup and graph capture mutate KV, conv, and recurrent states. Always reset/restore state after capture and verify graphed output matches eager output token-for-token.

## 3. Long Context on a Single 24 GB GPU

- **Sliding-window ring KV:** For hybrid models (e.g., Muse-Glimmer: 39 sliding layers at `W = 2048`, 13 full layers; Qwen4: 30 linear-attention layers with constant state, 10 full layers), never allocate `max_seq_len` on sliding/linear layers. Cap sliding layers at `W` slots using modulo ring indexing (`pos % W`).
- **Budget VRAM explicitly:** Track `target_weights + draft_weights + kv_cache + scratch_and_graphs`. Target <= 21.5 GB peak on RTX 3090 (24 GB) to avoid allocator thrashing.

## 4. Water JIT Multi-Model Daemon (`scripts/serve_water.py`)

- One persistent HTTP server (`--daemon`, port `8000`) advertising all registered local checkpoints on `GET /v1/models` and `GET /api/v1/models`.
- **Single-resident JIT eviction:** On `POST /v1/chat/completions`, if `body["model"]` differs from the loaded model, `del active_engine; gc.collect(); torch.cuda.empty_cache()` before loading the requested model.
- **OpenAI / OpenCode compatibility:** Support `stream: true` SSE, CORS headers, `reasoning_content` splitting (`<think>...</think>` and `thought\n`), `tools` / `tool_calls` pass-through, and clean model display names (`Water` -> `Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`).
- **Loader key mapping:** Always verify packed manifest prefix (`model.language_model.*` vs `model.*`) and reinitialize any `meta` non-persistent buffers (`rotary_emb.inv_freq`) immediately after `load_trellis2d_into_model`.

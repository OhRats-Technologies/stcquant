---
name: speculative-decoding
description: Implement, debug, and maximize acceptance length (tau) and tokens/sec for DFlash-2, MTP, and tree-based speculative decoding on Water models.
---

# Speculative Decoding (DFlash-2, MTP, TREE16)

## 1. Exact Contract Verification (Before Benchmarking Speed)

Low acceptance (`tau ~ 2.0` when published `tau ~ 4.3-4.7`) is almost always a **tap, mask, position, or rollback bug**, not quantization noise. Check these 5 invariants first on a 16-32 token prompt against the BF16 drafter:

1. **Target hidden-state tap semantics:** Verify the exact tensor width and hook point expected by `drafter.fc` (`in_features = len(target_layer_ids) * hidden_size`).
   - Example: Qwen4 decoder layer outputs are `8192`-wide (4 hyper-connection streams), whereas SGLang/RadixArk DFlash taps `layer.attn_hyper_connection` output `[0]` (`2048`-wide mixed stream) at `target_layer_ids = [19, 23, 27, 31, 35]`.
2. **Causal vs bidirectional draft block mask:** Read `is_causal` from the drafter's `config.json`.
   - Muse-Glimmer DFlash-2: `is_causal = false` (full block attention over `[ctx | block]`).
   - Qwen4 DFlash-2: `is_causal = true` (all context columns visible, lower-triangular causal mask within the `block_size` draft block).
3. **RoPE position IDs:** Verify whether the anchor token at `block[0]` uses `pos = ctx_len` and whether context KV uses `0 .. ctx_len - 1` with zero off-by-one shift after partial acceptance.
4. **Logit softcapping vs `CandidateSelector`:** Never apply `CandidateSelector` blindly over softcapped logits (Dead End #78: Muse's `[-20, 20]` softcap shrinks unary spread below selector transition spread, dropping `tau` from 3.75 to 2.68). Always A/B test `--use-selector` off vs on, and test raw vs softcapped logits.
5. **Exact cache rollback on rejection:** For hybrid/SSM/GDN models, test `verify(block) -> rollback(kept)` against `forward_ar` token-by-token on 32+ tokens. Every stateful buffer must roll back cleanly, including when `n_reject == 0` (compress/commit) and when `n_reject == block_size - 1`:
   - KV cache `seq_len`
   - GDN recurrent state `S` (copy from per-token history `hist[kept - 1]`)
   - GDN and PLE causal conv states (commit exact `kept` prefix, never overwrite un-committed tail)
   - PLE rolling token context window (`ple_ctx`)
   - DFlash context ring buffer (`_ctx_len` and ingested hidden features: ingest only accepted tokens!)

## 2. Topology and Drafter Compression Rules

- **Replace dead 1D chain tails with `TREE16`:** Profile per-position survival rates first. When chain positions `>= 10` survive `< 5%` of steps, pack a multi-branch tree (`TREE16`, proved dominant in `lean/Water/Speculative/ThroughputWall.lean`) into the same `B = 16` verification batch at identical `ms/step`.
- **Do not over-quantize the drafter (Dead End #79):** `3.0 bpw` Trellis2D (`dflash2-trellis3-m4`, 1.21 GB on Muse, 0.36 GB on Qwen4) matches BF16 acceptance; `2.0 bpw` drops `tau` by ~12% with zero latency win because the 5-layer drafter is bound by shared `lm_head` and attention glue.
- **Free unused `candidate_selector` codebooks** when selector is disabled (saves ~200+ MB VRAM).
- **Separate target-drift vs drafter-bug:** To isolate why `tau` is below published numbers, run the exact same BF16 drafter on (a) quantized target vs (b) BF16 target (or check target Top-1 agreement on the same prompt).

# One engine for every architecture

How the CUDA engine is put together, and what is still written per model.

## The shared parts

| Part | Where | Used by |
|---|---|---|
| Layer list: sizes, norms, position rule, checkpoint names | `water/runtime/decoder_layout.py` | Qwen3, Llama, Mistral, LFM3, Qwen3.5 |
| Forward body, for one token or a chunk of a prompt | `water/runtime/decoder.py`, `kernels/decoder.cu` | the same |
| Attention over the cache: full, sliding, ring | `causal_attention` in `water/kv/flash_decode.py` | every family |
| Experts: one decode for all tokens of an expert | `Trellis2DMoEExperts` in `water/codecs/trellis2d.py`, `group_by_expert` in `water/targets/cuda_load.py` | Qwen4; NemoChonk launches the same kernel itself |
| Gated delta over a prompt | `kernels/decoder.cu` | Qwen3.5, Qwen4 |
| Products with packed weights | `water/codecs`, generated in `water/targets/cuda_synth.py` | every family |
| Compiling and launching kernels | `water/targets/cuda_load.py` | every `.cu` file |
| Capture of the one-token step | `water/runtime/decode_graph.py` | the shared decoder, Qwen4 |
| Prefix reuse, sampling, cancellation | `water/runtime/prefix_session.py` | every family but Muse, and Qwen4 with a drafter |
| Image and video input | `water/serving/media.py` | Qwen3.5, Muse |

A new model whose layers are attention, gated delta, short convolution and gated MLP is a row in the layer
list. A new kind of layer is one mixer with one kernel, sized by `#define`s.

A runner that serves through `PrefixSession` offers `prefill`, `decode_step`, `recurrent_state`, `attention_kv`
and `reset_state`. State that can be cut back by position is `attention_kv`; all other state is copied.

## What is still per model

| Part | Why |
|---|---|
| Muse: forward body and generation loop in `serving/muse.py` and `serving/engine.py` | tree drafting, batches of requests and the packed cache exist only there |
| Qwen4: `models/qwen4_runner.py`, `kernels/qwen4_fast.cu` | hyper-connections, n-gram memory, experts |
| NemoChonk: `models/nemochonk_*.py` | wide residuals, experts, sparse attention |
| Vision towers | transformers modules, run once per image |

Two kernels still come from elsewhere: attention is written in Triton, and products of 32 or more tokens are
unpacked and multiplied by cuBLAS.

## Measured

One request at a time through the server's engine, prompts of 8,000 tokens, no drafter unless named. Raw values, also for
1,000 tokens: `benchmarks/results/engine_families_a10g_l40s.json`.

| Model | GPU | Prompt tok/s | Decode tok/s |
|---|---|---|---|
| Qwen3.5 0.8B `4.0b` | A10G | 18,400 | 301 |
| Qwen4 35B A3B `m1.5d4.0` | A10G | 3,500 | 109 |
| Muse Glimmer 1.5 30B `3.0b`, with its drafter | A10G | 1,700 | 71 |
| NemoChonk Nano 95B `m1.5d4.0` | L40S | 9,100 | 165 |

Not yet run on a GPU: `tests/test_nemochonk_session.py` in its present form, which replays the session's own calls,
and the second turn of the warm-up. The earlier form of the test compared a prompt with the same prompt cut in other
places and failed on NemoChonk with KL 3.3e-2. It could not tell a fault of the session from the change of experts
that rounding causes, so the new form has to pass before prefix reuse on NemoChonk counts as verified.

## Next

1. The generation loop of Muse over the runner interface, so that drafting, batching and the packed cache apply
   to every family. Until then Qwen4 with a drafter reads the whole conversation again on every turn.
2. Sparse attention for Qwen4. Past 2,048 tokens the model was trained with it, and Water runs dense attention.
3. Hyper-connections and experts as mixers of the shared decoder, then Qwen4 and NemoChonk as rows of the list.
4. Output heads other than text, with the first model that needs one.

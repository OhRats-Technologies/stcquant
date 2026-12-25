# One engine for every architecture

What is still written per model in the CUDA engine, and the order to remove it. From reading the code on
2026-12-25; nothing here has been timed unless a number is given.

## What is model specific today

| Problem | Where | Consequence |
|---|---|---|
| Each family has its own forward body, state and fusion code | `serving/muse.py`, `qwen4_runner.py`, `nemochonk_runner.py`, `lfm3_runner.py`, `qwen3_5_runner.py`, `generic_runner.py`, `qwen3_runner.py` | every new model starts at zero, and an improvement reaches one model |
| `WaterEngine.generate_stream` branches on the family | `serving/engine.py`, 47 mentions of `_is_muse`, `generic_runner`, `q4_runner` and model types | speculative decoding, batching, packed KV and quantized cache exist for Muse only |
| PyTorch attention in prefill | `muse.py`, `qwen4_runner.py`, `nemochonk_runner.py`, `dflash2.py` | unfused, needs masks, splits long chunks by hand |
| Prompts read one token at a time | LFM3 and every plain decoder (Qwen3, MiniCPM5) served through `generic_runner.py` | prefill is as slow as decode |
| Silent fallback to `StaticCache`, `torch.compile` and eager transformers layers | `generic_runner.capture_decode_graph` | a broken fast path looks like a slow model |
| Near copies of one kernel with fixed sizes | GDN in `qwen4_fast.cu` (16 and 32 heads, sigmoid) and `qwen3_5_fast.cu` (any heads, SiLU); QKV, norm and RoPE in four files, with head size 128 or 256 | fixes and tuning are repeated |
| Three ways to build kernels | NVRTC in `targets/cuda_load.py`; own copies of it in `trellis2d.py`, `lfm3_kernels.py`, `nemochonk_kernels.py`, `k4v2_cuda.py`; `nvcc` for Qwen4; `g++` for the launcher of `trellis2d.py` | Qwen4 needs the CUDA toolkit |
| Attention kernels in Triton | `serving/flash_decode.py` | a second compiler, and one compile per chunk length and cache size |
| Media | `serving/media.py` covers image and video inputs; the towers are transformers modules | no audio input, and the engine only outputs text |

## Target

A model is data: a list of layers, each a sequence mixer and a channel mixer with their sizes, norms and
position rule. One loader maps checkpoint names to that list. One forward body walks it.

- **Mixers** are kernels synthesized from the sizes, as `targets/cuda_synth.py` already does for the matrix
  products: attention (full, sliding, sparse), gated delta, convolution; gated MLP, MoE. Each takes a chunk of
  tokens, so decode is a chunk of one.
- **State** belongs to the mixer and says whether it can be cut back by position. `PrefixSession` needs only
  that, and is used by NemoChonk and Qwen3.5 now.
- **Heads** turn hidden states into an output: tokens, a class or score for decision models, audio codes for
  speech, or a denoising step for images. Sampling and streaming belong to the head, not to the engine loop.
- **Encoders** turn media into embeddings and positions (`serving/media.py`).
- **Targets**: the same list runs on Metal through `targets/base.py`.

## Order

Each step ships alone and must keep the logits of the models it touches.

1. Chunked prefill for the plain decoder in `generic_runner.py`, by giving its step the chunk form of
   `Qwen35FastDecoder`. Largest gain for the least code: it covers every Qwen3-like model.
2. An own attention kernel, synthesized for head size, group size and window, replacing Triton and the PyTorch
   attention in prefill.
3. One gated delta kernel and one QKV kernel for Qwen3.5, Qwen4 and LFM3, built by `targets/cuda_load.py`. This
   removes `nvcc`.
4. The layer list and the single forward body, first for Qwen3 and Qwen3.5, then LFM3, Qwen4, NemoChonk, Muse.
5. One generation loop over a small runner interface, so that drafting, batching and prefix reuse apply to all.
6. Output heads other than text, with the first model that needs one.

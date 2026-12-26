# Water docs

## Use it

- [Get started](../README.md)
- [Water on a Mac](METAL.md)

## Understand it

- [The paper](../paper/main.pdf) and the [proofs](../lean/Water/README.md)
- [Philosophy](PHILOSOPHY.md)
- [Negative results](DEAD_ENDS.md): ideas that did not work, and why. Read the relevant part before trying one again.

## Work on it

- [One engine for every architecture](notes/engine.md): how the shared decoder is built, and how to add a model
- [Metal notes](notes/metal.md): kernel design, measurements and limits on Apple GPUs
- [NemoChonk kernels](notes/nemochonk_kernels.md): state and next steps
- [Web interface](web/ARCHITECTURE.md): architecture, [pages](web/PAGES.md), [design system](web/DESIGN_SYSTEM.md)
- [Serving benchmarks](../benchmarks/serving/README.md)

## Where things are

| Folder | Content |
|---|---|
| `water/planning` | rate per tensor, memory and speed estimates. The only place for these formulas |
| `water/codecs` | weight codecs, packed formats, the CUDA layers on packed weights |
| `water/kv` | BF16 and packed key/value caches with their attention |
| `water/decoder` | the shared CUDA decoder: layer list, mixers, experts, residuals |
| `water/runtime` | the runner, loading, sessions, sampling, speculative decoding |
| `water/models` | what one family needs outside the decoder: the NemoChonk pack, chat formats, tokenizers |
| `water/metal` | inference on Apple GPUs |
| `water/targets` | kernel generators for CUDA and Metal |
| `water/serving` | the OpenAI-compatible server |

## Open work

1. **Finish the checks of the shared decoder** and the limit for short prompts. What passed and what was not run is in [the engine notes](notes/engine.md#state-2026-12-26).
2. **SealKV comparison.** Run the bit-plane cache under SealKV's protocol and build the fused XOR and popcount attention.
3. **Models larger than GPU memory.** Extend `--cpu-embed` with asynchronous transfers of rarely used weights.
4. **NemoChonk at long context.** Record held-out KL beyond 2,048 tokens against the MXFP4 reference.
5. **Muse Glimmer `2.5b`** for 12 GB cards.
6. **Audio input and output other than text.** The published packs of LFM3 Omni and d1 Omni run as text models.

## Checks

```bash
export PYTHONPATH=.
python tests/test_decoder_cpu.py                      # shared decoder against transformers, no GPU
python tests/test_agents.py --run                     # connecting the coding agents installed here, no GPU
python tests/test_serving_multimodal.py               # image and video input, no GPU
python tests/check_decoder_gpu.py tiny                # every family with random weights, NVIDIA GPU
python tests/check_decoder_gpu.py serve <model dir>   # any model through the server, NVIDIA GPU
python tests/test_water.py                            # codecs and packing, NVIDIA GPU
python -m water.planning.hw_bench --check             # generated kernels, NVIDIA GPU
./scripts/verify_lean.sh                              # proofs
```

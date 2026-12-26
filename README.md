<h1 align="center">Water</h1>

<p align="center">
  Large language models that fit the memory you have.
</p>

<p align="center">
  <a href="https://water.ohrats.party">Website</a> |
  <a href="https://huggingface.co/OhRats">Models</a> |
  <a href="paper/main.pdf">Paper</a> |
  <a href="lean/Water">Proofs</a> |
  <a href="docs/README.md">Docs</a>
</p>

Water compresses a language model to the size you choose and serves it on one GPU. It works out which
weights matter most, gives them more bits, and runs the compressed weights directly, without unpacking
the model first. The server speaks the OpenAI API, so existing tools can use it.

- **Pick a size, not a recipe.** One number trades quality against size for the whole model.
- **Fast on one GPU.** Kernels generated for each bit rate multiply with the compressed weights directly.
- **Made for agents.** One click connects OpenCode and Pi. Requests share cached prompts and run together.
- **Checked.** The rule that divides the bits is [proved](lean/Water), and every model card lists measured quality.

## Get started

```bash
curl -fsSL https://water.ohrats.party/install.sh | sh
water run qwen3.5-4b:4.0b
```

`water run` downloads the model once and serves it on `http://localhost:8000/v1`. The first start compiles kernels for
your GPU and takes longer than the next ones. `water models` lists the other models and their sizes, and `water update`
installs the newest version.

Water runs on Linux with an NVIDIA GPU and on [Macs with Apple silicon](#on-a-mac). The installer needs no `sudo`: it puts
everything into `~/.water`.

### Use it with a coding agent

```bash
water connect opencode    # or: pi
```

This adds the running model to the agent's own settings and prints the command that starts it. Your other providers
and your default model stay as they are, and `--remove` undoes it. The [web interface](#web-interface) has the same as
a button on its Server page.

Anything else that speaks the OpenAI chat API works too: set its base URL to `http://localhost:8000/v1`. Codex and
Claude Code use other APIs, which Water does not serve yet.

### Call it yourself

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

## Models

Each model comes in several sizes. `4.0b` means about four bits per weight and is a good first choice.
Mixture-of-experts models name two rates: `m1.5d4.0` stores experts at 1.5 bits and the rest at 4.

| Model | Input | Sizes |
|---|---|---|
| [Qwen3.5 0.8B](https://huggingface.co/OhRats/Qwen3.5-0.8B-Water), [2B](https://huggingface.co/OhRats/Qwen3.5-2B-Water), [4B](https://huggingface.co/OhRats/Qwen3.5-4B-Water), [9B](https://huggingface.co/OhRats/Qwen3.5-9B-Water) | text, images | `4.0b` to `8.0b`, 9B from `3.0b` |
| [MiniCPM5 2B](https://huggingface.co/OhRats/MiniCPM5-2B-Water) | text | `4.0b` to `8.0b` |
| [LFM3 Omni 2B](https://huggingface.co/OhRats/LFM3-Omni-2B-Water), [d1 Omni 2B](https://huggingface.co/OhRats/d1-Omni-2B-Water) | text | `4.0b` to `8.0b` |
| [Muse Glimmer 1.5 30B](https://huggingface.co/OhRats/Muse-Glimmer-1.5-30B-Water) | text, images, video | `3.0b` to `6.0b` |
| [Qwen4 35B A3B](https://huggingface.co/OhRats/Qwen4-35B-A3B-Water) | text | `m1.5d4.0` to `m4.0d4.0` |
| [NemoChonk Nano 95B](https://huggingface.co/OhRats/NemoChonk-Nano-95B-Water) | text | `m1.5d4.0` to `m4.0d4.0` |

Every model card lists its measured speed, memory and quality. Other models built from the same parts as
Qwen3, Llama, Mistral, LFM3 or Qwen3.5 also run. If a model has a part Water does not support, loading stops
and names it.

Two packs leave some weights in the original checkpoint. Download those files and pass their folder with
`--source-dir`:

- Qwen4 needs its n-gram table, 42 GB on disk that is read a few rows at a time:
  `hf download Qwen/Qwen4-35B-A3B --include "model.safetensors.index.json" --include "model-0000*" --include "model-0001[01]*" --local-dir qwen4-source`
- Muse needs its vision tower for images and video. Without it, Muse answers text only.

Muse and Qwen4 can also guess several tokens at a time with a small second model, passed with `--draft-dir`.
It has to be made for exactly that model: `meta-models/Muse-Glimmer-1.5-30B-assistant` for Muse 1.5 and
`incoai/Qwen4-35B-A3B-DFlash2` for Qwen4. One made for another version runs, but never guesses right.

## On a Mac

Apple silicon has its own kernels, and the installer is the same. Muse Glimmer is the model to run there; it needs
16 GB of memory:

```bash
water run muse-glimmer-1.5-30b:3.0b --context 32768
```

The [Metal guide](docs/METAL.md) has the rest: a drafter that makes it faster, saved prompts, and MiniCPM5 2B as a
chat in the terminal.

## Web interface

Inspect a model, choose a size, compress it and serve it from the browser:

```bash
water ui
```

It opens on `http://127.0.0.1:8080`.

## How it works

1. **Measure.** Water estimates how much an error in each weight matrix would change the model's predictions.
2. **Divide.** One number trades quality against size for all matrices at once, and is adjusted until the
   model fits. The [proofs](lean/Water) cover why this split is the best one.
3. **Compute.** Kernels generated for each bit rate multiply with the compressed weights directly.

## Questions

**Which size should I take?** The largest that leaves room for your context. `4.0b` is a good first choice. Below 3 bits
the answers change noticeably; the model card shows by how much.

**What if the model does not fit?** `--cpu-embed` keeps the token embeddings in main memory. The rest of the weights have
to fit on the GPU.

**Can I run a GGUF file?** No. Water has its own format. Compress the original model with the web interface, or take one
from [Hugging Face](https://huggingface.co/OhRats).

**AMD, Intel or no GPU?** Not supported. Water runs on NVIDIA GPUs and on Apple silicon.

## What is in here

```
water/          the Python package: codecs, planning, runtime, models, serving
kernels/        GPU source code
water_server/   the web interface's server, with its pages in web/
scripts/        serve, pack, evaluate, benchmark and publish
tests/          checks for CPU, NVIDIA and Apple GPUs
lean/           machine-checked proofs
paper/          the paper and its figures
docs/           guides, design notes and ideas that did not work
```

## License

[Apache 2.0](LICENSE). To cite Water, see [CITATION.cff](CITATION.cff).

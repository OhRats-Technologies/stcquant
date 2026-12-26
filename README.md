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
weights matter most and gives them more bits.

- **Pick a size, not a recipe.** One number trades quality against size for the whole model.
- **Fast.** On an RTX 3090, Qwen3.5 9B at 4 bits writes 100 tokens per second, against 41 uncompressed.
- **Made for agents.** One click connects OpenCode and Pi. Requests share cached prompts and run together.
- **Checked.** The rule that divides the bits is [proved](lean/Water), and every model card lists measured quality.

## Get started

```bash
curl -fsSL https://water.ohrats.party/install.sh | sh
water start qwen3.5-4b:4.0b
```

This downloads the model and serves it in the background on `http://localhost:8000/v1`.

| Command | |
|---|---|
| `water status` | what is running |
| `water stop` | stop it |
| `water models` | the other models and their sizes |
| `water run` | like `start`, in this terminal until Ctrl+C |
| `water update` | install the newest version |

You need Linux with an NVIDIA GPU, or a Mac with Apple silicon and 16 GB of memory. Macs run Muse Glimmer so far:
`water start muse-glimmer-1.5-30b:3.6b --context 32768`.

### Use it with a coding agent

```bash
water connect opencode    # or: pi
```

This adds the running model to the agent's own settings and prints the command that starts it. Your other providers
and your default model stay as they are, and `--remove` undoes it. The [web interface](#web-interface) has the same as
a button on its Server page.

For other tools, set the base URL to `http://localhost:8000/v1`. Codex and Claude Code are not supported yet.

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
| [Qwen4 35B A3B](https://huggingface.co/OhRats/Qwen4-35B-A3B-Water) | text, images | `m1.5d4.0` to `m4.0d4.0` |
| [NemoChonk Nano 95B](https://huggingface.co/OhRats/NemoChonk-Nano-95B-Water) | text | `m1.5d4.0` to `m4.0d4.0` |

[Benchmarks](https://water.ohrats.party/benchmarks/) compares their speed and quality. Qwen4 also downloads a 42 GB table
that it reads from disk.

## Web interface

Inspect a model, choose a size, compress it and serve it from the browser:

```bash
water ui
```

## Questions

**Which size should I take?** The largest that leaves room for your context. `4.0b` is a good first choice. Below 3 bits
the answers change noticeably; the model card shows by how much.

**What if the model does not fit?** Take a smaller size, or add `--cpu-embed` to keep the token embeddings in main memory.

**Can I run a GGUF file?** No. Water has its own format. Compress the original model with the web interface, or take one
from [Hugging Face](https://huggingface.co/OhRats).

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

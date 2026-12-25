# Water on a Mac

You need an Apple silicon Mac, the Xcode command line tools (`xcode-select --install`) and
[uv](https://docs.astral.sh/uv/).

## Set up

```bash
D=~/.cache/ohrats-water/metal-dev
uv venv --python 3.12 $D/venv
uv pip install --python $D/venv/bin/python torch numpy scipy safetensors transformers mlx mlx-lm
export PYTHONPATH=. PY=$D/venv/bin/python
$PY scripts/setup_metal_dev.py --dir $D     # downloads MiniCPM5 2B and an MLX copy to compare with
```

## Chat with MiniCPM5 2B

```bash
$PY scripts/chat_metal.py --pack-dir $D/dl_pack/4.0b
```

`--prompt "..."` answers one question and exits. The first run measures which launch sizes suit your GPU.

## Serve Muse Glimmer 30B

This needs 16 GB of memory. Download the model and its drafter, which guesses several tokens ahead:

```bash
hf download OhRats/Muse-Glimmer-1.5-30B-Water --include "3.0b/*" --local-dir $D/muse
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir $D/muse/draft_bf16
$PY scripts/pack/pack_drafter_metal.py --model-dir $D/muse/draft_bf16 --rate 3 --out $D/muse/draft_3.0b
$PY scripts/serve_metal.py --pack-dir $D/muse/3.0b --drafter $D/muse/draft_3.0b --context 32768 --port 8017
```

The server speaks the OpenAI API on `http://127.0.0.1:8017/v1`. Long prompts are slow to read on a laptop, so
start with a small context. `--cache-dir` keeps read prompts on disk for the next start.

Speeds, limits, an opencode configuration and the kernel design are in the [engineering notes](notes/metal.md).

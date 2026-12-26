#!/usr/bin/env python3
"""Write site/index.html and site/benchmarks/index.html from benchmarks/results: python scripts/publish/build_site.py

Every number on the site comes from here. Only published packs appear, and a speed only if it was measured on the
kernels that serve.
"""

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results"
SITE = ROOT / "site"
GITHUB = "https://github.com/OhRats-Technologies/water"
GIB = 1.073741824

# Published size -> name of the measurement. Dense packs of several models were measured under working names.
EVERETT = {"4.0b": "everett-high", "5.0b": "everett-5.0b", "6.0b": "everett-6.0b", "8.0b": "everett-8.0b"}
QWEN = {s: f"Water-{s}" for s in EVERETT}
MOE = {s: s for s in ("m1.5d4.0", "m2.0d4.0", "m3.0d4.0", "m4.0d4.0")}
MODELS = [
    ("Qwen3.5 0.8B", "Qwen3.5-0.8B", "qwen3_5_0.8b", QWEN),
    ("Qwen3.5 2B", "Qwen3.5-2B", "qwen3_5_2b", QWEN),
    ("Qwen3.5 4B", "Qwen3.5-4B", "qwen3_5_4b", QWEN),
    ("Qwen3.5 9B", "Qwen3.5-9B", "qwen3_5_9b", {"3.0b": "everett-mid", **EVERETT}),
    ("MiniCPM5 2B", "MiniCPM5-2B", "minicpm5_2b", EVERETT),
    ("LFM3 Omni 2B", "LFM3-Omni-2B", "lfm3_omni_2b", EVERETT),
    ("d1 Omni 2B", "d1-Omni-2B", "d1_omni_2b", EVERETT),
    ("Muse Glimmer 1.5 30B", "Muse-Glimmer-1.5-30B", "muse_glimmer_1_5",
     {"3.0b": "everett-mid", "3.9b": "everett-14.5g", "5.0b": "everett-18.0g", "6.0b": "everett-21.0g"}),
    ("Qwen4 35B A3B", "Qwen4-35B-A3B", "qwen4_35b_a3b", MOE),
    ("NemoChonk Nano 95B", "NemoChonk-Nano-95B", "nemochonk_nano_95b", MOE),
]
OLD_PATHS = ("static_cache_graph", "cpu_embed_eager_kv")  # slower ways of running that no longer exist
HERO = [("Qwen3.5 4B", "4.0b"), ("Qwen3.5 9B", "4.0b"), ("Qwen4 35B A3B", "m1.5d4.0"), ("Muse Glimmer 1.5 30B", "3.0b")]


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def packs() -> list:
    rows = []
    for title, repo, file, names in MODELS:
        data = load(f"{file}_calibration")
        original = data.get("bf16") or {}
        for size, name in names.items():
            found = [p for p in data["packs"] if p["name"] == name or p["name"].endswith(f"-{name}")]
            if len(found) != 1:
                raise SystemExit(f"{file}: {len(found)} measurements end in {name!r}")
            pack = found[0]
            speed = None if pack.get("decode_backend") in OLD_PATHS else pack.get("meas_tok_s")
            rows.append({
                "title": title, "repo": f"https://huggingface.co/OhRats/{repo}-Water", "size": size,
                "gb": pack["disk_gib"] * GIB, "top1": pack["top1_pct"], "kl": pack["meas_kl_nats"],
                "speed": speed, "original": original.get("tok_s"),
            })
    return rows


def cell(value, form: str) -> str:
    return "" if value is None else format(value, form)


def table(head: list, rows: list) -> str:
    def line(tag: str, cells: list) -> str:
        return "<tr>" + "".join(f'<{tag}{"" if i == 0 else " class=n"}>{c}</{tag}>' for i, c in enumerate(cells)) + "</tr>"

    body = "\n".join(line("td", r) for r in rows)
    return f'<div class="scroll"><table>\n<thead>{line("th", head)}</thead>\n<tbody>\n{body}\n</tbody></table></div>'


def quality(rows: list) -> str:
    out, last = [], None
    for r in rows:
        name = "" if r["title"] == last else f'<a href="{r["repo"]}">{escape(r["title"])}</a>'
        last = r["title"]
        out.append([name, r["size"], cell(r["gb"], ".1f"), cell(r["top1"], ".1f"), cell(r["kl"], ".3f"), cell(r["speed"], ".0f")])
    return table(["Model", "Size", "GB", "Same next word, %", "KL", "Tokens/s"], out)


def against_original(rows: list) -> str:
    chosen = [r for r in rows if r["size"] == "4.0b" and r["original"]]
    return table(
        ["Model at 4.0b", "Original, tokens/s", "Water, tokens/s", "Ratio"],
        [[escape(r["title"]), cell(r["original"], ".0f"), cell(r["speed"], ".0f"), f'{r["speed"] / r["original"]:.1f}x'] for r in chosen],
    )


def together() -> str:
    data = load("batch_and_short_prompts_l4")["batch_step"]
    models = {"Muse Glimmer 1.5 30B, 3.0b": "Muse-Glimmer-1.5-30B-Water/3.0b", "MiniCPM5 2B, 4.0b": "MiniCPM5-2B-Water/4.0b"}
    steps = {t: {r["requests"]: r["graph_ms"] for r in data[k] if r["past"] == 200} for t, k in models.items()}
    counts = [n for n in (1, 2, 4, 8, 16) if all(n in s for s in steps.values())]
    return table(["Requests", *steps], [[str(n), *(f"{n * 1000 / s[n]:.0f}" for s in steps.values())] for n in counts])


def prompts() -> str:
    data = load("engine_families_a10g_l40s")
    runs = [("Qwen4 35B A3B, m1.5d4.0", "A10G", data["a10g"]["qwen4_m1.5d4.0"]), ("Qwen3.5 0.8B, 4.0b", "A10G", data["a10g"]["qwen3.5_0.8b_4.0b"]),
            ("NemoChonk Nano 95B, m1.5d4.0", "L40S", data["l40s"]["nemochonk_m1.5d4.0"])]

    def mean(values: list) -> str:
        return f"{sum(values) / len(values):,.0f}"

    rows = [[name, gpu, mean(r["prompt_tok_s"]), mean(r["decode_tok_s"])] for name, gpu, at in runs for r in at if r["tokens"] == 8000]
    return table(["Model", "GPU", "Reading, tokens/s", "Writing, tokens/s"], rows)


STYLE = """
        .install { display: grid; gap: 0.6rem; margin: 1.5rem 0; }
        .hero-links { display: flex; flex-wrap: wrap; gap: 0.75rem 1.4rem; font-family: var(--or-font-mono); font-size: 0.8rem; }
        .hero-links a, .page a { border-bottom: 1px solid var(--or-border); }
        .hero-links a:hover, .page a:hover { color: var(--or-accent); border-color: var(--or-accent); }
        .page { max-width: 860px; margin: 0 auto; padding: 4rem 1.5rem; display: grid; gap: 3.5rem; }
        .page section { display: grid; gap: 1rem; min-width: 0; }
        .page h1 { font-size: clamp(2rem, 5vw, 3rem); }
        .page p, .page li { max-width: var(--or-measure); color: var(--or-text-muted); }
        .page ul { padding-left: 1.2rem; display: grid; gap: 0.4rem; }
        .scroll { overflow-x: auto; }
        table { width: 100%; border-collapse: collapse; font-size: 0.9rem; font-variant-numeric: tabular-nums; }
        th, td { padding: 0.5rem 0.75rem 0.5rem 0; text-align: left; white-space: nowrap; }
        th { font-weight: 600; border-bottom: 1px solid var(--or-border); }
        td { border-bottom: 1px solid var(--or-grid); }
        .n { text-align: right; padding-left: 0.75rem; }
        .fits { display: grid; gap: 1rem; align-content: center; min-width: 0; }
        .fits p { font-size: 0.85rem; color: var(--or-text-muted); }
"""


def page(path: str, title: str, description: str, main: str) -> None:
    shell = (Path(__file__).parent / "site_shell.html").read_text(encoding="utf-8")
    url = f"https://water.ohrats.party/{path}"
    for key, value in {"TITLE": title, "DESCRIPTION": description, "URL": url, "STYLE": STYLE, "MAIN": main}.items():
        shell = shell.replace("{{" + key + "}}", value)
    out = SITE / path / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(shell, encoding="utf-8")
    print(out.relative_to(ROOT))


def command(text: str) -> str:
    return (f'<div class="or-copy-field"><span class="or-copy-prefix">$</span><code>{escape(text)}</code>'
            '<button class="or-copy-button" aria-label="Copy command"><span class="or-copy-icon" aria-hidden="true"></span></button></div>')


def main() -> None:
    rows = packs()
    by_name = {(r["title"], r["size"]): r for r in rows}
    fits = table(["Model", "GB", "Tokens/s"], [[escape(t), cell(by_name[t, s]["gb"], ".1f"), cell(by_name[t, s]["speed"], ".0f")] for t, s in HERO])
    home = f"""<main class="or-hero">
        <div class="ohrats-grid"></div>
        <div class="or-hero-inner">
            <div class="or-hero-copy">
                <h1>Large models on the GPU you have.</h1>
                <p class="or-hero-lede">Water compresses a language model to the size you choose and runs it on one NVIDIA GPU or a Mac. Then it connects to your coding agent.</p>
                <div class="install">
                    {command("curl -fsSL https://water.ohrats.party/install.sh | sh")}
                    {command("water start qwen3.5-4b:4.0b")}
                    {command("water connect opencode")}
                </div>
                <div class="hero-links">
                    <a href="/benchmarks/">Benchmarks</a>
                    <a href="https://huggingface.co/OhRats">Models</a>
                    <a href="https://ohrats.party/blog/water">How it works</a>
                    <a href="{GITHUB}">GitHub</a>
                </div>
            </div>
            <div class="or-hero-visual fits">
                {fits}
                <p>Size of the compressed model, and speed for one request on an RTX 3090 with 24 GB. <a href="/benchmarks/">All sizes and models</a></p>
            </div>
        </div>
    </main>"""
    page("", "Water: large models on the GPU you have",
         "Compress a language model to the size you choose, run it on one NVIDIA GPU or a Mac, and connect it to your coding agent.", home)

    bench = f"""<main class="page">
        <section>
            <h1>Benchmarks</h1>
            <p>What each published model costs in memory, how fast it runs, and how much of the original is left.</p>
        </section>
        <section>
            <h2>Size, quality and speed</h2>
            <p>"Same next word" is how often the compressed model's first choice is also the original's. KL measures how far its predictions moved; 0 is identical. Speed is one request on an RTX 3090.</p>
            {quality(rows)}
            <p>An empty speed was not measured on the current kernels, or the model does not fit on that GPU. Muse Glimmer at 5.0b and 6.0b downloads 3.8 GB more than shown, for images and video. Qwen4 also reads a 42 GB table from disk.</p>
        </section>
        <section>
            <h2>Against the original</h2>
            <p>Smaller weights are read faster, which helps most when the model is large for the GPU. RTX 3090, for the models whose original fits.</p>
            {against_original(rows)}
        </section>
        <section>
            <h2>Several requests at once</h2>
            <p>Tokens per second of all requests together, on an L4 with 24 GB.</p>
            {together()}
        </section>
        <section>
            <h2>Long prompts</h2>
            <p>With 8,000 tokens of context, through the server.</p>
            {prompts()}
        </section>
        <section>
            <h2>How this was measured</h2>
            <ul>
                <li>Quality uses held-out WikiText-2 text: 4,088 tokens for models up to 9B, 2,046 for the larger ones. It compares every prediction with the original model's.</li>
                <li>It measures predictions. It is not a score on tasks such as coding or maths.</li>
                <li>Speeds are without a drafter. The raw results are <a href="{GITHUB}/tree/main/benchmarks/results">on GitHub</a>, and this page is generated from them.</li>
            </ul>
        </section>
    </main>"""
    page("benchmarks", "Benchmarks | Water", "Size, quality and speed of every published Water model.", bench)


if __name__ == "__main__":
    main()

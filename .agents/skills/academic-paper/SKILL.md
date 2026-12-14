---
name: academic-paper
description: Write or revise the SS-TCQ paper (paper/main.tex) as a mathematics paper. Use whenever editing main.tex, the abstract, theorems, or appendix, or when adding any result, number, or claim to the paper.
license: MIT
---

# Academic Paper Writing (OPQuant)

The paper is a mathematics paper, not a repository tour. It must read
correctly to a reader who has never seen the codebase.

## Hard rules

1. **No codebase references in `paper/main.tex`.** Never mention:
   Lean (or any proof assistant), theorem names in code style
   (`\texttt{some_theorem_name}`), file paths, module names, script
   names, `.md`/`.py`/`.sh` files, build commands, or counts of
   formalised theorems. Verification status lives in `AGENTS.md` and
   `README.md`, never in the paper.
2. **Cite results inside the paper by number.** Refer to
   Theorem/Lemma/Equation labels (`Theorem~\ref{...}`), never to
   internal identifiers. Every displayed claim needs either a numbered
   statement in the paper or a proof sketch in the appendix.
3. **Numbers only from `benchmarks/results/*.json`.** Every quantitative
   claim in text, tables, and captions must be traceable to a results
   JSON. Regenerate the JSON first, then update the paper. Run-to-run
   noise must be stated where it matters.
4. **Failed experiments do not belong in the paper.** Dead ends go to
   `docs/DEAD_ENDS.md`. In the paper, at most one compact sentence
   names an obstructed variant and its proved cause. No tables of
   failures, no lists of discarded heuristics.
5. **Prefer cuts.** Target: no page-count growth from additions. When
   adding a result, remove or compress an equal amount of prose
   elsewhere (intro bullets, prior work, encoding steps). Current
   budget: 8 pages.
6. **Constants discipline.** A constant appears in the paper only if it
   is proved optimal, quantified over by its theorem, architecture-given
   (dimensions, budgets), or an explicitly declared operating choice
   with its tradeoff stated. Hidden defaults are not paper material.
7. **Build check before landing any paper change:**
   `cd paper && latexmk -pdf -interaction=nonstopmode main.tex`, then
   confirm page count, zero undefined references, and no new overfull
   boxes. Commit `main.tex` and `main.pdf` together in one commit.

## Section map (what belongs where)

- **Abstract** (150–200 words, calm and authoritative):
  1. **Problem & gap** (1–2 sentences): what problem we solve and the structural limitation of prior approaches (mechanistic, not numeric).
  2. **Method** (2 sentences): the core construction and how it resolves both limits.
  3. **Theory anchor** (1 sentence, at most 1 surgical number): closeness to the information-theoretic bound (e.g. within `+0.086 dB` of the finite-$D$ spherical-cap lower bound).
  4. **Empirical takeaway** (1–2 calm sentences, zero number diarrhea): state clearly where the method outperforms prior baselines (retrieval, KV-cache quality, GPU decode faster than FP16) without listing parenthetical baseline names, `"up to Xx"` hype, or reciting table cells. Detailed numbers belong in Figures and Tables, not the Abstract.
- **Introduction**: formalise the problem (rate, distortion, constraints);
  the gap-factorisation equation that organises the paper; contributions
  as numbered claims, each pointing at its section. No numbers here that
  are not defined in the experiments section.
- **Prior Work**: grouped by mechanism, each class credited fairly with
  what it achieves and the one structural limitation we address. No
  strawmen: state prior constants only as proved/published values.
- **Theory sections**: definitions, theorems with equality conditions,
  proof sketches in appendix. Claims about practice (measured factors)
  belong in Experiments, labelled as measurements.
- **Experiments**: setup first (models, data, budgets, baseline
  definitions, metric definitions, hardware), then results at matched
  budgets, then noise/regeneration notes. Every table column defined
  before first use. Ablations that failed go to `docs/DEAD_ENDS.md`,
  with at most one sentence in the paper. Internal variants of the
  proposed method (inferior configurations, earlier internal designs)
  are **not baselines**: once the relevant optimality theorem is stated,
  real-data tracks present only the deployed configuration against
  published baselines at matched budgets. Parameter sweeps that verify
  a theorem's prediction (e.g. the Track-1 state-count law) are
  verification, not ablation, and may remain.
- **Conclusion**: what is proved, what is measured, what remains open
  (named factors, not vague future work). No new numbers.
- **Appendix**: proof sketches and notation. No inventories of code,
  modules, or verification status.

## Style

- Concise, objective prose. No emojis. No em dashes in favour of
  commas or colons where the house style forbids them (see AGENTS.md
  pitfall 6).
- Separate measured results from proved bounds. Label estimates as
  estimates and model-based numbers as model-based.
- Theorem boxes state the mathematical content only: assumptions,
  conclusion, equality conditions. Proof sketches go in the appendix.
- Model and dataset names are plain text; algorithm names (FWHT, TCQ)
  are text, not code formatting.
## Visual, Readability & Structural Polish Rules (Learned Standards)

8. **Never occlude data or tails with legends or annotations:**
   - Place figure legends in genuinely empty whitespace (e.g. `upper left`, `upper right`, or outside/above the plot) and visually inspect the rendered PNG/PDF before committing. Never let a legend box cover a distribution tail, curve, or marker.
9. **No number slop or math slop in the Abstract or main prose:**
   - Open the Abstract directly with `"We introduce <Method>, ..."` in plain language. Explain the problem, gap, and core idea simply without overwhelming the reader.
   - Keep the Abstract to 2–3 high-level contextualized takeaways; do not recite every table cell in prose. Let figures and tables carry granular numbers.
10. **Consistent method naming (avoid raw set symbols in prose/tables/legends):**
    - Use the method name (`STCQuant`) consistently in prose, captions, tables, and figure legends. Reserve mathematical set notation (`\mathcal{C}^*`) strictly for formal definitions, theorems, and appendix proofs.
11. **Clean Theory vs. Systems separation & spacious Appendix:**
    - Keep the main theory sections intuitive (explain *why* each mechanism exists before writing the equation) with clean Lemma boxes; move heavy derivations, bit-level tap formulas, and full proofs into a spacious `\onecolumn` Appendix (one clear subsection per Theorem/Lemma).
    - Separate GPU systems/kernel architecture into its own concise subsection rather than interleaving hardware constants (`Q, B, L`, byte layouts) inside core coding theory.
12. **Page 1 fit & layout audit:**
    - Visually verify Page 1 so Title + Authors + Abstract + Hero Figure + Main Theorem fit cleanly on Page 1 with zero lines spilling onto Page 2, verify zero orphan 2–3 line spills at the end of References before the Appendix, and verify zero duplicate QED boxes in the Appendix.
13. **No repeated branding or defensive negatives:**
    - State each structural property (lookup-table-free, uncalibrated, single-pass, etc.) once where it belongs. Never repeat `"zero extra bits"`, `"zero-LUT"`, or `"zero calibration"` as a catchphrase across sections.
    - Prefer direct positive statements over defensive negatives (`"without X"`, `"rather than Y"`, `"with no Viterbi search"`) whenever omitting the negative loses no mathematical meaning.
14. **Strict academic register:**
    - Never use informal or marketing phrasing such as `"head-to-head"`, `"warm clocks"`, `"idle"`, `"beats"`, `"hits"`, or overuse `"certified"`. Use `"direct comparison"`, `"outperforms"`, `"achieves"`, `"matches"`, and `"exact"` / `"$(1+\delta)$-optimal"`.
    - Keep benchmark measurements strictly inside Section 5 (Experiments); never drop stray benchmark numbers into Method prose.
15. **Figure locality, intuition, and zero clutter:**
    - Motivate mechanisms visually and intuitively (explain *why* a reader would arrive at the idea before introducing equations).
    - Prefer standalone single-column figures placed inline right next to their paragraph over wide multi-panel floats that drift onto other pages.
    - Omit redundant titles inside figures when the LaTeX caption already names the figure. Strip redundant inline coordinates, method config tags (`L=9`, `S=64`, `+s_ip`), and promotional `up to Xx` multipliers from legends and captions.
16. **Clean table hierarchy:**
    - Highlight our method's rows with a subtle light tint (`\rowcolor` / `\cellcolor`) and bold method name; bold **only** the best number per metric column (never bold an entire row).
    - Do not include uncompared single-method rows inside a multi-baseline comparison table.

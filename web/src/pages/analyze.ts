import { esc, info } from "../components/ui";
import { loadAnalyzeReport, store, triggerRender } from "../state/store";

function renderPareto(rep: any): string {
  const pts: any[] = rep?.pareto || [];
  if (pts.length === 0) return `<div class="muted mono">No Pareto points available.</div>`;

  const W = 680;
  const H = 280;
  const padL = 62;
  const padR = 28;
  const padT = 20;
  const padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxX = Math.max(40, ...pts.map((p) => p.size_gb)) * 1.05;
  const yVal = (kl: number) => (store.paretoLogY ? Math.log10(Math.max(kl, 0.005)) : kl);
  const yMin = store.paretoLogY ? Math.log10(0.005) : 0;
  const yMax = store.paretoLogY ? Math.log10(0.5) : Math.max(0.42, ...pts.map((p) => (Number(p.kl) || 0) * 1.1));

  const sx = (gb: number) => padL + (gb / maxX) * plotW;
  const sy = (kl: number) => padT + plotH - ((yVal(kl) - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

  const yTicks = store.paretoLogY ? [0.01, 0.03, 0.1, 0.3] : [0, 0.1, 0.2, 0.3, 0.4];
  const xTicks = [0, 10, 20, 30, 40];

  // Ideal Gaussian reference curve (approx 0.72x of measured KL across frontier)
  const idealPts = pts
    .slice()
    .sort((a, b) => a.size_gb - b.size_gb)
    .map((p) => `${sx(p.size_gb).toFixed(1)},${sy(p.kl * 0.72).toFixed(1)}`)
    .join(" ");

  const sorted = pts.slice().sort((a, b) => a.size_gb - b.size_gb);
  const hov = store.paretoHoverIdx >= 0 ? sorted[store.paretoHoverIdx] : sorted[1] || sorted[0];

  // Greedy collision-free label placement
  const placed: { x: number; y: number }[] = [];
  const labelSvg = sorted
    .map((p, idx) => {
      const cx = sx(p.size_gb);
      const cy = sy(p.kl);
      let lx = cx + 8;
      let ly = cy - 8;
      if (placed.some((q) => Math.abs(q.x - lx) < 88 && Math.abs(q.y - ly) < 15)) {
        ly = cy + 16;
      }
      if (placed.some((q) => Math.abs(q.x - lx) < 88 && Math.abs(q.y - ly) < 15)) {
        lx = cx - 92;
        ly = cy - 10;
      }
      placed.push({ x: lx, y: ly });
      const active = idx === store.paretoHoverIdx;
      return `
        <g data-pidx="${idx}" style="cursor:pointer;">
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${active ? 6 : 4.5}" fill="${p.source === "live_eval" ? "var(--or-positive)" : "var(--or-accent)"}" />
          <text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" font-size="10.5" fill="var(--or-text)" font-family="var(--or-font-mono)">${esc(p.name)}</text>
        </g>`;
    })
    .join("");

  return `
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:10px;">
      <div style="display:flex;align-items:center;gap:8px;">
        <strong>Size vs. Matched KL Divergence</strong>
        ${info("Measures output distribution shift vs BF16 in nats (lower is better). Below 0.05 is near-lossless; above 0.25 degrades coding and math reliability.")}
      </div>
      <div style="display:flex;align-items:center;gap:14px;font-family:var(--or-font-mono);font-size:11px;">
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="p-logy" type="checkbox" ${store.paretoLogY ? "checked" : ""} /> Log Y</label>
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="p-ideal" type="checkbox" ${store.paretoIdeal ? "checked" : ""} /> Ideal Codec Ceiling</label>
      </div>
    </div>

    <div class="mono" style="font-size:11.5px;padding:7px 0;border-top:1px solid var(--or-border-soft);border-bottom:1px solid var(--or-border-soft);margin-bottom:12px;display:flex;gap:18px;flex-wrap:wrap;">
      <span><strong>${esc(hov.name)}</strong></span>
      <span>Size: ${hov.size_gb.toFixed(2)} GiB</span>
      <span>KL: ${hov.kl.toFixed(4)} nats</span>
      <span>Top-1: ${hov.top1.toFixed(1)}%</span>
      <span class="muted">${esc(hov.recipe)} (${esc(hov.source)})</span>
    </div>

    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:780px;height:auto;display:block;margin-bottom:20px;">
      ${yTicks
        .map((t) => {
          const y = sy(t);
          return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--or-border-soft)" stroke-dasharray="3 3" />
                  <text x="${padL - 8}" y="${(y + 3).toFixed(1)}" font-size="10" text-anchor="end" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${t}</text>`;
        })
        .join("")}
      ${xTicks
        .map((t) => {
          const x = sx(t);
          return `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--or-border-soft)" stroke-dasharray="3 3" />
                  <text x="${x.toFixed(1)}" y="${H - 20}" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${t}G</text>`;
        })
        .join("")}
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--or-border)" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="var(--or-border)" />
      ${store.paretoIdeal ? `<polyline fill="none" stroke="var(--or-text-muted)" stroke-width="1.2" stroke-dasharray="5 4" points="${idealPts}" />` : ""}
      <polyline fill="none" stroke="var(--or-accent)" stroke-width="1.8" points="${sorted.map((p) => `${sx(p.size_gb).toFixed(1)},${sy(p.kl).toFixed(1)}`).join(" ")}" />
      ${labelSvg}
      <text x="${padL + plotW / 2}" y="${H - 4}" font-size="10.5" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">Checkpoint Size (GiB)</text>
    </svg>

    <table class="data-table">
      <thead><tr><th>Run</th><th>Size</th><th>Matched KL</th><th>Top-1</th><th>Recipe</th><th>Source</th></tr></thead>
      <tbody>
        ${sorted
          .map(
            (p) => `<tr><td>${esc(p.name)}</td><td>${p.size_gb.toFixed(2)} GiB</td><td>${p.kl.toFixed(4)}</td><td>${p.top1.toFixed(1)}%</td><td>${esc(p.recipe)}</td><td class="muted">${esc(p.source)}</td></tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderAnatomy(rep: any): string {
  const tensors: any[] = rep?.tensors || [];
  if (tensors.length === 0) return `<div class="muted mono">No tensor statistics available for this checkpoint.</div>`;

  const families = Array.from(new Set(tensors.map((t) => t.family))).sort();
  const layers = Array.from(new Set(tensors.filter((t) => t.layer >= 0).map((t) => t.layer))).sort((a, b) => a - b);
  const map = new Map<string, any>();
  for (const t of tensors) {
    if (t.layer < 0) continue;
    const key = `${t.layer}:${t.family}`;
    if (!map.has(key)) map.set(key, t);
  }

  const metric = store.anatomyMetric;
  const colorFor = (t: any) => {
    if (!t) return "transparent";
    if (metric === "rate_bpw") {
      const f = Math.min(1, Math.max(0, (t.rate_bpw - 2.0) / 2.5));
      return `rgba(201, 91, 43, ${(0.18 + f * 0.72).toFixed(2)})`;
    }
    if (metric === "db_above_ideal") {
      const f = Math.min(1, Math.max(0, t.db_above_ideal / 3.0));
      return `rgba(201, 91, 43, ${(0.15 + f * 0.8).toFixed(2)})`;
    }
    const f = Math.min(1, Math.max(0, t.rel_mse / 0.04));
    return `rgba(201, 91, 43, ${(0.15 + f * 0.8).toFixed(2)})`;
  };

  const cellW = 14;
  const cellH = 18;
  const padL = 96;
  const padT = 22;
  const svgW = padL + Math.max(layers.length, 1) * (cellW + 2) + 12;
  const svgH = padT + families.length * (cellH + 2) + 12;
  const sel = store.selectedTensor;

  return `
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
      <div style="display:flex;align-items:center;gap:8px;">
        <strong>Layer × Projection Anatomy</strong>
        ${info("Inspect per-layer quantization distortion and rate allocation. Click any cell to view tensor details.")}
        <span class="mono muted" style="font-size:11px;">(${esc(rep.source)})</span>
      </div>
      <select id="a-metric" style="width:210px;">
        <option value="db_above_ideal" ${metric === "db_above_ideal" ? "selected" : ""}>dB above ideal codec</option>
        <option value="rate_bpw" ${metric === "rate_bpw" ? "selected" : ""}>Allocated rate (bpw)</option>
        <option value="rel_mse" ${metric === "rel_mse" ? "selected" : ""}>Relative MSE</option>
      </select>
    </div>

    <div class="heatmap-wrap">
      <div class="heatmap-grid">
        <svg width="${svgW}" height="${svgH}" style="display:block;">
          ${layers
            .map((l, li) =>
              li % 5 === 0
                ? `<text x="${padL + li * (cellW + 2) + cellW / 2}" y="14" font-size="9.5" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">L${l}</text>`
                : ""
            )
            .join("")}
          ${families
            .map((fam, fi) => {
              const y = padT + fi * (cellH + 2);
              return `
                <text x="${padL - 8}" y="${y + 13}" font-size="10.5" text-anchor="end" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${esc(fam)}</text>
                ${layers
                  .map((l, li) => {
                    const t = map.get(`${l}:${fam}`);
                    if (!t) return "";
                    const x = padL + li * (cellW + 2);
                    return `<rect class="hm-cell" data-tkey="${esc(t.name)}" x="${x}" y="${y}" width="${cellW}" height="${cellH}" fill="${colorFor(t)}" stroke="var(--or-border-soft)" stroke-width="0.5"><title>${esc(t.name)}: ${t.rate_bpw} bpw, +${t.db_above_ideal} dB</title></rect>`;
                  })
                  .join("")}`;
            })
            .join("")}
        </svg>
      </div>

      <div style="border-left:1px solid var(--or-border-soft);padding-left:20px;">
        <div class="section-head" style="margin-bottom:8px;">Tensor Inspector</div>
        ${
          !sel
            ? `<div class="muted mono" style="font-size:11.5px;">Click a cell in the matrix to inspect its parameters.</div>`
            : `
          <table class="kv-table">
            <tr><th style="width:110px;">Name</th><td>${esc(sel.name)}</td></tr>
            <tr><th>Layer</th><td>${sel.layer}</td></tr>
            <tr><th>Family</th><td>${esc(sel.family)}</td></tr>
            <tr><th>Rate</th><td>${sel.rate_bpw} bpw</td></tr>
            <tr><th>Rel MSE</th><td>${sel.rel_mse}</td></tr>
            <tr><th>Ideal MSE</th><td>${sel.ideal_mse}</td></tr>
            <tr><th>Gap</th><td>+${sel.db_above_ideal} dB</td></tr>
          </table>`
        }
      </div>
    </div>
  `;
}

function renderBudget(rep: any): string {
  const comps: Record<string, number> = rep?.bytes_by_component || {};
  const entries = Object.entries(comps).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((acc, [, v]) => acc + v, 0) || 1;
  return `
    <div style="max-width:720px;">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
        <strong>Byte Budget Breakdown</strong>
        ${info("Total checkpoint storage split across routed experts, dense trunk, embeddings/PLE, and metadata.")}
      </div>
      <div style="display:flex;height:14px;width:100%;border:1px solid var(--or-border);margin-bottom:18px;">
        ${entries
          .map(
            ([k, v], i) =>
              `<div title="${esc(k)}" style="width:${((v / total) * 100).toFixed(2)}%;background:var(--or-accent);opacity:${(1 - i * 0.22).toFixed(2)};"></div>`
          )
          .join("")}
      </div>
      <table class="data-table">
        <thead><tr><th>Component</th><th>Size</th><th>Share</th></tr></thead>
        <tbody>
          ${entries
            .map(
              ([k, v]) =>
                `<tr><td>${esc(k)}</td><td>${(v / 1024 ** 3).toFixed(2)} GiB</td><td>${((v / total) * 100).toFixed(1)}%</td></tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

function renderRuntime(rep: any): string {
  const rt = rep?.runtime;
  if (!rt) return `<div class="muted mono">No runtime profile available.</div>`;
  const bd: { label: string; ms: number }[] = rt.breakdown || [];
  const totalMs = bd.reduce((a, b) => a + b.ms, 0) || 1;
  const surv: number[] = rt.survival || [];

  return `
    <div class="quant-split">
      <div>
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
          <strong>Decode Kernel Latency (${totalMs.toFixed(2)} ms CUDA)</strong>
          ${info("Per-step GPU time measured for B=8 speculative verification on this host.")}
        </div>
        <div class="mono muted" style="font-size:11px;margin-bottom:14px;">Source: ${esc(rt.source)} · Live: ${rt.tok_s} tok/s · Step: ${rt.step_ms} ms</div>
        ${bd
          .map(
            (b) => `
          <div style="margin-bottom:10px;">
            <div class="mono" style="font-size:11.5px;display:flex;justify-content:space-between;"><span>${esc(b.label)}</span><span>${b.ms.toFixed(2)} ms (${((b.ms / totalMs) * 100).toFixed(1)}%)</span></div>
            <div class="prog-track" style="margin-top:4px;"><div class="prog-fill" style="width:${((b.ms / totalMs) * 100).toFixed(1)}%;"></div></div>
          </div>`
          )
          .join("")}
      </div>

      <div class="quant-right">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
          <strong>DFlash-2 Survival Curve p[1..${surv.length}]</strong>
          ${info("Probability that speculative position k is accepted by the target model. Expected accepted tokens tau = 1 + sum(p_k).")}
        </div>
        <div class="mono muted" style="font-size:11px;margin-bottom:12px;">Mean tau = ${(1 + surv.reduce((a, b) => a + b, 0)).toFixed(3)} tok/step</div>
        <svg viewBox="0 0 380 210" style="width:100%;max-width:440px;height:auto;display:block;">
          <line x1="24" y1="175" x2="365" y2="175" stroke="var(--or-border)" />
          ${surv
            .map((p, i) => {
              const x = 32 + i * 48;
              const h = p * 145;
              return `<rect x="${x}" y="${(175 - h).toFixed(1)}" width="30" height="${h.toFixed(1)}" fill="var(--or-accent)" />
                      <text x="${x + 15}" y="${(169 - h).toFixed(1)}" font-size="10" text-anchor="middle" fill="var(--or-text)" font-family="var(--or-font-mono)">${(p * 100).toFixed(0)}%</text>
                      <text x="${x + 15}" y="192" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">t+${i + 1}</text>`;
            })
            .join("")}
        </svg>
      </div>
    </div>
  `;
}

let _analyzeInFlight = false;
let _analyzeLastPath: string | null = null;
let _analyzeErr = "";

function fetchAnalyzeOnce(): void {
  const path = store.analyzeModelPath || "";
  if (_analyzeInFlight) return;
  if (store.analyzeReport && _analyzeLastPath === path) return;
  _analyzeInFlight = true;
  _analyzeErr = "";
  _analyzeLastPath = path;
  loadAnalyzeReport()
    .catch((e: unknown) => {
      _analyzeErr = e instanceof Error ? e.message : "Failed to load analysis report.";
      triggerRender();
    })
    .finally(() => {
      _analyzeInFlight = false;
    });
}

export function renderAnalyze(): string {
  const s = store.snap;
  const quants = (s?.models || []).filter((m) => m.kind !== "base_bf16" && m.has_manifest);
  const rep = store.analyzeReport;

  return `
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;margin-bottom:18px;">
      <div class="tabs" style="border-bottom:0;">
        ${(["pareto", "anatomy", "budget", "runtime"] as const)
          .map(
            (t) =>
              `<button class="tab ${store.analyzeTab === t ? "active" : ""}" data-atab="${t}">${
                t === "pareto" ? "Pareto Wall" : t === "anatomy" ? "Layer Anatomy" : t === "budget" ? "Bit Allocation" : "Runtime & Speculative"
              }</button>`
          )
          .join("")}
      </div>
      <select id="a-model" style="width:280px;">
        ${quants.map((m) => `<option value="${esc(m.path)}" ${m.path === store.analyzeModelPath ? "selected" : ""}>${esc(m.name)}</option>`).join("")}
      </select>
    </div>
    <div style="border-top:1px solid var(--or-border-soft);padding-top:20px;">
      ${
        _analyzeErr
          ? `<div class="inline-msg err" style="display:flex;align-items:center;gap:12px;"><span>${esc(_analyzeErr)}</span><button class="or-button secondary" id="a-retry">Retry</button></div>`
          : !rep
            ? `<div class="muted mono">Loading analysis report...</div>`
            : store.analyzeTab === "pareto"
              ? renderPareto(rep)
              : store.analyzeTab === "anatomy"
                ? renderAnatomy(rep)
                : store.analyzeTab === "budget"
                  ? renderBudget(rep)
                  : renderRuntime(rep)
      }
    </div>
  `;
}

export function bindAnalyzeEvents(signal: AbortSignal): void {
  if (!store.analyzeReport && !_analyzeErr) {
    fetchAnalyzeOnce();
  }
  document.getElementById("a-retry")?.addEventListener("click", () => {
    _analyzeErr = "";
    _analyzeLastPath = null;
    fetchAnalyzeOnce();
    triggerRender();
  }, { signal });
  document.querySelectorAll<HTMLButtonElement>("[data-atab]").forEach((el) => {
    el.addEventListener("click", () => {
      store.analyzeTab = el.dataset.atab as typeof store.analyzeTab;
      triggerRender();
    }, { signal });
  });
  document.getElementById("a-model")?.addEventListener("change", (e) => {
    store.analyzeModelPath = (e.currentTarget as HTMLSelectElement).value;
    _analyzeLastPath = null;
    _analyzeErr = "";
    fetchAnalyzeOnce();
    triggerRender();
  }, { signal });
  document.getElementById("p-logy")?.addEventListener("change", (e) => {
    store.paretoLogY = (e.currentTarget as HTMLInputElement).checked;
    triggerRender();
  }, { signal });
  document.getElementById("p-ideal")?.addEventListener("change", (e) => {
    store.paretoIdeal = (e.currentTarget as HTMLInputElement).checked;
    triggerRender();
  }, { signal });
  document.querySelectorAll<SVGGElement>("[data-pidx]").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const idx = parseInt(el.dataset.pidx || "-1", 10);
      if (idx === store.paretoHoverIdx) return;
      store.paretoHoverIdx = idx;
      triggerRender();
    }, { signal });
  });
  document.getElementById("a-metric")?.addEventListener("change", (e) => {
    store.anatomyMetric = (e.currentTarget as HTMLSelectElement).value as typeof store.anatomyMetric;
    triggerRender();
  }, { signal });
  document.querySelectorAll<SVGRectElement>("[data-tkey]").forEach((el) => {
    el.addEventListener("click", () => {
      const name = el.dataset.tkey;
      store.selectedTensor = (store.analyzeReport?.tensors || []).find((t: any) => t.name === name) || null;
      triggerRender();
    }, { signal });
  });
}

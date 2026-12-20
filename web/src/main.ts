import type { AppSnapshot, JobRecord, LogEntry, ModelEntry, QuantPreflight } from "./generated/types";

type PageId = "models" | "quantize" | "analyze" | "evaluate" | "logs" | "settings";

const state: {
  page: PageId;
  snap: AppSnapshot | null;
  modelFilter: "all" | "water_quant" | "water_drafter" | "base_bf16";
  selectedModelId: string | null;
  analyzeTab: "pareto" | "anatomy" | "budget" | "runtime";
  logs: LogEntry[];
  logSource: string;
  preflight: QuantPreflight | null;
  qSource: string;
  qOut: string;
  qDense: number;
  qMoe: number;
  qMode: number;
  qThreads: number;
  qMaxRam: number;
  qGpu: boolean;
  banner: string;
  authRequired: boolean;
} = {
  page: "models",
  snap: null,
  modelFilter: "all",
  selectedModelId: null,
  analyzeTab: "pareto",
  logs: [],
  logSource: "",
  preflight: null,
  qSource: "",
  qOut: "",
  qDense: 4.0,
  qMoe: 3.0,
  qMode: 4,
  qThreads: 8,
  qMaxRam: 40,
  qGpu: true,
  banner: "",
  authRequired: false,
};

const esc = (s: string) =>
  String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function info(text: string): string {
  return `<span class="info-wrap"><button class="info-btn" type="button" aria-label="Info">i</button><span class="info-tip">${esc(text)}</span></span>`;
}

async function api<T>(url: string, opts?: RequestInit): Promise<T> {
  const res = await fetch(url, opts);
  if (res.status === 401) {
    state.authRequired = true;
    render();
    throw new Error("Authentication required");
  }
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data as T;
}

async function loadState(rescan = false): Promise<void> {
  const snap = await api<AppSnapshot>(`/api/v1/state${rescan ? "?rescan=1" : ""}`);
  state.snap = snap;
  state.authRequired = false;
  if (!state.selectedModelId && snap.models.length > 0) state.selectedModelId = snap.models[0].id;
  if (!state.qSource) {
    const base = snap.models.find((m) => m.kind === "base_bf16");
    if (base) {
      state.qSource = base.path;
      state.qOut = `${base.name.toLowerCase()}-trellis-m4`;
    }
  }
  if (state.qThreads === 8 && snap.settings.default_threads) {
    state.qThreads = snap.settings.default_threads;
    state.qMaxRam = snap.settings.default_max_ram_gb;
  }
  render();
}

async function loadLogs(): Promise<void> {
  const qs = state.logSource ? `?source=${encodeURIComponent(state.logSource)}` : "";
  const data = await api<{ logs: LogEntry[] }>(`/api/v1/logs${qs}`);
  state.logs = data.logs;
  render();
}

function connectSSE(): void {
  const es = new EventSource("/api/v1/events");
  es.addEventListener("hw.tick", (ev) => {
    if (!state.snap) return;
    const msg = JSON.parse((ev as MessageEvent).data);
    state.snap.hardware = msg.data;
    state.snap.seq = msg.seq;
    const strip = document.getElementById("hw-strip");
    if (strip) strip.innerHTML = renderHwStrip();
  });
  es.addEventListener("engine.state", (ev) => {
    if (!state.snap) return;
    state.snap.lease = JSON.parse((ev as MessageEvent).data).data;
    render();
  });
  es.addEventListener("job.progress", (ev) => {
    if (!state.snap) return;
    const job: JobRecord = JSON.parse((ev as MessageEvent).data).data;
    const idx = state.snap.jobs.findIndex((j) => j.id === job.id);
    if (idx >= 0) state.snap.jobs[idx] = job;
    else state.snap.jobs.unshift(job);
    if (state.page === "quantize") render();
  });
  es.addEventListener("job.log", (ev) => {
    const entry: LogEntry = JSON.parse((ev as MessageEvent).data).data;
    state.logs.push(entry);
    if (state.logs.length > 300) state.logs.shift();
    if (state.page === "logs") render();
  });
  es.addEventListener("models.changed", () => {
    loadState(true).catch(() => {});
  });
}

function renderHwStrip(): string {
  const s = state.snap;
  if (!s) return `<span class="pill">Loading telemetry...</span>`;
  const h = s.hardware;
  const busy = s.lease.state !== "idle";
  return `
    <span class="pill ${busy ? "busy" : "live"}"><span class="dot"></span>${esc(s.lease.label)}</span>
    <span class="pill">${h.vram_used_gb.toFixed(1)} / ${h.vram_total_gb.toFixed(0)} GiB VRAM</span>
    <span class="pill">${h.ram_used_gb.toFixed(1)} / ${h.ram_total_gb.toFixed(0)} GiB RAM</span>
    <span class="pill">${h.swap_used_gb.toFixed(1)} / ${h.swap_total_gb.toFixed(0)} GiB Swap</span>
    <span class="pill">${h.cpu_used_pct.toFixed(0)}% CPU · ${h.cpu_cores}c</span>
    <span class="pill">${h.gpu_temp_c.toFixed(0)} °C</span>
  `;
}

function renderModels(): string {
  const s = state.snap;
  if (!s) return `<div class="card muted">Loading models...</div>`;
  const filtered = s.models.filter((m) => state.modelFilter === "all" || m.kind === state.modelFilter);
  const sel = filtered.find((m) => m.id === state.selectedModelId) || filtered[0] || null;
  if (sel) state.selectedModelId = sel.id;

  const badgeText = (m: ModelEntry) =>
    m.kind === "water_quant" ? "W" : m.kind === "water_drafter" ? "D2" : "BF";
  const fitPill = (m: ModelEntry) => {
    if (m.kind === "base_bf16") return `<span class="pill">Source BF16 · Packable</span>`;
    if (m.is_partial) return `<span class="pill warn">Partial Checkpoint</span>`;
    if (m.fits_vram === "fits") return `<span class="pill fits">Likely fits · ${m.size_gb.toFixed(1)} GiB</span>`;
    if (m.fits_vram === "tight") return `<span class="pill tight">Tight fit · ${m.size_gb.toFixed(1)} GiB</span>`;
    return `<span class="pill exceeds">Exceeds VRAM · ${m.size_gb.toFixed(1)} GiB</span>`;
  };

  return `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px;">
      <div class="tabs" style="margin:0;">
        ${(["all", "water_quant", "water_drafter", "base_bf16"] as const)
          .map(
            (f) =>
              `<button class="tab ${state.modelFilter === f ? "active" : ""}" data-mfilter="${f}">${
                f === "all" ? "All" : f === "water_quant" ? "Water Quants" : f === "water_drafter" ? "Drafters" : "Base BF16"
              }</button>`
          )
          .join("")}
      </div>
      <div style="display:flex;gap:8px;">
        <button class="btn sm" id="btn-rescan">Rescan Folders</button>
      </div>
    </div>
    <div class="notice">Water serves only native <strong>Trellis2D</strong> quants (no GGUF, AWQ, or third-party quants). Raw <strong>BF16/FP16</strong> checkpoints appear here strictly as packing sources.</div>
    <div class="split">
      <div class="model-list">
        ${
          filtered.length === 0
            ? `<div class="card muted">No matching models in configured folders. Add paths in Settings.</div>`
            : filtered
                .map(
                  (m) => `
          <button class="model-row ${sel?.id === m.id ? "active" : ""}" data-mid="${esc(m.id)}">
            <span class="model-badge">${badgeText(m)}</span>
            <span class="model-meta">
              <strong>${esc(m.name)}</strong>
              <span>${esc(m.org)} · ${esc(m.rate_summary || "")} · ${m.size_gb.toFixed(1)} GiB</span>
            </span>
          </button>`
                )
                .join("")
        }
      </div>
      <div class="card">
        ${
          !sel
            ? `<div class="muted">Select a model to inspect specifications.</div>`
            : `
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:14px;">
            <div>
              <h2 style="margin:0 0 4px;font-size:20px;letter-spacing:-0.015em;">${esc(sel.name)}</h2>
              <div class="mono muted" style="font-size:12px;">${esc(sel.arch || sel.model_type)} · ${sel.params_b ?? "?"}B · ${sel.n_shards ?? 0} safetensors shards</div>
            </div>
            ${
              sel.kind === "base_bf16"
                ? `<button class="btn primary" id="btn-send-quant" data-path="${esc(sel.path)}" data-name="${esc(sel.name)}">Quantize…</button>`
                : `<button class="btn primary" disabled title="Serving daemon hook wired in next step">Ready to Serve</button>`
            }
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px;">
            ${fitPill(sel)}
            <span class="pill">${esc(sel.rate_summary || "Trellis2D")}</span>
            ${sel.compatible_drafter ? `<span class="pill">Drafter: ${esc(sel.compatible_drafter)}</span>` : ""}
          </div>
          <div class="grid2">
            <div class="kpi"><span>Location</span><strong style="font-size:12px;word-break:break-all;">${esc(sel.path)}</strong></div>
            <div class="kpi"><span>Disk Size</span><strong>${sel.size_gb.toFixed(2)} GiB</strong></div>
          </div>
          ${
            sel.is_partial
              ? `<div class="notice warn" style="margin-top:12px;">Partial manifest detected (<code>trellis2d_manifest.partial.json</code>). Open <strong>Quantize</strong> to resume this pack.</div>`
              : ""
          }
        `
        }
      </div>
    </div>
  `;
}

function renderQuantize(): string {
  const s = state.snap;
  if (!s) return `<div class="card muted">Loading...</div>`;
  const bases = s.models.filter((m) => m.kind === "base_bf16");
  const pf = state.preflight;

  return `
    <div class="grid2">
      <div class="card">
        <h3 style="margin:0 0 12px;">Pack Water / Trellis2D Checkpoint</h3>
        <div class="field">
          <label>Source Base Model (BF16 / FP16 only) ${info("Always quantize from full-precision base weights. Re-quantizing GGUF/FP4 checkpoints compounds rounding error and breaks RHT Gaussianity.")}</label>
          <select id="q-source">
            ${bases.map((b) => `<option value="${esc(b.path)}" ${b.path === state.qSource ? "selected" : ""}>${esc(b.name)} (${b.size_gb.toFixed(1)} GiB)</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label>Output Folder Name</label>
          <input id="q-out" value="${esc(state.qOut)}" placeholder="qwen4-trellis-14g-m4" />
        </div>
        <div class="grid3">
          <div class="field">
            <label>Dense Rate (bpw) ${info("Bits per weight for attention, GDN, and shared dense projections. 4.0 bpw is near-lossless for coding.")}</label>
            <input id="q-dense" type="number" step="0.5" min="2" max="4" value="${state.qDense}" />
          </div>
          <div class="field">
            <label>MoE Rate (bpw) ${info("Bits per weight for routed experts. 2.5–3.0 bpw fits 35B MoE models inside 15–16 GiB VRAM.")}</label>
            <input id="q-moe" type="number" step="0.5" min="2" max="4" value="${state.qMoe}" />
          </div>
          <div class="field">
            <label>Mode ${info("mode=4 is one-sided RHT with fused BF16 decode kernels (fastest serving path).")}</label>
            <select id="q-mode">
              <option value="4" ${state.qMode === 4 ? "selected" : ""}>mode=4 (fast)</option>
              <option value="3" ${state.qMode === 3 ? "selected" : ""}>mode=3 (2-sided)</option>
            </select>
          </div>
        </div>
        <div class="grid2">
          <div class="field">
            <label>CPU Threads (max ${s.hardware.cpu_cores})</label>
            <input id="q-threads" type="number" min="1" max="${s.hardware.cpu_cores}" value="${state.qThreads}" />
          </div>
          <div class="field">
            <label>RAM Budget (GiB)</label>
            <input id="q-ram" type="number" min="4" max="${Math.ceil(s.hardware.ram_total_gb)}" value="${state.qMaxRam}" />
          </div>
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;margin:10px 0 14px;">
          <label style="display:flex;align-items:center;gap:8px;font-size:13px;cursor:pointer;">
            <input id="q-gpu" type="checkbox" ${state.qGpu ? "checked" : ""} /> Use GPU acceleration
          </label>
          <div style="display:flex;gap:8px;">
            <button class="btn" id="btn-preflight">Estimate Resources</button>
            <button class="btn primary" id="btn-start-quant" ${bases.length === 0 ? "disabled" : ""}>Start Pack</button>
          </div>
        </div>
        ${
          pf
            ? `
          <div class="notice ${pf.severity}">
            <strong>Preflight (${pf.severity.toUpperCase()}):</strong>
            Output ~<strong>${pf.est_output_gb} GiB</strong> · Peak RAM ~<strong>${pf.est_peak_ram_gb} GiB</strong> · VRAM ~<strong>${pf.est_peak_vram_gb} GiB</strong> · Est. Duration ~<strong>${pf.est_duration_min} min</strong>
            ${pf.warnings.map((w) => `<div style="margin-top:4px;">• ${esc(w)}</div>`).join("")}
          </div>`
            : ""
        }
      </div>

      <div class="card">
        <h3 style="margin:0 0 12px;">Jobs (Checkpointable Pause &amp; Resume)</h3>
        ${
          s.jobs.length === 0
            ? `<div class="muted">No quantization jobs yet.</div>`
            : s.jobs
                .map(
                  (j) => `
          <div class="job-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong>${esc(j.title)}</strong>
              <span class="pill ${j.status === "running" ? "busy" : j.status === "completed" ? "fits" : j.status === "paused" ? "warn" : ""}">${esc(j.status)}</span>
            </div>
            <div class="mono muted" style="font-size:11px;">${esc(j.message)} · shards=${j.completed_shards ?? 0}</div>
            <div style="display:flex;gap:8px;">
              ${j.status === "running" ? `<button class="btn sm" data-jact="pause" data-jid="${esc(j.id)}">Pause (Flush Shard)</button>` : ""}
              ${j.status === "paused" ? `<button class="btn sm primary" data-jact="resume" data-jid="${esc(j.id)}">Resume</button>` : ""}
              ${j.status === "running" || j.status === "paused" ? `<button class="btn sm danger" data-jact="cancel" data-jid="${esc(j.id)}">Cancel</button>` : ""}
            </div>
          </div>`
                )
                .join("")
        }
      </div>
    </div>
  `;
}

function renderAnalyze(): string {
  const pts = [
    { name: "Q4-8G", gb: 8.0, kl: 0.382 },
    { name: "Q4-14G (Trellis2D)", gb: 14.2, kl: 0.095 },
    { name: "Q4-20G", gb: 20.6, kl: 0.041 },
    { name: "Q4-30G", gb: 30.4, kl: 0.015 },
    { name: "Q4-34G", gb: 34.4, kl: 0.009 },
  ];
  const survival = [0.839, 0.667, 0.533, 0.406, 0.328, 0.311, 0.256];
  return `
    <div class="tabs">
      ${(["pareto", "anatomy", "budget", "runtime"] as const)
        .map(
          (t) =>
            `<button class="tab ${state.analyzeTab === t ? "active" : ""}" data-atab="${t}">${
              t === "pareto" ? "Pareto Wall" : t === "anatomy" ? "Layer Anatomy" : t === "budget" ? "Bit Allocation" : "Runtime & Speculative"
            }</button>`
        )
        .join("")}
    </div>
    ${
      state.analyzeTab === "pareto"
        ? `
      <div class="card">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
          <h3 style="margin:0;">Size vs. Matched KL Divergence</h3>
          ${info("Measures output distribution shift vs BF16 in nats (lower is better). Below 0.05 is near-lossless; above 0.25 degrades coding & math reliability.")}
        </div>
        <svg viewBox="0 0 640 260" style="width:100%;max-width:720px;height:auto;display:block;">
          <line x1="56" y1="20" x2="56" y2="220" stroke="var(--or-border-soft)" />
          <line x1="56" y1="220" x2="610" y2="220" stroke="var(--or-border-soft)" />
          <polyline fill="none" stroke="var(--or-accent)" stroke-width="2"
            points="${pts.map((p) => `${56 + (p.gb / 40) * 540},${220 - (p.kl / 0.45) * 190}`).join(" ")}" />
          ${pts
            .map((p) => {
              const x = 56 + (p.gb / 40) * 540;
              const y = 220 - (p.kl / 0.45) * 190;
              return `<circle cx="${x}" cy="${y}" r="5" fill="var(--or-accent)" />
                      <text x="${x + 8}" y="${y - 6}" font-size="11" fill="var(--or-text)" font-family="var(--or-font-mono)">${p.name} (${p.kl})</text>`;
            })
            .join("")}
          <text x="320" y="248" font-size="11" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">Checkpoint Size (GB)</text>
        </svg>
      </div>`
        : state.analyzeTab === "runtime"
          ? `
      <div class="grid2">
        <div class="card">
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">
            <h3 style="margin:0;">Qwen4 B=8 Decode Breakdown (12.57 ms CUDA)</h3>
            ${info("Measured on RTX 3090 with CUDA-graphed Qwen4FastRunner (INT8 TC HC, zero-sync __hfma2 MoE, fused silu_mul_rht).")}
          </div>
          ${[
            ["MoE Experts (trellis2d_moe_r3)", 4.01],
            ["Input RHT (rht_pre_gemm_bf16)", 2.47],
            ["Dense Trellis2D (4.0 bpw)", 1.82],
            ["Hyper-Connections (INT8 TC)", 1.01],
            ["GDN Recurrent (30 layers)", 0.72],
            ["Full Attention SDPA (10 layers)", 0.37],
            ["Other (PLE, router, norms)", 2.17],
          ]
            .map(
              ([k, v]) => `
            <div style="margin-bottom:8px;">
              <div style="display:flex;justify-content:space-between;font-size:12px;font-family:var(--or-font-mono);"><span>${k}</span><span>${(v as number).toFixed(2)} ms</span></div>
              <div style="height:8px;background:var(--or-bg);border-radius:4px;overflow:hidden;margin-top:3px;">
                <div style="height:100%;width:${((v as number) / 12.57) * 100}%;background:var(--or-accent);"></div>
              </div>
            </div>`
            )
            .join("")}
        </div>
        <div class="card">
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">
            <h3 style="margin:0;">DFlash-2 Survival Curve p[1..7]</h3>
            ${info("Probability that speculative token k is accepted by the target model. Slot 7 still survives 25.6%, proving a 1D B=8 chain beats TREE8 on Qwen4.")}
          </div>
          <svg viewBox="0 0 380 210" style="width:100%;height:auto;">
            ${survival
              .map((p, i) => {
                const x = 32 + i * 48;
                const h = p * 150;
                return `<rect x="${x}" y="${175 - h}" width="32" height="${h}" rx="4" fill="var(--or-accent)" />
                        <text x="${x + 16}" y="${169 - h}" font-size="10" text-anchor="middle" fill="var(--or-text)" font-family="var(--or-font-mono)">${(p * 100).toFixed(0)}%</text>
                        <text x="${x + 16}" y="192" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">t+${i + 1}</text>`;
              })
              .join("")}
          </svg>
        </div>
      </div>`
          : `<div class="card muted">Select a packed checkpoint with <code>pack_report.json</code> to inspect per-layer MSE, outlier ratio, and water-filling allocation.</div>`
    }
  `;
}

function renderEvaluate(): string {
  return `
    <div class="grid2">
      <div class="card">
        <h3 style="margin:0 0 8px;">Latest Verified Benchmarks (RTX 3090)</h3>
        <div class="notice">Qwen4-35B-A3B (Trellis2D 14G) + DFlash-2 (+1 tap, graphed CandidateSelector, 15.24 GiB VRAM)</div>
        <div class="grid3">
          <div class="kpi"><span>Math (384 tok)</span><strong>372.7 tok/s</strong></div>
          <div class="kpi"><span>Dijkstra (384 tok)</span><strong>294.2 tok/s</strong></div>
          <div class="kpi"><span>LRUCache (384 tok)</span><strong>208.5 tok/s</strong></div>
        </div>
      </div>
      <div class="card">
        <h3 style="margin:0 0 8px;">Scientific Eval Suite</h3>
        <p class="muted" style="font-size:13px;margin-top:0;">Run deterministic WikiText-103 KL/PPL, coding/math fixed prompts, or side-by-side token divergence diffs without chat fluff.</p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn" disabled>WikiText-103 2×2048 KL</button>
          <button class="btn" disabled>Side-by-Side Diff</button>
          <button class="btn" disabled>Sanity Probe (T=0)</button>
        </div>
      </div>
    </div>
  `;
}

function renderLogs(): string {
  return `
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <div style="display:flex;gap:8px;align-items:center;">
          <h3 style="margin:0;">Structured Logs</h3>
          <select id="log-filter" style="padding:5px 8px;border:1px solid var(--or-border-soft);border-radius:6px;background:var(--or-bg);">
            <option value="" ${state.logSource === "" ? "selected" : ""}>All sources</option>
            <option value="server" ${state.logSource === "server" ? "selected" : ""}>server</option>
            <option value="packer" ${state.logSource === "packer" ? "selected" : ""}>packer</option>
            <option value="jobs" ${state.logSource === "jobs" ? "selected" : ""}>jobs</option>
          </select>
        </div>
        <button class="btn sm" id="btn-refresh-logs">Refresh</button>
      </div>
      <div class="log-box">
        ${
          state.logs.length === 0
            ? `<span class="muted">No logs yet.</span>`
            : state.logs
                .map(
                  (l) =>
                    `<div class="log-line ${esc(l.level)}">[${new Date(l.ts * 1000).toLocaleTimeString()}] [${esc(l.source)}] ${esc(l.message)}</div>`
                )
                .join("")
        }
      </div>
    </div>
  `;
}

function renderSettings(): string {
  const st = state.snap?.settings;
  if (!st) return `<div class="card muted">Loading settings...</div>`;
  return `
    <div class="grid2">
      <div class="card">
        <h3 style="margin:0 0 12px;">Model Directories &amp; Defaults</h3>
        <div class="field">
          <label>Scanned Model Folders (one per line) ${info("Water scans only these explicit directories (never blind filesystem sweeps). Defaults to /models and your Water output directories.")}</label>
          <textarea id="s-dirs" rows="4" style="padding:8px 10px;border:1px solid var(--or-border-soft);border-radius:7px;background:var(--or-bg);font-family:var(--or-font-mono);font-size:12px;">${esc(st.model_dirs.join("\n"))}</textarea>
        </div>
        <div class="field">
          <label>Quantization Output Directory</label>
          <input id="s-out" value="${esc(st.output_dir)}" />
        </div>
        <label style="display:flex;align-items:center;gap:8px;font-size:13px;margin-bottom:14px;cursor:pointer;">
          <input id="s-hfcache" type="checkbox" ${st.include_hf_cache ? "checked" : ""} /> Also scan Hugging Face Hub cache (<code>$HF_HOME/hub</code>)
        </label>
        <div class="grid2">
          <div class="field">
            <label>Default CPU Threads</label>
            <input id="s-threads" type="number" min="1" value="${st.default_threads}" />
          </div>
          <div class="field">
            <label>Default RAM Cap (GiB)</label>
            <input id="s-ram" type="number" min="4" value="${st.default_max_ram_gb}" />
          </div>
        </div>
        <button class="btn primary" id="btn-save-settings">Save Settings</button>
      </div>

      <div class="card">
        <h3 style="margin:0 0 12px;">.env Credentials (Write-Only)</h3>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px;">
          <span class="pill ${st.hf_token_configured ? "fits" : "tight"}">HF_TOKEN: ${st.hf_token_configured ? "Configured" : "Missing"}</span>
          <span class="pill ${st.password_configured ? "fits" : ""}">WATER_PASSWORD: ${st.password_configured ? "Enabled" : "Open"}</span>
          <span class="pill ${st.api_key_configured ? "fits" : ""}">WATER_API_KEY: ${st.api_key_configured ? "Configured" : "None"}</span>
        </div>
        <div class="field">
          <label>Update HF_TOKEN</label>
          <input id="s-hftok" type="password" placeholder="hf_... (leave blank to keep)" />
        </div>
        <div class="field">
          <label>Update WATER_PASSWORD</label>
          <input id="s-pass" type="password" placeholder="leave blank to keep" />
        </div>
        <div class="field">
          <label>Update WATER_API_KEY</label>
          <input id="s-apikey" type="password" placeholder="leave blank to keep" />
        </div>
        <button class="btn" id="btn-save-secrets">Update .env Secrets</button>
        <div style="border-top:1px solid var(--or-border-soft);margin:16px 0 12px;"></div>
        <h3 style="margin:0 0 10px;">Server Address ${info("Saves WATER_HOST and WATER_PORT to .env, test-binds the new socket first, and seamlessly redirects your browser.")}</h3>
        <div class="grid2">
          <div class="field">
            <label>Host</label>
            <input id="s-host" value="${esc(st.host)}" placeholder="127.0.0.1" />
          </div>
          <div class="field">
            <label>Port</label>
            <input id="s-port" type="number" min="1" max="65535" value="${st.port}" />
          </div>
        </div>
        <button class="btn" id="btn-save-server">Apply &amp; Rebind</button>
      </div>
    </div>
  `;
}

function render(): void {
  const root = document.getElementById("app")!;
  if (state.authRequired) {
    root.innerHTML = `
      <div style="min-height:100vh;display:grid;place-items:center;padding:24px;">
        <div class="card" style="width:min(100%,380px);">
          <h2 style="margin:0 0 6px;">Water Studio</h2>
          <p class="muted" style="font-size:13px;margin:0 0 14px;">Enter <code>WATER_PASSWORD</code> from <code>.env</code> to continue.</p>
          <div class="field"><input id="login-pw" type="password" placeholder="Password" /></div>
          <button class="btn primary" id="btn-login" style="width:100%;">Sign In</button>
          ${state.banner ? `<div class="notice critical" style="margin-top:10px;">${esc(state.banner)}</div>` : ""}
        </div>
      </div>`;
    document.getElementById("btn-login")?.addEventListener("click", async () => {
      const pw = (document.getElementById("login-pw") as HTMLInputElement).value;
      try {
        await api("/api/v1/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ password: pw }) });
        state.banner = "";
        await loadState();
      } catch (e) {
        state.banner = (e as Error).message;
        render();
      }
    });
    return;
  }

  const nav: [PageId, string][] = [
    ["models", "Models"],
    ["quantize", "Quantize"],
    ["analyze", "Analyze"],
    ["evaluate", "Evaluate"],
    ["logs", "Logs"],
    ["settings", "Settings"],
  ];
  const titles: Record<PageId, string> = {
    models: "Model Hub",
    quantize: "Quantize & Jobs",
    analyze: "Research Observatory",
    evaluate: "Evaluation Lab",
    logs: "System Logs",
    settings: "Settings & Credentials",
  };
  const body =
    state.page === "models"
      ? renderModels()
      : state.page === "quantize"
        ? renderQuantize()
        : state.page === "analyze"
          ? renderAnalyze()
          : state.page === "evaluate"
            ? renderEvaluate()
            : state.page === "logs"
              ? renderLogs()
              : renderSettings();

  root.innerHTML = `
    <div class="app-shell">
      <aside class="sidebar">
        <div class="brand">
          <div class="brand-mark">W</div>
          <div><strong>Water</strong><span>OhRats Studio</span></div>
        </div>
        ${nav.map(([id, label]) => `<button class="nav-item ${state.page === id ? "active" : ""}" data-nav="${id}">${label}</button>`).join("")}
        <div class="sidebar-foot">
          <button class="btn sm" id="btn-theme" style="flex:1;">Theme</button>
        </div>
      </aside>
      <div class="main-col">
        <header class="topbar">
          <div class="topbar-title">${titles[state.page]}</div>
          <div class="hw-strip" id="hw-strip">${renderHwStrip()}</div>
        </header>
        <main class="content">
          ${state.banner ? `<div class="notice warn">${esc(state.banner)}</div>` : ""}
          ${body}
        </main>
      </div>
    </div>`;

  bindEvents();
}

function bindEvents(): void {
  document.querySelectorAll<HTMLButtonElement>("[data-nav]").forEach((el) => {
    el.addEventListener("click", () => {
      state.page = el.dataset.nav as PageId;
      state.banner = "";
      if (state.page === "logs") loadLogs().catch(() => {});
      render();
    });
  });
  document.getElementById("btn-theme")?.addEventListener("click", () => {
    const html = document.documentElement;
    html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
  });
  document.querySelectorAll<HTMLButtonElement>("[data-mfilter]").forEach((el) => {
    el.addEventListener("click", () => {
      state.modelFilter = el.dataset.mfilter as typeof state.modelFilter;
      render();
    });
  });
  document.querySelectorAll<HTMLButtonElement>("[data-mid]").forEach((el) => {
    el.addEventListener("click", () => {
      state.selectedModelId = el.dataset.mid || null;
      render();
    });
  });
  document.getElementById("btn-rescan")?.addEventListener("click", () => loadState(true).catch(() => {}));
  document.getElementById("btn-send-quant")?.addEventListener("click", (e) => {
    const btn = e.currentTarget as HTMLButtonElement;
    state.qSource = btn.dataset.path || "";
    state.qOut = `${(btn.dataset.name || "model").toLowerCase()}-trellis-m4`;
    state.page = "quantize";
    render();
  });
  document.querySelectorAll<HTMLButtonElement>("[data-atab]").forEach((el) => {
    el.addEventListener("click", () => {
      state.analyzeTab = el.dataset.atab as typeof state.analyzeTab;
      render();
    });
  });

  const readQuantForm = () => {
    state.qSource = (document.getElementById("q-source") as HTMLSelectElement).value;
    state.qOut = (document.getElementById("q-out") as HTMLInputElement).value.trim();
    state.qDense = parseFloat((document.getElementById("q-dense") as HTMLInputElement).value) || 4.0;
    state.qMoe = parseFloat((document.getElementById("q-moe") as HTMLInputElement).value) || 3.0;
    state.qMode = parseInt((document.getElementById("q-mode") as HTMLSelectElement).value, 10) || 4;
    state.qThreads = parseInt((document.getElementById("q-threads") as HTMLInputElement).value, 10) || 4;
    state.qMaxRam = parseFloat((document.getElementById("q-ram") as HTMLInputElement).value) || 32;
    state.qGpu = (document.getElementById("q-gpu") as HTMLInputElement).checked;
    return {
      source_path: state.qSource,
      output_name: state.qOut,
      dense_rate: state.qDense,
      moe_rate: state.qMoe,
      mode: state.qMode,
      max_threads: state.qThreads,
      max_ram_gb: state.qMaxRam,
      gpu_offload: state.qGpu,
    };
  };

  document.getElementById("btn-preflight")?.addEventListener("click", async () => {
    try {
      state.preflight = await api<QuantPreflight>("/api/v1/quantize/preflight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readQuantForm()),
      });
      state.banner = "";
      render();
    } catch (e) {
      state.banner = (e as Error).message;
      render();
    }
  });
  document.getElementById("btn-start-quant")?.addEventListener("click", async () => {
    try {
      await api("/api/v1/quantize/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readQuantForm()),
      });
      state.banner = "";
      await loadState();
    } catch (e) {
      state.banner = (e as Error).message;
      render();
    }
  });
  document.querySelectorAll<HTMLButtonElement>("[data-jact]").forEach((el) => {
    el.addEventListener("click", async () => {
      const act = el.dataset.jact!;
      const jid = el.dataset.jid!;
      try {
        await api(`/api/v1/jobs/${jid}/${act}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
        await loadState();
      } catch (e) {
        state.banner = (e as Error).message;
        render();
      }
    });
  });

  document.getElementById("log-filter")?.addEventListener("change", (e) => {
    state.logSource = (e.currentTarget as HTMLSelectElement).value;
    loadLogs().catch(() => {});
  });
  document.getElementById("btn-refresh-logs")?.addEventListener("click", () => loadLogs().catch(() => {}));

  document.getElementById("btn-save-settings")?.addEventListener("click", async () => {
    const dirs = (document.getElementById("s-dirs") as HTMLTextAreaElement).value
      .split("\n")
      .map((x) => x.trim())
      .filter(Boolean);
    try {
      await api("/api/v1/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_dirs: dirs,
          output_dir: (document.getElementById("s-out") as HTMLInputElement).value.trim(),
          include_hf_cache: (document.getElementById("s-hfcache") as HTMLInputElement).checked,
          default_threads: parseInt((document.getElementById("s-threads") as HTMLInputElement).value, 10) || 4,
          default_max_ram_gb: parseFloat((document.getElementById("s-ram") as HTMLInputElement).value) || 32,
        }),
      });
      state.banner = "Settings saved & models rescanned.";
      await loadState(true);
    } catch (e) {
      state.banner = (e as Error).message;
      render();
    }
  });
  document.getElementById("btn-save-secrets")?.addEventListener("click", async () => {
    const payload: Record<string, string> = {};
    const hf = (document.getElementById("s-hftok") as HTMLInputElement).value.trim();
    const pw = (document.getElementById("s-pass") as HTMLInputElement).value.trim();
    const ak = (document.getElementById("s-apikey") as HTMLInputElement).value.trim();
    if (hf) payload.hf_token = hf;
    if (pw) payload.password = pw;
    if (ak) payload.api_key = ak;
    try {
      await api("/api/v1/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      state.banner = "Updated .env credentials.";
      await loadState();
    } catch (e) {
      state.banner = (e as Error).message;
      render();
    }
  });
  document.getElementById("btn-save-server")?.addEventListener("click", async () => {
    const host = (document.getElementById("s-host") as HTMLInputElement).value.trim();
    const port = parseInt((document.getElementById("s-port") as HTMLInputElement).value, 10);
    try {
      const res = await api<{ rebound?: boolean; host?: string; port?: number }>("/api/v1/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ host, port }),
      });
      if (res.rebound && res.port) {
        const navHost = !res.host || res.host === "0.0.0.0" || res.host === "::" ? window.location.hostname : res.host;
        const target = `${window.location.protocol}//${navHost}:${res.port}/settings`;
        state.banner = `Rebinding to ${target} ...`;
        render();
        setTimeout(() => {
          window.location.href = target;
        }, 650);
      } else {
        state.banner = "Server address unchanged.";
        render();
      }
    } catch (e) {
      state.banner = (e as Error).message;
      render();
    }
  });
}

loadState().catch(() => {});
connectSSE();

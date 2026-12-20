import { esc, fmtDuration, info } from "../components/ui";
import { api, loadAnalyzeReport, loadState, schedulePreflight, store, triggerRender } from "../state/store";

export function renderQuantize(): string {
  const s = store.snap;
  if (!s) return `<div class="muted mono">Loading...</div>`;
  const bases = s.models.filter((m) => m.kind === "base_bf16");
  const pf = store.preflight;

  return `
    <div class="quant-split">
      <div style="display:flex;flex-direction:column;gap:16px;">
        <div class="field">
          <label for="q-source">Source Base Model (BF16 / FP16) ${info("Water packs strictly from full-precision base weights. Re-quantizing GGUF or 4-bit checkpoints compounds distortion and breaks RHT Gaussianity.")}</label>
          ${
            bases.length === 0
              ? `<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from Models.</div>`
              : `<select id="q-source">
                  ${bases.map((b) => `<option value="${esc(b.path)}" ${b.path === store.qSource ? "selected" : ""}>${esc(b.name)} (${b.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`
          }
        </div>

        <div class="field">
          <label for="q-out">Output Folder Name</label>
          <input id="q-out" type="text" value="${esc(store.qOut)}" placeholder="qwen4-35b-a3b-trellis-m4" />
        </div>

        <div class="grid3">
          <div class="field">
            <label for="q-dense">Dense (bpw) ${info("Bits per weight for attention, GDN, and dense trunk projections. 4.0 bpw is near-lossless for coding.")}</label>
            <select id="q-dense">
              ${[2.0, 2.5, 3.0, 4.0].map((v) => `<option value="${v}" ${store.qDense === v ? "selected" : ""}>${v.toFixed(1)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="q-moe">MoE (bpw) ${info("Bits per weight for routed MoE experts. 3.0 bpw fits 35B MoE inside 15.2 GiB VRAM.")}</label>
            <select id="q-moe">
              ${[2.0, 2.5, 3.0, 4.0].map((v) => `<option value="${v}" ${store.qMoe === v ? "selected" : ""}>${v.toFixed(1)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="q-mode">Mode ${info("mode=4 uses one-sided RHT with fused BF16 decode kernels. mode=3 uses two-sided RHT.")}</label>
            <select id="q-mode">
              <option value="4" ${store.qMode === 4 ? "selected" : ""}>4 (fast)</option>
              <option value="3" ${store.qMode === 3 ? "selected" : ""}>3 (2-sided)</option>
            </select>
          </div>
        </div>

        <div class="grid2">
          <div class="field">
            <label for="q-threads">CPU Threads (max ${s.hardware.cpu_cores})</label>
            <input id="q-threads" type="number" min="1" max="${s.hardware.cpu_cores}" value="${store.qThreads}" />
          </div>
          <div class="field">
            <label for="q-ram">RAM Cap (GiB)</label>
            <input id="q-ram" type="number" min="4" max="${Math.ceil(s.hardware.ram_total_gb)}" value="${store.qMaxRam}" />
          </div>
        </div>

        <label style="display:inline-flex;align-items:center;gap:8px;font-size:13px;cursor:pointer;">
          <input id="q-gpu" type="checkbox" ${store.qGpu ? "checked" : ""} /> Use GPU acceleration (${esc(s.hardware.gpu_name)})
        </label>

        ${
          pf
            ? `
          <div class="metric-strip">
            <div class="metric-cell"><span>Est. Output</span><strong>${pf.est_output_gb.toFixed(1)} GiB</strong></div>
            <div class="metric-cell"><span>Peak RAM</span><strong>${pf.est_peak_ram_gb.toFixed(1)} GiB</strong></div>
            <div class="metric-cell"><span>Peak VRAM</span><strong>${pf.est_peak_vram_gb.toFixed(1)} GiB</strong></div>
            <div class="metric-cell"><span>Est. Time</span><strong>${pf.est_duration_min.toFixed(0)} min</strong></div>
          </div>
          ${
            pf.warnings.length > 0
              ? `<div class="inline-msg ${pf.severity === "critical" ? "err" : "warn"}">${pf.warnings.map((w) => `<div>• ${esc(w)}</div>`).join("")}</div>`
              : ""
          }`
            : `<div class="muted mono" style="font-size:11px;">Calculating resource preflight...</div>`
        }

        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button" id="btn-start-quant" ${bases.length === 0 ? "disabled" : ""}>Start Pack</button>
          ${store.quantErr ? `<span class="inline-msg err">${esc(store.quantErr)}</span>` : ""}
          ${store.quantMsg ? `<span class="inline-msg ok">${esc(store.quantMsg)}</span>` : ""}
        </div>
      </div>

      <div class="quant-right">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span>Jobs &amp; Checkpoints</span>
          <span class="mono muted" style="font-size:11px;">${s.jobs.length} total</span>
        </div>
        ${
          s.jobs.length === 0
            ? `<div style="padding:18px 0;" class="muted mono">No jobs recorded yet.</div>`
            : s.jobs
                .map((j) => {
                  const pct = Math.round((j.progress || 0) * 100);
                  const dot = j.status === "running" ? "busy" : j.status === "completed" ? "ok" : j.status === "paused" ? "warn" : j.status === "failed" ? "err" : "";
                  return `
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${esc(j.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${dot}"></span>${esc(j.status)} · ${pct}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${pct}%;"></div></div>
              <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span>${esc(j.message)}</span>
                <span class="nowrap">shards: ${j.completed_shards ?? 0}${j.total_shards ? `/${j.total_shards}` : ""} · ETA: ${fmtDuration(j.eta_s)}</span>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                ${j.status === "running" && j.checkpointable ? `<button class="or-button secondary sm" data-jact="pause" data-jid="${esc(j.id)}">Pause</button>` : ""}
                ${j.status === "paused" ? `<button class="or-button sm" data-jact="resume" data-jid="${esc(j.id)}">Resume</button>` : ""}
                ${j.status === "running" || j.status === "paused" ? `<button class="or-button danger sm" data-jact="cancel" data-jid="${esc(j.id)}">Cancel</button>` : ""}
                ${j.status === "completed" && j.output_path ? `<button class="text-action" data-janalyze="${esc(j.output_path)}">Analyze →</button>` : ""}
              </div>
            </div>`;
                })
                .join("")
        }
      </div>
    </div>
  `;
}

export function bindQuantizeEvents(signal: AbortSignal): void {
  const syncAndEstimate = () => {
    const src = document.getElementById("q-source") as HTMLSelectElement | null;
    if (src) store.qSource = src.value;
    store.qOut = (document.getElementById("q-out") as HTMLInputElement)?.value.trim() || "";
    store.qDense = parseFloat((document.getElementById("q-dense") as HTMLSelectElement)?.value || "4.0");
    store.qMoe = parseFloat((document.getElementById("q-moe") as HTMLSelectElement)?.value || "3.0");
    store.qMode = parseInt((document.getElementById("q-mode") as HTMLSelectElement)?.value || "4", 10);
    store.qThreads = parseInt((document.getElementById("q-threads") as HTMLInputElement)?.value || "4", 10);
    store.qMaxRam = parseFloat((document.getElementById("q-ram") as HTMLInputElement)?.value || "32");
    store.qGpu = (document.getElementById("q-gpu") as HTMLInputElement)?.checked ?? true;
    schedulePreflight();
  };

  ["q-source", "q-out", "q-dense", "q-moe", "q-mode", "q-threads", "q-ram", "q-gpu"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", syncAndEstimate, { signal });
    document.getElementById(id)?.addEventListener("input", syncAndEstimate, { signal });
  });

  if (!store.preflight && store.qSource) schedulePreflight();

  const startPack = async (forceUnload = false) => {
    syncAndEstimate();
    try {
      await api("/api/v1/quantize/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_path: store.qSource,
          output_name: store.qOut,
          dense_rate: store.qDense,
          moe_rate: store.qMoe,
          mode: store.qMode,
          max_threads: store.qThreads,
          max_ram_gb: store.qMaxRam,
          gpu_offload: store.qGpu,
          force_unload: forceUnload,
        }),
      });
      store.quantErr = "";
      store.quantMsg = "Pack started.";
      await loadState();
    } catch (err: any) {
      if (err.busy && err.lease?.state === "serving" && !forceUnload) {
        store.confirmModal = {
          title: "Unload serving model",
          body: `Unload ${err.lease.label} from GPU to start packing?`,
          confirmLabel: "Unload & Pack",
          onConfirm: async () => {
            await startPack(true);
          },
        };
        triggerRender();
      } else {
        store.quantErr = err.message;
        triggerRender();
      }
    }
  };

  document.getElementById("btn-start-quant")?.addEventListener("click", () => startPack(false), { signal });

  document.querySelectorAll<HTMLButtonElement>("[data-jact]").forEach((el) => {
    el.addEventListener("click", async () => {
      const act = el.dataset.jact!;
      const jid = el.dataset.jid!;
      const runAct = async (forceUnload = false) => {
        try {
          await api(`/api/v1/jobs/${jid}/${act}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ force_unload: forceUnload }),
          });
          store.quantErr = "";
          await loadState();
        } catch (err: any) {
          if (act === "resume" && err.busy && err.lease?.state === "serving" && !forceUnload) {
            store.confirmModal = {
              title: "Unload serving model",
              body: `Unload ${err.lease.label} from GPU to resume packing?`,
              confirmLabel: "Unload & Resume",
              onConfirm: async () => {
                await runAct(true);
              },
            };
            triggerRender();
          } else {
            store.quantErr = err.message;
            triggerRender();
          }
        }
      };
      await runAct(false);
    }, { signal });
  });

  document.querySelectorAll<HTMLButtonElement>("[data-janalyze]").forEach((el) => {
    el.addEventListener("click", () => {
      store.analyzeModelPath = el.dataset.janalyze || "";
      store.page = "analyze";
      loadAnalyzeReport().catch(() => {});
      triggerRender();
    }, { signal });
  });
}

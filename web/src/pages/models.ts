import type { ModelEntry } from "../generated/types";
import { esc } from "../components/ui";
import { modelMark } from "../icons/marks";
import { api, loadAnalyzeReport, loadState, schedulePreflight, store, triggerRender } from "../state/store";

export function renderModels(): string {
  const s = store.snap;
  if (!s) return `<div style="padding:24px;" class="muted mono">Loading models...</div>`;

  const q = store.modelSearch.trim().toLowerCase();
  const filtered = s.models.filter((m) => {
    if (store.modelFilter !== "all" && m.kind !== store.modelFilter) return false;
    if (q && !`${m.name} ${m.arch || ""} ${m.model_type} ${m.path}`.toLowerCase().includes(q)) return false;
    return true;
  });
  const sel = filtered.find((m) => m.id === store.selectedModelId) || filtered[0] || null;
  if (sel) store.selectedModelId = sel.id;

  const drafters = s.models.filter((m) => m.kind === "water_drafter");
  const isServingSel = sel && s.lease.state === "serving" && s.lease.model_id === sel.id;

  const dotClass = (m: ModelEntry) =>
    m.is_partial ? "warn" : m.fits_vram === "fits" ? "ok" : m.fits_vram === "tight" ? "warn" : m.fits_vram === "exceeds" ? "err" : "";

  const fitText = (m: ModelEntry) => {
    if (m.kind === "base_bf16") return "BF16 source (packable)";
    if (m.is_partial) return "Partial checkpoint (resumable)";
    if (m.fits_vram === "fits") return `Fits VRAM (${m.size_gb.toFixed(1)} / ${s.hardware.vram_total_gb.toFixed(0)} GiB)`;
    if (m.fits_vram === "tight") return `Tight fit (${m.size_gb.toFixed(1)} / ${s.hardware.vram_total_gb.toFixed(0)} GiB)`;
    return `Exceeds VRAM (${m.size_gb.toFixed(1)} / ${s.hardware.vram_total_gb.toFixed(0)} GiB)`;
  };

  return `
    <div class="toolbar">
      <div class="tabs" style="border-bottom:0;">
        ${(["all", "water_quant", "water_drafter", "base_bf16"] as const)
          .map(
            (f) =>
              `<button class="tab ${store.modelFilter === f ? "active" : ""}" data-mfilter="${f}">${
                f === "all" ? "All" : f === "water_quant" ? "Water Quants" : f === "water_drafter" ? "Drafters" : "Base BF16"
              }</button>`
          )
          .join("")}
      </div>
      <div style="display:flex;align-items:center;gap:12px;padding:6px 0;">
        <input id="m-search" type="search" value="${esc(store.modelSearch)}" placeholder="Filter models..." style="width:200px;padding:5px 8px;" />
        <button class="text-action" id="btn-open-dl">Download</button>
        <button class="text-action" id="btn-rescan">Rescan</button>
      </div>
    </div>

    <div class="models-split">
      <div class="models-list">
        ${
          filtered.length === 0
            ? `<div style="padding:24px 16px;" class="muted mono">No matching models found. Configure directories in Settings.</div>`
            : filtered
                .map(
                  (m) => `
          <button class="model-row ${sel?.id === m.id ? "active" : ""}" data-mid="${esc(m.id)}">
            <span class="model-mark">${modelMark(m)}</span>
            <span class="model-row-text">
              <span class="model-row-name">${esc(m.name)}</span>
              <span class="model-row-sub">${esc(m.arch || m.model_type)} · ${esc(m.rate_summary || "")}</span>
            </span>
            <span class="model-row-size">
              <span class="nowrap">${m.size_gb.toFixed(1)} GiB</span>
              <span class="dot ${dotClass(m)}"></span>
            </span>
          </button>`
                )
                .join("")
        }
      </div>

      <div class="model-detail">
        ${
          !sel
            ? `<div class="muted mono">Select a model to inspect details.</div>`
            : `
          <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:16px;padding-bottom:18px;border-bottom:1px solid var(--or-border-soft);">
            <div style="display:flex;align-items:center;gap:12px;min-width:0;">
              <span class="model-mark" style="width:26px;height:26px;">${modelMark(sel)}</span>
              <div style="min-width:0;">
                <h2 style="font-size:18px;font-weight:700;letter-spacing:-0.015em;word-break:break-word;">${esc(sel.name)}</h2>
                <div class="mono muted" style="font-size:11.5px;margin-top:2px;">${esc(fitText(sel))} · ${sel.params_b ?? "?"}B · ${sel.n_shards ?? 0} shards</div>
              </div>
            </div>
            <div style="display:flex;gap:8px;flex-shrink:0;">
              ${
                sel.kind === "base_bf16"
                  ? `<button class="or-button" id="btn-send-quant" data-path="${esc(sel.path)}" data-name="${esc(sel.name)}">Quantize</button>`
                  : sel.is_partial
                    ? `<button class="or-button" id="btn-resume-partial" data-name="${esc(sel.name)}">Resume Pack</button>`
                    : sel.kind === "water_quant"
                      ? isServingSel
                        ? `<button class="or-button danger" id="btn-stop-serve">Stop Serving</button>`
                        : `<button class="or-button" id="btn-start-serve" data-mid="${esc(sel.id)}">Serve</button>`
                      : ""
              }
            </div>
          </div>

          ${store.modelErr ? `<div class="inline-msg err" style="margin-top:10px;">${esc(store.modelErr)}</div>` : ""}
          ${store.modelMsg ? `<div class="inline-msg ok" style="margin-top:10px;">${esc(store.modelMsg)}</div>` : ""}

          ${
            sel.kind === "water_quant" && !sel.is_partial
              ? `
            <div class="section">
              <div class="field" style="max-width:420px;">
                <label for="m-drafter">Speculative Drafter (DFlash-2)</label>
                <select id="m-drafter">
                  <option value="">None (target only)</option>
                  ${drafters
                    .map((d) => {
                      const autoMatch = !store.selectedDrafterId && sel.compatible_drafter === d.name;
                      const isSel = store.selectedDrafterId === d.id || autoMatch;
                      return `<option value="${esc(d.id)}" ${isSel ? "selected" : ""}>${esc(d.name)} (${d.size_gb.toFixed(2)} GiB)</option>`;
                    })
                    .join("")}
                </select>
              </div>
              ${
                isServingSel
                  ? `<div class="mono" style="font-size:11.5px;">OpenAI endpoint active at <code>http://${esc(s.settings.host)}:${s.settings.port}/v1/chat/completions</code></div>`
                  : ""
              }
            </div>`
              : ""
          }

          <div class="section">
            <div class="section-head">
              <span>Specifications</span>
              ${
                sel.has_manifest
                  ? `<button class="text-action" id="btn-open-analyze" data-path="${esc(sel.path)}">Inspect in Analyze →</button>`
                  : ""
              }
            </div>
            <table class="kv-table">
              <tr><th>Architecture</th><td>${esc(sel.arch || sel.model_type)}</td></tr>
              <tr><th>Format</th><td>${esc(sel.rate_summary || sel.kind)}</td></tr>
              <tr><th>Disk Footprint</th><td class="nowrap">${sel.size_gb.toFixed(2)} GiB (${sel.n_shards ?? 0} safetensors)</td></tr>
              <tr><th>Location</th><td>${esc(sel.path)} <button class="text-action" id="btn-copy-path" data-copy="${esc(sel.path)}" style="margin-left:8px;">Copy</button></td></tr>
              <tr><th>Manifest</th><td>${sel.has_manifest ? "trellis2d_manifest.json" : sel.is_partial ? "trellis2d_manifest.partial.json" : "None (BF16 source)"}</td></tr>
              <tr><th>Pack Report</th><td>${sel.has_pack_report ? "pack_report.json" : "Derived from manifest"}</td></tr>
            </table>
          </div>
        `
        }
      </div>
    </div>
  `;
}

export function bindModelsEvents(signal: AbortSignal): void {
  document.querySelectorAll<HTMLButtonElement>("[data-mfilter]").forEach((el) => {
    el.addEventListener("click", () => {
      store.modelFilter = el.dataset.mfilter as typeof store.modelFilter;
      triggerRender();
    }, { signal });
  });
  document.getElementById("m-search")?.addEventListener("input", (e) => {
    store.modelSearch = (e.currentTarget as HTMLInputElement).value;
    triggerRender();
  }, { signal });
  document.querySelectorAll<HTMLButtonElement>("[data-mid]").forEach((el) => {
    el.addEventListener("click", () => {
      store.selectedModelId = el.dataset.mid || null;
      store.selectedDrafterId = "";
      store.modelErr = "";
      store.modelMsg = "";
      triggerRender();
    }, { signal });
  });
  document.getElementById("m-drafter")?.addEventListener("change", (e) => {
    store.selectedDrafterId = (e.currentTarget as HTMLSelectElement).value;
  }, { signal });
  document.getElementById("btn-rescan")?.addEventListener("click", () => {
    loadState(true).catch(() => {});
  }, { signal });
  document.getElementById("btn-open-dl")?.addEventListener("click", () => {
    store.showDownloadModal = true;
    triggerRender();
  }, { signal });
  document.getElementById("btn-copy-path")?.addEventListener("click", (e) => {
    const val = (e.currentTarget as HTMLButtonElement).dataset.copy || "";
    navigator.clipboard?.writeText(val).catch(() => {});
    store.modelMsg = "Copied path.";
    triggerRender();
  }, { signal });
  document.getElementById("btn-send-quant")?.addEventListener("click", (e) => {
    const btn = e.currentTarget as HTMLButtonElement;
    store.qSource = btn.dataset.path || "";
    store.qOut = `${(btn.dataset.name || "model").toLowerCase()}-trellis-m4`;
    store.page = "quantize";
    schedulePreflight();
    triggerRender();
  }, { signal });
  document.getElementById("btn-resume-partial")?.addEventListener("click", () => {
    store.page = "quantize";
    triggerRender();
  }, { signal });
  document.getElementById("btn-open-analyze")?.addEventListener("click", (e) => {
    store.analyzeModelPath = (e.currentTarget as HTMLButtonElement).dataset.path || "";
    store.page = "analyze";
    loadAnalyzeReport().catch(() => {});
    triggerRender();
  }, { signal });

  const doServe = async (modelId: string, forceUnload = false) => {
    const drEl = document.getElementById("m-drafter") as HTMLSelectElement | null;
    const drafterId = drEl ? drEl.value : store.selectedDrafterId;
    try {
      await api("/api/v1/serve/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId, drafter_id: drafterId || undefined, force_unload: forceUnload }),
      });
      store.modelErr = "";
      store.modelMsg = "Starting serving daemon...";
      await loadState();
    } catch (err: any) {
      if (err.busy && err.lease?.state === "serving" && !forceUnload) {
        store.confirmModal = {
          title: "Switch active model",
          body: `Unload ${err.lease.label} from GPU and load the selected model?`,
          confirmLabel: "Unload & Serve",
          onConfirm: async () => {
            await doServe(modelId, true);
          },
        };
        triggerRender();
      } else {
        store.modelErr = err.message;
        triggerRender();
      }
    }
  };

  document.getElementById("btn-start-serve")?.addEventListener("click", (e) => {
    const mid = (e.currentTarget as HTMLButtonElement).dataset.mid || "";
    doServe(mid, false);
  }, { signal });
  document.getElementById("btn-stop-serve")?.addEventListener("click", async () => {
    try {
      await api("/api/v1/serve/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      store.modelMsg = "Stopped serving.";
      await loadState();
    } catch (e) {
      store.modelErr = (e as Error).message;
      triggerRender();
    }
  }, { signal });
}

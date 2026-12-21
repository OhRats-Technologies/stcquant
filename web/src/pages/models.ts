import type { JobRecord, ModelEntry } from "../generated/types";
import { renderMarkdown } from "../components/markdown";
import { esc } from "../components/ui";
import { modelMark, modelMarkFromText } from "../icons/marks";
import {
  api,
  closeSSE,
  loadHubModels,
  loadHubRepoDetail,
  loadState,
  store,
  triggerRender,
} from "../state/store";

function activeDownloadJobs(): JobRecord[] {
  const jobs = store.snap?.jobs || [];
  return jobs.filter((j) => j.kind === "download" && (j.status === "running" || j.status === "queued"));
}

function findVariantJob(repoId: string, subdir: string): JobRecord | undefined {
  const targetTitle = `Download ${repoId}${subdir ? "/" + subdir : ""}`;
  return activeDownloadJobs().find((j) => j.title === targetTitle);
}

function isVariantInstalled(localName: string, subdir: string): boolean {
  const models = store.snap?.models || [];
  const ln = localName.toLowerCase();
  const sd = subdir.toLowerCase();
  return models.some((m) => {
    const mn = m.name.toLowerCase();
    return mn === ln || (sd && mn === sd);
  });
}

function renderActiveDownloadsBar(): string {
  const dls = activeDownloadJobs();
  if (dls.length === 0) return "";
  return `
    <div class="dl-active-bar">
      ${dls
        .map(
          (j) => `
        <div class="dl-active-item">
          <div class="dl-active-head">
            <span class="mono" style="font-size:11.5px;font-weight:600;">${esc(j.title)}</span>
            <span class="mono muted" style="font-size:11px;">${Math.round((j.progress || 0) * 100)}% | ${esc(j.message || "Downloading...")}</span>
          </div>
          <div class="prog-track"><div class="prog-fill" style="width:${Math.round((j.progress || 0) * 100)}%"></div></div>
        </div>`
        )
        .join("")}
    </div>
  `;
}

function renderLocalModels(): string {
  const s = store.snap!;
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

  const fitBarHtml = (m: ModelEntry) => {
    const cap = s.hardware.vram_total_gb || 0;
    if (cap <= 0) return "";
    const pct = Math.min(100, (m.size_gb / cap) * 100);
    const over = m.size_gb > cap;
    const tone = over ? "err" : m.fits_vram === "tight" ? "warn" : "ok";
    return `<span class="m-fit-bar" aria-hidden="true"><span class="m-fit-fill ${tone}" style="width:${pct.toFixed(1)}%;"></span></span>`;
  };

  return `
    <div class="subtoolbar">
      <div class="seg-group" role="group" aria-label="Model category">
        ${(["all", "water_quant", "water_drafter", "base_bf16"] as const)
          .map(
            (f) =>
              `<button class="seg-btn ${store.modelFilter === f ? "active" : ""}" data-mfilter="${f}">${
                f === "all" ? "All" : f === "water_quant" ? "Water Quants" : f === "water_drafter" ? "Drafters" : "Base BF16"
              }</button>`
          )
          .join("")}
      </div>
      <div class="toolbar-actions">
        <input id="m-search" type="search" value="${esc(store.modelSearch)}" placeholder="Filter local models..." class="toolbar-search" />
        <button class="text-action" id="btn-open-dl">Custom URL</button>
        <button class="text-action" id="btn-rescan">Rescan</button>
      </div>
    </div>

    ${renderActiveDownloadsBar()}

    <div class="models-split">
      <div class="models-list">
        ${
          filtered.length === 0
            ? `<div style="padding:24px 16px;" class="muted mono">No matching models on device. Switch to OhRats Hub to download Water quants.</div>`
            : filtered
                .map(
                  (m) => `
          <button class="model-row ${sel?.id === m.id ? "active" : ""}" data-mid="${esc(m.id)}">
            ${modelMark(m, "md")}
            <span class="model-row-text">
              <span class="model-row-name">${esc(m.name)}</span>
              <span class="model-row-sub">${esc(m.arch || m.model_type)} | ${esc(m.rate_summary || "")}</span>
              ${fitBarHtml(m)}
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
        <div class="detail-inner detail-wide">
          ${
            !sel
              ? `<div class="muted mono">Select a model to inspect details.</div>`
              : `
            <div class="detail-header detail-chassis">
              <div style="display:flex;align-items:center;gap:16px;min-width:0;">
                ${modelMark(sel, "lg")}
                <div style="min-width:0;">
                  <h2 class="detail-title">${esc(sel.name)}</h2>
                  <div class="mono muted" style="font-size:12px;margin-top:3px;">${esc(fitText(sel))} | ${sel.params_b ?? "?"}B | ${sel.n_shards ?? 0} shards</div>
                </div>
              </div>
              <div class="detail-action-dock">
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
                ${
                  sel.has_manifest
                    ? `<button class="or-button secondary" id="btn-open-analyze" data-path="${esc(sel.path)}">Analyze</button>`
                    : ""
                }
              </div>
            </div>

            ${store.modelErr ? `<div class="inline-msg err" style="margin-top:10px;">${esc(store.modelErr)}</div>` : ""}
            ${store.modelMsg ? `<div class="inline-msg ok" style="margin-top:10px;">${esc(store.modelMsg)}</div>` : ""}

            ${
              sel.kind === "water_quant" && !sel.is_partial
                ? `
              <div class="section m-drafter-bay">
                <div class="field" style="max-width:480px;">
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
                <span class="mono" style="letter-spacing:0.08em;text-transform:uppercase;font-size:11px;color:var(--or-text-muted);">Specifications</span>
              </div>
              <div class="spec-grid">
                <div class="spec-cell">
                  <span class="spec-k mono">ARCHITECTURE</span>
                  <strong class="spec-v">${esc(sel.arch || sel.model_type)}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">FORMAT</span>
                  <strong class="spec-v">${esc(sel.rate_summary || sel.kind)}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">DISK FOOTPRINT</span>
                  <strong class="spec-v mono">${sel.size_gb.toFixed(2)} GiB <span class="muted">(${sel.n_shards ?? 0} shards)</span></strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">MANIFEST</span>
                  <strong class="spec-v mono">${sel.has_manifest ? "trellis2d_manifest.json" : sel.is_partial ? "trellis2d_manifest.partial.json" : "BF16 source"}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">PACK REPORT</span>
                  <strong class="spec-v mono">${sel.has_pack_report ? "pack_report.json" : "Derived"}</strong>
                </div>
                <div class="spec-cell spec-cell-wide">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
                    <span class="spec-k mono">LOCATION</span>
                    <button class="text-action" id="btn-copy-path" data-copy="${esc(sel.path)}">Copy</button>
                  </div>
                  <strong class="spec-v mono" style="word-break:break-all;font-size:11.5px;">${esc(sel.path)}</strong>
                </div>
              </div>
            </div>
          `
          }
        </div>
      </div>
    </div>
  `;
}

function renderHubModels(): string {
  const s = store.snap!;
  const vramTotal = s.hardware.vram_total_gb || 0;
  const det = store.hubDetail;

  const variantFitDot = (sizeGb: number, kind: string) => {
    if (kind === "base_bf16" || vramTotal <= 0) return "";
    if (sizeGb + 1.5 <= vramTotal) return "ok";
    if (sizeGb <= vramTotal) return "warn";
    return "err";
  };

  return `
    <div class="subtoolbar">
      <div class="seg-group" role="group" aria-label="Hub scope">
        <button class="seg-btn ${store.hubAuthor === "OhRats" ? "active" : ""}" data-hub-author="OhRats">OhRats Water Quants</button>
        <button class="seg-btn ${store.hubAuthor === "all" ? "active" : ""}" data-hub-author="all">All Hugging Face</button>
      </div>
      <div class="toolbar-actions">
        <input id="hub-search" type="search" value="${esc(store.hubQuery)}" placeholder="Search OhRats or org/repo..." class="toolbar-search wide" />
        <button class="text-action" id="btn-hub-refresh">Refresh</button>
      </div>
    </div>

    ${renderActiveDownloadsBar()}

    <div class="models-split hub-mode">
      <div class="models-list">
        ${
          store.hubError
            ? `<div style="padding:20px 16px;" class="inline-msg err">${esc(store.hubError)}</div>`
            : store.hubLoading && store.hubModels.length === 0
              ? `<div style="padding:24px 16px;" class="muted mono">Fetching OhRats Hub...</div>`
              : store.hubModels.length === 0
                ? `<div style="padding:24px 16px;" class="muted mono">No matching repositories found.</div>`
                : store.hubModels
                    .map(
                      (r) => `
          <button class="model-row ${store.hubSelectedId === r.id ? "active" : ""}" data-hub-repo="${esc(r.id)}">
            ${modelMarkFromText(`${r.name} ${r.author}`, r.is_ohrats ? "water_quant" : undefined, "md", r.author)}
            <span class="model-row-text">
              <span class="model-row-name">${esc(r.name)}</span>
              <span class="model-row-sub">${esc(r.author)}${r.likes ? ` | ${r.likes} likes` : ""}${r.downloads ? ` | ${r.downloads.toLocaleString()} dl` : ""}</span>
            </span>
            <span class="model-row-size">
              ${r.is_ohrats ? `<span class="hub-badge">WATER</span>` : ""}
            </span>
          </button>`
                    )
                    .join("")
        }
      </div>

      ${
        store.hubDetailError
          ? `<div class="model-detail"><div class="inline-msg err">${esc(store.hubDetailError)}</div></div>`
          : store.hubDetailLoading && (!det || det.repo.id !== store.hubSelectedId)
            ? `<div class="model-detail"><div class="muted mono">Inspecting repository...</div></div>`
            : !det
              ? `<div class="model-detail"><div class="muted mono">Select a repository from the list to inspect README and downloadable checkpoints.</div></div>`
              : `
        <div class="hub-detail-grid">
          <div class="hub-readme-pane">
            <div class="detail-header">
              <div style="display:flex;align-items:center;gap:14px;min-width:0;">
                ${modelMarkFromText(`${det.repo.name} ${det.repo.author}`, det.repo.is_ohrats ? "water_quant" : undefined, "lg", det.repo.author)}
                <div style="min-width:0;">
                  <h2 style="font-size:18px;font-weight:700;letter-spacing:-0.015em;word-break:break-word;">${esc(det.repo.name)}</h2>
                  <div class="mono muted" style="font-size:11.5px;margin-top:2px;">
                    ${esc(det.repo.author)} | ${det.variants.length} ${det.variants.length === 1 ? "checkpoint" : "checkpoints"}
                    ${det.repo.likes ? ` | ${det.repo.likes} likes` : ""}
                  </div>
                </div>
              </div>
              <div style="display:flex;gap:8px;flex-shrink:0;">
                <a class="or-button secondary sm" href="${esc(det.url)}" target="_blank" rel="noopener noreferrer">Hugging Face</a>
              </div>
            </div>

            ${store.modelErr ? `<div class="inline-msg err" style="margin-top:12px;">${esc(store.modelErr)}</div>` : ""}
            ${store.modelMsg ? `<div class="inline-msg ok" style="margin-top:12px;">${esc(store.modelMsg)}</div>` : ""}

            ${
              det.readme_excerpt
                ? `<div class="hub-readme-content">${renderMarkdown(det.readme_excerpt, det.repo.id)}</div>`
                : `<div class="muted mono" style="padding-top:18px;">No README.md found in this repository.</div>`
            }
          </div>

          <aside class="hub-checkpoints-pane">
            <div class="hub-checkpoints-head">
              <span>Checkpoints</span>
              <span class="mono muted" style="font-size:10.5px;">${esc(s.settings.output_dir)}</span>
            </div>
            ${
              det.variants.length === 0
                ? `<div style="padding:16px;" class="inline-msg warn">No safetensors checkpoints found.</div>`
                : `
              <div class="hub-variant-list">
                ${det.variants
                  .map((v) => {
                    const dlJob = findVariantJob(det.repo.id, v.subdir);
                    const installed = isVariantInstalled(v.local_name, v.subdir);
                    const fitDot = variantFitDot(v.size_gb, v.kind);
                    return `
                  <div class="hub-variant-row">
                    <div class="hub-variant-info">
                      <div class="hub-variant-title">
                        <span class="mono" style="font-weight:600;">${esc(v.label)}</span>
                        ${v.has_manifest ? `<span class="hub-badge ready">SERVABLE</span>` : `<span class="hub-badge">${esc(v.format)}</span>`}
                      </div>
                      <div class="mono muted" style="font-size:11px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                        ${fitDot ? `<span class="dot ${fitDot}"></span>` : ""}
                        <span>${v.size_gb.toFixed(2)} GiB</span>
                        <span>|</span>
                        <span>${v.n_shards} ${v.n_shards === 1 ? "shard" : "shards"}</span>
                      </div>
                      ${
                        dlJob
                          ? `<div class="prog-track" style="margin-top:6px;"><div class="prog-fill" style="width:${Math.round((dlJob.progress || 0) * 100)}%"></div></div>
                             <div class="mono muted" style="font-size:10.5px;margin-top:3px;">${Math.round((dlJob.progress || 0) * 100)}% | ${esc(dlJob.message || "")}</div>`
                          : ""
                      }
                    </div>
                    <div class="hub-variant-action">
                      ${
                        dlJob
                          ? `<span class="mono muted" style="font-size:10.5px;">Downloading</span>`
                          : installed
                            ? `<span class="srv-badge loaded">INSTALLED</span>`
                            : `<button class="or-button sm" data-hub-dl-repo="${esc(det.repo.id)}" data-hub-dl-sub="${esc(v.subdir)}">Download</button>`
                      }
                    </div>
                  </div>`;
                  })
                  .join("")}
              </div>`
            }
          </aside>
        </div>`
      }
    </div>
  `;
}

export function renderModels(): string {
  const s = store.snap;
  if (!s) return `<div style="padding:24px;" class="muted mono">Loading models...</div>`;

  return `
    <div class="toolbar">
      <div class="tabs" style="border-bottom:0;">
        <button class="tab ${store.modelsTab === "local" ? "active" : ""}" data-mtab="local">On Device (${s.models.length})</button>
        <button class="tab ${store.modelsTab === "hub" ? "active" : ""}" data-mtab="hub">OhRats Hub</button>
      </div>
    </div>
    ${store.modelsTab === "hub" ? renderHubModels() : renderLocalModels()}
  `;
}

let _hubSearchTimer: number | null = null;

export function bindModelsEvents(signal: AbortSignal): void {
  document.querySelectorAll<HTMLButtonElement>("[data-mtab]").forEach((el) => {
    el.addEventListener("click", () => {
      const next = el.dataset.mtab as "local" | "hub";
      store.modelsTab = next;
      store.modelErr = "";
      store.modelMsg = "";
      if (next === "hub" && !store.hubLoaded && !store.hubLoading) {
        loadHubModels(false).catch(() => {});
      }
      triggerRender();
    }, { signal });
  });

  // Local models bindings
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
    const qs = new URLSearchParams({ source: btn.dataset.path || "", name: btn.dataset.name || "" });
    closeSSE();
    window.location.href = `/quantize?${qs.toString()}`;
  }, { signal });
  document.getElementById("btn-resume-partial")?.addEventListener("click", () => {
    closeSSE();
    window.location.href = "/quantize";
  }, { signal });
  document.getElementById("btn-open-analyze")?.addEventListener("click", (e) => {
    const path = (e.currentTarget as HTMLButtonElement).dataset.path || "";
    closeSSE();
    window.location.href = `/analyze?path=${encodeURIComponent(path)}`;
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

  // OhRats Hub bindings
  document.querySelectorAll<HTMLButtonElement>("[data-hub-author]").forEach((btn) => {
    btn.addEventListener("click", () => {
      store.hubAuthor = btn.dataset.hubAuthor as "OhRats" | "all";
      loadHubModels(false).catch(() => {});
    }, { signal });
  });
  document.getElementById("hub-search")?.addEventListener("input", (e) => {
    store.hubQuery = (e.currentTarget as HTMLInputElement).value;
    if (_hubSearchTimer !== null) window.clearTimeout(_hubSearchTimer);
    _hubSearchTimer = window.setTimeout(() => {
      loadHubModels(false).catch(() => {});
    }, 280);
  }, { signal });
  document.getElementById("hub-search")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      if (_hubSearchTimer !== null) window.clearTimeout(_hubSearchTimer);
      loadHubModels(true).catch(() => {});
    }
  }, { signal });
  document.getElementById("btn-hub-refresh")?.addEventListener("click", () => {
    loadHubModels(true).catch(() => {});
  }, { signal });
  document.querySelectorAll<HTMLButtonElement>("[data-hub-repo]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rid = btn.dataset.hubRepo || "";
      if (rid) loadHubRepoDetail(rid, false).catch(() => {});
    }, { signal });
  });
  document.querySelectorAll<HTMLButtonElement>("[data-hub-dl-repo]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const repoId = btn.dataset.hubDlRepo || "";
      const subdir = btn.dataset.hubDlSub || "";
      const targetDir = store.snap?.settings.output_dir || "";
      try {
        await api("/api/v1/models/download", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ repo_id: repoId, subdir, target_dir: targetDir }),
        });
        store.modelErr = "";
        store.modelMsg = `Downloading ${repoId}${subdir ? "/" + subdir : ""}...`;
        await loadState();
      } catch (err) {
        store.modelErr = (err as Error).message;
        triggerRender();
      }
    }, { signal });
  });
}

import { esc } from "./components/ui";
import { bindAnalyzeEvents, renderAnalyze } from "./pages/analyze";
import { bindEvaluateEvents, renderEvaluate } from "./pages/evaluate";
import { bindLogsEvents, renderLogs } from "./pages/logs";
import { bindModelsEvents, renderModels } from "./pages/models";
import { bindQuantizeEvents, renderQuantize } from "./pages/quantize";
import { bindSettingsEvents, renderSettings } from "./pages/settings";
import { api, applyTheme, connectSSE, loadState, type PageId, setRenderCallback, store, triggerRender } from "./state/store";

let _pageController: AbortController | null = null;

function renderHwStrip(): string {
  const s = store.snap;
  if (!s) return `<span>connecting</span>`;
  const h = s.hardware;
  const busy = s.lease.state !== "idle";
  return `
    <span class="hw-lease"><span class="dot ${busy ? "busy" : "ok"}"></span>${esc(s.lease.label)}</span>
    <span class="hw-sep">|</span>
    <span>VRAM ${h.vram_used_gb.toFixed(1)}/${h.vram_total_gb.toFixed(0)}G</span>
    <span class="hw-sep">|</span>
    <span>RAM ${h.ram_used_gb.toFixed(1)}/${h.ram_total_gb.toFixed(0)}G</span>
    <span class="hw-sep">|</span>
    <span>Swap ${h.swap_used_gb.toFixed(1)}/${h.swap_total_gb.toFixed(0)}G</span>
    <span class="hw-sep">|</span>
    <span>CPU ${h.cpu_used_pct.toFixed(0)}%</span>
    <span class="hw-sep">|</span>
    <span>${h.gpu_temp_c.toFixed(0)}C</span>
  `;
}

function renderDownloadModal(): string {
  if (!store.showDownloadModal) return "";
  const outDir = store.snap?.settings.output_dir || "";
  return `
    <dialog class="or-dialog" id="dl-dialog" open>
      <div class="dialog-body">
        <div class="section-head"><span>Download from Hugging Face</span></div>
        <div class="field">
          <label for="dl-repo">Repository ID (org/name)</label>
          <input id="dl-repo" type="text" placeholder="OhRats/Qwen4-35B-A3B-Water" />
        </div>
        <div class="field">
          <label for="dl-subdir">Subfolder (optional)</label>
          <input id="dl-subdir" type="text" placeholder="trellis2d-14g" />
        </div>
        <div class="field">
          <label for="dl-dest">Destination Root</label>
          <input id="dl-dest" type="text" value="${esc(outDir)}" />
        </div>
        <div id="dl-err" class="inline-msg err"></div>
        <div class="dialog-actions">
          <button class="or-button secondary" id="dl-cancel">Cancel</button>
          <button class="or-button" id="dl-start">Download</button>
        </div>
      </div>
    </dialog>`;
}

function renderConfirmModal(): string {
  const m = store.confirmModal;
  if (!m) return "";
  return `
    <dialog class="or-dialog" id="cf-dialog" open>
      <div class="dialog-body">
        <div class="section-head"><span>${esc(m.title)}</span></div>
        <p style="font-size:13px;color:var(--or-text-muted);">${esc(m.body)}</p>
        <div class="dialog-actions">
          <button class="or-button secondary" id="cf-cancel">Cancel</button>
          <button class="or-button" id="cf-ok">${esc(m.confirmLabel)}</button>
        </div>
      </div>
    </dialog>`;
}

function render(): void {
  if (_pageController) _pageController.abort();
  _pageController = new AbortController();
  const signal = _pageController.signal;

  const root = document.getElementById("app")!;
  if (store.authRequired) {
    root.innerHTML = `
      <div style="min-height:100vh;display:grid;place-items:center;padding:24px;">
        <div style="width:min(100%,360px);display:flex;flex-direction:column;gap:14px;">
          <div><span class="brand-name">Water</span><span class="brand-sub">by OhRats</span></div>
          <div class="field"><label for="login-pw">Password</label><input id="login-pw" type="password" /></div>
          <button class="or-button" id="btn-login">Sign In</button>
          ${store.authError ? `<div class="inline-msg err">${esc(store.authError)}</div>` : ""}
        </div>
      </div>`;
    document.getElementById("btn-login")?.addEventListener("click", async () => {
      const pw = (document.getElementById("login-pw") as HTMLInputElement).value;
      try {
        await api("/api/v1/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ password: pw }) });
        store.authError = "";
        await loadState();
      } catch (e) {
        store.authError = (e as Error).message;
        render();
      }
    }, { signal });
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

  const pageTitle = nav.find(([id]) => id === store.page)?.[1] || "Models";
  const isFlush = store.page === "models" || store.page === "logs";
  const body =
    store.page === "models"
      ? renderModels()
      : store.page === "quantize"
        ? renderQuantize()
        : store.page === "analyze"
          ? renderAnalyze()
          : store.page === "evaluate"
            ? renderEvaluate()
            : store.page === "logs"
              ? renderLogs()
              : renderSettings();

  root.innerHTML = `
    <div class="app-shell">
      <aside class="sidebar">
        <div class="brand">
          <span class="brand-name">Water</span>
          <span class="brand-sub">by OhRats</span>
        </div>
        ${nav.map(([id, label]) => `<button class="nav-item ${store.page === id ? "active" : ""}" data-nav="${id}">${label}</button>`).join("")}
      </aside>
      <div class="main-col">
        <header class="topbar">
          <div class="topbar-title">${pageTitle}</div>
          <div class="hw-strip" id="hw-strip">${renderHwStrip()}</div>
        </header>
        <main class="content ${isFlush ? "flush" : ""}">${body}</main>
      </div>
    </div>
    ${renderDownloadModal()}
    ${renderConfirmModal()}`;

  document.querySelectorAll<HTMLButtonElement>("[data-nav]").forEach((el) => {
    el.addEventListener("click", () => {
      store.page = el.dataset.nav as PageId;
      render();
    }, { signal });
  });

  document.getElementById("dl-cancel")?.addEventListener("click", () => {
    store.showDownloadModal = false;
    render();
  }, { signal });
  document.getElementById("dl-start")?.addEventListener("click", async () => {
    const repo = (document.getElementById("dl-repo") as HTMLInputElement).value.trim();
    const subdir = (document.getElementById("dl-subdir") as HTMLInputElement).value.trim();
    const dest = (document.getElementById("dl-dest") as HTMLInputElement).value.trim();
    try {
      await api("/api/v1/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo_id: repo, subdir, target_dir: dest }),
      });
      store.showDownloadModal = false;
      store.page = "quantize";
      await loadState();
    } catch (e) {
      const errEl = document.getElementById("dl-err");
      if (errEl) errEl.textContent = (e as Error).message;
    }
  }, { signal });

  document.getElementById("cf-cancel")?.addEventListener("click", () => {
    store.confirmModal = null;
    render();
  }, { signal });
  document.getElementById("cf-ok")?.addEventListener("click", async () => {
    const cb = store.confirmModal?.onConfirm;
    store.confirmModal = null;
    render();
    if (cb) await cb();
  }, { signal });

  if (store.page === "models") bindModelsEvents(signal);
  else if (store.page === "quantize") bindQuantizeEvents(signal);
  else if (store.page === "analyze") bindAnalyzeEvents(signal);
  else if (store.page === "evaluate") bindEvaluateEvents(signal);
  else if (store.page === "logs") bindLogsEvents(signal);
  else if (store.page === "settings") bindSettingsEvents(signal);
}

applyTheme(store.theme);
setRenderCallback(render);
render();
loadState().catch(() => {});
connectSSE(() => {
  const strip = document.getElementById("hw-strip");
  if (strip) strip.innerHTML = renderHwStrip();
});

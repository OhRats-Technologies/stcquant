import { renderHwStripHtml } from "./components/hw_strip";
import { esc } from "./components/ui";
import { menuIcon, navIcon } from "./icons/marks";
import { bindSettingsEvents, renderSettingsModal } from "./pages/settings";
import { hasFragmentRoute, loadFragment } from "./router";
import {
  api,
  closeSSE,
  connectSSE,
  loadState,
  type PageId,
  scheduleLoadEstimate,
  setRenderCallback,
  setSidebarState,
  store,
  triggerRender,
} from "./state/store";
import { installTelemetryHooks } from "./state/telemetry";

const NAV: [PageId, string, string][] = [
  ["models", "Models", "/models"],
  ["server", "Server", "/server"],
  ["quantize", "Quantize", "/quantize"],
  ["analyze", "Analyze", "/analyze"],
  ["evaluate", "Evaluate", "/evaluate"],
  ["logs", "Logs", "/logs"],
  ["settings", "Settings", "/settings"],
];

const OHRATS_THEME_ICONS = {
  dark: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line></svg>',
  light: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>',
};

let _shellController: AbortController | null = null;
let _pageController: AbortController | null = null;
let _navSeq = 0;
let _lastRenderedPageId: PageId | null = null;

function syncOhRatsThemeToggle(signal: AbortSignal): void {
  const root = document.documentElement;
  const updateBtns = () => {
    const isDark = root.classList.contains("dark") || root.dataset.theme === "dark";
    document.querySelectorAll<HTMLButtonElement>("[data-theme-toggle]").forEach((btn) => {
      btn.innerHTML = isDark ? OHRATS_THEME_ICONS.dark : OHRATS_THEME_ICONS.light;
      btn.setAttribute("aria-label", isDark ? "Use light theme" : "Use dark theme");
      btn.setAttribute("title", isDark ? "Use light theme" : "Use dark theme");
      btn.setAttribute("aria-pressed", String(isDark));
    });
  };
  updateBtns();
  document.querySelectorAll<HTMLButtonElement>("[data-theme-toggle]").forEach((btn) => {
    if (btn.dataset.themeBound === "1") return;
    btn.dataset.themeBound = "1";
    btn.addEventListener("click", () => {
      const isDark = root.classList.contains("dark") || root.dataset.theme === "dark";
      const next = isDark ? "light" : "dark";
      const ohratsTheme = (window as unknown as { OhRatsTheme?: { apply: (t: string, p: boolean) => void } }).OhRatsTheme;
      if (ohratsTheme) {
        ohratsTheme.apply(next, true);
      } else {
        root.classList.toggle("dark", next === "dark");
        root.dataset.theme = next;
        try { localStorage.setItem("theme", next); } catch {}
      }
      updateBtns();
    }, { signal });
  });
  window.addEventListener("ohrats:theme", updateBtns, { signal });
}

function renderHwStrip(): string {
  return renderHwStripHtml(store.snap);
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
          <input id="dl-repo" type="text" placeholder="OhRats/Muse-Glimmer-1.5-30B-Water" />
        </div>
        <div class="field">
          <label for="dl-subdir">Subfolder (optional)</label>
          <input id="dl-subdir" type="text" placeholder="trellis2d-12g" />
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

function renderLoadModal(): string {
  if (!store.showLoadModal) return "";
  const s = store.snap;
  if (!s) return "";
  const quants = s.models.filter((m) => m.kind === "water_quant" && m.has_manifest && !m.is_partial);
  const drafters = s.models.filter((m) => m.kind === "water_drafter" && m.has_manifest);
  const selId = quants.some((m) => m.id === store.loadModelId) ? store.loadModelId : quants[0]?.id || "";
  const sel = quants.find((m) => m.id === selId);
  const autoD = drafters.find((d) => d.name === sel?.compatible_drafter) || null;
  const choice = store.loadDrafterChoice;
  const est = store.loadEstimate;
  const estErr = store.loadEstimateError;
  const fitDot = estErr ? "err" : !est ? "" : est.fits === "fits" ? "ok" : est.fits === "tight" ? "warn" : "err";
  const nativeMax = est?.native_max_context || 0;
  const maxFittable = est?.max_fittable_context || 0;
  const sliderMin = nativeMax > 0 ? Math.min(2048, nativeMax) : 2048;
  const sliderStep = 1;
  const curCtx = store.loadContextLen || est?.chosen_context || 0;
  const selEmbedGb = sel?.embed_gb || 0;
  const selCpuOffloadGb = sel?.cpu_offload_gb || 0;
  const selCpuForced = Boolean(sel?.cpu_embed_forced);
  const cpuEmbedChecked = selCpuForced || store.loadCpuEmbed;
  const offloadParts: string[] = [];
  if (est?.offload_breakdown && typeof est.offload_breakdown === "object") {
    for (const [k, v] of Object.entries(est.offload_breakdown)) {
      if (typeof v === "number" && v > 0) {
        offloadParts.push(`${k.replace("_gb", "")} ${v.toFixed(2)} GiB`);
      }
    }
  }
  const showCpuOffloadControl = Boolean(sel && (selEmbedGb > 0 || selCpuForced || selCpuOffloadGb > 0));
  const cpuOffloadHelp = selCpuForced
    ? `Always enabled for this architecture (embed_tokens ${selEmbedGb.toFixed(2)} GiB pinned in CPU RAM).`
    : selEmbedGb > 0
      ? `Pin embed_tokens in CPU RAM to save ${selEmbedGb.toFixed(2)} GiB VRAM for larger checkpoints.`
      : "Keep embedding weights in CPU RAM to save GPU VRAM.";

  const fmtModelOption = (m: typeof quants[number]) => {
    const gpuGb = m.gpu_weights_gb;
    if (gpuGb != null && gpuGb < m.size_gb - 0.05) {
      return `${esc(m.name)} (${gpuGb.toFixed(2)} GiB GPU / ${m.size_gb.toFixed(2)} GiB disk)`;
    }
    return `${esc(m.name)} (${m.size_gb.toFixed(2)} GiB)`;
  };

  return `
    <dialog class="or-dialog" id="load-dialog" open>
      <div class="dialog-body">
        <div class="section-head">
          <span>Load Model</span>
          <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;">
            <span class="dot ${fitDot}"></span>
            ${
              estErr
                ? "Estimate unavailable"
                : est
                  ? `${est.total_gb.toFixed(2)} / ${est.vram_total_gb.toFixed(0)} GiB GPU`
                  : "Estimating VRAM..."
            }
          </span>
        </div>
        ${
          quants.length === 0
            ? `<div class="inline-msg warn">No Water quant checkpoints found. Download one from OhRats Hub or add a folder in Settings.</div>`
            : `
          <div class="field">
            <label for="lm-model">Water Quant</label>
            <select id="lm-model">
              ${quants.map((m) => `<option value="${esc(m.id)}" ${m.id === selId ? "selected" : ""}>${fmtModelOption(m)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="lm-drafter">Speculative Drafter (DFlash-2)</label>
            <select id="lm-drafter">
              <option value="auto" ${choice === "auto" ? "selected" : ""}>Auto (${esc(autoD ? autoD.name : "target only")})</option>
              <option value="none" ${choice === "none" ? "selected" : ""}>None (target only)</option>
              ${drafters.map((d) => `<option value="${esc(d.id)}" ${choice === d.id ? "selected" : ""}>${esc(d.name)} (${d.size_gb.toFixed(2)} GiB)</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
              <label for="lm-ctx-num" style="margin:0;">Context Length</label>
              <div class="seg-group" role="group" aria-label="Context Mode">
                <button type="button" class="seg-btn ${store.loadContextMode === "auto" ? "active" : ""}" data-lm-ctxmode="auto">Auto</button>
                <button type="button" class="seg-btn ${store.loadContextMode === "custom" ? "active" : ""}" data-lm-ctxmode="custom" ${!est ? "disabled" : ""}>Custom</button>
              </div>
            </div>
            ${
              estErr
                ? `<div class="inline-msg err">${esc(estErr)}</div>`
                : !est
                  ? `<div class="mono muted" style="font-size:11.5px;">Estimating optimal context for this GPU...</div>`
                  : store.loadContextMode === "custom"
                    ? `
                  <div style="display:flex;align-items:center;gap:10px;margin-top:4px;">
                    <input id="lm-ctx-range" type="range" min="${sliderMin}" max="${nativeMax}" step="${sliderStep}" value="${Math.min(curCtx, nativeMax)}" style="flex:1;" />
                    <input id="lm-ctx-num" type="number" min="${sliderMin}" max="${nativeMax}" step="1024" value="${curCtx}" style="width:116px;" />
                  </div>
                  <div class="mono muted" style="font-size:11px;">Fits up to ${maxFittable.toLocaleString()} on this GPU | model native max ${nativeMax.toLocaleString()}</div>`
                    : `<div class="mono muted" style="font-size:11.5px;">Optimal fit: ${est.chosen_context.toLocaleString()} tokens (fittable up to ${maxFittable.toLocaleString()} | native ${nativeMax.toLocaleString()})</div>`
            }
          </div>
          ${
            showCpuOffloadControl
              ? `
          <div class="field">
            <label for="lm-cpu-embed" style="display:flex;align-items:center;gap:8px;cursor:${selCpuForced ? "default" : "pointer"};margin:0;">
              <input id="lm-cpu-embed" type="checkbox" ${cpuEmbedChecked ? "checked" : ""} ${selCpuForced ? "disabled" : ""} />
              <span>CPU-RAM Offload (embed_tokens on CPU RAM)</span>
            </label>
            <div class="mono muted" style="font-size:11px;">${esc(cpuOffloadHelp)}</div>
          </div>`
              : ""
          }
          ${
            est
              ? `
            <div class="metric-strip" style="grid-template-columns:repeat(3,minmax(0,1fr));">
              <div class="metric-cell"><span>Weights (GPU)</span><strong>${est.weights_gb.toFixed(2)} GiB</strong></div>
              <div class="metric-cell"><span>KV Cache</span><strong>${est.kv_gb.toFixed(2)} GiB</strong></div>
              <div class="metric-cell"><span>Est. Total</span><strong>${est.total_gb.toFixed(2)} GiB</strong></div>
            </div>
            <div class="mono ${est.fits === "exceeds" ? "inline-msg err" : "muted"}" style="font-size:11px;line-height:1.45;">
              ${
                est.cpu_offload_gb > 0
                  ? `<div><strong>CPU RAM offload:</strong> ${est.cpu_offload_gb.toFixed(2)} GiB (${esc(offloadParts.join(", ") || "non-GPU tensors")}) | disk ${est.disk_weights_gb.toFixed(2)} GiB</div>`
                  : ""
              }
              <div><strong>Runtime plan:</strong> ${esc(est.kv_label)}</div>
              <div>${esc(est.reason)}</div>
            </div>`
              : ""
          }`
        }
        <div id="lm-err" class="inline-msg err"></div>
        <div class="dialog-actions">
          <button class="or-button secondary" id="lm-cancel">Cancel</button>
          <button class="or-button" id="lm-start" ${quants.length === 0 || (est && est.fits === "exceeds") ? "disabled" : ""}>Load Model</button>
        </div>
      </div>
    </dialog>`;
}

function renderServerSettingsModal(): string {
  if (!store.showServerSettingsModal) return "";
  const st = store.snap?.settings;
  if (!st) return "";
  return `
    <dialog class="or-dialog" id="ss-dialog" open>
      <div class="dialog-body">
        <div class="section-head"><span>Server Settings</span></div>
        <div class="grid2">
          <div class="field">
            <label for="ss-host">Host</label>
            <input id="ss-host" type="text" value="${esc(st.host)}" />
          </div>
          <div class="field">
            <label for="ss-port">Port</label>
            <input id="ss-port" type="number" min="1" max="65535" value="${st.port}" />
          </div>
        </div>
        <div class="mono muted" style="font-size:11px;">Use 0.0.0.0 to accept connections from other machines. Applying a new host or port rebinds the listener.</div>
        <div class="field">
          <label for="ss-apikey">WATER_API_KEY (${st.api_key_configured ? "configured, leave blank to keep" : "not set"})</label>
          <input id="ss-apikey" type="password" placeholder="leave blank to keep" autocomplete="off" />
        </div>
        <div class="mono muted" style="font-size:11px;word-break:break-all;">${esc(st.env_path)} | Password: ${st.password_configured ? "set" : "open"}</div>
        <div id="ss-err" class="inline-msg err"></div>
        <div class="dialog-actions">
          <button class="or-button secondary" id="ss-cancel">Cancel</button>
          <button class="or-button" id="ss-apply">Apply &amp; Rebind</button>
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

export function mountPage(
  pageId: PageId,
  pageTitle: string,
  renderBody: () => string,
  bindBody: (signal: AbortSignal) => void,
  opts?: { flush?: boolean; onStateLoaded?: () => void }
): void {
  installTelemetryHooks();

  const curPage = {
    id: pageId,
    title: pageTitle,
    render: renderBody,
    bind: bindBody,
    flush: !!opts?.flush,
  };
  store.page = curPage.id;

  const setLensTo = (el: HTMLElement | null, instant: boolean): void => {
    const navEl = document.getElementById("sidebar-nav");
    const lensEl = document.getElementById("nav-active-lens");
    const frameEl = document.getElementById("nav-active-frame");
    if (!navEl || !lensEl || !frameEl || !el) return;
    const top = el.offsetTop;
    const height = el.offsetHeight;
    const bottom = Math.max(0, navEl.scrollHeight - top - height);
    lensEl.style.transition = instant ? "none" : "";
    frameEl.style.transition = instant ? "none" : "";
    navEl.style.setProperty("--lens-top", `${top}px`);
    navEl.style.setProperty("--lens-bottom", `${bottom}px`);
    navEl.style.setProperty("--lens-y", `${top}px`);
    navEl.style.setProperty("--lens-h", `${height}px`);
    if (instant) void navEl.offsetHeight;
  };

  const syncActiveNav = (id: PageId, instant: boolean, pending = false): void => {
    const navEl = document.getElementById("sidebar-nav");
    const frameEl = document.getElementById("nav-active-frame");
    if (!navEl) return;
    navEl.querySelectorAll<HTMLAnchorElement>(".nav-link").forEach((el) => {
      const isMatch = el.dataset.navId === id;
      el.classList.toggle("active", isMatch);
      if (isMatch) el.setAttribute("aria-current", "page");
      else el.removeAttribute("aria-current");
    });
    const target = navEl.querySelector<HTMLElement>(`.nav-link[data-nav-id="${id}"]`);
    if (target) {
      setLensTo(target, instant);
      navEl.classList.add("has-lens");
      frameEl?.classList.toggle("nav-pending", pending);
    } else {
      navEl.classList.remove("has-lens");
      frameEl?.classList.remove("nav-pending");
    }
    document.getElementById("btn-open-settings")?.classList.toggle("active", id === "settings" || store.showSettingsModal);
  };

  const ensureShellMounted = (): boolean => {
    const root = document.getElementById("app")!;
    if (store.authRequired) return false;
    if (root.querySelector(".site-shell")) return true;

    if (_shellController) _shellController.abort();
    _shellController = new AbortController();
    const sSignal = _shellController.signal;

    root.innerHTML = `
      <div class="site-shell ${store.mobileMenuOpen ? "mobile-open" : ""}">
        <div class="sidebar-backdrop" id="sidebar-backdrop"></div>
        <button type="button" class="sidebar-toggle" id="sidebar-toggle" aria-label="Toggle sidebar" title="Toggle sidebar">
          <svg class="sidebar-chevron" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true">
            <path d="M10 3L5 8l5 5"></path>
            <path d="M12.5 5L9.5 8l3 3" opacity="0.45"></path>
          </svg>
        </button>
        <aside class="site-sidebar" aria-label="Primary navigation">
          <div class="site-brand">
            <strong>Water</strong>
          </div>
          <div class="sidebar-scroll">
            <nav class="sidebar-section" id="sidebar-nav">
              ${NAV.map(
                ([id, label, href]) =>
                  `<a class="nav-link ${curPage.id === id ? "active" : ""}" data-nav-id="${id}" href="${href}" title="${label}"${curPage.id === id ? ' aria-current="page"' : ""}>
                    <span class="nav-icon">${navIcon(id)}</span>
                    <span class="nav-panel">
                      <span class="nav-label">${label}</span>
                    </span>
                  </a>`
              ).join("")}
              <div class="nav-active-lens" id="nav-active-lens" aria-hidden="true">
                ${NAV.map(
                  ([id, label]) =>
                    `<div class="nav-item-clone">
                      <span class="nav-icon">${navIcon(id)}</span>
                      <span class="nav-panel">
                        <span class="nav-label">${label}</span>
                      </span>
                    </div>`
                ).join("")}
              </div>
              <div class="nav-active-frame" id="nav-active-frame" aria-hidden="true"></div>
            </nav>
          </div>
        </aside>
        <div class="main-col">
          <header class="topbar">
            <div class="topbar-left">
              <button type="button" class="icon-button mobile-menu-trigger" id="btn-mobile-menu" aria-label="Open navigation">
                ${menuIcon()}
              </button>
              <div class="topbar-title" id="topbar-title">${esc(curPage.title)}</div>
            </div>
            <div class="hw-strip" id="hw-strip">${renderHwStrip()}</div>
          </header>
          <main class="content ${curPage.flush ? "flush" : "page"}" id="page-main"></main>
        </div>
      </div>
      <div id="modals-root"></div>
      <div class="global-focus-reticle" id="global-focus-reticle" aria-hidden="true"></div>`;

    syncOhRatsThemeToggle(sSignal);
    syncActiveNav(curPage.id, true, false);

    window.addEventListener("resize", () => {
      syncActiveNav(curPage.id, true, false);
    }, { signal: sSignal });

    document.getElementById("sidebar-toggle")?.addEventListener("click", () => {
      if (window.innerWidth <= 960) {
        store.mobileMenuOpen = false;
        render();
      } else {
        const next = document.documentElement.dataset.sidebar === "closed" ? "open" : "closed";
        setSidebarState(next);
      }
    }, { signal: sSignal });
    document.getElementById("btn-mobile-menu")?.addEventListener("click", () => {
      store.mobileMenuOpen = !store.mobileMenuOpen;
      document.querySelector(".site-shell")?.classList.toggle("mobile-open", store.mobileMenuOpen);
    }, { signal: sSignal });
    document.getElementById("sidebar-backdrop")?.addEventListener("click", () => {
      store.mobileMenuOpen = false;
      document.querySelector(".site-shell")?.classList.remove("mobile-open");
    }, { signal: sSignal });

    // One global sliding HUD focus reticle for the entire app (sidebar tabs, collapse toggle, buttons, inputs, selects, seg-groups).
    const globalReticle = document.getElementById("global-focus-reticle");
    let _globalFocusTarget: HTMLElement | null = null;
    let _lastInputWasKeyboard = false;
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Tab" || ev.key.startsWith("Arrow") || ev.key === "Home" || ev.key === "End") {
        _lastInputWasKeyboard = true;
      }
    }, { capture: true, signal: sSignal });
    const isGlobalReticleTarget = (el: Element | null): el is HTMLElement => {
      if (!(el instanceof HTMLElement)) return false;
      if (el.matches("input[type=\"text\"], input[type=\"number\"], input[type=\"password\"], input[type=\"search\"], textarea")) {
        return _lastInputWasKeyboard;
      }
      return el.matches(":focus-visible");
    };
    const placeGlobalReticle = (el: HTMLElement, instant: boolean): void => {
      if (!globalReticle) return;
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) {
        globalReticle.classList.remove("is-visible");
        return;
      }
      const isNav = el.classList.contains("nav-link");
      const isField = el.matches("input:not([type=\"checkbox\"]):not([type=\"radio\"]), textarea, select");
      const pad = isNav ? 0 : isField ? 2 : 3;
      const left = isNav ? r.left + 2 : r.left - pad;
      const top = isNav ? r.top + 2 : r.top - pad;
      const width = isNav ? r.width - 4 : r.width + pad * 2;
      const height = isNav ? r.height - 4 : r.height + pad * 2;
      globalReticle.style.transition = instant ? "none" : "";
      globalReticle.style.transform = `translate3d(${Math.round(left)}px, ${Math.round(top)}px, 0)`;
      globalReticle.style.width = `${Math.round(width)}px`;
      globalReticle.style.height = `${Math.round(height)}px`;
      if (instant) void globalReticle.offsetHeight;
    };
    document.addEventListener("focusin", (ev) => {
      if (!globalReticle) return;
      const el = ev.target as Element | null;
      if (!isGlobalReticleTarget(el)) {
        _globalFocusTarget = null;
        globalReticle.classList.remove("is-visible");
        return;
      }
      const wasVisible = globalReticle.classList.contains("is-visible");
      _globalFocusTarget = el;
      if (!wasVisible) {
        placeGlobalReticle(el, true);
        requestAnimationFrame(() => {
          globalReticle.classList.add("is-visible");
          globalReticle.style.transition = "";
        });
      } else {
        placeGlobalReticle(el, false);
      }
    }, { signal: sSignal });
    document.addEventListener("focusout", (ev) => {
      if (!globalReticle) return;
      const next = ev.relatedTarget as Element | null;
      if (!next) {
        _globalFocusTarget = null;
        globalReticle.classList.remove("is-visible");
      }
    }, { signal: sSignal });
    document.addEventListener("pointerdown", () => {
      _lastInputWasKeyboard = false;
      _globalFocusTarget = null;
      globalReticle?.classList.remove("is-visible");
    }, { capture: true, signal: sSignal });
    document.addEventListener("beforetoggle", (ev) => {
      const tip = ev.target;
      if (!(tip instanceof HTMLElement) || !tip.classList.contains("info-tip")) return;
      const tEv = ev as Event & { newState?: string };
      if (tEv.newState !== "open") return;
      const btn = tip.closest(".info-wrap")?.querySelector<HTMLElement>(".info-btn");
      if (!btn) return;
      const r = btn.getBoundingClientRect();
      const shouldFlip = r.left + r.width / 2 > window.innerWidth / 2 || r.left + 320 > window.innerWidth;
      tip.classList.toggle("is-flipped", shouldFlip);
    }, { capture: true, signal: sSignal });
    window.addEventListener("scroll", () => {
      if (_globalFocusTarget && globalReticle?.classList.contains("is-visible")) {
        placeGlobalReticle(_globalFocusTarget, true);
      }
    }, { capture: true, passive: true, signal: sSignal });
    window.addEventListener("resize", () => {
      if (_globalFocusTarget && globalReticle?.classList.contains("is-visible")) {
        placeGlobalReticle(_globalFocusTarget, true);
      }
    }, { signal: sSignal });

    // Scoped game-menu keyboard navigation inside #sidebar-nav (never affects <main> or inputs).
    document.getElementById("sidebar-nav")?.addEventListener("keydown", (ev) => {
      const links = Array.from(
        (ev.currentTarget as HTMLElement).querySelectorAll<HTMLAnchorElement>(".nav-link")
      );
      if (links.length === 0) return;
      const cur = (ev.target as Element | null)?.closest<HTMLAnchorElement>(".nav-link");
      const idx = cur ? links.indexOf(cur) : -1;
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        links[(idx + 1) % links.length].focus();
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        links[(idx - 1 + links.length) % links.length].focus();
      } else if (ev.key === "Home") {
        ev.preventDefault();
        links[0].focus();
      } else if (ev.key === "End") {
        ev.preventDefault();
        links[links.length - 1].focus();
      } else if (ev.key === " " && cur) {
        ev.preventDefault();
        cur.click();
      }
    }, { signal: sSignal });

    // Intercept internal links for zero-reload atomic fragment swaps.
    document.addEventListener("click", (ev) => {
      if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
      const a = (ev.target as Element | null)?.closest<HTMLAnchorElement>('a[href^="/"]');
      if (!a || a.target === "_blank" || a.hasAttribute("download")) return;
      const url = new URL(a.getAttribute("href")!, window.location.origin);
      if (url.origin !== window.location.origin || !hasFragmentRoute(url.pathname)) return;
      ev.preventDefault();
      if (url.pathname === window.location.pathname && url.search === window.location.search) {
        store.mobileMenuOpen = false;
        document.querySelector(".site-shell")?.classList.remove("mobile-open");
        return;
      }
      navigate(url.pathname + url.search, true);
    }, { signal: sSignal });

    window.addEventListener("popstate", () => {
      navigate(window.location.pathname + window.location.search, false);
    }, { signal: sSignal });

    return true;
  };

  const navigate = async (href: string, push: boolean): Promise<void> => {
    const url = new URL(href, window.location.origin);
    const loader = loadFragment(url.pathname);
    if (!loader) {
      closeSSE();
      window.location.href = href;
      return;
    }

    const seq = ++_navSeq;
    const targetId = (url.pathname === "/" ? "models" : url.pathname.slice(1)) as PageId;
    store.mobileMenuOpen = false;
    document.querySelector(".site-shell")?.classList.remove("mobile-open");
    // Glide sliding border + color mask immediately on click, before chunk resolves.
    syncActiveNav(targetId, false, true);

    try {
      const spec = await loader;
      if (seq !== _navSeq) return;
      if (push) history.pushState({}, "", url.pathname + url.search);
      curPage.id = spec.id;
      curPage.title = spec.title;
      curPage.render = spec.render;
      curPage.bind = spec.bind;
      curPage.flush = !!spec.flush;
      store.page = spec.id;
      document.title = `${spec.title} | Water`;
      spec.onEnter?.(url);
      render();
      syncActiveNav(spec.id, false, false);
    } catch {
      if (seq !== _navSeq) return;
      closeSSE();
      window.location.href = href;
    }
  };

  const render = (): void => {
    if (_pageController) _pageController.abort();
    _pageController = new AbortController();
    const signal = _pageController.signal;

    const root = document.getElementById("app")!;
    if (store.authRequired) {
      if (_shellController) {
        _shellController.abort();
        _shellController = null;
      }
      root.innerHTML = `
        <div style="min-height:100vh;display:grid;place-items:center;padding:24px;">
          <div style="width:min(100%,360px);display:flex;flex-direction:column;gap:14px;">
            <div class="site-brand" style="padding:0;min-height:0;">
              <strong>Water</strong>
            </div>
            <div class="field"><label for="login-pw">Password</label><input id="login-pw" type="password" /></div>
            <button class="or-button" id="btn-login">Sign In</button>
            ${store.authError ? `<div class="inline-msg err">${esc(store.authError)}</div>` : ""}
          </div>
        </div>`;
      document.getElementById("btn-login")?.addEventListener("click", async () => {
        const pw = (document.getElementById("login-pw") as HTMLInputElement).value;
        try {
          await api("/api/v1/login", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ password: pw }),
          });
          store.authError = "";
          await loadState();
        } catch (e) {
          store.authError = (e as Error).message;
          render();
        }
      }, { signal });
      return;
    }

    ensureShellMounted();

    const shellEl = root.querySelector<HTMLElement>(".site-shell");
    shellEl?.classList.toggle("mobile-open", store.mobileMenuOpen);

    const titleEl = document.getElementById("topbar-title");
    if (titleEl) titleEl.textContent = curPage.title;

    const stripEl = document.getElementById("hw-strip");
    if (stripEl) stripEl.innerHTML = renderHwStrip();

    const mainEl = document.getElementById("page-main");
    if (mainEl) {
      const active = document.activeElement as HTMLElement | null;
      const restoreId = active && mainEl.contains(active) ? active.id : "";
      const selStart = active instanceof HTMLInputElement || active instanceof HTMLTextAreaElement ? active.selectionStart : null;
      const selEnd = active instanceof HTMLInputElement || active instanceof HTMLTextAreaElement ? active.selectionEnd : null;
      const isPageSwap = curPage.id !== _lastRenderedPageId;
      _lastRenderedPageId = curPage.id;
      mainEl.className = `content ${curPage.flush ? "flush" : isPageSwap ? "page page-enter" : "page"}`;
      mainEl.innerHTML = curPage.render();
      if (!isPageSwap && restoreId) {
        const nextEl = document.getElementById(restoreId);
        if (nextEl instanceof HTMLElement && mainEl.contains(nextEl)) {
          nextEl.focus({ preventScroll: true });
          if (
            selStart !== null &&
            selEnd !== null &&
            (nextEl instanceof HTMLInputElement || nextEl instanceof HTMLTextAreaElement)
          ) {
            try { nextEl.setSelectionRange(selStart, selEnd); } catch {}
          }
        }
      }
    }

    const modalsEl = document.getElementById("modals-root");
    if (modalsEl) {
      modalsEl.innerHTML =
        renderDownloadModal() +
        renderLoadModal() +
        renderServerSettingsModal() +
        renderSettingsModal() +
        renderConfirmModal();
    }

    document.getElementById("btn-open-settings")?.classList.toggle("active", curPage.id === "settings" || store.showSettingsModal);
    if (store.showSettingsModal) {
      bindSettingsEvents(signal);
    }

    window.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (store.confirmModal) { store.confirmModal = null; render(); }
      else if (store.showSettingsModal) { store.showSettingsModal = false; render(); }
      else if (store.showDownloadModal) { store.showDownloadModal = false; render(); }
      else if (store.showLoadModal) { store.showLoadModal = false; render(); }
      else if (store.showServerSettingsModal) { store.showServerSettingsModal = false; render(); }
      else if (store.mobileMenuOpen) { store.mobileMenuOpen = false; render(); }
    }, { signal });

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
        store.modelMsg = `Started downloading ${repo}${subdir ? "/" + subdir : ""}.`;
        await loadState();
      } catch (e) {
        const errEl = document.getElementById("dl-err");
        if (errEl) errEl.textContent = (e as Error).message;
      }
    }, { signal });

    document.getElementById("lm-cancel")?.addEventListener("click", () => {
      store.showLoadModal = false;
      render();
    }, { signal });
    document.getElementById("lm-model")?.addEventListener("change", (e) => {
      store.loadModelId = (e.currentTarget as HTMLSelectElement).value;
      store.loadDrafterChoice = "auto";
      store.loadContextMode = "auto";
      store.loadContextLen = 0;
      store.loadCpuEmbed = false;
      store.loadEstimate = null;
      scheduleLoadEstimate();
      render();
    }, { signal });
    document.getElementById("lm-cpu-embed")?.addEventListener("change", (e) => {
      store.loadCpuEmbed = (e.currentTarget as HTMLInputElement).checked;
      if (store.loadContextMode === "auto") store.loadContextLen = 0;
      scheduleLoadEstimate();
    }, { signal });
    document.getElementById("lm-drafter")?.addEventListener("change", (e) => {
      store.loadDrafterChoice = (e.currentTarget as HTMLSelectElement).value;
      scheduleLoadEstimate();
    }, { signal });
    document.querySelectorAll<HTMLButtonElement>("[data-lm-ctxmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        store.loadContextMode = btn.dataset.lmCtxmode as "auto" | "custom";
        if (store.loadContextMode === "custom" && store.loadEstimate?.chosen_context) {
          store.loadContextLen = store.loadEstimate.chosen_context;
        }
        scheduleLoadEstimate();
        render();
      }, { signal });
    });
    document.getElementById("lm-ctx-range")?.addEventListener("input", (e) => {
      const val = parseInt((e.currentTarget as HTMLInputElement).value, 10);
      if (Number.isFinite(val) && val > 0) {
        store.loadContextLen = val;
        const numEl = document.getElementById("lm-ctx-num") as HTMLInputElement | null;
        if (numEl) numEl.value = String(val);
        scheduleLoadEstimate();
      }
    }, { signal });
    document.getElementById("lm-ctx-num")?.addEventListener("input", (e) => {
      const val = parseInt((e.currentTarget as HTMLInputElement).value, 10);
      if (Number.isFinite(val) && val > 0) {
        store.loadContextLen = val;
        const rangeEl = document.getElementById("lm-ctx-range") as HTMLInputElement | null;
        if (rangeEl) rangeEl.value = String(val);
        scheduleLoadEstimate();
      }
    }, { signal });
    document.getElementById("lm-start")?.addEventListener("click", async () => {
      const s = store.snap;
      if (!s) return;
      const modelEl = document.getElementById("lm-model") as HTMLSelectElement | null;
      const drafterEl = document.getElementById("lm-drafter") as HTMLSelectElement | null;
      const mid = modelEl?.value || "";
      const choice = drafterEl?.value || "auto";
      if (!mid) return;
      const sel = s.models.find((m) => m.id === mid);
      const autoD = s.models.find((d) => d.kind === "water_drafter" && d.has_manifest && d.name === sel?.compatible_drafter);
      const did = choice === "auto" ? autoD?.id || "" : choice === "none" ? "" : choice;
      const reqCtx = store.loadContextMode === "custom" ? store.loadContextLen : 0;
      const cpuEmbed = Boolean(sel?.cpu_embed_forced || store.loadCpuEmbed);
      const startReq = async (force: boolean) => {
        await api("/api/v1/serve/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_id: mid,
            drafter_id: did || undefined,
            max_seq_len: reqCtx,
            cpu_embed: cpuEmbed,
            force_unload: force,
          }),
        });
        store.showLoadModal = false;
        store.serverErr = "";
        store.serverMsg = "Starting serving daemon...";
        await loadState();
      };
      try {
        await startReq(false);
      } catch (e: any) {
        if (e.busy && e.lease?.state === "serving") {
          store.showLoadModal = false;
          store.confirmModal = {
            title: "Switch active model",
            body: `Unload ${e.lease.label} from GPU and load the selected model?`,
            confirmLabel: "Unload & Load",
            onConfirm: () => startReq(true).catch((err) => {
              store.serverErr = (err as Error).message;
              triggerRender();
            }),
          };
          render();
        } else {
          const errEl = document.getElementById("lm-err");
          if (errEl) errEl.textContent = e.message;
          else {
            store.serverErr = e.message;
            render();
          }
        }
      }
    }, { signal });

    document.getElementById("ss-cancel")?.addEventListener("click", () => {
      store.showServerSettingsModal = false;
      render();
    }, { signal });
    document.getElementById("ss-apply")?.addEventListener("click", async () => {
      const host = ((document.getElementById("ss-host") as HTMLInputElement | null)?.value || "").trim();
      const port = parseInt((document.getElementById("ss-port") as HTMLInputElement | null)?.value || "0", 10);
      const apiKey = ((document.getElementById("ss-apikey") as HTMLInputElement | null)?.value || "").trim();
      const errEl = document.getElementById("ss-err");
      if (!host) {
        if (errEl) errEl.textContent = "Host cannot be empty.";
        return;
      }
      if (!Number.isFinite(port) || port < 1 || port > 65535) {
        if (errEl) errEl.textContent = "Port must be between 1 and 65535.";
        return;
      }
      const payload: Record<string, unknown> = { host, port };
      if (apiKey) payload.api_key = apiKey;
      try {
        const res = await api<{ rebound?: boolean; host?: string; port?: number }>("/api/v1/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        store.showServerSettingsModal = false;
        if (res.rebound && res.port) {
          const navHost = !res.host || res.host === "0.0.0.0" || res.host === "::" ? window.location.hostname : res.host;
          const target = `${window.location.protocol}//${navHost}:${res.port}${window.location.pathname}`;
          store.serverMsg = `Rebinding to ${target}...`;
          render();
          closeSSE();
          window.setTimeout(() => { window.location.href = target; }, 650);
        } else {
          store.serverMsg = "Server settings updated.";
          store.serverErr = "";
          await loadState();
        }
      } catch (e) {
        if (errEl) errEl.textContent = (e as Error).message;
        else {
          store.serverErr = (e as Error).message;
          render();
        }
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

    curPage.bind(signal);
  };

  setRenderCallback(render);
  render();
  loadState()
    .then(() => { opts?.onStateLoaded?.(); })
    .catch(() => {});
  connectSSE(() => {
    const strip = document.getElementById("hw-strip");
    if (strip) strip.innerHTML = renderHwStrip();
  });
}

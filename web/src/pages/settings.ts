import { esc, info } from "../components/ui";
import { api, loadState, store, triggerRender } from "../state/store";

function msgHtml(key: string): string {
  const m = store.settingsMsg[key];
  if (!m) return "";
  return `<span class="inline-msg ${m.kind}">${esc(m.text)}</span>`;
}

function currentThemeMode(): "dark" | "light" {
  const root = document.documentElement;
  return root.classList.contains("dark") || root.dataset.theme === "dark" ? "dark" : "light";
}

function renderSettingsPanel(): string {
  const st = store.snap?.settings;
  if (store.settingsTab === "appearance") {
    const mode = currentThemeMode();
    return `
      <div class="settings-panel-head">
        <h3>Appearance</h3>
        <p class="muted">Choose the surface polarity for the Water console. Saved automatically in this browser.</p>
      </div>
      <div class="theme-choice-grid" role="group" aria-label="Theme">
        <button type="button" class="theme-choice-card ${mode === "dark" ? "active" : ""}" data-theme-choice="dark" aria-pressed="${mode === "dark"}">
          <span class="theme-preview theme-preview-dark" aria-hidden="true">
            <span class="tp-rail"><i></i><i></i><i></i></span>
            <span class="tp-main"><span class="tp-bar"></span><span class="tp-body"></span></span>
          </span>
          <span class="theme-choice-meta">
            <strong>DARK</strong>
            <span class="mono muted">Charcoal ground, bronze hairlines</span>
          </span>
        </button>
        <button type="button" class="theme-choice-card ${mode === "light" ? "active" : ""}" data-theme-choice="light" aria-pressed="${mode === "light"}">
          <span class="theme-preview theme-preview-light" aria-hidden="true">
            <span class="tp-rail"><i></i><i></i><i></i></span>
            <span class="tp-main"><span class="tp-bar"></span><span class="tp-body"></span></span>
          </span>
          <span class="theme-choice-meta">
            <strong>LIGHT</strong>
            <span class="mono muted">Paper ground, crisp ink contrast</span>
          </span>
        </button>
      </div>
    `;
  }
  if (!st) return `<div class="muted mono" style="padding:12px 0;">Loading settings...</div>`;

  if (store.settingsTab === "credentials") {
    return `
      <div class="settings-panel-head">
        <h3>Credentials</h3>
        <p class="muted">Stored locally in <code>${esc(st.env_path)}</code></p>
      </div>
      <div class="settings-status-row mono muted">
        <span>HF_TOKEN: <strong>${st.hf_token_configured ? "set" : "unset"}</strong></span>
        <span>PASSWORD: <strong>${st.password_configured ? "set" : "open"}</strong></span>
        <span>API_KEY: <strong>${st.api_key_configured ? "set" : "unset"}</strong></span>
      </div>
      <div class="field">
        <label for="s-hftok">HF_TOKEN</label>
        <input id="s-hftok" type="password" placeholder="leave blank to keep" autocomplete="off" />
      </div>
      <div class="field">
        <label for="s-pass">WATER_PASSWORD</label>
        <input id="s-pass" type="password" placeholder="leave blank to keep" autocomplete="off" />
      </div>
      <div class="field">
        <label for="s-apikey">WATER_API_KEY</label>
        <input id="s-apikey" type="password" placeholder="leave blank to keep" autocomplete="off" />
      </div>
      <div style="display:flex;align-items:center;gap:12px;margin-top:4px;">
        <button class="or-button" id="btn-save-secrets">Update Credentials</button>
        ${msgHtml("secrets")}
      </div>
    `;
  }

  if (store.settingsTab === "network") {
    return `
      <div class="settings-panel-head">
        <h3>Server Network ${info("Verifies the new address is free before switching, saves it to your local config, and redirects.")}</h3>
        <p class="muted">Configure the local HTTP and OpenAI-compatible API listener.</p>
      </div>
      <div class="grid2">
        <div class="field">
          <label for="s-host">Host</label>
          <input id="s-host" type="text" value="${esc(st.host)}" />
        </div>
        <div class="field">
          <label for="s-port">Port</label>
          <input id="s-port" type="number" min="1" max="65535" value="${st.port}" />
        </div>
      </div>
      <div class="mono muted" style="font-size:11px;">Use 0.0.0.0 to accept connections from other machines on your network.</div>
      <div style="display:flex;align-items:center;gap:12px;margin-top:4px;">
        <button class="or-button" id="btn-save-server">Apply &amp; Rebind</button>
        ${msgHtml("server")}
      </div>
    `;
  }

  return `
    <div class="settings-panel-head">
      <h3>Model Storage</h3>
      <p class="muted">Directories scanned for Water quants, DFlash-2 drafters, and BF16 base checkpoints.</p>
    </div>
    <div>
      ${st.model_dirs
        .map(
          (d, i) => `
        <div class="dir-row">
          <span class="dir-path">${esc(d)}</span>
          <button class="text-action" data-rm-dir="${i}">Remove</button>
        </div>`
        )
        .join("")}
    </div>
    <div style="display:flex;gap:8px;">
      <input id="s-add-dir" type="text" placeholder="/path/to/models" />
      <button class="or-button secondary sm" id="btn-add-dir">Add</button>
    </div>
    <label style="display:flex;align-items:flex-start;gap:8px;font-size:13px;cursor:pointer;">
      <input id="s-hfcache" type="checkbox" ${st.include_hf_cache ? "checked" : ""} style="margin-top:3px;" />
      <span>
        Scan Hugging Face Hub cache
        <span class="mono muted" style="display:block;font-size:11px;word-break:break-all;">${esc(st.hf_cache_path)}</span>
      </span>
    </label>
    <div class="field">
      <label for="s-out">Download &amp; Quantization Output Directory</label>
      <input id="s-out" type="text" value="${esc(st.output_dir)}" />
    </div>
    <div style="display:flex;align-items:center;gap:12px;margin-top:4px;">
      <button class="or-button" id="btn-save-storage">Save Storage</button>
      ${msgHtml("storage")}
    </div>
  `;
}

export function renderSettingsModal(): string {
  if (!store.showSettingsModal) return "";
  return `
    <dialog class="or-dialog settings-dialog" id="settings-dialog" open>
      <div class="settings-modal-shell">
        <aside class="settings-modal-nav">
          <div class="settings-modal-title">Settings</div>
          <button type="button" class="settings-nav-btn ${store.settingsTab === "storage" ? "active" : ""}" data-stab="storage">Storage</button>
          <button type="button" class="settings-nav-btn ${store.settingsTab === "credentials" ? "active" : ""}" data-stab="credentials">Credentials</button>
          <button type="button" class="settings-nav-btn ${store.settingsTab === "network" ? "active" : ""}" data-stab="network">Network</button>
          <button type="button" class="settings-nav-btn ${store.settingsTab === "appearance" ? "active" : ""}" data-stab="appearance">Appearance</button>
        </aside>
        <div class="settings-modal-body">
          <button type="button" class="modal-close-btn" id="settings-close" aria-label="Close settings">&times;</button>
          ${renderSettingsPanel()}
        </div>
      </div>
    </dialog>
  `;
}

export function renderSettings(): string {
  return `
    <div class="settings-page-center">
      <div class="settings-modal-shell inline">
        <aside class="settings-modal-nav">
          <div class="settings-modal-title">Settings</div>
          <button type="button" class="settings-nav-btn ${store.settingsTab === "storage" ? "active" : ""}" data-stab="storage">Storage</button>
          <button type="button" class="settings-nav-btn ${store.settingsTab === "credentials" ? "active" : ""}" data-stab="credentials">Credentials</button>
          <button type="button" class="settings-nav-btn ${store.settingsTab === "network" ? "active" : ""}" data-stab="network">Network</button>
          <button type="button" class="settings-nav-btn ${store.settingsTab === "appearance" ? "active" : ""}" data-stab="appearance">Appearance</button>
        </aside>
        <div class="settings-modal-body">
          ${renderSettingsPanel()}
        </div>
      </div>
    </div>
  `;
}

export function bindSettingsEvents(signal: AbortSignal): void {
  document.querySelectorAll<HTMLButtonElement>("[data-stab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      store.settingsTab = btn.dataset.stab as "storage" | "credentials" | "network" | "appearance";
      triggerRender();
    }, { signal });
  });

  const syncThemeCards = () => {
    const mode = currentThemeMode();
    document.querySelectorAll<HTMLButtonElement>("[data-theme-choice]").forEach((card) => {
      const isMatch = card.dataset.themeChoice === mode;
      card.classList.toggle("active", isMatch);
      card.setAttribute("aria-pressed", String(isMatch));
    });
  };
  document.querySelectorAll<HTMLButtonElement>("[data-theme-choice]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = btn.dataset.themeChoice === "light" ? "light" : "dark";
      const root = document.documentElement;
      const ohratsTheme = (window as unknown as { OhRatsTheme?: { apply: (t: string, p: boolean) => void } }).OhRatsTheme;
      if (ohratsTheme) {
        ohratsTheme.apply(next, true);
      } else {
        root.classList.toggle("dark", next === "dark");
        root.dataset.theme = next;
        try { localStorage.setItem("theme", next); } catch {}
      }
      syncThemeCards();
    }, { signal });
  });
  window.addEventListener("ohrats:theme", syncThemeCards, { signal });

  document.getElementById("settings-close")?.addEventListener("click", () => {
    store.showSettingsModal = false;
    triggerRender();
  }, { signal });

  document.querySelectorAll<HTMLButtonElement>("[data-rm-dir]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const st = store.snap?.settings;
      if (!st) return;
      const idx = parseInt(btn.dataset.rmDir || "-1", 10);
      const next = st.model_dirs.filter((_, i) => i !== idx);
      await api("/api/v1/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_dirs: next }) });
      await loadState(true);
    }, { signal });
  });

  document.getElementById("btn-add-dir")?.addEventListener("click", async () => {
    const st = store.snap?.settings;
    if (!st) return;
    const val = (document.getElementById("s-add-dir") as HTMLInputElement).value.trim();
    if (!val) return;
    const next = Array.from(new Set([...st.model_dirs, val]));
    await api("/api/v1/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_dirs: next }) });
    await loadState(true);
  }, { signal });

  document.getElementById("btn-save-storage")?.addEventListener("click", async () => {
    try {
      await api("/api/v1/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          output_dir: (document.getElementById("s-out") as HTMLInputElement).value.trim(),
          include_hf_cache: (document.getElementById("s-hfcache") as HTMLInputElement).checked,
        }),
      });
      store.settingsMsg.storage = { text: "Saved and rescanned.", kind: "ok" };
      await loadState(true);
    } catch (e) {
      store.settingsMsg.storage = { text: (e as Error).message, kind: "err" };
      triggerRender();
    }
  }, { signal });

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
      store.settingsMsg.secrets = { text: "Updated credentials.", kind: "ok" };
      await loadState();
    } catch (e) {
      store.settingsMsg.secrets = { text: (e as Error).message, kind: "err" };
      triggerRender();
    }
  }, { signal });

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
        const target = `${window.location.protocol}//${navHost}:${res.port}${window.location.pathname}`;
        store.settingsMsg.server = { text: `Rebinding to ${target}...`, kind: "ok" };
        triggerRender();
        setTimeout(() => { window.location.href = target; }, 650);
      } else {
        store.settingsMsg.server = { text: "Address unchanged.", kind: "ok" };
        triggerRender();
      }
    } catch (e) {
      store.settingsMsg.server = { text: (e as Error).message, kind: "err" };
      triggerRender();
    }
  }, { signal });
}

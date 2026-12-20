import { esc, info } from "../components/ui";
import { api, applyTheme, loadState, store, triggerRender } from "../state/store";

function msgHtml(key: string): string {
  const m = store.settingsMsg[key];
  if (!m) return "";
  return `<span class="inline-msg ${m.kind}">${esc(m.text)}</span>`;
}

export function renderSettings(): string {
  const st = store.snap?.settings;
  if (!st) return `<div class="muted mono">Loading settings...</div>`;

  return `
    <div class="settings-wrap">
      <section class="section">
        <div class="section-head"><span>Appearance</span></div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;">
          <span class="mono muted" style="font-size:12px;">Theme</span>
          <div class="seg-group" role="group" aria-label="Theme">
            ${(["light", "dark", "system"] as const)
              .map((t) => `<button class="seg-btn ${store.theme === t ? "active" : ""}" data-theme-mode="${t}">${t}</button>`)
              .join("")}
          </div>
        </div>
      </section>

      <section class="section">
        <div class="section-head"><span>Model Storage</span></div>
        <div>
          ${st.model_dirs
            .map(
              (d, i) => `
            <div class="dir-row">
              <span>${esc(d)}</span>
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
            <span class="mono muted" style="display:block;font-size:11px;">${esc(st.hf_cache_path)}</span>
          </span>
        </label>
        <div class="field">
          <label for="s-out">Quantization Output Directory</label>
          <input id="s-out" type="text" value="${esc(st.output_dir)}" />
        </div>
        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button" id="btn-save-storage">Save Storage</button>
          ${msgHtml("storage")}
        </div>
      </section>

      <section class="section">
        <div class="section-head"><span>Credentials</span></div>
        <div class="mono muted" style="font-size:11.5px;">
          ${esc(st.env_path)} · HF_TOKEN: ${st.hf_token_configured ? "set" : "unset"} · PASSWORD: ${st.password_configured ? "set" : "open"} · API_KEY: ${st.api_key_configured ? "set" : "unset"}
        </div>
        <div class="field">
          <label for="s-hftok">HF_TOKEN</label>
          <input id="s-hftok" type="password" placeholder="leave blank to keep" />
        </div>
        <div class="field">
          <label for="s-pass">WATER_PASSWORD</label>
          <input id="s-pass" type="password" placeholder="leave blank to keep" />
        </div>
        <div class="field">
          <label for="s-apikey">WATER_API_KEY</label>
          <input id="s-apikey" type="password" placeholder="leave blank to keep" />
        </div>
        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button secondary" id="btn-save-secrets">Update Credentials</button>
          ${msgHtml("secrets")}
        </div>
      </section>

      <section class="section">
        <div class="section-head"><span>Server Network ${info("Test-binds the new socket before switching, writes WATER_HOST and WATER_PORT, and redirects.")}</span></div>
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
        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button secondary" id="btn-save-server">Apply &amp; Rebind</button>
          ${msgHtml("server")}
        </div>
      </section>
    </div>
  `;
}

export function bindSettingsEvents(signal: AbortSignal): void {
  document.querySelectorAll<HTMLButtonElement>("[data-theme-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyTheme(btn.dataset.themeMode as "light" | "dark" | "system");
      triggerRender();
    }, { signal });
  });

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
        const target = `${window.location.protocol}//${navHost}:${res.port}/settings`;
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

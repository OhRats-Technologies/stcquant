import type { ModelEntry } from "../generated/types";
import { esc, fmtTime } from "../components/ui";
import { modelMark } from "../icons/marks";
import { api, loadLogs, loadState, scheduleLoadEstimate, store, triggerRender, type AgentState } from "../state/store";

function displayHost(host: string): string {
  if (!host || host === "0.0.0.0" || host === "::") return window.location.hostname || "127.0.0.1";
  return host;
}

function autoDrafterId(model: ModelEntry): string {
  if (!model.compatible_drafter || !store.snap) return "";
  return store.snap.models.find((d) => d.kind === "water_drafter" && d.name === model.compatible_drafter)?.id || "";
}

async function serveModel(modelId: string, drafterId: string, forceUnload: boolean): Promise<void> {
  await api("/api/v1/serve/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: modelId, drafter_id: drafterId || undefined, force_unload: forceUnload }),
  });
  store.serverErr = "";
  store.serverMsg = "Starting serving daemon...";
  await loadState();
}

async function changeAgent(agent: string, connect: boolean): Promise<void> {
  try {
    const done = await api<{ start?: string; file: string; agents: AgentState[] }>(
      `/api/v1/agents/${connect ? "connect" : "disconnect"}`,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ agent }) },
    );
    store.agents = done.agents;
    store.serverErr = "";
    store.serverMsg = done.start ? `Connected. Start it with: ${done.start}` : `Removed Water from ${done.file}`;
  } catch (e) {
    store.serverErr = (e as Error).message;
  }
  triggerRender();
}

function handleServeError(err: any, retry: (force: boolean) => Promise<void>): void {
  if (err?.busy && err.lease?.state === "serving") {
    store.confirmModal = {
      title: "Switch active model",
      body: `Unload ${err.lease.label} from GPU and load the selected model?`,
      confirmLabel: "Unload & Load",
      onConfirm: () => retry(true),
    };
    triggerRender();
  } else {
    store.serverErr = (err as Error)?.message || "Failed to serve model.";
    triggerRender();
  }
}

function agentAction(a: AgentState, serving: boolean): string {
  if (a.connected) {
    return `<button class="text-action" data-srv-agent="${esc(a.id)}" data-connect="0">Disconnect</button>`;
  }
  const blocked = !a.installed || !!a.error || !serving;
  return `<button class="text-action" data-srv-agent="${esc(a.id)}" data-connect="1" ${blocked ? "disabled" : ""}>Connect</button>`;
}

function agentNote(a: AgentState, serving: boolean): string {
  if (a.error) return a.error;
  if (a.connected) return "Connected";
  if (!a.installed) return "Not found on this computer";
  return serving ? "Ready to connect" : "Load a model first";
}

function renderAgents(serving: boolean): string {
  const rows = (store.agents || [])
    .map((a) => `
      <div class="srv-agent-row">
        <span class="srv-model-name">${esc(a.name)}</span>
        <span class="srv-model-sub mono muted">${esc(agentNote(a, serving))}</span>
        ${agentAction(a, serving)}
      </div>`)
    .join("");
  return `
    <section class="srv-section srv-agents">
      <div class="section-head"><span>Coding Agents</span></div>
      ${rows || `<span class="muted">Looking for agents...</span>`}
    </section>`;
}

export function renderServer(): string {
  const s = store.snap;
  if (!s) return `<div style="padding:24px;" class="muted mono">Loading server state...</div>`;

  const st = s.settings;
  const lease = s.lease;
  const serving = lease.state === "serving";
  const otherBusy = lease.state === "quantizing" || lease.state === "evaluating";
  const quants = s.models.filter((m) => m.kind === "water_quant" && m.has_manifest && !m.is_partial);
  const loaded = serving ? s.models.find((m) => m.id === lease.model_id) || null : null;
  const loadedDrafter = serving && lease.drafter_id ? s.models.find((m) => m.id === lease.drafter_id) || null : null;
  const loadedName = loaded?.name || lease.model_id || "Model";
  const exampleModel = loaded ? loadedName : quants[0]?.name || "model";
  const hostGap = displayHost(st.host);
  const baseUrl = `http://${hostGap}:${st.port}`;

  const loadedHtml = serving
    ? `
      <div class="srv-loaded-row">
        ${loaded ? modelMark(loaded, "md") : modelMark({ name: loadedName, org: "", model_type: "", kind: "water_quant" }, "md")}
        <div class="srv-loaded-text">
          <div class="srv-loaded-name">${esc(loadedName)}</div>
          <div class="srv-loaded-sub mono muted">${
            loaded
              ? `${esc(loaded.rate_summary || loaded.arch || loaded.model_type)} | ${
                  loaded.gpu_weights_gb != null && loaded.gpu_weights_gb < loaded.size_gb - 0.05
                    ? `${loaded.gpu_weights_gb.toFixed(2)} GiB GPU`
                    : `${loaded.size_gb.toFixed(2)} GiB`
                }`
              : "actively serving"
          }${loadedDrafter ? ` · drafter ${esc(loadedDrafter.name)}` : " · target only"}${
            lease.max_seq_len ? ` · ${lease.max_seq_len.toLocaleString()} ctx` : ""
          }${lease.cpu_embed ? " | CPU embed" : ""}${lease.kv_label ? ` | ${esc(lease.kv_label)}` : ""}</div>
        </div>
        <span class="srv-badge loaded">LOADED</span>
        <button class="or-button secondary sm" data-srv-unload>Unload</button>
      </div>`
    : otherBusy
      ? `<div class="srv-empty">
          <span>GPU lease busy: ${esc(lease.label)}</span>
          <span class="muted">Finish the active job before loading a model.</span>
        </div>`
      : `<div class="srv-empty">
          <span>Use Water from other apps or from your code.</span>
          <span class="muted">Press + Load Model to start serving.</span>
        </div>`;

  const sideRows =
    quants.length === 0
      ? `<div style="padding:16px;" class="mono muted">No runnable Water quant found. Add the model directory in Settings.</div>`
      : quants
          .map((m) => {
            const isLoaded = serving && lease.model_id === m.id;
            const sizeLabel =
              m.gpu_weights_gb != null && m.gpu_weights_gb < m.size_gb - 0.05
                ? `${m.gpu_weights_gb.toFixed(2)} GiB GPU`
                : `${m.size_gb.toFixed(1)} GiB`;
            const sub = isLoaded && loadedDrafter
              ? `drafter ${loadedDrafter.name}`
              : `${m.rate_summary || m.arch || m.model_type} | ${sizeLabel}`;
            return `
              <div class="srv-model-row ${isLoaded ? "active" : ""}">
                ${modelMark(m, "sm")}
                <div class="srv-model-text">
                  <span class="srv-model-name">${esc(m.name)}</span>
                  <span class="srv-model-sub mono muted">${esc(sub)}</span>
                </div>
                ${
                  isLoaded
                    ? `<button class="text-action" data-srv-unload>Unload</button>`
                    : `<button class="text-action" data-srv-load="${esc(m.id)}" ${otherBusy ? "disabled" : ""}>Load</button>`
                }
              </div>`;
          })
          .join("");

  const serverLogs = store.logs.filter((l) => l.source === "engine").slice(-80);
  const logHtml =
    serverLogs.length === 0
      ? `<span class="muted srv-log-empty">No server activity yet.</span>`
      : serverLogs
          .map((l) => `<div class="log-line ${esc(l.level)}"><span class="muted">${fmtTime(l.ts)}</span> [${esc(l.level.toUpperCase())}] [${esc(l.source)}] ${esc(l.message)}</div>`)
          .join("");
  const authText = st.api_key_configured
    ? "Requires Authorization: Bearer <WATER_API_KEY>"
    : st.password_configured
      ? "Session cookie required; set WATER_API_KEY for Bearer token clients"
      : "Open auth (no password or API key configured)";

  return `
    <div class="server-page">
      <div class="server-topbar">
        <div class="server-topbar-left">
          <button class="or-button secondary sm" id="srv-settings-btn">Server Settings</button>
          ${store.serverMsg ? `<span class="inline-msg ok">${esc(store.serverMsg)}</span>` : ""}
          ${store.serverErr ? `<span class="inline-msg err">${esc(store.serverErr)}</span>` : ""}
        </div>
        <div class="server-topbar-right">
          <span class="server-reach mono muted">Reachable at:</span>
          <span class="server-url mono" data-srv-url="${esc(baseUrl)}">${esc(baseUrl)}<button class="server-copy" id="srv-copy-url" title="Copy base URL">Copy</button></span>
          <button class="or-button sm" id="srv-load-open" ${quants.length === 0 ? "disabled" : ""}>+ Load Model</button>
        </div>
      </div>

      <div class="server-split">
        <div class="server-main">
          <section class="srv-section srv-loaded-section">
            <div class="section-head"><span>Loaded Models</span><span class="mono muted" style="font-weight:400;font-size:11px;">${serving ? "1 loaded" : "0 loaded"}</span></div>
            ${loadedHtml}
            ${
              store.serveStats
                ? `
              <div class="metric-strip" style="margin-top:12px;">
                <div class="metric-cell"><span>Last TTFT</span><strong>${store.serveStats.ttft_ms.toFixed(0)} ms</strong></div>
                <div class="metric-cell"><span>Decode</span><strong>${store.serveStats.decode_tok_s.toFixed(1)} tok/s</strong></div>
                <div class="metric-cell"><span>Mean Tau</span><strong>${store.serveStats.tau.toFixed(2)}</strong></div>
                <div class="metric-cell"><span>Prefix Hit</span><strong>${store.serveStats.cached_tokens.toLocaleString()} / ${store.serveStats.prompt_tokens.toLocaleString()}</strong></div>
              </div>`
                : ""
            }
          </section>

          ${renderAgents(serving)}

          <details class="srv-endpoints">
            <summary>
              <span>Supported endpoints</span>
              <span class="srv-endpoints-meta mono">REST API v1 <span class="srv-caret">›</span></span>
            </summary>
            <div class="srv-endpoints-body">
              <table class="data-table">
                <thead><tr><th>Method</th><th>Path</th><th>Description</th></tr></thead>
                <tbody>
                  <tr><td>GET</td><td>/v1/models</td><td>List the serving model</td></tr>
                  <tr><td>POST</td><td>/v1/chat/completions</td><td>Chat completions (JSON or SSE stream)</td></tr>
                  <tr><td>GET</td><td>/api/v1/health</td><td>Webserver liveness</td></tr>
                </tbody>
              </table>
              <div class="mono muted" style="font-size:11px;">${esc(authText)}</div>
              <div class="srv-code">curl ${esc(baseUrl)}/v1/chat/completions \\
  -H "Authorization: Bearer $WATER_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${esc(exampleModel)}","messages":[{"role":"user","content":"Hello"}]}'</div>
            </div>
          </details>
        </div>

        <aside class="server-side">
          <div class="server-side-head"><span>Water Models</span><span class="mono muted" style="font-weight:400;font-size:11px;">${quants.length}</span></div>
          ${sideRows}
        </aside>
      </div>

      <div class="server-logs">
        <div class="server-logs-head">
          <span>Server Logs</span>
          <div style="display:flex;align-items:center;gap:12px;">
            <label class="mono muted" style="font-size:10.5px;display:inline-flex;align-items:center;gap:5px;cursor:pointer;font-weight:400;">
              <input id="srv-log-autoscroll" type="checkbox" ${store.serverLogAutoScroll ? "checked" : ""} /> Auto-scroll
            </label>
            <button class="text-action" id="srv-copy-logs">Copy</button>
            <button class="text-action" id="srv-open-logs">All Logs →</button>
          </div>
        </div>
        <div class="log-stream" id="server-log-stream">${logHtml}</div>
      </div>
    </div>
  `;
}

export function bindServerEvents(signal: AbortSignal): void {
  if (store.logs.length === 0) loadLogs().catch(() => {});
  if (!store.serveStats) {
    api<{ stats: any }>("/api/v1/serve/stats").then((r) => { if (r.stats) { store.serveStats = r.stats; triggerRender(); } }).catch(() => {});
  }
  if (!store.agents) {
    api<{ agents: AgentState[] }>("/api/v1/agents")
      .then((r) => { store.agents = r.agents; triggerRender(); })
      .catch((e) => { store.agents = []; store.serverErr = (e as Error).message; triggerRender(); });
  }
  document.querySelectorAll<HTMLButtonElement>("[data-srv-agent]").forEach((btn) => {
    btn.addEventListener("click", () => {
      changeAgent(btn.dataset.srvAgent || "", btn.dataset.connect === "1");
    }, { signal });
  });
  const box = document.getElementById("server-log-stream");
  if (box && store.serverLogAutoScroll) box.scrollTop = box.scrollHeight;

  document.getElementById("srv-settings-btn")?.addEventListener("click", () => {
    store.showServerSettingsModal = true;
    triggerRender();
  }, { signal });

  document.getElementById("srv-load-open")?.addEventListener("click", () => {
    store.loadModelId = "";
    store.loadDrafterChoice = "auto";
    store.loadContextMode = "auto";
    store.loadContextLen = 0;
    store.loadCpuEmbed = false;
    store.loadEstimateError = "";
    store.loadEstimate = null;
    store.showLoadModal = true;
    triggerRender();
    scheduleLoadEstimate();
  }, { signal });

  document.getElementById("srv-copy-url")?.addEventListener("click", () => {
    const el = document.querySelector<HTMLElement>("[data-srv-url]");
    const url = el?.dataset.srvUrl || "";
    if (!url) return;
    navigator.clipboard?.writeText(url).then(() => {
      store.serverMsg = `Copied ${url}`;
      triggerRender();
    }).catch(() => {});
  }, { signal });

  const loadModel = async (mid: string, force: boolean, drafterId?: string): Promise<void> => {
    const m = store.snap?.models.find((x) => x.id === mid);
    const did = drafterId !== undefined ? drafterId : m ? autoDrafterId(m) : "";
    try {
      await serveModel(mid, did, force);
    } catch (err) {
      handleServeError(err, (f) => loadModel(mid, f, did));
    }
  };

  const unload = async (): Promise<void> => {
    try {
      await api("/api/v1/serve/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      store.serverErr = "";
      store.serverMsg = "Model unloaded.";
      await loadState();
    } catch (e) {
      store.serverErr = (e as Error).message;
      triggerRender();
    }
  };

  document.querySelectorAll<HTMLButtonElement>("[data-srv-load]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mid = btn.dataset.srvLoad || "";
      if (mid) loadModel(mid, false);
    }, { signal });
  });
  document.querySelectorAll<HTMLButtonElement>("[data-srv-unload]").forEach((btn) => {
    btn.addEventListener("click", () => {
      unload();
    }, { signal });
  });

  document.getElementById("srv-log-autoscroll")?.addEventListener("change", (e) => {
    store.serverLogAutoScroll = (e.currentTarget as HTMLInputElement).checked;
    const b = document.getElementById("server-log-stream");
    if (b && store.serverLogAutoScroll) b.scrollTop = b.scrollHeight;
  }, { signal });

  document.getElementById("srv-copy-logs")?.addEventListener("click", () => {
    const lines = Array.from(document.querySelectorAll("#server-log-stream .log-line"))
      .map((el) => el.textContent || "")
      .join("\n");
    navigator.clipboard?.writeText(lines).catch(() => {});
  }, { signal });

  document.getElementById("srv-open-logs")?.addEventListener("click", () => {
    window.location.href = "/logs";
  }, { signal });
}

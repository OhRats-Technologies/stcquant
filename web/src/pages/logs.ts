import { esc, fmtTime } from "../components/ui";
import { api, loadLogs, loadTelemetry, store, triggerRender } from "../state/store";

function renderTelemetryView(): string {
  const sum = store.telemetrySummary;
  const issues = store.telemetryIssues;
  const events = store.telemetryEvents;
  return `
    <div class="subtoolbar">
      <div class="mono" style="font-size:11.5px;display:flex;gap:14px;flex-wrap:wrap;">
        <span>Events: <strong>${sum.total}</strong></span>
        <span>Issues: <strong>${sum.unique_issues}</strong></span>
        <span style="color:var(--or-negative);">Errors: <strong>${sum.errors}</strong></span>
        <span style="color:var(--or-warn);">Warnings: <strong>${sum.warns}</strong></span>
      </div>
      <div class="toolbar-actions">
        <button class="text-action" id="btn-refresh-tel">Refresh</button>
        <button class="text-action" id="btn-clear-tel">Clear</button>
      </div>
    </div>
    <div class="telemetry-wrap">
      <section class="section">
        <div class="section-head"><span>Grouped Issues (by Fingerprint)</span></div>
        ${
          issues.length === 0
            ? `<div class="muted mono" style="font-size:12px;">No telemetry issues recorded. Runtime exceptions, slow HTTP requests, timeouts, SSE drops, and UI freezes are captured automatically.</div>`
            : `
          <div class="telemetry-list">
            ${issues
              .map(
                (iss) => `
              <details class="telemetry-row">
                <summary class="telemetry-summary">
                  <span class="dot ${iss.level === "error" || iss.level === "fatal" ? "err" : iss.level === "warn" ? "warn" : "ok"}"></span>
                  <span class="mono telemetry-cat">${esc(iss.category)}</span>
                  <span class="telemetry-msg">${esc(iss.message)}</span>
                  <span class="mono muted telemetry-meta">${esc(iss.route || iss.source)}${iss.max_ms > 0 ? ` | ${iss.max_ms.toFixed(0)}ms` : ""} | x${iss.count} | ${fmtTime(iss.last_ts)}</span>
                </summary>
                <div class="telemetry-detail">
                  <div class="mono muted" style="font-size:11px;">fingerprint: ${esc(iss.fingerprint)} | source: ${esc(iss.source)} | code: ${esc(iss.code || "-")} | first: ${fmtTime(iss.first_ts)}</div>
                  ${iss.stack ? `<pre class="srv-code" style="margin-top:8px;">${esc(iss.stack)}</pre>` : ""}
                </div>
              </details>`
              )
              .join("")}
          </div>`
        }
      </section>

      <section class="section">
        <div class="section-head"><span>Recent Event Stream (${events.length})</span></div>
        ${
          events.length === 0
            ? `<div class="muted mono" style="font-size:12px;">No events yet.</div>`
            : `
          <div class="md-table-wrap">
            <table class="data-table">
              <thead>
                <tr><th>Time</th><th>Level</th><th>Category</th><th>Source</th><th>Route</th><th>Duration</th><th>Message</th></tr>
              </thead>
              <tbody>
                ${events
                  .slice(0, 60)
                  .map(
                    (ev) => `
                  <tr>
                    <td class="muted">${fmtTime(ev.ts)}</td>
                    <td class="log-line ${esc(ev.level)}">${esc(ev.level.toUpperCase())}</td>
                    <td>${esc(ev.category)}</td>
                    <td class="muted">${esc(ev.source)}</td>
                    <td class="muted">${esc(ev.route || ev.page || "-")}</td>
                    <td>${ev.duration_ms > 0 ? `${ev.duration_ms.toFixed(0)}ms` : "-"}</td>
                    <td style="white-space:normal;word-break:break-word;">${esc(ev.message)}</td>
                  </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>`
        }
      </section>
    </div>
  `;
}

export function renderLogs(): string {
  const q = store.logSearch.trim().toLowerCase();
  const rows = store.logs.filter((l) => {
    if (store.logSource && l.source !== store.logSource) return false;
    if (store.logLevel && l.level !== store.logLevel) return false;
    if (q && !`${l.source} ${l.message} ${l.job_id || ""}`.toLowerCase().includes(q)) return false;
    return true;
  });

  return `
    <div class="toolbar">
      <div class="tabs" style="border-bottom:0;">
        <button class="tab ${store.logsTab === "logs" ? "active" : ""}" data-ltab="logs">Server Logs</button>
        <button class="tab ${store.logsTab === "telemetry" ? "active" : ""}" data-ltab="telemetry">Telemetry &amp; Issues${store.telemetrySummary.errors > 0 ? ` (${store.telemetrySummary.errors})` : ""}</button>
      </div>
    </div>
    ${
      store.logsTab === "telemetry"
        ? renderTelemetryView()
        : `
      <div class="subtoolbar">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <select id="l-source" style="width:140px;padding:5px 8px;">
            <option value="" ${store.logSource === "" ? "selected" : ""}>All sources</option>
            <option value="server" ${store.logSource === "server" ? "selected" : ""}>server</option>
            <option value="engine" ${store.logSource === "engine" ? "selected" : ""}>engine</option>
            <option value="packer" ${store.logSource === "packer" ? "selected" : ""}>packer</option>
            <option value="eval" ${store.logSource === "eval" ? "selected" : ""}>eval</option>
            <option value="jobs" ${store.logSource === "jobs" ? "selected" : ""}>jobs</option>
            <option value="frontend" ${store.logSource === "frontend" ? "selected" : ""}>frontend</option>
            <option value="hub" ${store.logSource === "hub" ? "selected" : ""}>hub</option>
          </select>
          <select id="l-level" style="width:120px;padding:5px 8px;">
            <option value="" ${store.logLevel === "" ? "selected" : ""}>All levels</option>
            <option value="info" ${store.logLevel === "info" ? "selected" : ""}>info</option>
            <option value="warn" ${store.logLevel === "warn" ? "selected" : ""}>warn</option>
            <option value="error" ${store.logLevel === "error" ? "selected" : ""}>error</option>
          </select>
          <input id="l-search" type="search" value="${esc(store.logSearch)}" placeholder="Filter log lines..." style="width:220px;padding:5px 8px;" />
        </div>
        <div style="display:flex;align-items:center;gap:14px;">
          <label class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;cursor:pointer;">
            <input id="l-autoscroll" type="checkbox" ${store.logAutoScroll ? "checked" : ""} /> Auto-scroll
          </label>
          <button class="text-action" id="btn-copy-jsonl">Copy JSONL</button>
          <button class="text-action" id="btn-refresh-logs">Refresh</button>
          <button class="text-action" id="btn-delete-logs">Delete</button>
        </div>
      </div>
      <div class="log-stream" id="log-stream">
        ${
          rows.length === 0
            ? `<span class="muted">No matching log lines.</span>`
            : rows
                .map(
                  (l) =>
                    `<div class="log-line ${esc(l.level)}"><span class="muted">${fmtTime(l.ts)}</span> [${esc(l.level.toUpperCase())}] [${esc(l.source)}] ${esc(l.message)}</div>`
                )
                .join("")
        }
      </div>`
    }
  `;
}

export function bindLogsEvents(signal: AbortSignal): void {
  if (store.logs.length === 0) loadLogs().catch(() => {});
  if (store.logsTab === "telemetry" && store.telemetryEvents.length === 0) loadTelemetry().catch(() => {});

  const box = document.getElementById("log-stream");
  if (box && store.logAutoScroll) box.scrollTop = box.scrollHeight;

  document.querySelectorAll<HTMLButtonElement>("[data-ltab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      store.logsTab = btn.dataset.ltab as "logs" | "telemetry";
      if (store.logsTab === "telemetry") loadTelemetry().catch(() => {});
      triggerRender();
    }, { signal });
  });

  document.getElementById("l-source")?.addEventListener("change", (e) => {
    store.logSource = (e.currentTarget as HTMLSelectElement).value;
    loadLogs().catch(() => {});
  }, { signal });
  document.getElementById("l-level")?.addEventListener("change", (e) => {
    store.logLevel = (e.currentTarget as HTMLSelectElement).value;
    triggerRender();
  }, { signal });
  document.getElementById("l-search")?.addEventListener("input", (e) => {
    store.logSearch = (e.currentTarget as HTMLInputElement).value;
    triggerRender();
  }, { signal });
  document.getElementById("l-autoscroll")?.addEventListener("change", (e) => {
    store.logAutoScroll = (e.currentTarget as HTMLInputElement).checked;
  }, { signal });
  document.getElementById("btn-refresh-logs")?.addEventListener("click", () => loadLogs().catch(() => {}), { signal });
  document.getElementById("btn-delete-logs")?.addEventListener("click", () => {
    store.confirmModal = {
      title: "Delete logs",
      body: "Delete all persisted log lines (server, engine, packer, eval)? This cannot be undone.",
      confirmLabel: "Delete Logs",
      onConfirm: async () => {
        try {
          await api("/api/v1/logs/clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
          store.logs = [];
        } catch {
          // api() records the failure in telemetry; keep the existing log lines visible
        }
        triggerRender();
      },
    };
    triggerRender();
  }, { signal });
  document.getElementById("btn-copy-jsonl")?.addEventListener("click", () => {
    const jsonl = store.logs.map((l) => JSON.stringify(l)).join("\n");
    navigator.clipboard?.writeText(jsonl).catch(() => {});
  }, { signal });

  document.getElementById("btn-refresh-tel")?.addEventListener("click", () => loadTelemetry().catch(() => {}), { signal });
  document.getElementById("btn-clear-tel")?.addEventListener("click", async () => {
    await api("/api/v1/telemetry/clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    await loadTelemetry();
  }, { signal });
}

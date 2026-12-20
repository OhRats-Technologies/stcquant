import { esc, fmtTime } from "../components/ui";
import { loadLogs, store, triggerRender } from "../state/store";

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
      <div style="display:flex;align-items:center;gap:10px;padding:7px 0;flex-wrap:wrap;">
        <select id="l-source" style="width:140px;padding:5px 8px;">
          <option value="" ${store.logSource === "" ? "selected" : ""}>All sources</option>
          <option value="server" ${store.logSource === "server" ? "selected" : ""}>server</option>
          <option value="engine" ${store.logSource === "engine" ? "selected" : ""}>engine</option>
          <option value="packer" ${store.logSource === "packer" ? "selected" : ""}>packer</option>
          <option value="eval" ${store.logSource === "eval" ? "selected" : ""}>eval</option>
          <option value="jobs" ${store.logSource === "jobs" ? "selected" : ""}>jobs</option>
        </select>
        <select id="l-level" style="width:120px;padding:5px 8px;">
          <option value="" ${store.logLevel === "" ? "selected" : ""}>All levels</option>
          <option value="info" ${store.logLevel === "info" ? "selected" : ""}>info</option>
          <option value="warn" ${store.logLevel === "warn" ? "selected" : ""}>warn</option>
          <option value="error" ${store.logLevel === "error" ? "selected" : ""}>error</option>
        </select>
        <input id="l-search" type="search" value="${esc(store.logSearch)}" placeholder="Filter log lines..." style="width:220px;padding:5px 8px;" />
      </div>
      <div style="display:flex;align-items:center;gap:14px;padding:7px 0;">
        <label class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;cursor:pointer;">
          <input id="l-autoscroll" type="checkbox" ${store.logAutoScroll ? "checked" : ""} /> Auto-scroll
        </label>
        <button class="text-action" id="btn-copy-jsonl">Copy JSONL</button>
        <button class="text-action" id="btn-refresh-logs">Refresh</button>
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
    </div>
  `;
}

export function bindLogsEvents(signal: AbortSignal): void {
  if (store.logs.length === 0) loadLogs().catch(() => {});
  const box = document.getElementById("log-stream");
  if (box && store.logAutoScroll) box.scrollTop = box.scrollHeight;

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
  document.getElementById("btn-copy-jsonl")?.addEventListener("click", () => {
    const jsonl = store.logs.map((l) => JSON.stringify(l)).join("\n");
    navigator.clipboard?.writeText(jsonl).catch(() => {});
  }, { signal });
}

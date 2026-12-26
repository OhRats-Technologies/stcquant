import{B as e,D as n,F as d,K as i,L as r,v as l,y as c}from"/assets/chunk-j0wyrsmd.js";function p(){let s=e.telemetrySummary,a=e.telemetryIssues,o=e.telemetryEvents;return`
    <div class="subtoolbar">
      <div class="mono" style="font-size:11.5px;display:flex;gap:14px;flex-wrap:wrap;">
        <span>Events: <strong>${s.total}</strong></span>
        <span>Issues: <strong>${s.unique_issues}</strong></span>
        <span style="color:var(--or-negative);">Errors: <strong>${s.errors}</strong></span>
        <span style="color:var(--or-warn);">Warnings: <strong>${s.warns}</strong></span>
      </div>
      <div class="toolbar-actions">
        <button class="text-action" id="btn-refresh-tel">Refresh</button>
        <button class="text-action" id="btn-clear-tel">Clear</button>
      </div>
    </div>
    <div class="telemetry-wrap">
      <section class="section">
        <div class="section-head"><span>Grouped Issues (by Fingerprint)</span></div>
        ${a.length===0?'<div class="muted mono" style="font-size:12px;">No telemetry issues recorded. Runtime exceptions, slow HTTP requests, timeouts, SSE drops, and UI freezes are captured automatically.</div>':`
          <div class="telemetry-list">
            ${a.map((t)=>`
              <details class="telemetry-row">
                <summary class="telemetry-summary">
                  <span class="dot ${t.level==="error"||t.level==="fatal"?"err":t.level==="warn"?"warn":"ok"}"></span>
                  <span class="mono telemetry-cat">${l(t.category)}</span>
                  <span class="telemetry-msg">${l(t.message)}</span>
                  <span class="mono muted telemetry-meta">${l(t.route||t.source)}${t.max_ms>0?` | ${t.max_ms.toFixed(0)}ms`:""} | x${t.count} | ${c(t.last_ts)}</span>
                </summary>
                <div class="telemetry-detail">
                  <div class="mono muted" style="font-size:11px;">fingerprint: ${l(t.fingerprint)} | source: ${l(t.source)} | code: ${l(t.code||"-")} | first: ${c(t.first_ts)}</div>
                  ${t.stack?`<pre class="srv-code" style="margin-top:8px;">${l(t.stack)}</pre>`:""}
                </div>
              </details>`).join("")}
          </div>`}
      </section>

      <section class="section">
        <div class="section-head"><span>Recent Event Stream (${o.length})</span></div>
        ${o.length===0?'<div class="muted mono" style="font-size:12px;">No events yet.</div>':`
          <div class="md-table-wrap">
            <table class="data-table">
              <thead>
                <tr><th>Time</th><th>Level</th><th>Category</th><th>Source</th><th>Route</th><th>Duration</th><th>Message</th></tr>
              </thead>
              <tbody>
                ${o.slice(0,60).map((t)=>`
                  <tr>
                    <td class="muted">${c(t.ts)}</td>
                    <td class="log-line ${l(t.level)}">${l(t.level.toUpperCase())}</td>
                    <td>${l(t.category)}</td>
                    <td class="muted">${l(t.source)}</td>
                    <td class="muted">${l(t.route||t.page||"-")}</td>
                    <td>${t.duration_ms>0?`${t.duration_ms.toFixed(0)}ms`:"-"}</td>
                    <td style="white-space:normal;word-break:break-word;">${l(t.message)}</td>
                  </tr>`).join("")}
              </tbody>
            </table>
          </div>`}
      </section>
    </div>
  `}function g(){let s=e.logSearch.trim().toLowerCase(),a=e.logs.filter((o)=>{if(e.logSource&&o.source!==e.logSource)return!1;if(e.logLevel&&o.level!==e.logLevel)return!1;if(s&&!`${o.source} ${o.message} ${o.job_id||""}`.toLowerCase().includes(s))return!1;return!0});return`
    <div class="toolbar">
      <div class="tabs" style="border-bottom:0;">
        <button class="tab ${e.logsTab==="logs"?"active":""}" data-ltab="logs">Server Logs</button>
        <button class="tab ${e.logsTab==="telemetry"?"active":""}" data-ltab="telemetry">Telemetry &amp; Issues${e.telemetrySummary.errors>0?` (${e.telemetrySummary.errors})`:""}</button>
      </div>
    </div>
    ${e.logsTab==="telemetry"?p():`
      <div class="subtoolbar">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <select id="l-source" style="width:140px;padding:5px 8px;">
            <option value="" ${e.logSource===""?"selected":""}>All sources</option>
            <option value="server" ${e.logSource==="server"?"selected":""}>server</option>
            <option value="engine" ${e.logSource==="engine"?"selected":""}>engine</option>
            <option value="packer" ${e.logSource==="packer"?"selected":""}>packer</option>
            <option value="eval" ${e.logSource==="eval"?"selected":""}>eval</option>
            <option value="jobs" ${e.logSource==="jobs"?"selected":""}>jobs</option>
            <option value="frontend" ${e.logSource==="frontend"?"selected":""}>frontend</option>
            <option value="hub" ${e.logSource==="hub"?"selected":""}>hub</option>
          </select>
          <select id="l-level" style="width:120px;padding:5px 8px;">
            <option value="" ${e.logLevel===""?"selected":""}>All levels</option>
            <option value="info" ${e.logLevel==="info"?"selected":""}>info</option>
            <option value="warn" ${e.logLevel==="warn"?"selected":""}>warn</option>
            <option value="error" ${e.logLevel==="error"?"selected":""}>error</option>
          </select>
          <input id="l-search" type="search" value="${l(e.logSearch)}" placeholder="Filter log lines..." style="width:220px;padding:5px 8px;" />
        </div>
        <div style="display:flex;align-items:center;gap:14px;">
          <label class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;cursor:pointer;">
            <input id="l-autoscroll" type="checkbox" ${e.logAutoScroll?"checked":""} /> Auto-scroll
          </label>
          <button class="text-action" id="btn-copy-jsonl">Copy JSONL</button>
          <button class="text-action" id="btn-refresh-logs">Refresh</button>
          <button class="text-action" id="btn-delete-logs">Delete</button>
        </div>
      </div>
      <div class="log-stream" id="log-stream">
        ${a.length===0?'<span class="muted">No matching log lines.</span>':a.map((o)=>`<div class="log-line ${l(o.level)}"><span class="muted">${c(o.ts)}</span> [${l(o.level.toUpperCase())}] [${l(o.source)}] ${l(o.message)}</div>`).join("")}
      </div>`}
  `}function v(s){if(e.logs.length===0)i().catch(()=>{});if(e.logsTab==="telemetry"&&e.telemetryEvents.length===0)r().catch(()=>{});let a=document.getElementById("log-stream");if(a&&e.logAutoScroll)a.scrollTop=a.scrollHeight;document.querySelectorAll("[data-ltab]").forEach((o)=>{o.addEventListener("click",()=>{if(e.logsTab=o.dataset.ltab,e.logsTab==="telemetry")r().catch(()=>{});n()},{signal:s})}),document.getElementById("l-source")?.addEventListener("change",(o)=>{e.logSource=o.currentTarget.value,i().catch(()=>{})},{signal:s}),document.getElementById("l-level")?.addEventListener("change",(o)=>{e.logLevel=o.currentTarget.value,n()},{signal:s}),document.getElementById("l-search")?.addEventListener("input",(o)=>{e.logSearch=o.currentTarget.value,n()},{signal:s}),document.getElementById("l-autoscroll")?.addEventListener("change",(o)=>{e.logAutoScroll=o.currentTarget.checked},{signal:s}),document.getElementById("btn-refresh-logs")?.addEventListener("click",()=>i().catch(()=>{}),{signal:s}),document.getElementById("btn-delete-logs")?.addEventListener("click",()=>{e.confirmModal={title:"Delete logs",body:"Delete all persisted log lines (server, engine, packer, eval)? This cannot be undone.",confirmLabel:"Delete Logs",onConfirm:async()=>{try{await d("/api/v1/logs/clear",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),e.logs=[]}catch{}n()}},n()},{signal:s}),document.getElementById("btn-copy-jsonl")?.addEventListener("click",()=>{let o=e.logs.map((t)=>JSON.stringify(t)).join(`
`);navigator.clipboard?.writeText(o).catch(()=>{})},{signal:s}),document.getElementById("btn-refresh-tel")?.addEventListener("click",()=>r().catch(()=>{}),{signal:s}),document.getElementById("btn-clear-tel")?.addEventListener("click",async()=>{await d("/api/v1/telemetry/clear",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),await r()},{signal:s})}
export{g as e,v as f};

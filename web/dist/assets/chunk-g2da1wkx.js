import{t,d,e,s,a,m,h}from"/assets/chunk-gkp45ged.js";function c(){let n=e.telemetrySummary,r=e.telemetryIssues,l=e.telemetryEvents;return`
    <div class="subtoolbar">
      <div class="mono" style="font-size:11.5px;display:flex;gap:14px;flex-wrap:wrap;">
        <span>Events: <strong>${n.total}</strong></span>
        <span>Issues: <strong>${n.unique_issues}</strong></span>
        <span style="color:var(--or-negative);">Errors: <strong>${n.errors}</strong></span>
        <span style="color:var(--or-warn);">Warnings: <strong>${n.warns}</strong></span>
      </div>
      <div class="toolbar-actions">
        <button class="text-action" id="btn-refresh-tel">Refresh</button>
        <button class="text-action" id="btn-clear-tel">Clear</button>
      </div>
    </div>
    <div class="telemetry-wrap">
      <section class="section">
        <div class="section-head"><span>Grouped Issues (by Fingerprint)</span></div>
        ${r.length===0?'<div class="muted mono" style="font-size:12px;">No telemetry issues recorded. Runtime exceptions, slow HTTP requests, timeouts, SSE drops, and UI freezes are captured automatically.</div>':`
          <div class="telemetry-list">
            ${r.map((o)=>`
              <details class="telemetry-row">
                <summary class="telemetry-summary">
                  <span class="dot ${o.level==="error"||o.level==="fatal"?"err":o.level==="warn"?"warn":"ok"}"></span>
                  <span class="mono telemetry-cat">${t(o.category)}</span>
                  <span class="telemetry-msg">${t(o.message)}</span>
                  <span class="mono muted telemetry-meta">${t(o.route||o.source)}${o.max_ms>0?` | ${o.max_ms.toFixed(0)}ms`:""} | x${o.count} | ${d(o.last_ts)}</span>
                </summary>
                <div class="telemetry-detail">
                  <div class="mono muted" style="font-size:11px;">fingerprint: ${t(o.fingerprint)} | source: ${t(o.source)} | code: ${t(o.code||"-")} | first: ${d(o.first_ts)}</div>
                  ${o.stack?`<pre class="srv-code" style="margin-top:8px;">${t(o.stack)}</pre>`:""}
                </div>
              </details>`).join("")}
          </div>`}
      </section>

      <section class="section">
        <div class="section-head"><span>Recent Event Stream (${l.length})</span></div>
        ${l.length===0?'<div class="muted mono" style="font-size:12px;">No events yet.</div>':`
          <div class="md-table-wrap">
            <table class="data-table">
              <thead>
                <tr><th>Time</th><th>Level</th><th>Category</th><th>Source</th><th>Route</th><th>Duration</th><th>Message</th></tr>
              </thead>
              <tbody>
                ${l.slice(0,60).map((o)=>`
                  <tr>
                    <td class="muted">${d(o.ts)}</td>
                    <td class="log-line ${t(o.level)}">${t(o.level.toUpperCase())}</td>
                    <td>${t(o.category)}</td>
                    <td class="muted">${t(o.source)}</td>
                    <td class="muted">${t(o.route||o.page||"-")}</td>
                    <td>${o.duration_ms>0?`${o.duration_ms.toFixed(0)}ms`:"-"}</td>
                    <td style="white-space:normal;word-break:break-word;">${t(o.message)}</td>
                  </tr>`).join("")}
              </tbody>
            </table>
          </div>`}
      </section>
    </div>
  `}function M(){let n=e.logSearch.trim().toLowerCase(),r=e.logs.filter((l)=>{if(e.logSource&&l.source!==e.logSource)return!1;if(e.logLevel&&l.level!==e.logLevel)return!1;if(n&&!`${l.source} ${l.message} ${l.job_id||""}`.toLowerCase().includes(n))return!1;return!0});return`
    <div class="toolbar">
      <div class="tabs" style="border-bottom:0;">
        <button class="tab ${e.logsTab==="logs"?"active":""}" data-ltab="logs">Server Logs</button>
        <button class="tab ${e.logsTab==="telemetry"?"active":""}" data-ltab="telemetry">Telemetry &amp; Issues${e.telemetrySummary.errors>0?` (${e.telemetrySummary.errors})`:""}</button>
      </div>
    </div>
    ${e.logsTab==="telemetry"?c():`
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
          <input id="l-search" type="search" value="${t(e.logSearch)}" placeholder="Filter log lines..." style="width:220px;padding:5px 8px;" />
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
        ${r.length===0?'<span class="muted">No matching log lines.</span>':r.map((l)=>`<div class="log-line ${t(l.level)}"><span class="muted">${d(l.ts)}</span> [${t(l.level.toUpperCase())}] [${t(l.source)}] ${t(l.message)}</div>`).join("")}
      </div>`}
  `}function w(n){if(e.logs.length===0)m().catch(()=>{});if(e.logsTab==="telemetry"&&e.telemetryEvents.length===0)h().catch(()=>{});let r=document.getElementById("log-stream");if(r&&e.logAutoScroll)r.scrollTop=r.scrollHeight;document.querySelectorAll("[data-ltab]").forEach((l)=>{l.addEventListener("click",()=>{if(e.logsTab=l.dataset.ltab,e.logsTab==="telemetry")h().catch(()=>{});s()},{signal:n})}),document.getElementById("l-source")?.addEventListener("change",(l)=>{e.logSource=l.currentTarget.value,m().catch(()=>{})},{signal:n}),document.getElementById("l-level")?.addEventListener("change",(l)=>{e.logLevel=l.currentTarget.value,s()},{signal:n}),document.getElementById("l-search")?.addEventListener("input",(l)=>{e.logSearch=l.currentTarget.value,s()},{signal:n}),document.getElementById("l-autoscroll")?.addEventListener("change",(l)=>{e.logAutoScroll=l.currentTarget.checked},{signal:n}),document.getElementById("btn-refresh-logs")?.addEventListener("click",()=>m().catch(()=>{}),{signal:n}),document.getElementById("btn-delete-logs")?.addEventListener("click",()=>{e.confirmModal={title:"Delete logs",body:"Delete all persisted log lines (server, engine, packer, eval)? This cannot be undone.",confirmLabel:"Delete Logs",onConfirm:async()=>{try{await a("/api/v1/logs/clear",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),e.logs=[]}catch{}s()}},s()},{signal:n}),document.getElementById("btn-copy-jsonl")?.addEventListener("click",()=>{let l=e.logs.map((o)=>JSON.stringify(o)).join(`
`);navigator.clipboard?.writeText(l).catch(()=>{})},{signal:n}),document.getElementById("btn-refresh-tel")?.addEventListener("click",()=>h().catch(()=>{}),{signal:n}),document.getElementById("btn-clear-tel")?.addEventListener("click",async()=>{await a("/api/v1/telemetry/clear",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),await h()},{signal:n})}
export{M,w};

import{q as u}from"/assets/chunk-7m97rrwb.js";import{B as e,D as i,F as g,G as y,K as S,P as L,v as r,y as E}from"/assets/chunk-38jxq06q.js";function P(t){if(!t||t==="0.0.0.0"||t==="::")return window.location.hostname||"127.0.0.1";return t}function B(t){if(!t.compatible_drafter||!e.snap)return"";return e.snap.models.find((l)=>l.kind==="water_drafter"&&l.name===t.compatible_drafter)?.id||""}async function C(t,l,n){await g("/api/v1/serve/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:t,drafter_id:l||void 0,force_unload:n})}),e.serverErr="",e.serverMsg="Starting serving daemon...",await y()}function I(t,l){if(t?.busy&&t.lease?.state==="serving")e.confirmModal={title:"Switch active model",body:`Unload ${t.lease.label} from GPU and load the selected model?`,confirmLabel:"Unload & Load",onConfirm:()=>l(!0)},i();else e.serverErr=t?.message||"Failed to serve model.",i()}function z(){let t=e.snap;if(!t)return'<div style="padding:24px;" class="muted mono">Loading server state...</div>';let{settings:l,lease:n}=t,c=n.state==="serving",o=n.state==="quantizing"||n.state==="evaluating",a=t.models.filter((s)=>s.kind==="water_quant"&&s.has_manifest&&!s.is_partial),d=c?t.models.find((s)=>s.id===n.model_id)||null:null,v=c&&n.drafter_id?t.models.find((s)=>s.id===n.drafter_id)||null:null,p=d?.name||n.model_id||"Model",m=d?p:a[0]?.name||"model",b=`http://${P(l.host)}:${l.port}`,x=c?`
      <div class="srv-loaded-row">
        ${d?u(d,"md"):u({name:p,org:"",model_type:"",kind:"water_quant"},"md")}
        <div class="srv-loaded-text">
          <div class="srv-loaded-name">${r(p)}</div>
          <div class="srv-loaded-sub mono muted">${d?`${r(d.rate_summary||d.arch||d.model_type)} | ${d.gpu_weights_gb!=null&&d.gpu_weights_gb<d.size_gb-0.05?`${d.gpu_weights_gb.toFixed(2)} GiB GPU`:`${d.size_gb.toFixed(2)} GiB`}`:"actively serving"}${v?` · drafter ${r(v.name)}`:" · target only"}${n.max_seq_len?` · ${n.max_seq_len.toLocaleString()} ctx`:""}${n.cpu_embed?" | CPU embed":""}${n.kv_label?` | ${r(n.kv_label)}`:""}</div>
        </div>
        <span class="srv-badge loaded">LOADED</span>
        <button class="or-button secondary sm" data-srv-unload>Unload</button>
      </div>`:o?`<div class="srv-empty">
          <span>GPU lease busy: ${r(n.label)}</span>
          <span class="muted">Finish the active job before loading a model.</span>
        </div>`:`<div class="srv-empty">
          <span>Use Water from other apps or from your code.</span>
          <span class="muted">Press + Load Model to start serving.</span>
        </div>`,w=a.length===0?'<div style="padding:16px;" class="mono muted">No runnable Water quant found. Add the model directory in Settings.</div>':a.map((s)=>{let h=c&&n.model_id===s.id,k=s.gpu_weights_gb!=null&&s.gpu_weights_gb<s.size_gb-0.05?`${s.gpu_weights_gb.toFixed(2)} GiB GPU`:`${s.size_gb.toFixed(1)} GiB`,A=h&&v?`drafter ${v.name}`:`${s.rate_summary||s.arch||s.model_type} | ${k}`;return`
              <div class="srv-model-row ${h?"active":""}">
                ${u(s,"sm")}
                <div class="srv-model-text">
                  <span class="srv-model-name">${r(s.name)}</span>
                  <span class="srv-model-sub mono muted">${r(A)}</span>
                </div>
                ${h?'<button class="text-action" data-srv-unload>Unload</button>':`<button class="text-action" data-srv-load="${r(s.id)}" ${o?"disabled":""}>Load</button>`}
              </div>`}).join(""),_=e.logs.filter((s)=>s.source==="engine").slice(-80),M=_.length===0?'<span class="muted srv-log-empty">No server activity yet.</span>':_.map((s)=>`<div class="log-line ${r(s.level)}"><span class="muted">${E(s.ts)}</span> [${r(s.level.toUpperCase())}] [${r(s.source)}] ${r(s.message)}</div>`).join(""),T=l.api_key_configured?"Requires Authorization: Bearer <WATER_API_KEY>":l.password_configured?"Session cookie required; set WATER_API_KEY for Bearer token clients":"Open auth (no password or API key configured)";return`
    <div class="server-page">
      <div class="server-topbar">
        <div class="server-topbar-left">
          <button class="or-button secondary sm" id="srv-settings-btn">Server Settings</button>
          ${e.serverMsg?`<span class="inline-msg ok">${r(e.serverMsg)}</span>`:""}
          ${e.serverErr?`<span class="inline-msg err">${r(e.serverErr)}</span>`:""}
        </div>
        <div class="server-topbar-right">
          <span class="server-reach mono muted">Reachable at:</span>
          <span class="server-url mono" data-srv-url="${r(b)}">${r(b)}<button class="server-copy" id="srv-copy-url" title="Copy base URL">Copy</button></span>
          <button class="or-button sm" id="srv-load-open" ${a.length===0?"disabled":""}>+ Load Model</button>
        </div>
      </div>

      <div class="server-split">
        <div class="server-main">
          <section class="srv-section srv-loaded-section">
            <div class="section-head"><span>Loaded Models</span><span class="mono muted" style="font-weight:400;font-size:11px;">${c?"1 loaded":"0 loaded"}</span></div>
            ${x}
            ${e.serveStats?`
              <div class="metric-strip" style="margin-top:12px;">
                <div class="metric-cell"><span>Last TTFT</span><strong>${e.serveStats.ttft_ms.toFixed(0)} ms</strong></div>
                <div class="metric-cell"><span>Decode</span><strong>${e.serveStats.decode_tok_s.toFixed(1)} tok/s</strong></div>
                <div class="metric-cell"><span>Mean Tau</span><strong>${e.serveStats.tau.toFixed(2)}</strong></div>
                <div class="metric-cell"><span>Prefix Hit</span><strong>${e.serveStats.cached_tokens.toLocaleString()} / ${e.serveStats.prompt_tokens.toLocaleString()}</strong></div>
              </div>`:""}
          </section>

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
              <div class="mono muted" style="font-size:11px;">${r(T)}</div>
              <div class="srv-code">curl ${r(b)}/v1/chat/completions \\
  -H "Authorization: Bearer $WATER_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${r(m)}","messages":[{"role":"user","content":"Hello"}]}'</div>
            </div>
          </details>
        </div>

        <aside class="server-side">
          <div class="server-side-head"><span>Water Models</span><span class="mono muted" style="font-weight:400;font-size:11px;">${a.length}</span></div>
          ${w}
        </aside>
      </div>

      <div class="server-logs">
        <div class="server-logs-head">
          <span>Server Logs</span>
          <div style="display:flex;align-items:center;gap:12px;">
            <label class="mono muted" style="font-size:10.5px;display:inline-flex;align-items:center;gap:5px;cursor:pointer;font-weight:400;">
              <input id="srv-log-autoscroll" type="checkbox" ${e.serverLogAutoScroll?"checked":""} /> Auto-scroll
            </label>
            <button class="text-action" id="srv-copy-logs">Copy</button>
            <button class="text-action" id="srv-open-logs">All Logs →</button>
          </div>
        </div>
        <div class="log-stream" id="server-log-stream">${M}</div>
      </div>
    </div>
  `}function G(t){if(e.logs.length===0)S().catch(()=>{});if(!e.serveStats)g("/api/v1/serve/stats").then((o)=>{if(o.stats)e.serveStats=o.stats,i()}).catch(()=>{});let l=document.getElementById("server-log-stream");if(l&&e.serverLogAutoScroll)l.scrollTop=l.scrollHeight;document.getElementById("srv-settings-btn")?.addEventListener("click",()=>{e.showServerSettingsModal=!0,i()},{signal:t}),document.getElementById("srv-load-open")?.addEventListener("click",()=>{e.loadModelId="",e.loadDrafterChoice="auto",e.loadContextMode="auto",e.loadContextLen=0,e.loadCpuEmbed=!1,e.loadEstimateError="",e.loadEstimate=null,e.showLoadModal=!0,i(),L()},{signal:t}),document.getElementById("srv-copy-url")?.addEventListener("click",()=>{let a=document.querySelector("[data-srv-url]")?.dataset.srvUrl||"";if(!a)return;navigator.clipboard?.writeText(a).then(()=>{e.serverMsg=`Copied ${a}`,i()}).catch(()=>{})},{signal:t});let n=async(o,a,d)=>{let v=e.snap?.models.find((m)=>m.id===o),p=d!==void 0?d:v?B(v):"";try{await C(o,p,a)}catch(m){I(m,(f)=>n(o,f,p))}},c=async()=>{try{await g("/api/v1/serve/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),e.serverErr="",e.serverMsg="Model unloaded.",await y()}catch(o){e.serverErr=o.message,i()}};document.querySelectorAll("[data-srv-load]").forEach((o)=>{o.addEventListener("click",()=>{let a=o.dataset.srvLoad||"";if(a)n(a,!1)},{signal:t})}),document.querySelectorAll("[data-srv-unload]").forEach((o)=>{o.addEventListener("click",()=>{c()},{signal:t})}),document.getElementById("srv-log-autoscroll")?.addEventListener("change",(o)=>{e.serverLogAutoScroll=o.currentTarget.checked;let a=document.getElementById("server-log-stream");if(a&&e.serverLogAutoScroll)a.scrollTop=a.scrollHeight},{signal:t}),document.getElementById("srv-copy-logs")?.addEventListener("click",()=>{let o=Array.from(document.querySelectorAll("#server-log-stream .log-line")).map((a)=>a.textContent||"").join(`
`);navigator.clipboard?.writeText(o).catch(()=>{})},{signal:t}),document.getElementById("srv-open-logs")?.addEventListener("click",()=>{window.location.href="/logs"},{signal:t})}
export{z as i,G as j};

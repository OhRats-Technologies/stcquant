import{t,d,e,s,a,n,m,p,u}from"/assets/chunk-xa0tf0pd.js";function P(o){if(!o||o==="0.0.0.0"||o==="::")return window.location.hostname||"127.0.0.1";return o}function B(o){if(!o.compatible_drafter||!e.snap)return"";return e.snap.models.find((v)=>v.kind==="water_drafter"&&v.name===o.compatible_drafter)?.id||""}async function I(o,v,c){await a("/api/v1/serve/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:o,drafter_id:v||void 0,force_unload:c})}),e.serverErr="",e.serverMsg="Starting serving daemon...",await n()}function C(o,v){if(o?.busy&&o.lease?.state==="serving")e.confirmModal={title:"Switch active model",body:`Unload ${o.lease.label} from GPU and load the selected model?`,confirmLabel:"Unload & Load",onConfirm:()=>v(!0)},s();else e.serverErr=o?.message||"Failed to serve model.",s()}function S(){let o=e.snap;if(!o)return'<div style="padding:24px;" class="muted mono">Loading server state...</div>';let{settings:v,lease:c}=o,y=c.state==="serving",l=c.state==="quantizing"||c.state==="evaluating",i=o.models.filter((r)=>r.kind==="water_quant"&&r.has_manifest&&!r.is_partial),g=y?o.models.find((r)=>r.id===c.model_id)||null:null,f=y&&c.drafter_id?o.models.find((r)=>r.id===c.drafter_id)||null:null,h=g?.name||c.model_id||"Model",b=g?h:i[0]?.name||"model",E=`http://${P(v.host)}:${v.port}`,M=y?`
      <div class="srv-loaded-row">
        ${g?u(g,"md"):u({name:h,org:"",model_type:"",kind:"water_quant"},"md")}
        <div class="srv-loaded-text">
          <div class="srv-loaded-name">${t(h)}</div>
          <div class="srv-loaded-sub mono muted">${g?`${t(g.rate_summary||g.arch||g.model_type)} · ${g.size_gb.toFixed(2)} GiB`:"actively serving"}${f?` · drafter ${t(f.name)}`:" · target only"}${c.max_seq_len?` · ${c.max_seq_len.toLocaleString()} ctx`:""}${c.kv_label?` · ${t(c.kv_label)}`:""}</div>
        </div>
        <span class="srv-badge loaded">LOADED</span>
        <button class="or-button secondary sm" data-srv-unload>Unload</button>
      </div>`:l?`<div class="srv-empty">
          <span>GPU lease busy: ${t(c.label)}</span>
          <span class="muted">Finish the active job before loading a model.</span>
        </div>`:`<div class="srv-empty">
          <span>Use Water from other apps or from your code.</span>
          <span class="muted">Press + Load Model to start serving.</span>
        </div>`,T=i.length===0?'<div style="padding:16px;" class="mono muted">No runnable Water quant found. Add the model directory in Settings.</div>':i.map((r)=>{let _=y&&c.model_id===r.id,A=_&&f?`drafter ${f.name}`:`${r.rate_summary||r.arch||r.model_type} · ${r.size_gb.toFixed(1)} GiB`;return`
              <div class="srv-model-row ${_?"active":""}">
                ${u(r,"sm")}
                <div class="srv-model-text">
                  <span class="srv-model-name">${t(r.name)}</span>
                  <span class="srv-model-sub mono muted">${t(A)}</span>
                </div>
                ${_?'<button class="text-action" data-srv-unload>Unload</button>':`<button class="text-action" data-srv-load="${t(r.id)}" ${l?"disabled":""}>Load</button>`}
              </div>`}).join(""),x=e.logs.filter((r)=>r.source==="engine").slice(-80),k=x.length===0?'<span class="muted srv-log-empty">No server activity yet.</span>':x.map((r)=>`<div class="log-line ${t(r.level)}"><span class="muted">${d(r.ts)}</span> [${t(r.level.toUpperCase())}] [${t(r.source)}] ${t(r.message)}</div>`).join(""),w=v.api_key_configured?"Requires Authorization: Bearer <WATER_API_KEY>":v.password_configured?"Session cookie required; set WATER_API_KEY for Bearer token clients":"Open auth (no password or API key configured)";return`
    <div class="server-page">
      <div class="server-topbar">
        <div class="server-topbar-left">
          <button class="or-button secondary sm" id="srv-settings-btn">Server Settings</button>
          ${e.serverMsg?`<span class="inline-msg ok">${t(e.serverMsg)}</span>`:""}
          ${e.serverErr?`<span class="inline-msg err">${t(e.serverErr)}</span>`:""}
        </div>
        <div class="server-topbar-right">
          <span class="server-reach mono muted">Reachable at:</span>
          <span class="server-url mono" data-srv-url="${t(E)}">${t(E)}<button class="server-copy" id="srv-copy-url" title="Copy base URL">Copy</button></span>
          <button class="or-button sm" id="srv-load-open" ${i.length===0?"disabled":""}>+ Load Model</button>
        </div>
      </div>

      <div class="server-split">
        <div class="server-main">
          <section class="srv-section srv-loaded-section">
            <div class="section-head"><span>Loaded Models</span><span class="mono muted" style="font-weight:400;font-size:11px;">${y?"1 loaded":"0 loaded"}</span></div>
            ${M}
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
              <div class="mono muted" style="font-size:11px;">${t(w)}</div>
              <div class="srv-code">curl ${t(E)}/v1/chat/completions \\
  -H "Authorization: Bearer $WATER_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${t(b)}","messages":[{"role":"user","content":"Hello"}]}'</div>
            </div>
          </details>
        </div>

        <aside class="server-side">
          <div class="server-side-head"><span>Water Models</span><span class="mono muted" style="font-weight:400;font-size:11px;">${i.length}</span></div>
          ${T}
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
        <div class="log-stream" id="server-log-stream">${k}</div>
      </div>
    </div>
  `}function q(o){if(e.logs.length===0)m().catch(()=>{});if(!e.serveStats)a("/api/v1/serve/stats").then((l)=>{if(l.stats)e.serveStats=l.stats,s()}).catch(()=>{});let v=document.getElementById("server-log-stream");if(v&&e.serverLogAutoScroll)v.scrollTop=v.scrollHeight;document.getElementById("srv-settings-btn")?.addEventListener("click",()=>{e.showServerSettingsModal=!0,s()},{signal:o}),document.getElementById("srv-load-open")?.addEventListener("click",()=>{e.loadModelId="",e.loadDrafterChoice="auto",e.loadContextMode="auto",e.loadContextLen=0,e.loadEstimateError="",e.loadEstimate=null,e.showLoadModal=!0,s(),p()},{signal:o}),document.getElementById("srv-copy-url")?.addEventListener("click",()=>{let i=document.querySelector("[data-srv-url]")?.dataset.srvUrl||"";if(!i)return;navigator.clipboard?.writeText(i).then(()=>{e.serverMsg=`Copied ${i}`,s()}).catch(()=>{})},{signal:o});let c=async(l,i,g)=>{let f=e.snap?.models.find((b)=>b.id===l),h=g!==void 0?g:f?B(f):"";try{await I(l,h,i)}catch(b){C(b,(L)=>c(l,L,h))}},y=async()=>{try{await a("/api/v1/serve/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),e.serverErr="",e.serverMsg="Model unloaded.",await n()}catch(l){e.serverErr=l.message,s()}};document.querySelectorAll("[data-srv-load]").forEach((l)=>{l.addEventListener("click",()=>{let i=l.dataset.srvLoad||"";if(i)c(i,!1)},{signal:o})}),document.querySelectorAll("[data-srv-unload]").forEach((l)=>{l.addEventListener("click",()=>{y()},{signal:o})}),document.getElementById("srv-log-autoscroll")?.addEventListener("change",(l)=>{e.serverLogAutoScroll=l.currentTarget.checked;let i=document.getElementById("server-log-stream");if(i&&e.serverLogAutoScroll)i.scrollTop=i.scrollHeight},{signal:o}),document.getElementById("srv-copy-logs")?.addEventListener("click",()=>{let l=Array.from(document.querySelectorAll("#server-log-stream .log-line")).map((i)=>i.textContent||"").join(`
`);navigator.clipboard?.writeText(l).catch(()=>{})},{signal:o}),document.getElementById("srv-open-logs")?.addEventListener("click",()=>{window.location.href="/logs"},{signal:o})}
export{S,q};

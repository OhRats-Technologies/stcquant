import{q as u}from"/assets/chunk-7m97rrwb.js";import{B as e,D as l,F as m,G as h,K as S,P as L,v as n,y as _}from"/assets/chunk-j0wyrsmd.js";function P(t){if(!t||t==="0.0.0.0"||t==="::")return window.location.hostname||"127.0.0.1";return t}function C(t){if(!t.compatible_drafter||!e.snap)return"";return e.snap.models.find((r)=>r.kind==="water_drafter"&&r.name===t.compatible_drafter)?.id||""}async function B(t,r,s){await m("/api/v1/serve/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:t,drafter_id:r||void 0,force_unload:s})}),e.serverErr="",e.serverMsg="Starting serving daemon...",await h()}async function I(t,r){try{let s=await m(`/api/v1/agents/${r?"connect":"disconnect"}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({agent:t})});e.agents=s.agents,e.serverErr="",e.serverMsg=s.start?`Connected. Start it with: ${s.start}`:`Removed Water from ${s.file}`}catch(s){e.serverErr=s.message}l()}function q(t,r){if(t?.busy&&t.lease?.state==="serving")e.confirmModal={title:"Switch active model",body:`Unload ${t.lease.label} from GPU and load the selected model?`,confirmLabel:"Unload & Load",onConfirm:()=>r(!0)},l();else e.serverErr=t?.message||"Failed to serve model.",l()}function H(t,r){if(t.connected)return`<button class="text-action" data-srv-agent="${n(t.id)}" data-connect="0">Disconnect</button>`;let s=!t.installed||!!t.error||!r;return`<button class="text-action" data-srv-agent="${n(t.id)}" data-connect="1" ${s?"disabled":""}>Connect</button>`}function U(t,r){if(t.error)return t.error;if(t.connected)return"Connected";if(!t.installed)return"Not found on this computer";return r?"Ready to connect":"Load a model first"}function z(t){return`
    <section class="srv-section srv-agents">
      <div class="section-head"><span>Coding Agents</span></div>
      ${(e.agents||[]).map((s)=>`
      <div class="srv-agent-row">
        <span class="srv-model-name">${n(s.name)}</span>
        <span class="srv-model-sub mono muted">${n(U(s,t))}</span>
        ${H(s,t)}
      </div>`).join("")||'<span class="muted">Looking for agents...</span>'}
    </section>`}function j(){let t=e.snap;if(!t)return'<div style="padding:24px;" class="muted mono">Loading server state...</div>';let{settings:r,lease:s}=t,c=s.state==="serving",o=s.state==="quantizing"||s.state==="evaluating",d=t.models.filter((a)=>a.kind==="water_quant"&&a.has_manifest&&!a.is_partial),i=c?t.models.find((a)=>a.id===s.model_id)||null:null,v=c&&s.drafter_id?t.models.find((a)=>a.id===s.drafter_id)||null:null,p=i?.name||s.model_id||"Model",g=i?p:d[0]?.name||"model",f=`http://${P(r.host)}:${r.port}`,x=c?`
      <div class="srv-loaded-row">
        ${i?u(i,"md"):u({name:p,org:"",model_type:"",kind:"water_quant"},"md")}
        <div class="srv-loaded-text">
          <div class="srv-loaded-name">${n(p)}</div>
          <div class="srv-loaded-sub mono muted">${i?`${n(i.rate_summary||i.arch||i.model_type)} | ${i.gpu_weights_gb!=null&&i.gpu_weights_gb<i.size_gb-0.05?`${i.gpu_weights_gb.toFixed(2)} GiB GPU`:`${i.size_gb.toFixed(2)} GiB`}`:"actively serving"}${v?` · drafter ${n(v.name)}`:" · target only"}${s.max_seq_len?` · ${s.max_seq_len.toLocaleString()} ctx`:""}${s.cpu_embed?" | CPU embed":""}${s.kv_label?` | ${n(s.kv_label)}`:""}</div>
        </div>
        <span class="srv-badge loaded">LOADED</span>
        <button class="or-button secondary sm" data-srv-unload>Unload</button>
      </div>`:o?`<div class="srv-empty">
          <span>GPU lease busy: ${n(s.label)}</span>
          <span class="muted">Finish the active job before loading a model.</span>
        </div>`:`<div class="srv-empty">
          <span>Use Water from other apps or from your code.</span>
          <span class="muted">Press + Load Model to start serving.</span>
        </div>`,w=d.length===0?'<div style="padding:16px;" class="mono muted">No runnable Water quant found. Add the model directory in Settings.</div>':d.map((a)=>{let b=c&&s.model_id===a.id,T=a.gpu_weights_gb!=null&&a.gpu_weights_gb<a.size_gb-0.05?`${a.gpu_weights_gb.toFixed(2)} GiB GPU`:`${a.size_gb.toFixed(1)} GiB`,k=b&&v?`drafter ${v.name}`:`${a.rate_summary||a.arch||a.model_type} | ${T}`;return`
              <div class="srv-model-row ${b?"active":""}">
                ${u(a,"sm")}
                <div class="srv-model-text">
                  <span class="srv-model-name">${n(a.name)}</span>
                  <span class="srv-model-sub mono muted">${n(k)}</span>
                </div>
                ${b?'<button class="text-action" data-srv-unload>Unload</button>':`<button class="text-action" data-srv-load="${n(a.id)}" ${o?"disabled":""}>Load</button>`}
              </div>`}).join(""),E=e.logs.filter((a)=>a.source==="engine").slice(-80),A=E.length===0?'<span class="muted srv-log-empty">No server activity yet.</span>':E.map((a)=>`<div class="log-line ${n(a.level)}"><span class="muted">${_(a.ts)}</span> [${n(a.level.toUpperCase())}] [${n(a.source)}] ${n(a.message)}</div>`).join(""),M=r.api_key_configured?"Requires Authorization: Bearer <WATER_API_KEY>":r.password_configured?"Session cookie required; set WATER_API_KEY for Bearer token clients":"Open auth (no password or API key configured)";return`
    <div class="server-page">
      <div class="server-topbar">
        <div class="server-topbar-left">
          <button class="or-button secondary sm" id="srv-settings-btn">Server Settings</button>
          ${e.serverMsg?`<span class="inline-msg ok">${n(e.serverMsg)}</span>`:""}
          ${e.serverErr?`<span class="inline-msg err">${n(e.serverErr)}</span>`:""}
        </div>
        <div class="server-topbar-right">
          <span class="server-reach mono muted">Reachable at:</span>
          <span class="server-url mono" data-srv-url="${n(f)}">${n(f)}<button class="server-copy" id="srv-copy-url" title="Copy base URL">Copy</button></span>
          <button class="or-button sm" id="srv-load-open" ${d.length===0?"disabled":""}>+ Load Model</button>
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

          ${z(c)}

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
              <div class="mono muted" style="font-size:11px;">${n(M)}</div>
              <div class="srv-code">curl ${n(f)}/v1/chat/completions \\
  -H "Authorization: Bearer $WATER_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${n(g)}","messages":[{"role":"user","content":"Hello"}]}'</div>
            </div>
          </details>
        </div>

        <aside class="server-side">
          <div class="server-side-head"><span>Water Models</span><span class="mono muted" style="font-weight:400;font-size:11px;">${d.length}</span></div>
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
        <div class="log-stream" id="server-log-stream">${A}</div>
      </div>
    </div>
  `}function O(t){if(e.logs.length===0)S().catch(()=>{});if(!e.serveStats)m("/api/v1/serve/stats").then((o)=>{if(o.stats)e.serveStats=o.stats,l()}).catch(()=>{});if(!e.agents)m("/api/v1/agents").then((o)=>{e.agents=o.agents,l()}).catch((o)=>{e.agents=[],e.serverErr=o.message,l()});document.querySelectorAll("[data-srv-agent]").forEach((o)=>{o.addEventListener("click",()=>{I(o.dataset.srvAgent||"",o.dataset.connect==="1")},{signal:t})});let r=document.getElementById("server-log-stream");if(r&&e.serverLogAutoScroll)r.scrollTop=r.scrollHeight;document.getElementById("srv-settings-btn")?.addEventListener("click",()=>{e.showServerSettingsModal=!0,l()},{signal:t}),document.getElementById("srv-load-open")?.addEventListener("click",()=>{e.loadModelId="",e.loadDrafterChoice="auto",e.loadContextMode="auto",e.loadContextLen=0,e.loadCpuEmbed=!1,e.loadEstimateError="",e.loadEstimate=null,e.showLoadModal=!0,l(),L()},{signal:t}),document.getElementById("srv-copy-url")?.addEventListener("click",()=>{let d=document.querySelector("[data-srv-url]")?.dataset.srvUrl||"";if(!d)return;navigator.clipboard?.writeText(d).then(()=>{e.serverMsg=`Copied ${d}`,l()}).catch(()=>{})},{signal:t});let s=async(o,d,i)=>{let v=e.snap?.models.find((g)=>g.id===o),p=i!==void 0?i:v?C(v):"";try{await B(o,p,d)}catch(g){q(g,(y)=>s(o,y,p))}},c=async()=>{try{await m("/api/v1/serve/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),e.serverErr="",e.serverMsg="Model unloaded.",await h()}catch(o){e.serverErr=o.message,l()}};document.querySelectorAll("[data-srv-load]").forEach((o)=>{o.addEventListener("click",()=>{let d=o.dataset.srvLoad||"";if(d)s(d,!1)},{signal:t})}),document.querySelectorAll("[data-srv-unload]").forEach((o)=>{o.addEventListener("click",()=>{c()},{signal:t})}),document.getElementById("srv-log-autoscroll")?.addEventListener("change",(o)=>{e.serverLogAutoScroll=o.currentTarget.checked;let d=document.getElementById("server-log-stream");if(d&&e.serverLogAutoScroll)d.scrollTop=d.scrollHeight},{signal:t}),document.getElementById("srv-copy-logs")?.addEventListener("click",()=>{let o=Array.from(document.querySelectorAll("#server-log-stream .log-line")).map((d)=>d.textContent||"").join(`
`);navigator.clipboard?.writeText(o).catch(()=>{})},{signal:t}),document.getElementById("srv-open-logs")?.addEventListener("click",()=>{window.location.href="/logs"},{signal:t})}
export{j as i,O as j};

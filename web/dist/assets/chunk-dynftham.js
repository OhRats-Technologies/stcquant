import{l as ce,n as ue}from"/assets/chunk-mtt3f9tg.js";import{s as N,t as de}from"/assets/chunk-7m97rrwb.js";import{A as se,B as t,C as ie,D as ae,E as le,F as A,G as H,M as X,N as z,O as re,P as T,u as I,v as x}from"/assets/chunk-j0wyrsmd.js";var V=48,C=[],Q=0;function me(n,s=!1){if(!n)return;let v=Date.now();if(!s&&C.length>0&&v-Q<750)return;Q=v;let d=n.hardware,u=(h,w)=>w>0?Math.max(0,Math.min(100,h/w*100)):0;if(C.push({vramPct:u(d.vram_used_gb,d.vram_total_gb),ramPct:u(d.ram_used_gb,d.ram_total_gb),swapPct:u(d.swap_used_gb,d.swap_total_gb),cpuPct:Math.max(0,Math.min(100,d.cpu_used_pct)),tempC:d.gpu_temp_c}),C.length>V)C.splice(0,C.length-V)}function D(n,s=14){let v=Math.max(0,Math.min(100,n))/100*s,d=5.4,u=0.9,h=7.5,w=2,m=2.5,E=s*6.300000000000001+2+1,L=11,p=[];for(let l=0;l<s;l++){let r=0.5+l*6.300000000000001,a=3,g=l<Math.floor(v),y=!g&&l<v,M=g?0.88:y?0.45:0,f=g?0.46:y?0.25:0.05,e=g?0.34:y?0.18:0.04;if(p.push(`<rect x="${r.toFixed(1)}" y="${3 .toFixed(1)}" width="${5.4 .toFixed(1)}" height="${7.5 .toFixed(1)}" fill="currentColor" fill-opacity="${M.toFixed(2)}" stroke="currentColor" stroke-opacity="0.48" stroke-width="0.6"/>`),p.push(`<polygon points="${r.toFixed(1)},${3 .toFixed(1)} ${(r+2).toFixed(1)},${0.5 .toFixed(1)} ${(r+5.4+2).toFixed(1)},${0.5 .toFixed(1)} ${(r+5.4).toFixed(1)},${3 .toFixed(1)}" fill="currentColor" fill-opacity="${f.toFixed(2)}" stroke="currentColor" stroke-opacity="0.32" stroke-width="0.5"/>`),l===s-1)p.push(`<polygon points="${(r+5.4).toFixed(1)},${3 .toFixed(1)} ${(r+5.4+2).toFixed(1)},${0.5 .toFixed(1)} ${(r+5.4+2).toFixed(1)},${8 .toFixed(1)} ${(r+5.4).toFixed(1)},${10.5 .toFixed(1)}" fill="currentColor" fill-opacity="${e.toFixed(2)}" stroke="currentColor" stroke-opacity="0.36" stroke-width="0.5"/>`)}return`<svg class="hw-bar-svg" viewBox="0 0 ${E.toFixed(1)} ${11 .toFixed(1)}" width="${Math.round(E)}" height="${Math.round(11)}" aria-hidden="true">${p.join("")}</svg>`}function P(n,s,v,d,u,h){let w=n.length,m=Math.max(v-s,0.000001),E=[];if(h?.grid){for(let a=1;a<4;a++){let g=u*a/4;E.push(`<line x1="0" y1="${g.toFixed(1)}" x2="${d}" y2="${g.toFixed(1)}" stroke="currentColor" stroke-opacity="0.14" stroke-width="0.5"/>`)}for(let a=10;a<d;a+=10)E.push(`<line x1="${a}" y1="0" x2="${a}" y2="${u}" stroke="currentColor" stroke-opacity="0.12" stroke-width="0.5"/>`);E.push(`<rect x="0.25" y="0.25" width="${(d-0.5).toFixed(1)}" height="${(u-0.5).toFixed(1)}" fill="none" stroke="currentColor" stroke-opacity="0.22" stroke-width="0.5"/>`)}if(w===0)return`<svg class="hw-spark-svg" viewBox="0 0 ${d} ${u}" width="${d}" height="${u}" aria-hidden="true">${E.join("")}</svg>`;let L=w>1&&n.every((a)=>Math.abs(a-n[0])<0.3);if(h?.dottedFlat&&L&&n[0]<15)return`<svg class="hw-spark-svg" viewBox="0 0 ${d} ${u}" width="${d}" height="${u}" aria-hidden="true">${E.join("")}<line x1="0" y1="${(u-1.5).toFixed(1)}" x2="${d}" y2="${(u-1.5).toFixed(1)}" stroke="currentColor" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="1.5 2"/></svg>`;let l=(w===1?[[0,u-1-(n[0]-s)/m*(u-2)],[d,u-1-(n[0]-s)/m*(u-2)]]:n.map((a,g)=>[g/(w-1)*d,u-1-Math.max(0,Math.min(1,(a-s)/m))*(u-2)])).map(([a,g])=>`${a.toFixed(1)},${g.toFixed(1)}`).join(" "),r=`0,${u} ${l} ${d},${u}`;return`<svg class="hw-spark-svg" viewBox="0 0 ${d} ${u}" width="${d}" height="${u}" aria-hidden="true">${E.join("")}<polygon points="${r}" fill="currentColor" fill-opacity="0.18"/><polyline points="${l}" fill="none" stroke="currentColor" stroke-opacity="0.92" stroke-width="1.15" stroke-linejoin="round"/></svg>`}function pe(n,s=20,v=95){let w=Math.max(0,Math.min(1,(n-s)/(v-s)))*44,m=[];for(let L=0;L<=14;L++){let p=L/14*44,l=L%7===0?4.2:2.5;m.push(`<line x1="${p.toFixed(1)}" y1="${(5-l).toFixed(1)}" x2="${p.toFixed(1)}" y2="5" stroke="currentColor" stroke-opacity="0.55" stroke-width="0.6"/>`)}let E=w.toFixed(1);return`<svg class="hw-bar-svg" viewBox="0 0 44 11" width="44" height="11" aria-hidden="true">${m.join("")}<rect x="0.3" y="6.2" width="${43.4 .toFixed(1)}" height="3.2" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-opacity="0.40" stroke-width="0.5"/><rect x="0.3" y="6.2" width="${Math.max(0,w-0.3).toFixed(1)}" height="3.2" fill="currentColor" fill-opacity="0.75"/><line x1="${E}" y1="5.2" x2="${E}" y2="10.8" stroke="currentColor" stroke-width="1"/></svg>`}function J(n){if(!n)return'<span class="hw-connecting">connecting</span>';me(n);let s=n.hardware,v=n.lease.state!=="idle",d=C.map((r)=>r.vramPct),u=C.map((r)=>r.ramPct),h=C.map((r)=>r.swapPct),w=C.map((r)=>r.cpuPct),m=C.map((r)=>r.tempC),E=s.vram_total_gb>0?s.vram_used_gb/s.vram_total_gb*100:0,L=s.ram_total_gb>0?s.ram_used_gb/s.ram_total_gb*100:0,p=s.swap_total_gb>0?s.swap_used_gb/s.swap_total_gb*100:0;return`${v?`<span class="hw-lease"><span class="dot busy"></span>${x(n.lease.label)}</span>`:""}
    <div class="hw-mod" title="GPU VRAM usage and history (${d.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">VRAM</span><span class="hw-mod-v">${s.vram_used_gb.toFixed(1)}/${s.vram_total_gb.toFixed(0)}G</span></div>
      <div class="hw-mod-body">${D(E,12)}${P(d,0,100,36,11)}</div>
    </div>
    <div class="hw-mod hw-hide-sm" title="System RAM usage and history (${u.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">RAM</span><span class="hw-mod-v">${s.ram_used_gb.toFixed(1)}/${s.ram_total_gb.toFixed(0)}G</span></div>
      <div class="hw-mod-body">${D(L,12)}${P(u,0,100,36,11)}</div>
    </div>
    <div class="hw-mod hw-hide-md" title="Swap usage and history (${h.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">SWAP</span><span class="hw-mod-v">${s.swap_used_gb.toFixed(1)}/${s.swap_total_gb.toFixed(0)}G</span></div>
      <div class="hw-mod-body">${D(p,12)}${P(h,0,100,36,11,{dottedFlat:!0})}</div>
    </div>
    <div class="hw-mod hw-hide-sm" title="CPU utilization history (${w.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">CPU</span><span class="hw-mod-v">${s.cpu_used_pct.toFixed(0)}%</span></div>
      <div class="hw-mod-body">${P(w,0,100,96,13,{grid:!0})}</div>
    </div>
    <div class="hw-mod" title="GPU temperature history (${m.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">TEMP</span><span class="hw-mod-v">${s.gpu_temp_c.toFixed(0)}C</span></div>
      <div class="hw-mod-body">${pe(s.gpu_temp_c)}${P(m,20,95,56,12)}</div>
    </div>
    <div class="hw-mod hw-hide-md" title="Free disk space on output drive">
      <div class="hw-mod-head"><span class="hw-mod-k">DISK</span><span class="hw-mod-v">${s.disk_free_gb.toFixed(0)}G FREE</span></div>
    </div>`}var Y={"/":()=>import("/assets/chunk-dsgtcqy3.js").then((n)=>({id:"models",title:"Models",flush:!0,render:n.renderModels,bind:n.bindModelsEvents})),"/models":()=>import("/assets/chunk-dsgtcqy3.js").then((n)=>({id:"models",title:"Models",flush:!0,render:n.renderModels,bind:n.bindModelsEvents})),"/server":()=>import("/assets/chunk-3ngp6dn9.js").then((n)=>({id:"server",title:"Server",flush:!0,render:n.renderServer,bind:n.bindServerEvents})),"/quantize":()=>import("/assets/chunk-c3pyq2dw.js").then((n)=>({id:"quantize",title:"Quantize",render:n.renderQuantize,bind:n.bindQuantizeEvents,onEnter:(s)=>{let v=s.searchParams.get("source"),d=s.searchParams.get("name");if(v)t.qSource=v;if(d)t.qOut=`${d.toLowerCase()}-trellis-m4`;if(t.qSource)X()}})),"/analyze":()=>import("/assets/chunk-50tkd516.js").then((n)=>({id:"analyze",title:"Analyze",render:n.renderAnalyze,bind:n.bindAnalyzeEvents,onEnter:(s)=>{let v=s.searchParams.get("path");if(v)t.analyzeModelPath=v}})),"/evaluate":()=>import("/assets/chunk-4etre73x.js").then((n)=>({id:"evaluate",title:"Evaluate",render:n.renderEvaluate,bind:n.bindEvaluateEvents})),"/logs":()=>import("/assets/chunk-s84yvtba.js").then((n)=>({id:"logs",title:"Logs",flush:!0,render:n.renderLogs,bind:n.bindLogsEvents})),"/settings":()=>import("/assets/chunk-eqr1ra62.js").then((n)=>({id:"settings",title:"Settings",render:n.renderSettings,bind:n.bindSettingsEvents}))},U=new Map;function Z(n){return Object.prototype.hasOwnProperty.call(Y,n)}function ee(n){let s=Y[n];if(!s)return null;let v=U.get(n);if(!v)v=s().catch((d)=>{throw U.delete(n),d}),U.set(n,v);return v}var te=[["models","Models","/models"],["server","Server","/server"],["quantize","Quantize","/quantize"],["analyze","Analyze","/analyze"],["evaluate","Evaluate","/evaluate"],["logs","Logs","/logs"],["settings","Settings","/settings"]],ne={dark:'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line></svg>',light:'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>'},F=null,O=null,W=0,oe=null;function ge(n){let s=document.documentElement,v=()=>{let d=s.classList.contains("dark")||s.dataset.theme==="dark";document.querySelectorAll("[data-theme-toggle]").forEach((u)=>{u.innerHTML=d?ne.dark:ne.light,u.setAttribute("aria-label",d?"Use light theme":"Use dark theme"),u.setAttribute("title",d?"Use light theme":"Use dark theme"),u.setAttribute("aria-pressed",String(d))})};v(),document.querySelectorAll("[data-theme-toggle]").forEach((d)=>{if(d.dataset.themeBound==="1")return;d.dataset.themeBound="1",d.addEventListener("click",()=>{let h=s.classList.contains("dark")||s.dataset.theme==="dark"?"light":"dark",w=window.OhRatsTheme;if(w)w.apply(h,!0);else{s.classList.toggle("dark",h==="dark"),s.dataset.theme=h;try{localStorage.setItem("theme",h)}catch{}}v()},{signal:n})}),window.addEventListener("ohrats:theme",v,{signal:n})}function j(){return J(t.snap)}function he(){if(!t.showDownloadModal)return"";let n=t.snap?.settings.output_dir||"";return`
    <dialog class="or-dialog" id="dl-dialog" open>
      <div class="dialog-body">
        <div class="section-head"><span>Download from Hugging Face</span></div>
        <div class="field">
          <label for="dl-repo">Repository ID (org/name)</label>
          <input id="dl-repo" type="text" placeholder="OhRats/Muse-Glimmer-1.5-30B-Water" />
        </div>
        <div class="field">
          <label for="dl-subdir">Subfolder (optional)</label>
          <input id="dl-subdir" type="text" placeholder="trellis2d-12g" />
        </div>
        <div class="field">
          <label for="dl-dest">Destination Root</label>
          <input id="dl-dest" type="text" value="${x(n)}" />
        </div>
        <div id="dl-err" class="inline-msg err"></div>
        <div class="dialog-actions">
          <button class="or-button secondary" id="dl-cancel">Cancel</button>
          <button class="or-button" id="dl-start">Download</button>
        </div>
      </div>
    </dialog>`}function fe(){if(!t.showLoadModal)return"";let n=t.snap;if(!n)return"";let s=n.models.filter((i)=>i.kind==="water_quant"&&i.has_manifest&&!i.is_partial),v=n.models.filter((i)=>i.kind==="water_drafter"&&i.has_manifest),d=s.some((i)=>i.id===t.loadModelId)?t.loadModelId:s[0]?.id||"",u=s.find((i)=>i.id===d),h=v.find((i)=>i.name===u?.compatible_drafter)||null,w=t.loadDrafterChoice,m=t.loadEstimate,E=t.loadEstimateError,L=E?"err":!m?"":m.fits==="fits"?"ok":m.fits==="tight"?"warn":"err",p=m?.native_max_context||0,l=m?.max_fittable_context||0,r=p>0?Math.min(2048,p):2048,a=1,g=t.loadContextLen||m?.chosen_context||0,y=u?.embed_gb||0,M=u?.cpu_offload_gb||0,f=Boolean(u?.cpu_embed_forced),e=f||t.loadCpuEmbed,o=[];if(m?.offload_breakdown&&typeof m.offload_breakdown==="object"){for(let[i,_]of Object.entries(m.offload_breakdown))if(typeof _==="number"&&_>0)o.push(`${i.replace("_gb","")} ${_.toFixed(2)} GiB`)}let c=Boolean(u&&(y>0||f||M>0)),b=f?`Always enabled for this architecture (embed_tokens ${y.toFixed(2)} GiB pinned in CPU RAM).`:y>0?`Pin embed_tokens in CPU RAM to save ${y.toFixed(2)} GiB VRAM for larger checkpoints.`:"Keep embedding weights in CPU RAM to save GPU VRAM.",k=(i)=>{let _=i.gpu_weights_gb;if(_!=null&&_<i.size_gb-0.05)return`${x(i.name)} (${_.toFixed(2)} GiB GPU / ${i.size_gb.toFixed(2)} GiB disk)`;return`${x(i.name)} (${i.size_gb.toFixed(2)} GiB)`};return`
    <dialog class="or-dialog" id="load-dialog" open>
      <div class="dialog-body">
        <div class="section-head">
          <span>Load Model</span>
          <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;">
            <span class="dot ${L}"></span>
            ${E?"Estimate unavailable":m?`${m.total_gb.toFixed(2)} / ${m.vram_total_gb.toFixed(0)} GiB GPU`:"Estimating VRAM..."}
          </span>
        </div>
        ${s.length===0?'<div class="inline-msg warn">No Water quant checkpoints found. Download one from OhRats Hub or add a folder in Settings.</div>':`
          <div class="field">
            <label for="lm-model">Water Quant</label>
            <select id="lm-model">
              ${s.map((i)=>`<option value="${x(i.id)}" ${i.id===d?"selected":""}>${k(i)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="lm-drafter">Speculative Drafter (DFlash-2)</label>
            <select id="lm-drafter">
              <option value="auto" ${w==="auto"?"selected":""}>Auto (${x(h?h.name:"target only")})</option>
              <option value="none" ${w==="none"?"selected":""}>None (target only)</option>
              ${v.map((i)=>`<option value="${x(i.id)}" ${w===i.id?"selected":""}>${x(i.name)} (${i.size_gb.toFixed(2)} GiB)</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
              <label for="lm-ctx-num" style="margin:0;">Context Length</label>
              <div class="seg-group" role="group" aria-label="Context Mode">
                <button type="button" class="seg-btn ${t.loadContextMode==="auto"?"active":""}" data-lm-ctxmode="auto">Auto</button>
                <button type="button" class="seg-btn ${t.loadContextMode==="custom"?"active":""}" data-lm-ctxmode="custom" ${!m?"disabled":""}>Custom</button>
              </div>
            </div>
            ${E?`<div class="inline-msg err">${x(E)}</div>`:!m?'<div class="mono muted" style="font-size:11.5px;">Estimating optimal context for this GPU...</div>':t.loadContextMode==="custom"?`
                  <div style="display:flex;align-items:center;gap:10px;margin-top:4px;">
                    <input id="lm-ctx-range" type="range" min="${r}" max="${p}" step="${a}" value="${Math.min(g,p)}" style="flex:1;" />
                    <input id="lm-ctx-num" type="number" min="${r}" max="${p}" step="1024" value="${g}" style="width:116px;" />
                  </div>
                  <div class="mono muted" style="font-size:11px;">Fits up to ${l.toLocaleString()} on this GPU | model native max ${p.toLocaleString()}</div>`:`<div class="mono muted" style="font-size:11.5px;">Optimal fit: ${m.chosen_context.toLocaleString()} tokens (fittable up to ${l.toLocaleString()} | native ${p.toLocaleString()})</div>`}
          </div>
          ${c?`
          <div class="field">
            <label for="lm-cpu-embed" style="display:flex;align-items:center;gap:8px;cursor:${f?"default":"pointer"};margin:0;">
              <input id="lm-cpu-embed" type="checkbox" ${e?"checked":""} ${f?"disabled":""} />
              <span>CPU-RAM Offload (embed_tokens on CPU RAM)</span>
            </label>
            <div class="mono muted" style="font-size:11px;">${x(b)}</div>
          </div>`:""}
          ${m?`
            <div class="metric-strip" style="grid-template-columns:repeat(3,minmax(0,1fr));">
              <div class="metric-cell"><span>Weights (GPU)</span><strong>${m.weights_gb.toFixed(2)} GiB</strong></div>
              <div class="metric-cell"><span>KV Cache</span><strong>${m.kv_gb.toFixed(2)} GiB</strong></div>
              <div class="metric-cell"><span>Est. Total</span><strong>${m.total_gb.toFixed(2)} GiB</strong></div>
            </div>
            <div class="mono ${m.fits==="exceeds"?"inline-msg err":"muted"}" style="font-size:11px;line-height:1.45;">
              ${m.cpu_offload_gb>0?`<div><strong>CPU RAM offload:</strong> ${m.cpu_offload_gb.toFixed(2)} GiB (${x(o.join(", ")||"non-GPU tensors")}) | disk ${m.disk_weights_gb.toFixed(2)} GiB</div>`:""}
              <div><strong>Runtime plan:</strong> ${x(m.kv_label)}</div>
              <div>${x(m.reason)}</div>
            </div>`:""}`}
        <div id="lm-err" class="inline-msg err"></div>
        <div class="dialog-actions">
          <button class="or-button secondary" id="lm-cancel">Cancel</button>
          <button class="or-button" id="lm-start" ${s.length===0||m&&m.fits==="exceeds"?"disabled":""}>Load Model</button>
        </div>
      </div>
    </dialog>`}function ve(){if(!t.showServerSettingsModal)return"";let n=t.snap?.settings;if(!n)return"";return`
    <dialog class="or-dialog" id="ss-dialog" open>
      <div class="dialog-body">
        <div class="section-head"><span>Server Settings</span></div>
        <div class="grid2">
          <div class="field">
            <label for="ss-host">Host</label>
            <input id="ss-host" type="text" value="${x(n.host)}" />
          </div>
          <div class="field">
            <label for="ss-port">Port</label>
            <input id="ss-port" type="number" min="1" max="65535" value="${n.port}" />
          </div>
        </div>
        <div class="mono muted" style="font-size:11px;">Use 0.0.0.0 to accept connections from other machines. Applying a new host or port rebinds the listener.</div>
        <div class="field">
          <label for="ss-apikey">WATER_API_KEY (${n.api_key_configured?"configured, leave blank to keep":"not set"})</label>
          <input id="ss-apikey" type="password" placeholder="leave blank to keep" autocomplete="off" />
        </div>
        <div class="mono muted" style="font-size:11px;word-break:break-all;">${x(n.env_path)} | Password: ${n.password_configured?"set":"open"}</div>
        <div id="ss-err" class="inline-msg err"></div>
        <div class="dialog-actions">
          <button class="or-button secondary" id="ss-cancel">Cancel</button>
          <button class="or-button" id="ss-apply">Apply &amp; Rebind</button>
        </div>
      </div>
    </dialog>`}function be(){let n=t.confirmModal;if(!n)return"";return`
    <dialog class="or-dialog" id="cf-dialog" open>
      <div class="dialog-body">
        <div class="section-head"><span>${x(n.title)}</span></div>
        <p style="font-size:13px;color:var(--or-text-muted);">${x(n.body)}</p>
        <div class="dialog-actions">
          <button class="or-button secondary" id="cf-cancel">Cancel</button>
          <button class="or-button" id="cf-ok">${x(n.confirmLabel)}</button>
        </div>
      </div>
    </dialog>`}function Ie(n,s,v,d,u){se();let h={id:n,title:s,render:v,bind:d,flush:!!u?.flush};t.page=h.id;let w=(l,r)=>{let a=document.getElementById("sidebar-nav"),g=document.getElementById("nav-active-lens"),y=document.getElementById("nav-active-frame");if(!a||!g||!y||!l)return;let{offsetTop:M,offsetHeight:f}=l,e=Math.max(0,a.scrollHeight-M-f);if(g.style.transition=r?"none":"",y.style.transition=r?"none":"",a.style.setProperty("--lens-top",`${M}px`),a.style.setProperty("--lens-bottom",`${e}px`),a.style.setProperty("--lens-y",`${M}px`),a.style.setProperty("--lens-h",`${f}px`),r)a.offsetHeight},m=(l,r,a=!1)=>{let g=document.getElementById("sidebar-nav"),y=document.getElementById("nav-active-frame");if(!g)return;g.querySelectorAll(".nav-link").forEach((f)=>{let e=f.dataset.navId===l;if(f.classList.toggle("active",e),e)f.setAttribute("aria-current","page");else f.removeAttribute("aria-current")});let M=g.querySelector(`.nav-link[data-nav-id="${l}"]`);if(M)w(M,r),g.classList.add("has-lens"),y?.classList.toggle("nav-pending",a);else g.classList.remove("has-lens"),y?.classList.remove("nav-pending");document.getElementById("btn-open-settings")?.classList.toggle("active",l==="settings"||t.showSettingsModal)},E=()=>{let l=document.getElementById("app");if(t.authRequired)return!1;if(l.querySelector(".site-shell"))return!0;if(F)F.abort();F=new AbortController;let r=F.signal;l.innerHTML=`
      <div class="site-shell ${t.mobileMenuOpen?"mobile-open":""}">
        <div class="sidebar-backdrop" id="sidebar-backdrop"></div>
        <button type="button" class="sidebar-toggle" id="sidebar-toggle" aria-label="Toggle sidebar" title="Toggle sidebar">
          <svg class="sidebar-chevron" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true">
            <path d="M10 3L5 8l5 5"></path>
            <path d="M12.5 5L9.5 8l3 3" opacity="0.45"></path>
          </svg>
        </button>
        <aside class="site-sidebar" aria-label="Primary navigation">
          <div class="site-brand">
            <strong>Water</strong>
          </div>
          <div class="sidebar-scroll">
            <nav class="sidebar-section" id="sidebar-nav">
              ${te.map(([e,o,c])=>`<a class="nav-link ${h.id===e?"active":""}" data-nav-id="${e}" href="${c}" title="${o}"${h.id===e?' aria-current="page"':""}>
                    <span class="nav-icon">${N(e)}</span>
                    <span class="nav-panel">
                      <span class="nav-label">${o}</span>
                    </span>
                  </a>`).join("")}
              <div class="nav-active-lens" id="nav-active-lens" aria-hidden="true">
                ${te.map(([e,o])=>`<div class="nav-item-clone">
                      <span class="nav-icon">${N(e)}</span>
                      <span class="nav-panel">
                        <span class="nav-label">${o}</span>
                      </span>
                    </div>`).join("")}
              </div>
              <div class="nav-active-frame" id="nav-active-frame" aria-hidden="true"></div>
            </nav>
          </div>
        </aside>
        <div class="main-col">
          <header class="topbar">
            <div class="topbar-left">
              <button type="button" class="icon-button mobile-menu-trigger" id="btn-mobile-menu" aria-label="Open navigation">
                ${de()}
              </button>
              <div class="topbar-title" id="topbar-title">${x(h.title)}</div>
            </div>
            <div class="hw-strip" id="hw-strip">${j()}</div>
          </header>
          <main class="content ${h.flush?"flush":"page"}" id="page-main"></main>
        </div>
      </div>
      <div id="modals-root"></div>
      <div class="global-focus-reticle" id="global-focus-reticle" aria-hidden="true"></div>`,ge(r),m(h.id,!0,!1),window.addEventListener("resize",()=>{m(h.id,!0,!1)},{signal:r}),document.getElementById("sidebar-toggle")?.addEventListener("click",()=>{if(window.innerWidth<=960)t.mobileMenuOpen=!1,p();else{let e=document.documentElement.dataset.sidebar==="closed"?"open":"closed";le(e)}},{signal:r}),document.getElementById("btn-mobile-menu")?.addEventListener("click",()=>{t.mobileMenuOpen=!t.mobileMenuOpen,document.querySelector(".site-shell")?.classList.toggle("mobile-open",t.mobileMenuOpen)},{signal:r}),document.getElementById("sidebar-backdrop")?.addEventListener("click",()=>{t.mobileMenuOpen=!1,document.querySelector(".site-shell")?.classList.remove("mobile-open")},{signal:r});let a=document.getElementById("global-focus-reticle"),g=null,y=!1;document.addEventListener("keydown",(e)=>{if(e.key==="Tab"||e.key.startsWith("Arrow")||e.key==="Home"||e.key==="End")y=!0},{capture:!0,signal:r});let M=(e)=>{if(!(e instanceof HTMLElement))return!1;if(e.matches('input[type="text"], input[type="number"], input[type="password"], input[type="search"], textarea'))return y;return e.matches(":focus-visible")},f=(e,o)=>{if(!a)return;let c=e.getBoundingClientRect();if(c.width===0||c.height===0){a.classList.remove("is-visible");return}let b=e.classList.contains("nav-link"),k=e.matches('input:not([type="checkbox"]):not([type="radio"]), textarea, select'),i=b?0:k?2:3,_=b?c.left+2:c.left-i,B=b?c.top+2:c.top-i,q=b?c.width-4:c.width+i*2,G=b?c.height-4:c.height+i*2;if(a.style.transition=o?"none":"",a.style.transform=`translate3d(${Math.round(_)}px, ${Math.round(B)}px, 0)`,a.style.width=`${Math.round(q)}px`,a.style.height=`${Math.round(G)}px`,o)a.offsetHeight};return document.addEventListener("focusin",(e)=>{if(!a)return;let o=e.target;if(!M(o)){g=null,a.classList.remove("is-visible");return}let c=a.classList.contains("is-visible");if(g=o,!c)f(o,!0),requestAnimationFrame(()=>{a.classList.add("is-visible"),a.style.transition=""});else f(o,!1)},{signal:r}),document.addEventListener("focusout",(e)=>{if(!a)return;if(!e.relatedTarget)g=null,a.classList.remove("is-visible")},{signal:r}),document.addEventListener("pointerdown",()=>{y=!1,g=null,a?.classList.remove("is-visible")},{capture:!0,signal:r}),document.addEventListener("beforetoggle",(e)=>{let o=e.target;if(!(o instanceof HTMLElement)||!o.classList.contains("info-tip"))return;if(e.newState!=="open")return;let b=o.closest(".info-wrap")?.querySelector(".info-btn");if(!b)return;let k=b.getBoundingClientRect(),i=k.left+k.width/2>window.innerWidth/2||k.left+320>window.innerWidth;o.classList.toggle("is-flipped",i)},{capture:!0,signal:r}),window.addEventListener("scroll",()=>{if(g&&a?.classList.contains("is-visible"))f(g,!0)},{capture:!0,passive:!0,signal:r}),window.addEventListener("resize",()=>{if(g&&a?.classList.contains("is-visible"))f(g,!0)},{signal:r}),document.getElementById("sidebar-nav")?.addEventListener("keydown",(e)=>{let o=Array.from(e.currentTarget.querySelectorAll(".nav-link"));if(o.length===0)return;let c=e.target?.closest(".nav-link"),b=c?o.indexOf(c):-1;if(e.key==="ArrowDown")e.preventDefault(),o[(b+1)%o.length].focus();else if(e.key==="ArrowUp")e.preventDefault(),o[(b-1+o.length)%o.length].focus();else if(e.key==="Home")e.preventDefault(),o[0].focus();else if(e.key==="End")e.preventDefault(),o[o.length-1].focus();else if(e.key===" "&&c)e.preventDefault(),c.click()},{signal:r}),document.addEventListener("click",(e)=>{if(e.defaultPrevented||e.button!==0||e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;let o=e.target?.closest('a[href^="/"]');if(!o||o.target==="_blank"||o.hasAttribute("download"))return;let c=new URL(o.getAttribute("href"),window.location.origin);if(c.origin!==window.location.origin||!Z(c.pathname))return;if(e.preventDefault(),c.pathname===window.location.pathname&&c.search===window.location.search){t.mobileMenuOpen=!1,document.querySelector(".site-shell")?.classList.remove("mobile-open");return}L(c.pathname+c.search,!0)},{signal:r}),window.addEventListener("popstate",()=>{L(window.location.pathname+window.location.search,!1)},{signal:r}),!0},L=async(l,r)=>{let a=new URL(l,window.location.origin),g=ee(a.pathname);if(!g){z(),window.location.href=l;return}let y=++W,M=a.pathname==="/"?"models":a.pathname.slice(1);t.mobileMenuOpen=!1,document.querySelector(".site-shell")?.classList.remove("mobile-open"),m(M,!1,!0);try{let f=await g;if(y!==W)return;if(r)history.pushState({},"",a.pathname+a.search);h.id=f.id,h.title=f.title,h.render=f.render,h.bind=f.bind,h.flush=!!f.flush,t.page=f.id,document.title=`${f.title} | Water`,f.onEnter?.(a),p(),m(f.id,!1,!1)}catch{if(y!==W)return;z(),window.location.href=l}},p=()=>{if(O)O.abort();O=new AbortController;let l=O.signal,r=document.getElementById("app");if(t.authRequired){if(F)F.abort(),F=null;r.innerHTML=`
        <div style="min-height:100vh;display:grid;place-items:center;padding:24px;">
          <div style="width:min(100%,360px);display:flex;flex-direction:column;gap:14px;">
            <div class="site-brand" style="padding:0;min-height:0;">
              <strong>Water</strong>
            </div>
            <div class="field"><label for="login-pw">Password</label><input id="login-pw" type="password" /></div>
            <button class="or-button" id="btn-login">Sign In</button>
            ${t.authError?`<div class="inline-msg err">${x(t.authError)}</div>`:""}
          </div>
        </div>`,document.getElementById("btn-login")?.addEventListener("click",async()=>{let e=document.getElementById("login-pw").value;try{await A("/api/v1/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({password:e})}),t.authError="",await H()}catch(o){t.authError=o.message,p()}},{signal:l});return}E(),r.querySelector(".site-shell")?.classList.toggle("mobile-open",t.mobileMenuOpen);let g=document.getElementById("topbar-title");if(g)g.textContent=h.title;let y=document.getElementById("hw-strip");if(y)y.innerHTML=j();let M=document.getElementById("page-main");if(M){let e=document.activeElement,o=e&&M.contains(e)?e.id:"",c=e instanceof HTMLInputElement||e instanceof HTMLTextAreaElement?e.selectionStart:null,b=e instanceof HTMLInputElement||e instanceof HTMLTextAreaElement?e.selectionEnd:null,k=h.id!==oe;if(oe=h.id,M.className=`content ${h.flush?"flush":k?"page page-enter":"page"}`,M.innerHTML=h.render(),!k&&o){let i=document.getElementById(o);if(i instanceof HTMLElement&&M.contains(i)){if(i.focus({preventScroll:!0}),c!==null&&b!==null&&(i instanceof HTMLInputElement||i instanceof HTMLTextAreaElement))try{i.setSelectionRange(c,b)}catch{}}}}let f=document.getElementById("modals-root");if(f)f.innerHTML=he()+fe()+ve()+ce()+be();if(document.getElementById("btn-open-settings")?.classList.toggle("active",h.id==="settings"||t.showSettingsModal),t.showSettingsModal)ue(l);window.addEventListener("keydown",(e)=>{if(e.key!=="Escape")return;if(t.confirmModal)t.confirmModal=null,p();else if(t.showSettingsModal)t.showSettingsModal=!1,p();else if(t.showDownloadModal)t.showDownloadModal=!1,p();else if(t.showLoadModal)t.showLoadModal=!1,p();else if(t.showServerSettingsModal)t.showServerSettingsModal=!1,p();else if(t.mobileMenuOpen)t.mobileMenuOpen=!1,p()},{signal:l}),document.getElementById("dl-cancel")?.addEventListener("click",()=>{t.showDownloadModal=!1,p()},{signal:l}),document.getElementById("dl-start")?.addEventListener("click",async()=>{let e=document.getElementById("dl-repo").value.trim(),o=document.getElementById("dl-subdir").value.trim(),c=document.getElementById("dl-dest").value.trim();try{await A("/api/v1/models/download",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({repo_id:e,subdir:o,target_dir:c})}),t.showDownloadModal=!1,t.modelMsg=`Started downloading ${e}${o?"/"+o:""}.`,await H()}catch(b){let k=document.getElementById("dl-err");if(k)k.textContent=b.message}},{signal:l}),document.getElementById("lm-cancel")?.addEventListener("click",()=>{t.showLoadModal=!1,p()},{signal:l}),document.getElementById("lm-model")?.addEventListener("change",(e)=>{t.loadModelId=e.currentTarget.value,t.loadDrafterChoice="auto",t.loadContextMode="auto",t.loadContextLen=0,t.loadCpuEmbed=!1,t.loadEstimate=null,T(),p()},{signal:l}),document.getElementById("lm-cpu-embed")?.addEventListener("change",(e)=>{if(t.loadCpuEmbed=e.currentTarget.checked,t.loadContextMode==="auto")t.loadContextLen=0;T()},{signal:l}),document.getElementById("lm-drafter")?.addEventListener("change",(e)=>{t.loadDrafterChoice=e.currentTarget.value,T()},{signal:l}),document.querySelectorAll("[data-lm-ctxmode]").forEach((e)=>{e.addEventListener("click",()=>{if(t.loadContextMode=e.dataset.lmCtxmode,t.loadContextMode==="custom"&&t.loadEstimate?.chosen_context)t.loadContextLen=t.loadEstimate.chosen_context;T(),p()},{signal:l})}),document.getElementById("lm-ctx-range")?.addEventListener("input",(e)=>{let o=parseInt(e.currentTarget.value,10);if(Number.isFinite(o)&&o>0){t.loadContextLen=o;let c=document.getElementById("lm-ctx-num");if(c)c.value=String(o);T()}},{signal:l}),document.getElementById("lm-ctx-num")?.addEventListener("input",(e)=>{let o=parseInt(e.currentTarget.value,10);if(Number.isFinite(o)&&o>0){t.loadContextLen=o;let c=document.getElementById("lm-ctx-range");if(c)c.value=String(o);T()}},{signal:l}),document.getElementById("lm-start")?.addEventListener("click",async()=>{let e=t.snap;if(!e)return;let o=document.getElementById("lm-model"),c=document.getElementById("lm-drafter"),b=o?.value||"",k=c?.value||"auto";if(!b)return;let i=e.models.find((S)=>S.id===b),_=e.models.find((S)=>S.kind==="water_drafter"&&S.has_manifest&&S.name===i?.compatible_drafter),B=k==="auto"?_?.id||"":k==="none"?"":k,q=t.loadContextMode==="custom"?t.loadContextLen:0,G=Boolean(i?.cpu_embed_forced||t.loadCpuEmbed),K=async(S)=>{await A("/api/v1/serve/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:b,drafter_id:B||void 0,max_seq_len:q,cpu_embed:G,force_unload:S})}),t.showLoadModal=!1,t.serverErr="",t.serverMsg="Starting serving daemon...",await H()};try{await K(!1)}catch(S){if(S.busy&&S.lease?.state==="serving")t.showLoadModal=!1,t.confirmModal={title:"Switch active model",body:`Unload ${S.lease.label} from GPU and load the selected model?`,confirmLabel:"Unload & Load",onConfirm:()=>K(!0).catch((R)=>{t.serverErr=R.message,ae()})},p();else{let R=document.getElementById("lm-err");if(R)R.textContent=S.message;else t.serverErr=S.message,p()}}},{signal:l}),document.getElementById("ss-cancel")?.addEventListener("click",()=>{t.showServerSettingsModal=!1,p()},{signal:l}),document.getElementById("ss-apply")?.addEventListener("click",async()=>{let e=(document.getElementById("ss-host")?.value||"").trim(),o=parseInt(document.getElementById("ss-port")?.value||"0",10),c=(document.getElementById("ss-apikey")?.value||"").trim(),b=document.getElementById("ss-err");if(!e){if(b)b.textContent="Host cannot be empty.";return}if(!Number.isFinite(o)||o<1||o>65535){if(b)b.textContent="Port must be between 1 and 65535.";return}let k={host:e,port:o};if(c)k.api_key=c;try{let i=await A("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(k)});if(t.showServerSettingsModal=!1,i.rebound&&i.port){let _=!i.host||i.host==="0.0.0.0"||i.host==="::"?window.location.hostname:i.host,B=`${window.location.protocol}//${_}:${i.port}${window.location.pathname}`;t.serverMsg=`Rebinding to ${B}...`,p(),z(),window.setTimeout(()=>{window.location.href=B},650)}else t.serverMsg="Server settings updated.",t.serverErr="",await H()}catch(i){if(b)b.textContent=i.message;else t.serverErr=i.message,p()}},{signal:l}),document.getElementById("cf-cancel")?.addEventListener("click",()=>{t.confirmModal=null,p()},{signal:l}),document.getElementById("cf-ok")?.addEventListener("click",async()=>{let e=t.confirmModal?.onConfirm;if(t.confirmModal=null,p(),e)await e()},{signal:l}),h.bind(l)};ie(p),p(),H().then(()=>{u?.onStateLoaded?.()}).catch(()=>{}),re(()=>{let l=document.getElementById("hw-strip");if(l)l.innerHTML=j()})}
export{Ie as k};

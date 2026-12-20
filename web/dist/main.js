var i=(a)=>String(a??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"),ue=0;function b(a){let n=`pop-${++ue}`;return`<span class="info-wrap"><button class="info-btn" type="button" popovertarget="${n}" aria-label="Info">i</button><span id="${n}" popover="auto" class="info-tip">${i(a)}</span></span>`}function P(a){if(!a)return"—";return new Date(a*1000).toLocaleTimeString([],{hour12:!1})}function W(a){if(!a||a<=0)return"—";if(a<60)return`${Math.round(a)}s`;let n=Math.floor(a/60),s=Math.round(a%60);return`${n}m ${s}s`}var e={page:"models",snap:null,authRequired:!1,authError:"",theme:localStorage.getItem("water_theme")||"system",modelFilter:"all",modelSearch:"",selectedModelId:null,selectedDrafterId:"",modelMsg:"",modelErr:"",showDownloadModal:!1,qSource:"",qOut:"",qDense:4,qMoe:3,qMode:4,qThreads:8,qMaxRam:40,qGpu:!0,preflight:null,quantMsg:"",quantErr:"",analyzeTab:"pareto",analyzeModelPath:"",analyzeReport:null,paretoLogY:!1,paretoIdeal:!0,paretoHoverIdx:-1,anatomyMetric:"db_above_ideal",selectedTensor:null,evalTab:"probe",evalModelId:"",evalDrafterId:"",evalCompareId:"",evalPromptPreset:"math",evalPrompt:"Solve step by step: Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15.",evalMaxTokens:256,evalActiveId:null,evalErr:"",logs:[],logSource:"",logLevel:"",logSearch:"",logAutoScroll:!0,settingsMsg:{},confirmModal:null},V=()=>{};function K(a){V=a}function c(){V()}function R(a){if(e.theme=a,localStorage.setItem("water_theme",a),a==="system")delete document.documentElement.dataset.theme;else document.documentElement.dataset.theme=a}async function v(a,n){let s=await fetch(a,n);if(s.status===401)throw e.authRequired=!0,c(),Error("Authentication required");let t=await s.json();if(!s.ok){let r=Error(t.error||`HTTP ${s.status}`);throw r.busy=t.busy,r.lease=t.lease,r}return t}async function g(a=!1){let n=await v(`/api/v1/state${a?"?rescan=1":""}`);if(e.snap=n,e.authRequired=!1,!e.selectedModelId&&n.models.length>0)e.selectedModelId=n.models[0].id;if(!e.qSource){let s=n.models.find((t)=>t.kind==="base_bf16");if(s)e.qSource=s.path,e.qOut=`${s.name.toLowerCase()}-trellis-m4`;e.qThreads=Math.max(1,Math.floor(n.hardware.cpu_cores/2)),e.qMaxRam=Math.max(8,Math.round(n.hardware.ram_total_gb*0.7))}if(!e.evalModelId){let s=n.models.find((t)=>t.kind==="water_quant");if(s)e.evalModelId=s.id}if(!e.analyzeModelPath){let s=n.models.find((t)=>t.kind==="water_quant"&&t.has_manifest);if(s)e.analyzeModelPath=s.path}c()}async function k(){let a=e.analyzeModelPath?`?path=${encodeURIComponent(e.analyzeModelPath)}`:"";e.analyzeReport=await v(`/api/v1/analyze/report${a}`),e.selectedTensor=null,c()}async function A(){let a=e.logSource?`?source=${encodeURIComponent(e.logSource)}`:"",n=await v(`/api/v1/logs${a}`);e.logs=n.logs,c()}var N=null;function z(){if(N!==null)window.clearTimeout(N);N=window.setTimeout(async()=>{if(!e.qSource)return;try{if(e.preflight=await v("/api/v1/quantize/preflight",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:e.qOut||"water-quant",dense_rate:e.qDense,moe_rate:e.qMoe,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu})}),e.page==="quantize")c()}catch{}},150)}function Q(a){let n=0,s=new EventSource("/api/v1/events"),t=(o)=>{if(n>0&&o>n+1)g(!1).catch(()=>{});n=o};s.addEventListener("hello",(o)=>{n=JSON.parse(o.data).seq||0}),s.addEventListener("hw.tick",(o)=>{if(!e.snap)return;let d=JSON.parse(o.data);t(d.seq),e.snap.hardware=d.data,e.snap.seq=d.seq,a()}),s.addEventListener("engine.state",(o)=>{if(!e.snap)return;let d=JSON.parse(o.data);t(d.seq),e.snap.lease=d.data,c()}),s.addEventListener("job.progress",(o)=>{if(!e.snap)return;let d=JSON.parse(o.data);t(d.seq);let m=d.data,l=e.snap.jobs.findIndex((f)=>f.id===m.id);if(l>=0)e.snap.jobs[l]=m;else e.snap.jobs.unshift(m);if(e.page==="quantize"||e.page==="models")c()});let r=(o)=>{if(!e.snap)return;let d=JSON.parse(o.data);t(d.seq);let m=d.data,l=e.snap.eval_runs.findIndex((f)=>f.id===m.id);if(l>=0)e.snap.eval_runs[l]=m;else e.snap.eval_runs.unshift(m);if(e.page==="evaluate")c()};s.addEventListener("eval.progress",r),s.addEventListener("eval.result",r),s.addEventListener("job.log",(o)=>{let d=JSON.parse(o.data);t(d.seq);let m=d.data;if(e.logs.push(m),e.logs.length>400)e.logs.shift();if(e.page==="logs")c()}),s.addEventListener("models.changed",()=>{g(!0).catch(()=>{})})}function ve(a){let n=a?.pareto||[];if(n.length===0)return'<div class="muted mono">No Pareto points available.</div>';let s=680,t=280,r=62,o=28,d=20,m=42,l=s-r-o,f=t-d-m,w=Math.max(40,...n.map((p)=>p.size_gb))*1.05,C=(p)=>e.paretoLogY?Math.log10(Math.max(p,0.005)):p,B=e.paretoLogY?Math.log10(0.005):0,E=e.paretoLogY?Math.log10(0.5):Math.max(0.42,...n.map((p)=>p.kl)*1.1),u=(p)=>r+p/w*l,y=(p)=>d+f-(C(p)-B)/Math.max(E-B,0.000001)*f,S=e.paretoLogY?[0.01,0.03,0.1,0.3]:[0,0.1,0.2,0.3,0.4],j=[0,10,20,30,40],O=n.slice().sort((p,h)=>p.size_gb-h.size_gb).map((p)=>`${u(p.size_gb).toFixed(1)},${y(p.kl*0.72).toFixed(1)}`).join(" "),x=n.slice().sort((p,h)=>p.size_gb-h.size_gb),_=e.paretoHoverIdx>=0?x[e.paretoHoverIdx]:x[1]||x[0],D=[],pe=x.map((p,h)=>{let G=u(p.size_gb),F=y(p.kl),q=G+8,L=F-8;if(D.some((I)=>Math.abs(I.x-q)<88&&Math.abs(I.y-L)<15))L=F+16;if(D.some((I)=>Math.abs(I.x-q)<88&&Math.abs(I.y-L)<15))q=G-92,L=F-10;D.push({x:q,y:L});let me=h===e.paretoHoverIdx;return`
        <g data-pidx="${h}" style="cursor:pointer;">
          <circle cx="${G.toFixed(1)}" cy="${F.toFixed(1)}" r="${me?6:4.5}" fill="${p.source==="live_eval"?"var(--or-positive)":"var(--or-accent)"}" />
          <text x="${q.toFixed(1)}" y="${L.toFixed(1)}" font-size="10.5" fill="var(--or-text)" font-family="var(--or-font-mono)">${i(p.name)}</text>
        </g>`}).join("");return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:10px;">
      <div style="display:flex;align-items:center;gap:8px;">
        <strong>Size vs. Matched KL Divergence</strong>
        ${b("Measures output distribution shift vs BF16 in nats (lower is better). Below 0.05 is near-lossless; above 0.25 degrades coding and math reliability.")}
      </div>
      <div style="display:flex;align-items:center;gap:14px;font-family:var(--or-font-mono);font-size:11px;">
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="p-logy" type="checkbox" ${e.paretoLogY?"checked":""} /> Log Y</label>
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="p-ideal" type="checkbox" ${e.paretoIdeal?"checked":""} /> Ideal Codec Ceiling</label>
      </div>
    </div>

    <div class="mono" style="font-size:11.5px;padding:7px 0;border-top:1px solid var(--or-border-soft);border-bottom:1px solid var(--or-border-soft);margin-bottom:12px;display:flex;gap:18px;flex-wrap:wrap;">
      <span><strong>${i(_.name)}</strong></span>
      <span>Size: ${_.size_gb.toFixed(2)} GiB</span>
      <span>KL: ${_.kl.toFixed(4)} nats</span>
      <span>Top-1: ${_.top1.toFixed(1)}%</span>
      <span class="muted">${i(_.recipe)} (${i(_.source)})</span>
    </div>

    <svg viewBox="0 0 ${s} ${t}" style="width:100%;max-width:780px;height:auto;display:block;margin-bottom:20px;">
      ${S.map((p)=>{let h=y(p);return`<line x1="${r}" y1="${h.toFixed(1)}" x2="${s-o}" y2="${h.toFixed(1)}" stroke="var(--or-border-soft)" stroke-dasharray="3 3" />
                  <text x="${r-8}" y="${(h+3).toFixed(1)}" font-size="10" text-anchor="end" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${p}</text>`}).join("")}
      ${j.map((p)=>{let h=u(p);return`<line x1="${h.toFixed(1)}" y1="${d}" x2="${h.toFixed(1)}" y2="${d+f}" stroke="var(--or-border-soft)" stroke-dasharray="3 3" />
                  <text x="${h.toFixed(1)}" y="${t-20}" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${p}G</text>`}).join("")}
      <line x1="${r}" y1="${d}" x2="${r}" y2="${d+f}" stroke="var(--or-border)" />
      <line x1="${r}" y1="${d+f}" x2="${s-o}" y2="${d+f}" stroke="var(--or-border)" />
      ${e.paretoIdeal?`<polyline fill="none" stroke="var(--or-text-muted)" stroke-width="1.2" stroke-dasharray="5 4" points="${O}" />`:""}
      <polyline fill="none" stroke="var(--or-accent)" stroke-width="1.8" points="${x.map((p)=>`${u(p.size_gb).toFixed(1)},${y(p.kl).toFixed(1)}`).join(" ")}" />
      ${pe}
      <text x="${r+l/2}" y="${t-4}" font-size="10.5" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">Checkpoint Size (GiB)</text>
    </svg>

    <table class="data-table">
      <thead><tr><th>Run</th><th>Size</th><th>Matched KL</th><th>Top-1</th><th>Recipe</th><th>Source</th></tr></thead>
      <tbody>
        ${x.map((p)=>`<tr><td>${i(p.name)}</td><td>${p.size_gb.toFixed(2)} GiB</td><td>${p.kl.toFixed(4)}</td><td>${p.top1.toFixed(1)}%</td><td>${i(p.recipe)}</td><td class="muted">${i(p.source)}</td></tr>`).join("")}
      </tbody>
    </table>
  `}function ge(a){let n=a?.tensors||[];if(n.length===0)return'<div class="muted mono">No tensor statistics available for this checkpoint.</div>';let s=Array.from(new Set(n.map((u)=>u.family))).sort(),t=Array.from(new Set(n.filter((u)=>u.layer>=0).map((u)=>u.layer))).sort((u,y)=>u-y),r=new Map;for(let u of n){if(u.layer<0)continue;let y=`${u.layer}:${u.family}`;if(!r.has(y))r.set(y,u)}let o=e.anatomyMetric,d=(u)=>{if(!u)return"transparent";if(o==="rate_bpw")return`rgba(201, 91, 43, ${(0.18+Math.min(1,Math.max(0,(u.rate_bpw-2)/2.5))*0.72).toFixed(2)})`;if(o==="db_above_ideal")return`rgba(201, 91, 43, ${(0.15+Math.min(1,Math.max(0,u.db_above_ideal/3))*0.8).toFixed(2)})`;return`rgba(201, 91, 43, ${(0.15+Math.min(1,Math.max(0,u.rel_mse/0.04))*0.8).toFixed(2)})`},m=14,l=18,f=96,w=22,C=f+Math.max(t.length,1)*(m+2)+12,B=w+s.length*(l+2)+12,E=e.selectedTensor;return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
      <div style="display:flex;align-items:center;gap:8px;">
        <strong>Layer × Projection Anatomy</strong>
        ${b("Inspect per-layer quantization distortion and rate allocation. Click any cell to view tensor details.")}
        <span class="mono muted" style="font-size:11px;">(${i(a.source)})</span>
      </div>
      <select id="a-metric" style="width:210px;">
        <option value="db_above_ideal" ${o==="db_above_ideal"?"selected":""}>dB above ideal codec</option>
        <option value="rate_bpw" ${o==="rate_bpw"?"selected":""}>Allocated rate (bpw)</option>
        <option value="rel_mse" ${o==="rel_mse"?"selected":""}>Relative MSE</option>
      </select>
    </div>

    <div class="heatmap-wrap">
      <div class="heatmap-grid">
        <svg width="${C}" height="${B}" style="display:block;">
          ${t.map((u,y)=>y%5===0?`<text x="${f+y*(m+2)+m/2}" y="14" font-size="9.5" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">L${u}</text>`:"").join("")}
          ${s.map((u,y)=>{let S=w+y*(l+2);return`
                <text x="${f-8}" y="${S+13}" font-size="10.5" text-anchor="end" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${i(u)}</text>
                ${t.map((j,O)=>{let x=r.get(`${j}:${u}`);if(!x)return"";let _=f+O*(m+2);return`<rect class="hm-cell" data-tkey="${i(x.name)}" x="${_}" y="${S}" width="${m}" height="${l}" fill="${d(x)}" stroke="var(--or-border-soft)" stroke-width="0.5"><title>${i(x.name)}: ${x.rate_bpw} bpw, +${x.db_above_ideal} dB</title></rect>`}).join("")}`}).join("")}
        </svg>
      </div>

      <div style="border-left:1px solid var(--or-border-soft);padding-left:20px;">
        <div class="section-head" style="margin-bottom:8px;">Tensor Inspector</div>
        ${!E?'<div class="muted mono" style="font-size:11.5px;">Click a cell in the matrix to inspect its parameters.</div>':`
          <table class="kv-table">
            <tr><th style="width:110px;">Name</th><td>${i(E.name)}</td></tr>
            <tr><th>Layer</th><td>${E.layer}</td></tr>
            <tr><th>Family</th><td>${i(E.family)}</td></tr>
            <tr><th>Rate</th><td>${E.rate_bpw} bpw</td></tr>
            <tr><th>Rel MSE</th><td>${E.rel_mse}</td></tr>
            <tr><th>Ideal MSE</th><td>${E.ideal_mse}</td></tr>
            <tr><th>Gap</th><td>+${E.db_above_ideal} dB</td></tr>
          </table>`}
      </div>
    </div>
  `}function fe(a){let n=a?.bytes_by_component||{},s=Object.entries(n).filter(([,r])=>r>0).sort((r,o)=>o[1]-r[1]),t=s.reduce((r,[,o])=>r+o,0)||1;return`
    <div style="max-width:720px;">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
        <strong>Byte Budget Breakdown</strong>
        ${b("Total checkpoint storage split across routed experts, dense trunk, embeddings/PLE, and metadata.")}
      </div>
      <div style="display:flex;height:14px;width:100%;border:1px solid var(--or-border);margin-bottom:18px;">
        ${s.map(([r,o],d)=>`<div title="${i(r)}" style="width:${(o/t*100).toFixed(2)}%;background:var(--or-accent);opacity:${(1-d*0.22).toFixed(2)};"></div>`).join("")}
      </div>
      <table class="data-table">
        <thead><tr><th>Component</th><th>Size</th><th>Share</th></tr></thead>
        <tbody>
          ${s.map(([r,o])=>`<tr><td>${i(r)}</td><td>${(o/1073741824).toFixed(2)} GiB</td><td>${(o/t*100).toFixed(1)}%</td></tr>`).join("")}
        </tbody>
      </table>
    </div>
  `}function ye(a){let n=a?.runtime;if(!n)return'<div class="muted mono">No runtime profile available.</div>';let s=n.breakdown||[],t=s.reduce((o,d)=>o+d.ms,0)||1,r=n.survival||[];return`
    <div class="quant-split">
      <div>
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
          <strong>Decode Kernel Latency (${t.toFixed(2)} ms CUDA)</strong>
          ${b("Per-step GPU time for B=8 verification on RTX 3090.")}
        </div>
        <div class="mono muted" style="font-size:11px;margin-bottom:14px;">Source: ${i(n.source)} · Live: ${n.tok_s} tok/s · Step: ${n.step_ms} ms</div>
        ${s.map((o)=>`
          <div style="margin-bottom:10px;">
            <div class="mono" style="font-size:11.5px;display:flex;justify-content:space-between;"><span>${i(o.label)}</span><span>${o.ms.toFixed(2)} ms (${(o.ms/t*100).toFixed(1)}%)</span></div>
            <div class="prog-track" style="margin-top:4px;"><div class="prog-fill" style="width:${(o.ms/t*100).toFixed(1)}%;"></div></div>
          </div>`).join("")}
      </div>

      <div class="quant-right">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
          <strong>DFlash-2 Survival Curve p[1..${r.length}]</strong>
          ${b("Probability that speculative position k is accepted by the target model. Expected accepted tokens tau = 1 + sum(p_k).")}
        </div>
        <div class="mono muted" style="font-size:11px;margin-bottom:12px;">Mean tau = ${(1+r.reduce((o,d)=>o+d,0)).toFixed(3)} tok/step</div>
        <svg viewBox="0 0 380 210" style="width:100%;max-width:440px;height:auto;display:block;">
          <line x1="24" y1="175" x2="365" y2="175" stroke="var(--or-border)" />
          ${r.map((o,d)=>{let m=32+d*48,l=o*145;return`<rect x="${m}" y="${(175-l).toFixed(1)}" width="30" height="${l.toFixed(1)}" fill="var(--or-accent)" />
                      <text x="${m+15}" y="${(169-l).toFixed(1)}" font-size="10" text-anchor="middle" fill="var(--or-text)" font-family="var(--or-font-mono)">${(o*100).toFixed(0)}%</text>
                      <text x="${m+15}" y="192" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">t+${d+1}</text>`}).join("")}
        </svg>
      </div>
    </div>
  `}function Y(){let n=(e.snap?.models||[]).filter((t)=>t.kind!=="base_bf16"&&t.has_manifest),s=e.analyzeReport;return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;margin-bottom:18px;">
      <div class="tabs" style="border-bottom:0;">
        ${["pareto","anatomy","budget","runtime"].map((t)=>`<button class="tab ${e.analyzeTab===t?"active":""}" data-atab="${t}">${t==="pareto"?"Pareto Wall":t==="anatomy"?"Layer Anatomy":t==="budget"?"Bit Allocation":"Runtime & Speculative"}</button>`).join("")}
      </div>
      <select id="a-model" style="width:280px;">
        ${n.map((t)=>`<option value="${i(t.path)}" ${t.path===e.analyzeModelPath?"selected":""}>${i(t.name)}</option>`).join("")}
      </select>
    </div>
    <div style="border-top:1px solid var(--or-border-soft);padding-top:20px;">
      ${!s?'<div class="muted mono">Loading analysis report...</div>':e.analyzeTab==="pareto"?ve(s):e.analyzeTab==="anatomy"?ge(s):e.analyzeTab==="budget"?fe(s):ye(s)}
    </div>
  `}function X(a){if(!e.analyzeReport)k().catch(()=>{});document.querySelectorAll("[data-atab]").forEach((n)=>{n.addEventListener("click",()=>{e.analyzeTab=n.dataset.atab,c()},{signal:a})}),document.getElementById("a-model")?.addEventListener("change",(n)=>{e.analyzeModelPath=n.currentTarget.value,k().catch(()=>{})},{signal:a}),document.getElementById("p-logy")?.addEventListener("change",(n)=>{e.paretoLogY=n.currentTarget.checked,c()},{signal:a}),document.getElementById("p-ideal")?.addEventListener("change",(n)=>{e.paretoIdeal=n.currentTarget.checked,c()},{signal:a}),document.querySelectorAll("[data-pidx]").forEach((n)=>{n.addEventListener("mouseenter",()=>{e.paretoHoverIdx=parseInt(n.dataset.pidx||"-1",10),c()},{signal:a})}),document.getElementById("a-metric")?.addEventListener("change",(n)=>{e.anatomyMetric=n.currentTarget.value,c()},{signal:a}),document.querySelectorAll("[data-tkey]").forEach((n)=>{n.addEventListener("click",()=>{let s=n.dataset.tkey;e.selectedTensor=(e.analyzeReport?.tensors||[]).find((t)=>t.name===s)||null,c()},{signal:a})})}var Z={math:"Solve step by step: Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15.",dijkstra:"Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints.",lru:"Write a Python LRUCache class with O(1) get and put using a doubly linked list, plus unit tests."};function ee(){let a=e.snap;if(!a)return'<div class="muted mono">Loading...</div>';let n=a.models.filter((o)=>o.kind==="water_quant"&&o.has_manifest),s=a.models.filter((o)=>o.kind==="water_drafter"&&o.has_manifest),t=a.eval_runs||[],r=t.find((o)=>o.id===e.evalActiveId)||t[0]||null;return`
    <div class="quant-split">
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div class="tabs">
          ${["probe","kl","diff"].map((o)=>`<button class="tab ${e.evalTab===o?"active":""}" data-etab="${o}">${o==="probe"?"Throughput Probe":o==="kl"?"WikiText KL":"Side-by-Side Diff"}</button>`).join("")}
        </div>

        <div class="field">
          <label for="e-model">Target Model</label>
          <select id="e-model">
            ${n.map((o)=>`<option value="${i(o.id)}" ${o.id===e.evalModelId?"selected":""}>${i(o.name)} (${o.size_gb.toFixed(1)} GiB)</option>`).join("")}
          </select>
        </div>

        ${e.evalTab==="probe"?`
          <div class="field">
            <label for="e-drafter">DFlash-2 Drafter</label>
            <select id="e-drafter">
              <option value="">None (target only)</option>
              ${s.map((o)=>`<option value="${i(o.id)}" ${o.id===e.evalDrafterId?"selected":""}>${i(o.name)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="e-preset">Fixed Prompt Preset</label>
            <select id="e-preset">
              <option value="math" ${e.evalPromptPreset==="math"?"selected":""}>Math (1..1000 divisibility)</option>
              <option value="dijkstra" ${e.evalPromptPreset==="dijkstra"?"selected":""}>Dijkstra (Python)</option>
              <option value="lru" ${e.evalPromptPreset==="lru"?"selected":""}>LRUCache (Python)</option>
              <option value="custom" ${e.evalPromptPreset==="custom"?"selected":""}>Custom</option>
            </select>
          </div>
          <div class="field">
            <label for="e-prompt">Prompt (T = 0 deterministic)</label>
            <textarea id="e-prompt" rows="3">${i(e.evalPrompt)}</textarea>
          </div>
          <div class="field" style="max-width:180px;">
            <label for="e-maxtok">Max New Tokens</label>
            <input id="e-maxtok" type="number" min="32" max="1024" value="${e.evalMaxTokens}" />
          </div>`:e.evalTab==="diff"?`
          <div class="field">
            <label for="e-compare">Compare Against</label>
            <select id="e-compare">
              ${n.map((o)=>`<option value="${i(o.id)}" ${o.id===e.evalCompareId?"selected":""}>${i(o.name)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="e-prompt">Prompt (greedy divergence check)</label>
            <textarea id="e-prompt" rows="3">${i(e.evalPrompt)}</textarea>
          </div>`:'<div class="mono muted" style="font-size:12px;">Runs matched 2×2048 WikiText-103 KL divergence and perplexity evaluation, recording results to SQLite for the Pareto Wall.</div>'}

        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button" id="btn-run-eval" ${n.length===0?"disabled":""}>Run Evaluation</button>
          ${e.evalErr?`<span class="inline-msg err">${i(e.evalErr)}</span>`:""}
        </div>
      </div>

      <div class="quant-right">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span>Active / Latest Run</span>
          ${b("Deterministic greedy runs (T=0) with live streaming throughput, mean acceptance tau, and token divergence metrics.")}
        </div>

        ${!r?'<div style="padding:18px 0;" class="muted mono">No evaluation runs recorded yet.</div>':`
          <div style="padding:12px 0;display:flex;flex-direction:column;gap:12px;">
            <div class="mono" style="font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
              <strong>${i(r.model_name)} · ${i(r.mode)}</strong>
              <span class="muted">${i(r.status)} · ${i(r.message)}</span>
            </div>
            <div class="metric-strip">
              <div class="metric-cell"><span>Throughput</span><strong>${r.tok_s!=null?`${r.tok_s.toFixed(1)} t/s`:"—"}</strong></div>
              <div class="metric-cell"><span>Mean tau</span><strong>${r.tau!=null?r.tau.toFixed(2):"—"}</strong></div>
              <div class="metric-cell"><span>Step</span><strong>${r.step_ms!=null?`${r.step_ms.toFixed(1)} ms`:"—"}</strong></div>
              <div class="metric-cell"><span>KL / Agree</span><strong>${r.kl!=null?r.kl.toFixed(4):r.diff_agree_pct!=null?`${r.diff_agree_pct}%`:"—"}</strong></div>
            </div>
            ${r.mode==="diff"?`
              <div class="grid2">
                <div>
                  <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Model A · first div @ ${r.diff_first_idx??"—"}</div>
                  <pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:240px;">${i(r.output_text||"")}</pre>
                </div>
                <div>
                  <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Model B</div>
                  <pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:240px;">${i(r.compare_text||"")}</pre>
                </div>
              </div>`:`<pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:280px;">${i(r.output_text||"")}</pre>`}
          </div>`}

        <div class="section-head" style="margin-top:20px;padding-bottom:8px;border-bottom:1px solid var(--or-border-soft);">
          <span>History</span>
        </div>
        <table class="data-table">
          <thead><tr><th>Time</th><th>Model</th><th>Mode</th><th>Metric</th><th>Status</th></tr></thead>
          <tbody>
            ${t.map((o)=>{let d=o.tok_s!=null?`${o.tok_s.toFixed(1)} tok/s`:o.kl!=null?`KL ${o.kl.toFixed(4)}`:o.diff_agree_pct!=null?`${o.diff_agree_pct}%`:"—";return`<tr data-erid="${i(o.id)}" style="cursor:pointer;"><td>${P(o.updated_at)}</td><td>${i(o.model_name)}</td><td>${i(o.mode)}</td><td>${d}</td><td>${i(o.status)}</td></tr>`}).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `}function te(a){document.querySelectorAll("[data-etab]").forEach((s)=>{s.addEventListener("click",()=>{e.evalTab=s.dataset.etab,c()},{signal:a})}),document.getElementById("e-model")?.addEventListener("change",(s)=>{e.evalModelId=s.currentTarget.value},{signal:a}),document.getElementById("e-drafter")?.addEventListener("change",(s)=>{e.evalDrafterId=s.currentTarget.value},{signal:a}),document.getElementById("e-compare")?.addEventListener("change",(s)=>{e.evalCompareId=s.currentTarget.value},{signal:a}),document.getElementById("e-preset")?.addEventListener("change",(s)=>{let t=s.currentTarget.value;if(e.evalPromptPreset=t,Z[t])e.evalPrompt=Z[t];c()},{signal:a}),document.getElementById("e-prompt")?.addEventListener("input",(s)=>{e.evalPrompt=s.currentTarget.value},{signal:a}),document.getElementById("e-maxtok")?.addEventListener("input",(s)=>{e.evalMaxTokens=parseInt(s.currentTarget.value,10)||256},{signal:a}),document.querySelectorAll("[data-erid]").forEach((s)=>{s.addEventListener("click",()=>{e.evalActiveId=s.dataset.erid||null,c()},{signal:a})});let n=async(s=!1)=>{try{let t=await v("/api/v1/eval/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode:e.evalTab,model_id:e.evalModelId,drafter_id:e.evalDrafterId||void 0,compare_model_id:e.evalCompareId||void 0,prompt:e.evalPrompt,max_new_tokens:e.evalMaxTokens,force_unload:s})});e.evalActiveId=t.id,e.evalErr="",await g()}catch(t){if(t.busy&&t.lease?.state==="serving"&&!s)e.confirmModal={title:"Unload serving model",body:`Unload ${t.lease.label} from GPU to run evaluation?`,confirmLabel:"Unload & Evaluate",onConfirm:async()=>{await n(!0)}},c();else e.evalErr=t.message,c()}};document.getElementById("btn-run-eval")?.addEventListener("click",()=>n(!1),{signal:a})}function ae(){let a=e.logSearch.trim().toLowerCase(),n=e.logs.filter((s)=>{if(e.logSource&&s.source!==e.logSource)return!1;if(e.logLevel&&s.level!==e.logLevel)return!1;if(a&&!`${s.source} ${s.message} ${s.job_id||""}`.toLowerCase().includes(a))return!1;return!0});return`
    <div class="toolbar">
      <div style="display:flex;align-items:center;gap:10px;padding:7px 0;flex-wrap:wrap;">
        <select id="l-source" style="width:140px;padding:5px 8px;">
          <option value="" ${e.logSource===""?"selected":""}>All sources</option>
          <option value="server" ${e.logSource==="server"?"selected":""}>server</option>
          <option value="engine" ${e.logSource==="engine"?"selected":""}>engine</option>
          <option value="packer" ${e.logSource==="packer"?"selected":""}>packer</option>
          <option value="eval" ${e.logSource==="eval"?"selected":""}>eval</option>
          <option value="jobs" ${e.logSource==="jobs"?"selected":""}>jobs</option>
        </select>
        <select id="l-level" style="width:120px;padding:5px 8px;">
          <option value="" ${e.logLevel===""?"selected":""}>All levels</option>
          <option value="info" ${e.logLevel==="info"?"selected":""}>info</option>
          <option value="warn" ${e.logLevel==="warn"?"selected":""}>warn</option>
          <option value="error" ${e.logLevel==="error"?"selected":""}>error</option>
        </select>
        <input id="l-search" type="search" value="${i(e.logSearch)}" placeholder="Filter log lines..." style="width:220px;padding:5px 8px;" />
      </div>
      <div style="display:flex;align-items:center;gap:14px;padding:7px 0;">
        <label class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;cursor:pointer;">
          <input id="l-autoscroll" type="checkbox" ${e.logAutoScroll?"checked":""} /> Auto-scroll
        </label>
        <button class="text-action" id="btn-copy-jsonl">Copy JSONL</button>
        <button class="text-action" id="btn-refresh-logs">Refresh</button>
      </div>
    </div>
    <div class="log-stream" id="log-stream">
      ${n.length===0?'<span class="muted">No matching log lines.</span>':n.map((s)=>`<div class="log-line ${i(s.level)}"><span class="muted">${P(s.ts)}</span> [${i(s.level.toUpperCase())}] [${i(s.source)}] ${i(s.message)}</div>`).join("")}
    </div>
  `}function se(a){if(e.logs.length===0)A().catch(()=>{});let n=document.getElementById("log-stream");if(n&&e.logAutoScroll)n.scrollTop=n.scrollHeight;document.getElementById("l-source")?.addEventListener("change",(s)=>{e.logSource=s.currentTarget.value,A().catch(()=>{})},{signal:a}),document.getElementById("l-level")?.addEventListener("change",(s)=>{e.logLevel=s.currentTarget.value,c()},{signal:a}),document.getElementById("l-search")?.addEventListener("input",(s)=>{e.logSearch=s.currentTarget.value,c()},{signal:a}),document.getElementById("l-autoscroll")?.addEventListener("change",(s)=>{e.logAutoScroll=s.currentTarget.checked},{signal:a}),document.getElementById("btn-refresh-logs")?.addEventListener("click",()=>A().catch(()=>{}),{signal:a}),document.getElementById("btn-copy-jsonl")?.addEventListener("click",()=>{let s=e.logs.map((t)=>JSON.stringify(t)).join(`
`);navigator.clipboard?.writeText(s).catch(()=>{})},{signal:a})}var M={qwen:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 15.5 7.5 22 8.5 17.5 13.5 18.5 20 12 17 5.5 20 6.5 13.5 2 8.5 8.5 7.5 12 2" fill="currentColor" fill-opacity="0.12"/><circle cx="12" cy="12" r="2.2" fill="currentColor" stroke="none"/></svg>',meta:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.2 15.8c0-4 2.4-8.3 4.8-8.3 1.9 0 3.2 2.4 4.5 4.8 1.2 2.2 2.3 3.8 3.6 3.8 1.5 0 2.7-1.7 2.7-4.1 0-2.7-1.4-4.5-3-4.5-1.5 0-2.7 1.4-3.8 3.3"/><path d="M19.8 12c0 2.8-1.4 4.5-3 4.5-1.9 0-3.2-2.4-4.5-4.8-1.2-2.2-2.3-3.8-3.6-3.8-1.5 0-2.7 1.8-2.7 4.2 0 2.4 1.2 4.1 2.7 4.1 1.4 0 2.6-1.3 3.6-3.1"/></svg>',deepseek:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 13c0-3.8 3.5-6.5 8.2-6.5 4.2 0 7.3 2.4 8.3 5.5l1.5-2.2v4.7c-1.8 2.2-5 3.5-9.5 3.5C6.5 18 3 16 3 13z" fill="currentColor" fill-opacity="0.12"/><circle cx="8.5" cy="11.5" r="1" fill="currentColor" stroke="none"/></svg>',google:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 12.2c0 4.5-3.1 7.8-7.8 7.8a8 8 0 1 1 5.6-13.7"/><path d="M12.2 12.2H20"/></svg>',dflash:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13 2L5.5 13h5.5L10 22l8.5-11.5H13L13 2z" fill="currentColor" fill-opacity="0.14"/></svg>',ohrats:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="7.5" cy="7.5" r="3"/><circle cx="16.5" cy="7.5" r="3"/><path d="M6.5 10.2C5.8 14.5 8.5 19 12 20.5c3.5-1.5 6.2-6 5.5-10.3"/><circle cx="10" cy="13.5" r="0.9" fill="currentColor" stroke="none"/><circle cx="14" cy="13.5" r="0.9" fill="currentColor" stroke="none"/></svg>',generic:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg>'};function U(a){let n=`${a.name} ${a.org} ${a.model_type}`.toLowerCase();if(a.kind==="water_drafter"||n.includes("dflash")||n.includes("radixark"))return M.dflash;if(n.includes("qwen"))return M.qwen;if(n.includes("muse")||n.includes("llama")||n.includes("meta"))return M.meta;if(n.includes("deepseek"))return M.deepseek;if(n.includes("gemma")||n.includes("google"))return M.google;if(a.kind==="water_quant"||n.includes("ohrats"))return M.ohrats;return M.generic}function ne(){let a=e.snap;if(!a)return'<div style="padding:24px;" class="muted mono">Loading models...</div>';let n=e.modelSearch.trim().toLowerCase(),s=a.models.filter((l)=>{if(e.modelFilter!=="all"&&l.kind!==e.modelFilter)return!1;if(n&&!`${l.name} ${l.arch||""} ${l.model_type} ${l.path}`.toLowerCase().includes(n))return!1;return!0}),t=s.find((l)=>l.id===e.selectedModelId)||s[0]||null;if(t)e.selectedModelId=t.id;let r=a.models.filter((l)=>l.kind==="water_drafter"),o=t&&a.lease.state==="serving"&&a.lease.model_id===t.id,d=(l)=>l.is_partial?"warn":l.fits_vram==="fits"?"ok":l.fits_vram==="tight"?"warn":l.fits_vram==="exceeds"?"err":"",m=(l)=>{if(l.kind==="base_bf16")return"BF16 source (packable)";if(l.is_partial)return"Partial checkpoint (resumable)";if(l.fits_vram==="fits")return`Fits VRAM (${l.size_gb.toFixed(1)} / ${a.hardware.vram_total_gb.toFixed(0)} GiB)`;if(l.fits_vram==="tight")return`Tight fit (${l.size_gb.toFixed(1)} / ${a.hardware.vram_total_gb.toFixed(0)} GiB)`;return`Exceeds VRAM (${l.size_gb.toFixed(1)} / ${a.hardware.vram_total_gb.toFixed(0)} GiB)`};return`
    <div class="toolbar">
      <div class="tabs" style="border-bottom:0;">
        ${["all","water_quant","water_drafter","base_bf16"].map((l)=>`<button class="tab ${e.modelFilter===l?"active":""}" data-mfilter="${l}">${l==="all"?"All":l==="water_quant"?"Water Quants":l==="water_drafter"?"Drafters":"Base BF16"}</button>`).join("")}
      </div>
      <div style="display:flex;align-items:center;gap:12px;padding:6px 0;">
        <input id="m-search" type="search" value="${i(e.modelSearch)}" placeholder="Filter models..." style="width:200px;padding:5px 8px;" />
        <button class="text-action" id="btn-open-dl">Download</button>
        <button class="text-action" id="btn-rescan">Rescan</button>
      </div>
    </div>

    <div class="models-split">
      <div class="models-list">
        ${s.length===0?'<div style="padding:24px 16px;" class="muted mono">No matching models found. Configure directories in Settings.</div>':s.map((l)=>`
          <button class="model-row ${t?.id===l.id?"active":""}" data-mid="${i(l.id)}">
            <span class="model-mark">${U(l)}</span>
            <span class="model-row-text">
              <span class="model-row-name">${i(l.name)}</span>
              <span class="model-row-sub">${i(l.arch||l.model_type)} · ${i(l.rate_summary||"")}</span>
            </span>
            <span class="model-row-size">
              <span class="nowrap">${l.size_gb.toFixed(1)} GiB</span>
              <span class="dot ${d(l)}"></span>
            </span>
          </button>`).join("")}
      </div>

      <div class="model-detail">
        ${!t?'<div class="muted mono">Select a model to inspect details.</div>':`
          <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:16px;padding-bottom:18px;border-bottom:1px solid var(--or-border-soft);">
            <div style="display:flex;align-items:center;gap:12px;min-width:0;">
              <span class="model-mark" style="width:26px;height:26px;">${U(t)}</span>
              <div style="min-width:0;">
                <h2 style="font-size:18px;font-weight:700;letter-spacing:-0.015em;word-break:break-word;">${i(t.name)}</h2>
                <div class="mono muted" style="font-size:11.5px;margin-top:2px;">${i(m(t))} · ${t.params_b??"?"}B · ${t.n_shards??0} shards</div>
              </div>
            </div>
            <div style="display:flex;gap:8px;flex-shrink:0;">
              ${t.kind==="base_bf16"?`<button class="or-button" id="btn-send-quant" data-path="${i(t.path)}" data-name="${i(t.name)}">Quantize</button>`:t.is_partial?`<button class="or-button" id="btn-resume-partial" data-name="${i(t.name)}">Resume Pack</button>`:t.kind==="water_quant"?o?'<button class="or-button danger" id="btn-stop-serve">Stop Serving</button>':`<button class="or-button" id="btn-start-serve" data-mid="${i(t.id)}">Serve</button>`:""}
            </div>
          </div>

          ${e.modelErr?`<div class="inline-msg err" style="margin-top:10px;">${i(e.modelErr)}</div>`:""}
          ${e.modelMsg?`<div class="inline-msg ok" style="margin-top:10px;">${i(e.modelMsg)}</div>`:""}

          ${t.kind==="water_quant"&&!t.is_partial?`
            <div class="section">
              <div class="field" style="max-width:420px;">
                <label for="m-drafter">Speculative Drafter (DFlash-2)</label>
                <select id="m-drafter">
                  <option value="">None (target only)</option>
                  ${r.map((l)=>{let f=!e.selectedDrafterId&&t.compatible_drafter===l.name,w=e.selectedDrafterId===l.id||f;return`<option value="${i(l.id)}" ${w?"selected":""}>${i(l.name)} (${l.size_gb.toFixed(2)} GiB)</option>`}).join("")}
                </select>
              </div>
              ${o?`<div class="mono" style="font-size:11.5px;">OpenAI endpoint active at <code>http://${i(a.settings.host)}:${a.settings.port}/v1/chat/completions</code></div>`:""}
            </div>`:""}

          <div class="section">
            <div class="section-head">
              <span>Specifications</span>
              ${t.has_manifest?`<button class="text-action" id="btn-open-analyze" data-path="${i(t.path)}">Inspect in Analyze →</button>`:""}
            </div>
            <table class="kv-table">
              <tr><th>Architecture</th><td>${i(t.arch||t.model_type)}</td></tr>
              <tr><th>Format</th><td>${i(t.rate_summary||t.kind)}</td></tr>
              <tr><th>Disk Footprint</th><td class="nowrap">${t.size_gb.toFixed(2)} GiB (${t.n_shards??0} safetensors)</td></tr>
              <tr><th>Location</th><td>${i(t.path)} <button class="text-action" id="btn-copy-path" data-copy="${i(t.path)}" style="margin-left:8px;">Copy</button></td></tr>
              <tr><th>Manifest</th><td>${t.has_manifest?"trellis2d_manifest.json":t.is_partial?"trellis2d_manifest.partial.json":"None (BF16 source)"}</td></tr>
              <tr><th>Pack Report</th><td>${t.has_pack_report?"pack_report.json":"Derived from manifest"}</td></tr>
            </table>
          </div>
        `}
      </div>
    </div>
  `}function oe(a){document.querySelectorAll("[data-mfilter]").forEach((s)=>{s.addEventListener("click",()=>{e.modelFilter=s.dataset.mfilter,c()},{signal:a})}),document.getElementById("m-search")?.addEventListener("input",(s)=>{e.modelSearch=s.currentTarget.value,c()},{signal:a}),document.querySelectorAll("[data-mid]").forEach((s)=>{s.addEventListener("click",()=>{e.selectedModelId=s.dataset.mid||null,e.selectedDrafterId="",e.modelErr="",e.modelMsg="",c()},{signal:a})}),document.getElementById("m-drafter")?.addEventListener("change",(s)=>{e.selectedDrafterId=s.currentTarget.value},{signal:a}),document.getElementById("btn-rescan")?.addEventListener("click",()=>{g(!0).catch(()=>{})},{signal:a}),document.getElementById("btn-open-dl")?.addEventListener("click",()=>{e.showDownloadModal=!0,c()},{signal:a}),document.getElementById("btn-copy-path")?.addEventListener("click",(s)=>{let t=s.currentTarget.dataset.copy||"";navigator.clipboard?.writeText(t).catch(()=>{}),e.modelMsg="Copied path.",c()},{signal:a}),document.getElementById("btn-send-quant")?.addEventListener("click",(s)=>{let t=s.currentTarget;e.qSource=t.dataset.path||"",e.qOut=`${(t.dataset.name||"model").toLowerCase()}-trellis-m4`,e.page="quantize",z(),c()},{signal:a}),document.getElementById("btn-resume-partial")?.addEventListener("click",()=>{e.page="quantize",c()},{signal:a}),document.getElementById("btn-open-analyze")?.addEventListener("click",(s)=>{e.analyzeModelPath=s.currentTarget.dataset.path||"",e.page="analyze",k().catch(()=>{}),c()},{signal:a});let n=async(s,t=!1)=>{let r=document.getElementById("m-drafter"),o=r?r.value:e.selectedDrafterId;try{await v("/api/v1/serve/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:s,drafter_id:o||void 0,force_unload:t})}),e.modelErr="",e.modelMsg="Starting serving daemon...",await g()}catch(d){if(d.busy&&d.lease?.state==="serving"&&!t)e.confirmModal={title:"Switch active model",body:`Unload ${d.lease.label} from GPU and load the selected model?`,confirmLabel:"Unload & Serve",onConfirm:async()=>{await n(s,!0)}},c();else e.modelErr=d.message,c()}};document.getElementById("btn-start-serve")?.addEventListener("click",(s)=>{let t=s.currentTarget.dataset.mid||"";n(t,!1)},{signal:a}),document.getElementById("btn-stop-serve")?.addEventListener("click",async()=>{try{await v("/api/v1/serve/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),e.modelMsg="Stopped serving.",await g()}catch(s){e.modelErr=s.message,c()}},{signal:a})}function ie(){let a=e.snap;if(!a)return'<div class="muted mono">Loading...</div>';let n=a.models.filter((t)=>t.kind==="base_bf16"),s=e.preflight;return`
    <div class="quant-split">
      <div style="display:flex;flex-direction:column;gap:16px;">
        <div class="field">
          <label for="q-source">Source Base Model (BF16 / FP16) ${b("Water packs strictly from full-precision base weights. Re-quantizing GGUF or 4-bit checkpoints compounds distortion and breaks RHT Gaussianity.")}</label>
          ${n.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from Models.</div>':`<select id="q-source">
                  ${n.map((t)=>`<option value="${i(t.path)}" ${t.path===e.qSource?"selected":""}>${i(t.name)} (${t.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
        </div>

        <div class="field">
          <label for="q-out">Output Folder Name</label>
          <input id="q-out" type="text" value="${i(e.qOut)}" placeholder="qwen4-35b-a3b-trellis-m4" />
        </div>

        <div class="grid3">
          <div class="field">
            <label for="q-dense">Dense (bpw) ${b("Bits per weight for attention, GDN, and dense trunk projections. 4.0 bpw is near-lossless for coding.")}</label>
            <select id="q-dense">
              ${[2,2.5,3,4].map((t)=>`<option value="${t}" ${e.qDense===t?"selected":""}>${t.toFixed(1)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="q-moe">MoE (bpw) ${b("Bits per weight for routed MoE experts. 3.0 bpw fits 35B MoE inside 15.2 GiB VRAM.")}</label>
            <select id="q-moe">
              ${[2,2.5,3,4].map((t)=>`<option value="${t}" ${e.qMoe===t?"selected":""}>${t.toFixed(1)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="q-mode">Mode ${b("mode=4 uses one-sided RHT with fused BF16 decode kernels. mode=3 uses two-sided RHT.")}</label>
            <select id="q-mode">
              <option value="4" ${e.qMode===4?"selected":""}>4 (fast)</option>
              <option value="3" ${e.qMode===3?"selected":""}>3 (2-sided)</option>
            </select>
          </div>
        </div>

        <div class="grid2">
          <div class="field">
            <label for="q-threads">CPU Threads (max ${a.hardware.cpu_cores})</label>
            <input id="q-threads" type="number" min="1" max="${a.hardware.cpu_cores}" value="${e.qThreads}" />
          </div>
          <div class="field">
            <label for="q-ram">RAM Cap (GiB)</label>
            <input id="q-ram" type="number" min="4" max="${Math.ceil(a.hardware.ram_total_gb)}" value="${e.qMaxRam}" />
          </div>
        </div>

        <label style="display:inline-flex;align-items:center;gap:8px;font-size:13px;cursor:pointer;">
          <input id="q-gpu" type="checkbox" ${e.qGpu?"checked":""} /> Use GPU acceleration (${i(a.hardware.gpu_name)})
        </label>

        ${s?`
          <div class="metric-strip">
            <div class="metric-cell"><span>Est. Output</span><strong>${s.est_output_gb.toFixed(1)} GiB</strong></div>
            <div class="metric-cell"><span>Peak RAM</span><strong>${s.est_peak_ram_gb.toFixed(1)} GiB</strong></div>
            <div class="metric-cell"><span>Peak VRAM</span><strong>${s.est_peak_vram_gb.toFixed(1)} GiB</strong></div>
            <div class="metric-cell"><span>Est. Time</span><strong>${s.est_duration_min.toFixed(0)} min</strong></div>
          </div>
          ${s.warnings.length>0?`<div class="inline-msg ${s.severity==="critical"?"err":"warn"}">${s.warnings.map((t)=>`<div>• ${i(t)}</div>`).join("")}</div>`:""}`:'<div class="muted mono" style="font-size:11px;">Calculating resource preflight...</div>'}

        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button" id="btn-start-quant" ${n.length===0?"disabled":""}>Start Pack</button>
          ${e.quantErr?`<span class="inline-msg err">${i(e.quantErr)}</span>`:""}
          ${e.quantMsg?`<span class="inline-msg ok">${i(e.quantMsg)}</span>`:""}
        </div>
      </div>

      <div class="quant-right">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span>Jobs &amp; Checkpoints</span>
          <span class="mono muted" style="font-size:11px;">${a.jobs.length} total</span>
        </div>
        ${a.jobs.length===0?'<div style="padding:18px 0;" class="muted mono">No jobs recorded yet.</div>':a.jobs.map((t)=>{let r=Math.round((t.progress||0)*100),o=t.status==="running"?"busy":t.status==="completed"?"ok":t.status==="paused"?"warn":t.status==="failed"?"err":"";return`
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${i(t.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${o}"></span>${i(t.status)} · ${r}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${r}%;"></div></div>
              <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span>${i(t.message)}</span>
                <span class="nowrap">shards: ${t.completed_shards??0}${t.total_shards?`/${t.total_shards}`:""} · ETA: ${W(t.eta_s)}</span>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                ${t.status==="running"&&t.checkpointable?`<button class="or-button secondary sm" data-jact="pause" data-jid="${i(t.id)}">Pause</button>`:""}
                ${t.status==="paused"?`<button class="or-button sm" data-jact="resume" data-jid="${i(t.id)}">Resume</button>`:""}
                ${t.status==="running"||t.status==="paused"?`<button class="or-button danger sm" data-jact="cancel" data-jid="${i(t.id)}">Cancel</button>`:""}
                ${t.status==="completed"&&t.output_path?`<button class="text-action" data-janalyze="${i(t.output_path)}">Analyze →</button>`:""}
              </div>
            </div>`}).join("")}
      </div>
    </div>
  `}function re(a){let n=()=>{let t=document.getElementById("q-source");if(t)e.qSource=t.value;e.qOut=document.getElementById("q-out")?.value.trim()||"",e.qDense=parseFloat(document.getElementById("q-dense")?.value||"4.0"),e.qMoe=parseFloat(document.getElementById("q-moe")?.value||"3.0"),e.qMode=parseInt(document.getElementById("q-mode")?.value||"4",10),e.qThreads=parseInt(document.getElementById("q-threads")?.value||"4",10),e.qMaxRam=parseFloat(document.getElementById("q-ram")?.value||"32"),e.qGpu=document.getElementById("q-gpu")?.checked??!0,z()};if(["q-source","q-out","q-dense","q-moe","q-mode","q-threads","q-ram","q-gpu"].forEach((t)=>{document.getElementById(t)?.addEventListener("change",n,{signal:a}),document.getElementById(t)?.addEventListener("input",n,{signal:a})}),!e.preflight&&e.qSource)z();let s=async(t=!1)=>{n();try{await v("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:e.qOut,dense_rate:e.qDense,moe_rate:e.qMoe,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:t})}),e.quantErr="",e.quantMsg="Pack started.",await g()}catch(r){if(r.busy&&r.lease?.state==="serving"&&!t)e.confirmModal={title:"Unload serving model",body:`Unload ${r.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await s(!0)}},c();else e.quantErr=r.message,c()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>s(!1),{signal:a}),document.querySelectorAll("[data-jact]").forEach((t)=>{t.addEventListener("click",async()=>{let r=t.dataset.jact,o=t.dataset.jid,d=async(m=!1)=>{try{await v(`/api/v1/jobs/${o}/${r}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:m})}),e.quantErr="",await g()}catch(l){if(r==="resume"&&l.busy&&l.lease?.state==="serving"&&!m)e.confirmModal={title:"Unload serving model",body:`Unload ${l.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await d(!0)}},c();else e.quantErr=l.message,c()}};await d(!1)},{signal:a})}),document.querySelectorAll("[data-janalyze]").forEach((t)=>{t.addEventListener("click",()=>{e.analyzeModelPath=t.dataset.janalyze||"",e.page="analyze",k().catch(()=>{}),c()},{signal:a})})}function J(a){let n=e.settingsMsg[a];if(!n)return"";return`<span class="inline-msg ${n.kind}">${i(n.text)}</span>`}function le(){let a=e.snap?.settings;if(!a)return'<div class="muted mono">Loading settings...</div>';return`
    <div class="settings-wrap">
      <section class="section">
        <div class="section-head"><span>Appearance</span></div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;">
          <span class="mono muted" style="font-size:12px;">Theme</span>
          <div class="seg-group" role="group" aria-label="Theme">
            ${["light","dark","system"].map((n)=>`<button class="seg-btn ${e.theme===n?"active":""}" data-theme-mode="${n}">${n}</button>`).join("")}
          </div>
        </div>
      </section>

      <section class="section">
        <div class="section-head"><span>Model Storage</span></div>
        <div>
          ${a.model_dirs.map((n,s)=>`
            <div class="dir-row">
              <span>${i(n)}</span>
              <button class="text-action" data-rm-dir="${s}">Remove</button>
            </div>`).join("")}
        </div>
        <div style="display:flex;gap:8px;">
          <input id="s-add-dir" type="text" placeholder="/path/to/models" />
          <button class="or-button secondary sm" id="btn-add-dir">Add</button>
        </div>
        <label style="display:flex;align-items:flex-start;gap:8px;font-size:13px;cursor:pointer;">
          <input id="s-hfcache" type="checkbox" ${a.include_hf_cache?"checked":""} style="margin-top:3px;" />
          <span>
            Scan Hugging Face Hub cache
            <span class="mono muted" style="display:block;font-size:11px;">${i(a.hf_cache_path)}</span>
          </span>
        </label>
        <div class="field">
          <label for="s-out">Quantization Output Directory</label>
          <input id="s-out" type="text" value="${i(a.output_dir)}" />
        </div>
        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button" id="btn-save-storage">Save Storage</button>
          ${J("storage")}
        </div>
      </section>

      <section class="section">
        <div class="section-head"><span>Credentials</span></div>
        <div class="mono muted" style="font-size:11.5px;">
          ${i(a.env_path)} · HF_TOKEN: ${a.hf_token_configured?"set":"unset"} · PASSWORD: ${a.password_configured?"set":"open"} · API_KEY: ${a.api_key_configured?"set":"unset"}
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
          ${J("secrets")}
        </div>
      </section>

      <section class="section">
        <div class="section-head"><span>Server Network ${b("Test-binds the new socket before switching, writes WATER_HOST and WATER_PORT, and redirects.")}</span></div>
        <div class="grid2">
          <div class="field">
            <label for="s-host">Host</label>
            <input id="s-host" type="text" value="${i(a.host)}" />
          </div>
          <div class="field">
            <label for="s-port">Port</label>
            <input id="s-port" type="number" min="1" max="65535" value="${a.port}" />
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button secondary" id="btn-save-server">Apply &amp; Rebind</button>
          ${J("server")}
        </div>
      </section>
    </div>
  `}function de(a){document.querySelectorAll("[data-theme-mode]").forEach((n)=>{n.addEventListener("click",()=>{R(n.dataset.themeMode),c()},{signal:a})}),document.querySelectorAll("[data-rm-dir]").forEach((n)=>{n.addEventListener("click",async()=>{let s=e.snap?.settings;if(!s)return;let t=parseInt(n.dataset.rmDir||"-1",10),r=s.model_dirs.filter((o,d)=>d!==t);await v("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_dirs:r})}),await g(!0)},{signal:a})}),document.getElementById("btn-add-dir")?.addEventListener("click",async()=>{let n=e.snap?.settings;if(!n)return;let s=document.getElementById("s-add-dir").value.trim();if(!s)return;let t=Array.from(new Set([...n.model_dirs,s]));await v("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_dirs:t})}),await g(!0)},{signal:a}),document.getElementById("btn-save-storage")?.addEventListener("click",async()=>{try{await v("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({output_dir:document.getElementById("s-out").value.trim(),include_hf_cache:document.getElementById("s-hfcache").checked})}),e.settingsMsg.storage={text:"Saved and rescanned.",kind:"ok"},await g(!0)}catch(n){e.settingsMsg.storage={text:n.message,kind:"err"},c()}},{signal:a}),document.getElementById("btn-save-secrets")?.addEventListener("click",async()=>{let n={},s=document.getElementById("s-hftok").value.trim(),t=document.getElementById("s-pass").value.trim(),r=document.getElementById("s-apikey").value.trim();if(s)n.hf_token=s;if(t)n.password=t;if(r)n.api_key=r;try{await v("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(n)}),e.settingsMsg.secrets={text:"Updated credentials.",kind:"ok"},await g()}catch(o){e.settingsMsg.secrets={text:o.message,kind:"err"},c()}},{signal:a}),document.getElementById("btn-save-server")?.addEventListener("click",async()=>{let n=document.getElementById("s-host").value.trim(),s=parseInt(document.getElementById("s-port").value,10);try{let t=await v("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({host:n,port:s})});if(t.rebound&&t.port){let r=!t.host||t.host==="0.0.0.0"||t.host==="::"?window.location.hostname:t.host,o=`${window.location.protocol}//${r}:${t.port}/settings`;e.settingsMsg.server={text:`Rebinding to ${o}...`,kind:"ok"},c(),setTimeout(()=>{window.location.href=o},650)}else e.settingsMsg.server={text:"Address unchanged.",kind:"ok"},c()}catch(t){e.settingsMsg.server={text:t.message,kind:"err"},c()}},{signal:a})}var H=null;function ce(){let a=e.snap;if(!a)return"<span>connecting</span>";let n=a.hardware;return`
    <span class="hw-lease"><span class="dot ${a.lease.state!=="idle"?"busy":"ok"}"></span>${i(a.lease.label)}</span>
    <span class="hw-sep">|</span>
    <span>VRAM ${n.vram_used_gb.toFixed(1)}/${n.vram_total_gb.toFixed(0)}G</span>
    <span class="hw-sep">|</span>
    <span>RAM ${n.ram_used_gb.toFixed(1)}/${n.ram_total_gb.toFixed(0)}G</span>
    <span class="hw-sep">|</span>
    <span>Swap ${n.swap_used_gb.toFixed(1)}/${n.swap_total_gb.toFixed(0)}G</span>
    <span class="hw-sep">|</span>
    <span>CPU ${n.cpu_used_pct.toFixed(0)}%</span>
    <span class="hw-sep">|</span>
    <span>${n.gpu_temp_c.toFixed(0)}C</span>
  `}function be(){if(!e.showDownloadModal)return"";let a=e.snap?.settings.output_dir||"";return`
    <dialog class="or-dialog" id="dl-dialog" open>
      <div class="dialog-body">
        <div class="section-head"><span>Download from Hugging Face</span></div>
        <div class="field">
          <label for="dl-repo">Repository ID (org/name)</label>
          <input id="dl-repo" type="text" placeholder="OhRats/Qwen4-35B-A3B-Water" />
        </div>
        <div class="field">
          <label for="dl-subdir">Subfolder (optional)</label>
          <input id="dl-subdir" type="text" placeholder="trellis2d-14g" />
        </div>
        <div class="field">
          <label for="dl-dest">Destination Root</label>
          <input id="dl-dest" type="text" value="${i(a)}" />
        </div>
        <div id="dl-err" class="inline-msg err"></div>
        <div class="dialog-actions">
          <button class="or-button secondary" id="dl-cancel">Cancel</button>
          <button class="or-button" id="dl-start">Download</button>
        </div>
      </div>
    </dialog>`}function he(){let a=e.confirmModal;if(!a)return"";return`
    <dialog class="or-dialog" id="cf-dialog" open>
      <div class="dialog-body">
        <div class="section-head"><span>${i(a.title)}</span></div>
        <p style="font-size:13px;color:var(--or-text-muted);">${i(a.body)}</p>
        <div class="dialog-actions">
          <button class="or-button secondary" id="cf-cancel">Cancel</button>
          <button class="or-button" id="cf-ok">${i(a.confirmLabel)}</button>
        </div>
      </div>
    </dialog>`}function T(){if(H)H.abort();H=new AbortController;let a=H.signal,n=document.getElementById("app");if(e.authRequired){n.innerHTML=`
      <div style="min-height:100vh;display:grid;place-items:center;padding:24px;">
        <div style="width:min(100%,360px);display:flex;flex-direction:column;gap:14px;">
          <div><span class="brand-name">Water</span><span class="brand-sub">by OhRats</span></div>
          <div class="field"><label for="login-pw">Password</label><input id="login-pw" type="password" /></div>
          <button class="or-button" id="btn-login">Sign In</button>
          ${e.authError?`<div class="inline-msg err">${i(e.authError)}</div>`:""}
        </div>
      </div>`,document.getElementById("btn-login")?.addEventListener("click",async()=>{let d=document.getElementById("login-pw").value;try{await v("/api/v1/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({password:d})}),e.authError="",await g()}catch(m){e.authError=m.message,T()}},{signal:a});return}let s=[["models","Models"],["quantize","Quantize"],["analyze","Analyze"],["evaluate","Evaluate"],["logs","Logs"],["settings","Settings"]],t=s.find(([d])=>d===e.page)?.[1]||"Models",r=e.page==="models"||e.page==="logs",o=e.page==="models"?ne():e.page==="quantize"?ie():e.page==="analyze"?Y():e.page==="evaluate"?ee():e.page==="logs"?ae():le();if(n.innerHTML=`
    <div class="app-shell">
      <aside class="sidebar">
        <div class="brand">
          <span class="brand-name">Water</span>
          <span class="brand-sub">by OhRats</span>
        </div>
        ${s.map(([d,m])=>`<button class="nav-item ${e.page===d?"active":""}" data-nav="${d}">${m}</button>`).join("")}
      </aside>
      <div class="main-col">
        <header class="topbar">
          <div class="topbar-title">${t}</div>
          <div class="hw-strip" id="hw-strip">${ce()}</div>
        </header>
        <main class="content ${r?"flush":""}">${o}</main>
      </div>
    </div>
    ${be()}
    ${he()}`,document.querySelectorAll("[data-nav]").forEach((d)=>{d.addEventListener("click",()=>{e.page=d.dataset.nav,T()},{signal:a})}),document.getElementById("dl-cancel")?.addEventListener("click",()=>{e.showDownloadModal=!1,T()},{signal:a}),document.getElementById("dl-start")?.addEventListener("click",async()=>{let d=document.getElementById("dl-repo").value.trim(),m=document.getElementById("dl-subdir").value.trim(),l=document.getElementById("dl-dest").value.trim();try{await v("/api/v1/models/download",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({repo_id:d,subdir:m,target_dir:l})}),e.showDownloadModal=!1,e.page="quantize",await g()}catch(f){let w=document.getElementById("dl-err");if(w)w.textContent=f.message}},{signal:a}),document.getElementById("cf-cancel")?.addEventListener("click",()=>{e.confirmModal=null,T()},{signal:a}),document.getElementById("cf-ok")?.addEventListener("click",async()=>{let d=e.confirmModal?.onConfirm;if(e.confirmModal=null,T(),d)await d()},{signal:a}),e.page==="models")oe(a);else if(e.page==="quantize")re(a);else if(e.page==="analyze")X(a);else if(e.page==="evaluate")te(a);else if(e.page==="logs")se(a);else if(e.page==="settings")de(a)}R(e.theme);K(T);T();g().catch(()=>{});Q(()=>{let a=document.getElementById("hw-strip");if(a)a.innerHTML=ce()});

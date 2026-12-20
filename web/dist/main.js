var e={page:"models",snap:null,modelFilter:"all",selectedModelId:null,analyzeTab:"pareto",logs:[],logSource:"",preflight:null,qSource:"",qOut:"",qDense:4,qMoe:3,qMode:4,qThreads:8,qMaxRam:40,qGpu:!0,banner:"",authRequired:!1},o=(n)=>String(n).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");function c(n){return`<span class="info-wrap"><button class="info-btn" type="button" aria-label="Info">i</button><span class="info-tip">${o(n)}</span></span>`}async function r(n,a){let t=await fetch(n,a);if(t.status===401)throw e.authRequired=!0,l(),Error("Authentication required");let s=await t.json();if(!t.ok)throw Error(s.error||`HTTP ${t.status}`);return s}async function p(n=!1){let a=await r(`/api/v1/state${n?"?rescan=1":""}`);if(e.snap=a,e.authRequired=!1,!e.selectedModelId&&a.models.length>0)e.selectedModelId=a.models[0].id;if(!e.qSource){let t=a.models.find((s)=>s.kind==="base_bf16");if(t)e.qSource=t.path,e.qOut=`${t.name.toLowerCase()}-trellis-m4`}if(e.qThreads===8&&a.settings.default_threads)e.qThreads=a.settings.default_threads,e.qMaxRam=a.settings.default_max_ram_gb;l()}async function u(){let n=e.logSource?`?source=${encodeURIComponent(e.logSource)}`:"",a=await r(`/api/v1/logs${n}`);e.logs=a.logs,l()}function g(){let n=new EventSource("/api/v1/events");n.addEventListener("hw.tick",(a)=>{if(!e.snap)return;let t=JSON.parse(a.data);e.snap.hardware=t.data,e.snap.seq=t.seq;let s=document.getElementById("hw-strip");if(s)s.innerHTML=m()}),n.addEventListener("engine.state",(a)=>{if(!e.snap)return;e.snap.lease=JSON.parse(a.data).data,l()}),n.addEventListener("job.progress",(a)=>{if(!e.snap)return;let t=JSON.parse(a.data).data,s=e.snap.jobs.findIndex((d)=>d.id===t.id);if(s>=0)e.snap.jobs[s]=t;else e.snap.jobs.unshift(t);if(e.page==="quantize")l()}),n.addEventListener("job.log",(a)=>{let t=JSON.parse(a.data).data;if(e.logs.push(t),e.logs.length>300)e.logs.shift();if(e.page==="logs")l()}),n.addEventListener("models.changed",()=>{p(!0).catch(()=>{})})}function m(){let n=e.snap;if(!n)return'<span class="pill">Loading telemetry...</span>';let a=n.hardware;return`
    <span class="pill ${n.lease.state!=="idle"?"busy":"live"}"><span class="dot"></span>${o(n.lease.label)}</span>
    <span class="pill">${a.vram_used_gb.toFixed(1)} / ${a.vram_total_gb.toFixed(0)} GiB VRAM</span>
    <span class="pill">${a.ram_used_gb.toFixed(1)} / ${a.ram_total_gb.toFixed(0)} GiB RAM</span>
    <span class="pill">${a.swap_used_gb.toFixed(1)} / ${a.swap_total_gb.toFixed(0)} GiB Swap</span>
    <span class="pill">${a.cpu_used_pct.toFixed(0)}% CPU · ${a.cpu_cores}c</span>
    <span class="pill">${a.gpu_temp_c.toFixed(0)} °C</span>
  `}function v(){let n=e.snap;if(!n)return'<div class="card muted">Loading models...</div>';let a=n.models.filter((i)=>e.modelFilter==="all"||i.kind===e.modelFilter),t=a.find((i)=>i.id===e.selectedModelId)||a[0]||null;if(t)e.selectedModelId=t.id;let s=(i)=>i.kind==="water_quant"?"W":i.kind==="water_drafter"?"D2":"BF",d=(i)=>{if(i.kind==="base_bf16")return'<span class="pill">Source BF16 · Packable</span>';if(i.is_partial)return'<span class="pill warn">Partial Checkpoint</span>';if(i.fits_vram==="fits")return`<span class="pill fits">Likely fits · ${i.size_gb.toFixed(1)} GiB</span>`;if(i.fits_vram==="tight")return`<span class="pill tight">Tight fit · ${i.size_gb.toFixed(1)} GiB</span>`;return`<span class="pill exceeds">Exceeds VRAM · ${i.size_gb.toFixed(1)} GiB</span>`};return`
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px;">
      <div class="tabs" style="margin:0;">
        ${["all","water_quant","water_drafter","base_bf16"].map((i)=>`<button class="tab ${e.modelFilter===i?"active":""}" data-mfilter="${i}">${i==="all"?"All":i==="water_quant"?"Water Quants":i==="water_drafter"?"Drafters":"Base BF16"}</button>`).join("")}
      </div>
      <div style="display:flex;gap:8px;">
        <button class="btn sm" id="btn-rescan">Rescan Folders</button>
      </div>
    </div>
    <div class="notice">Water serves only native <strong>Trellis2D</strong> quants (no GGUF, AWQ, or third-party quants). Raw <strong>BF16/FP16</strong> checkpoints appear here strictly as packing sources.</div>
    <div class="split">
      <div class="model-list">
        ${a.length===0?'<div class="card muted">No matching models in configured folders. Add paths in Settings.</div>':a.map((i)=>`
          <button class="model-row ${t?.id===i.id?"active":""}" data-mid="${o(i.id)}">
            <span class="model-badge">${s(i)}</span>
            <span class="model-meta">
              <strong>${o(i.name)}</strong>
              <span>${o(i.org)} · ${o(i.rate_summary||"")} · ${i.size_gb.toFixed(1)} GiB</span>
            </span>
          </button>`).join("")}
      </div>
      <div class="card">
        ${!t?'<div class="muted">Select a model to inspect specifications.</div>':`
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:14px;">
            <div>
              <h2 style="margin:0 0 4px;font-size:20px;letter-spacing:-0.015em;">${o(t.name)}</h2>
              <div class="mono muted" style="font-size:12px;">${o(t.arch||t.model_type)} · ${t.params_b??"?"}B · ${t.n_shards??0} safetensors shards</div>
            </div>
            ${t.kind==="base_bf16"?`<button class="btn primary" id="btn-send-quant" data-path="${o(t.path)}" data-name="${o(t.name)}">Quantize…</button>`:'<button class="btn primary" disabled title="Serving daemon hook wired in next step">Ready to Serve</button>'}
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px;">
            ${d(t)}
            <span class="pill">${o(t.rate_summary||"Trellis2D")}</span>
            ${t.compatible_drafter?`<span class="pill">Drafter: ${o(t.compatible_drafter)}</span>`:""}
          </div>
          <div class="grid2">
            <div class="kpi"><span>Location</span><strong style="font-size:12px;word-break:break-all;">${o(t.path)}</strong></div>
            <div class="kpi"><span>Disk Size</span><strong>${t.size_gb.toFixed(2)} GiB</strong></div>
          </div>
          ${t.is_partial?'<div class="notice warn" style="margin-top:12px;">Partial manifest detected (<code>trellis2d_manifest.partial.json</code>). Open <strong>Quantize</strong> to resume this pack.</div>':""}
        `}
      </div>
    </div>
  `}function b(){let n=e.snap;if(!n)return'<div class="card muted">Loading...</div>';let a=n.models.filter((s)=>s.kind==="base_bf16"),t=e.preflight;return`
    <div class="grid2">
      <div class="card">
        <h3 style="margin:0 0 12px;">Pack Water / Trellis2D Checkpoint</h3>
        <div class="field">
          <label>Source Base Model (BF16 / FP16 only) ${c("Always quantize from full-precision base weights. Re-quantizing GGUF/FP4 checkpoints compounds rounding error and breaks RHT Gaussianity.")}</label>
          <select id="q-source">
            ${a.map((s)=>`<option value="${o(s.path)}" ${s.path===e.qSource?"selected":""}>${o(s.name)} (${s.size_gb.toFixed(1)} GiB)</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label>Output Folder Name</label>
          <input id="q-out" value="${o(e.qOut)}" placeholder="qwen4-trellis-14g-m4" />
        </div>
        <div class="grid3">
          <div class="field">
            <label>Dense Rate (bpw) ${c("Bits per weight for attention, GDN, and shared dense projections. 4.0 bpw is near-lossless for coding.")}</label>
            <input id="q-dense" type="number" step="0.5" min="2" max="4" value="${e.qDense}" />
          </div>
          <div class="field">
            <label>MoE Rate (bpw) ${c("Bits per weight for routed experts. 2.5–3.0 bpw fits 35B MoE models inside 15–16 GiB VRAM.")}</label>
            <input id="q-moe" type="number" step="0.5" min="2" max="4" value="${e.qMoe}" />
          </div>
          <div class="field">
            <label>Mode ${c("mode=4 is one-sided RHT with fused BF16 decode kernels (fastest serving path).")}</label>
            <select id="q-mode">
              <option value="4" ${e.qMode===4?"selected":""}>mode=4 (fast)</option>
              <option value="3" ${e.qMode===3?"selected":""}>mode=3 (2-sided)</option>
            </select>
          </div>
        </div>
        <div class="grid2">
          <div class="field">
            <label>CPU Threads (max ${n.hardware.cpu_cores})</label>
            <input id="q-threads" type="number" min="1" max="${n.hardware.cpu_cores}" value="${e.qThreads}" />
          </div>
          <div class="field">
            <label>RAM Budget (GiB)</label>
            <input id="q-ram" type="number" min="4" max="${Math.ceil(n.hardware.ram_total_gb)}" value="${e.qMaxRam}" />
          </div>
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;margin:10px 0 14px;">
          <label style="display:flex;align-items:center;gap:8px;font-size:13px;cursor:pointer;">
            <input id="q-gpu" type="checkbox" ${e.qGpu?"checked":""} /> Use GPU acceleration
          </label>
          <div style="display:flex;gap:8px;">
            <button class="btn" id="btn-preflight">Estimate Resources</button>
            <button class="btn primary" id="btn-start-quant" ${a.length===0?"disabled":""}>Start Pack</button>
          </div>
        </div>
        ${t?`
          <div class="notice ${t.severity}">
            <strong>Preflight (${t.severity.toUpperCase()}):</strong>
            Output ~<strong>${t.est_output_gb} GiB</strong> · Peak RAM ~<strong>${t.est_peak_ram_gb} GiB</strong> · VRAM ~<strong>${t.est_peak_vram_gb} GiB</strong> · Est. Duration ~<strong>${t.est_duration_min} min</strong>
            ${t.warnings.map((s)=>`<div style="margin-top:4px;">• ${o(s)}</div>`).join("")}
          </div>`:""}
      </div>

      <div class="card">
        <h3 style="margin:0 0 12px;">Jobs (Checkpointable Pause &amp; Resume)</h3>
        ${n.jobs.length===0?'<div class="muted">No quantization jobs yet.</div>':n.jobs.map((s)=>`
          <div class="job-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong>${o(s.title)}</strong>
              <span class="pill ${s.status==="running"?"busy":s.status==="completed"?"fits":s.status==="paused"?"warn":""}">${o(s.status)}</span>
            </div>
            <div class="mono muted" style="font-size:11px;">${o(s.message)} · shards=${s.completed_shards??0}</div>
            <div style="display:flex;gap:8px;">
              ${s.status==="running"?`<button class="btn sm" data-jact="pause" data-jid="${o(s.id)}">Pause (Flush Shard)</button>`:""}
              ${s.status==="paused"?`<button class="btn sm primary" data-jact="resume" data-jid="${o(s.id)}">Resume</button>`:""}
              ${s.status==="running"||s.status==="paused"?`<button class="btn sm danger" data-jact="cancel" data-jid="${o(s.id)}">Cancel</button>`:""}
            </div>
          </div>`).join("")}
      </div>
    </div>
  `}function f(){let n=[{name:"Q4-8G",gb:8,kl:0.382},{name:"Q4-14G (Trellis2D)",gb:14.2,kl:0.095},{name:"Q4-20G",gb:20.6,kl:0.041},{name:"Q4-30G",gb:30.4,kl:0.015},{name:"Q4-34G",gb:34.4,kl:0.009}],a=[0.839,0.667,0.533,0.406,0.328,0.311,0.256];return`
    <div class="tabs">
      ${["pareto","anatomy","budget","runtime"].map((t)=>`<button class="tab ${e.analyzeTab===t?"active":""}" data-atab="${t}">${t==="pareto"?"Pareto Wall":t==="anatomy"?"Layer Anatomy":t==="budget"?"Bit Allocation":"Runtime & Speculative"}</button>`).join("")}
    </div>
    ${e.analyzeTab==="pareto"?`
      <div class="card">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
          <h3 style="margin:0;">Size vs. Matched KL Divergence</h3>
          ${c("Measures output distribution shift vs BF16 in nats (lower is better). Below 0.05 is near-lossless; above 0.25 degrades coding & math reliability.")}
        </div>
        <svg viewBox="0 0 640 260" style="width:100%;max-width:720px;height:auto;display:block;">
          <line x1="56" y1="20" x2="56" y2="220" stroke="var(--or-border-soft)" />
          <line x1="56" y1="220" x2="610" y2="220" stroke="var(--or-border-soft)" />
          <polyline fill="none" stroke="var(--or-accent)" stroke-width="2"
            points="${n.map((t)=>`${56+t.gb/40*540},${220-t.kl/0.45*190}`).join(" ")}" />
          ${n.map((t)=>{let s=56+t.gb/40*540,d=220-t.kl/0.45*190;return`<circle cx="${s}" cy="${d}" r="5" fill="var(--or-accent)" />
                      <text x="${s+8}" y="${d-6}" font-size="11" fill="var(--or-text)" font-family="var(--or-font-mono)">${t.name} (${t.kl})</text>`}).join("")}
          <text x="320" y="248" font-size="11" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">Checkpoint Size (GB)</text>
        </svg>
      </div>`:e.analyzeTab==="runtime"?`
      <div class="grid2">
        <div class="card">
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">
            <h3 style="margin:0;">Qwen4 B=8 Decode Breakdown (12.57 ms CUDA)</h3>
            ${c("Measured on RTX 3090 with CUDA-graphed Qwen4FastRunner (INT8 TC HC, zero-sync __hfma2 MoE, fused silu_mul_rht).")}
          </div>
          ${[["MoE Experts (trellis2d_moe_r3)",4.01],["Input RHT (rht_pre_gemm_bf16)",2.47],["Dense Trellis2D (4.0 bpw)",1.82],["Hyper-Connections (INT8 TC)",1.01],["GDN Recurrent (30 layers)",0.72],["Full Attention SDPA (10 layers)",0.37],["Other (PLE, router, norms)",2.17]].map(([t,s])=>`
            <div style="margin-bottom:8px;">
              <div style="display:flex;justify-content:space-between;font-size:12px;font-family:var(--or-font-mono);"><span>${t}</span><span>${s.toFixed(2)} ms</span></div>
              <div style="height:8px;background:var(--or-bg);border-radius:4px;overflow:hidden;margin-top:3px;">
                <div style="height:100%;width:${s/12.57*100}%;background:var(--or-accent);"></div>
              </div>
            </div>`).join("")}
        </div>
        <div class="card">
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">
            <h3 style="margin:0;">DFlash-2 Survival Curve p[1..7]</h3>
            ${c("Probability that speculative token k is accepted by the target model. Slot 7 still survives 25.6%, proving a 1D B=8 chain beats TREE8 on Qwen4.")}
          </div>
          <svg viewBox="0 0 380 210" style="width:100%;height:auto;">
            ${a.map((t,s)=>{let d=32+s*48,i=t*150;return`<rect x="${d}" y="${175-i}" width="32" height="${i}" rx="4" fill="var(--or-accent)" />
                        <text x="${d+16}" y="${169-i}" font-size="10" text-anchor="middle" fill="var(--or-text)" font-family="var(--or-font-mono)">${(t*100).toFixed(0)}%</text>
                        <text x="${d+16}" y="192" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">t+${s+1}</text>`}).join("")}
          </svg>
        </div>
      </div>`:'<div class="card muted">Select a packed checkpoint with <code>pack_report.json</code> to inspect per-layer MSE, outlier ratio, and water-filling allocation.</div>'}
  `}function y(){return`
    <div class="grid2">
      <div class="card">
        <h3 style="margin:0 0 8px;">Latest Verified Benchmarks (RTX 3090)</h3>
        <div class="notice">Qwen4-35B-A3B (Trellis2D 14G) + DFlash-2 (+1 tap, graphed CandidateSelector, 15.24 GiB VRAM)</div>
        <div class="grid3">
          <div class="kpi"><span>Math (384 tok)</span><strong>372.7 tok/s</strong></div>
          <div class="kpi"><span>Dijkstra (384 tok)</span><strong>294.2 tok/s</strong></div>
          <div class="kpi"><span>LRUCache (384 tok)</span><strong>208.5 tok/s</strong></div>
        </div>
      </div>
      <div class="card">
        <h3 style="margin:0 0 8px;">Scientific Eval Suite</h3>
        <p class="muted" style="font-size:13px;margin-top:0;">Run deterministic WikiText-103 KL/PPL, coding/math fixed prompts, or side-by-side token divergence diffs without chat fluff.</p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn" disabled>WikiText-103 2×2048 KL</button>
          <button class="btn" disabled>Side-by-Side Diff</button>
          <button class="btn" disabled>Sanity Probe (T=0)</button>
        </div>
      </div>
    </div>
  `}function h(){return`
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <div style="display:flex;gap:8px;align-items:center;">
          <h3 style="margin:0;">Structured Logs</h3>
          <select id="log-filter" style="padding:5px 8px;border:1px solid var(--or-border-soft);border-radius:6px;background:var(--or-bg);">
            <option value="" ${e.logSource===""?"selected":""}>All sources</option>
            <option value="server" ${e.logSource==="server"?"selected":""}>server</option>
            <option value="packer" ${e.logSource==="packer"?"selected":""}>packer</option>
            <option value="jobs" ${e.logSource==="jobs"?"selected":""}>jobs</option>
          </select>
        </div>
        <button class="btn sm" id="btn-refresh-logs">Refresh</button>
      </div>
      <div class="log-box">
        ${e.logs.length===0?'<span class="muted">No logs yet.</span>':e.logs.map((n)=>`<div class="log-line ${o(n.level)}">[${new Date(n.ts*1000).toLocaleTimeString()}] [${o(n.source)}] ${o(n.message)}</div>`).join("")}
      </div>
    </div>
  `}function x(){let n=e.snap?.settings;if(!n)return'<div class="card muted">Loading settings...</div>';return`
    <div class="grid2">
      <div class="card">
        <h3 style="margin:0 0 12px;">Model Directories &amp; Defaults</h3>
        <div class="field">
          <label>Scanned Model Folders (one per line) ${c("Water scans only these explicit directories (never blind filesystem sweeps). Defaults to /models and your Water output directories.")}</label>
          <textarea id="s-dirs" rows="4" style="padding:8px 10px;border:1px solid var(--or-border-soft);border-radius:7px;background:var(--or-bg);font-family:var(--or-font-mono);font-size:12px;">${o(n.model_dirs.join(`
`))}</textarea>
        </div>
        <div class="field">
          <label>Quantization Output Directory</label>
          <input id="s-out" value="${o(n.output_dir)}" />
        </div>
        <label style="display:flex;align-items:center;gap:8px;font-size:13px;margin-bottom:14px;cursor:pointer;">
          <input id="s-hfcache" type="checkbox" ${n.include_hf_cache?"checked":""} /> Also scan Hugging Face Hub cache (<code>$HF_HOME/hub</code>)
        </label>
        <div class="grid2">
          <div class="field">
            <label>Default CPU Threads</label>
            <input id="s-threads" type="number" min="1" value="${n.default_threads}" />
          </div>
          <div class="field">
            <label>Default RAM Cap (GiB)</label>
            <input id="s-ram" type="number" min="4" value="${n.default_max_ram_gb}" />
          </div>
        </div>
        <button class="btn primary" id="btn-save-settings">Save Settings</button>
      </div>

      <div class="card">
        <h3 style="margin:0 0 12px;">.env Credentials (Write-Only)</h3>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px;">
          <span class="pill ${n.hf_token_configured?"fits":"tight"}">HF_TOKEN: ${n.hf_token_configured?"Configured":"Missing"}</span>
          <span class="pill ${n.password_configured?"fits":""}">WATER_PASSWORD: ${n.password_configured?"Enabled":"Open"}</span>
          <span class="pill ${n.api_key_configured?"fits":""}">WATER_API_KEY: ${n.api_key_configured?"Configured":"None"}</span>
        </div>
        <div class="field">
          <label>Update HF_TOKEN</label>
          <input id="s-hftok" type="password" placeholder="hf_... (leave blank to keep)" />
        </div>
        <div class="field">
          <label>Update WATER_PASSWORD</label>
          <input id="s-pass" type="password" placeholder="leave blank to keep" />
        </div>
        <div class="field">
          <label>Update WATER_API_KEY</label>
          <input id="s-apikey" type="password" placeholder="leave blank to keep" />
        </div>
        <button class="btn" id="btn-save-secrets">Update .env Secrets</button>
        <div style="border-top:1px solid var(--or-border-soft);margin:16px 0 12px;"></div>
        <h3 style="margin:0 0 10px;">Server Address ${c("Saves WATER_HOST and WATER_PORT to .env, test-binds the new socket first, and seamlessly redirects your browser.")}</h3>
        <div class="grid2">
          <div class="field">
            <label>Host</label>
            <input id="s-host" value="${o(n.host)}" placeholder="127.0.0.1" />
          </div>
          <div class="field">
            <label>Port</label>
            <input id="s-port" type="number" min="1" max="65535" value="${n.port}" />
          </div>
        </div>
        <button class="btn" id="btn-save-server">Apply &amp; Rebind</button>
      </div>
    </div>
  `}function l(){let n=document.getElementById("app");if(e.authRequired){n.innerHTML=`
      <div style="min-height:100vh;display:grid;place-items:center;padding:24px;">
        <div class="card" style="width:min(100%,380px);">
          <h2 style="margin:0 0 6px;">Water Studio</h2>
          <p class="muted" style="font-size:13px;margin:0 0 14px;">Enter <code>WATER_PASSWORD</code> from <code>.env</code> to continue.</p>
          <div class="field"><input id="login-pw" type="password" placeholder="Password" /></div>
          <button class="btn primary" id="btn-login" style="width:100%;">Sign In</button>
          ${e.banner?`<div class="notice critical" style="margin-top:10px;">${o(e.banner)}</div>`:""}
        </div>
      </div>`,document.getElementById("btn-login")?.addEventListener("click",async()=>{let d=document.getElementById("login-pw").value;try{await r("/api/v1/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({password:d})}),e.banner="",await p()}catch(i){e.banner=i.message,l()}});return}let a=[["models","Models"],["quantize","Quantize"],["analyze","Analyze"],["evaluate","Evaluate"],["logs","Logs"],["settings","Settings"]],t={models:"Model Hub",quantize:"Quantize & Jobs",analyze:"Research Observatory",evaluate:"Evaluation Lab",logs:"System Logs",settings:"Settings & Credentials"},s=e.page==="models"?v():e.page==="quantize"?b():e.page==="analyze"?f():e.page==="evaluate"?y():e.page==="logs"?h():x();n.innerHTML=`
    <div class="app-shell">
      <aside class="sidebar">
        <div class="brand">
          <div class="brand-mark">W</div>
          <div><strong>Water</strong><span>OhRats Studio</span></div>
        </div>
        ${a.map(([d,i])=>`<button class="nav-item ${e.page===d?"active":""}" data-nav="${d}">${i}</button>`).join("")}
        <div class="sidebar-foot">
          <button class="btn sm" id="btn-theme" style="flex:1;">Theme</button>
        </div>
      </aside>
      <div class="main-col">
        <header class="topbar">
          <div class="topbar-title">${t[e.page]}</div>
          <div class="hw-strip" id="hw-strip">${m()}</div>
        </header>
        <main class="content">
          ${e.banner?`<div class="notice warn">${o(e.banner)}</div>`:""}
          ${s}
        </main>
      </div>
    </div>`,E()}function E(){document.querySelectorAll("[data-nav]").forEach((a)=>{a.addEventListener("click",()=>{if(e.page=a.dataset.nav,e.banner="",e.page==="logs")u().catch(()=>{});l()})}),document.getElementById("btn-theme")?.addEventListener("click",()=>{let a=document.documentElement;a.dataset.theme=a.dataset.theme==="dark"?"light":"dark"}),document.querySelectorAll("[data-mfilter]").forEach((a)=>{a.addEventListener("click",()=>{e.modelFilter=a.dataset.mfilter,l()})}),document.querySelectorAll("[data-mid]").forEach((a)=>{a.addEventListener("click",()=>{e.selectedModelId=a.dataset.mid||null,l()})}),document.getElementById("btn-rescan")?.addEventListener("click",()=>p(!0).catch(()=>{})),document.getElementById("btn-send-quant")?.addEventListener("click",(a)=>{let t=a.currentTarget;e.qSource=t.dataset.path||"",e.qOut=`${(t.dataset.name||"model").toLowerCase()}-trellis-m4`,e.page="quantize",l()}),document.querySelectorAll("[data-atab]").forEach((a)=>{a.addEventListener("click",()=>{e.analyzeTab=a.dataset.atab,l()})});let n=()=>(e.qSource=document.getElementById("q-source").value,e.qOut=document.getElementById("q-out").value.trim(),e.qDense=parseFloat(document.getElementById("q-dense").value)||4,e.qMoe=parseFloat(document.getElementById("q-moe").value)||3,e.qMode=parseInt(document.getElementById("q-mode").value,10)||4,e.qThreads=parseInt(document.getElementById("q-threads").value,10)||4,e.qMaxRam=parseFloat(document.getElementById("q-ram").value)||32,e.qGpu=document.getElementById("q-gpu").checked,{source_path:e.qSource,output_name:e.qOut,dense_rate:e.qDense,moe_rate:e.qMoe,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu});document.getElementById("btn-preflight")?.addEventListener("click",async()=>{try{e.preflight=await r("/api/v1/quantize/preflight",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(n())}),e.banner="",l()}catch(a){e.banner=a.message,l()}}),document.getElementById("btn-start-quant")?.addEventListener("click",async()=>{try{await r("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(n())}),e.banner="",await p()}catch(a){e.banner=a.message,l()}}),document.querySelectorAll("[data-jact]").forEach((a)=>{a.addEventListener("click",async()=>{let t=a.dataset.jact,s=a.dataset.jid;try{await r(`/api/v1/jobs/${s}/${t}`,{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),await p()}catch(d){e.banner=d.message,l()}})}),document.getElementById("log-filter")?.addEventListener("change",(a)=>{e.logSource=a.currentTarget.value,u().catch(()=>{})}),document.getElementById("btn-refresh-logs")?.addEventListener("click",()=>u().catch(()=>{})),document.getElementById("btn-save-settings")?.addEventListener("click",async()=>{let a=document.getElementById("s-dirs").value.split(`
`).map((t)=>t.trim()).filter(Boolean);try{await r("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_dirs:a,output_dir:document.getElementById("s-out").value.trim(),include_hf_cache:document.getElementById("s-hfcache").checked,default_threads:parseInt(document.getElementById("s-threads").value,10)||4,default_max_ram_gb:parseFloat(document.getElementById("s-ram").value)||32})}),e.banner="Settings saved & models rescanned.",await p(!0)}catch(t){e.banner=t.message,l()}}),document.getElementById("btn-save-secrets")?.addEventListener("click",async()=>{let a={},t=document.getElementById("s-hftok").value.trim(),s=document.getElementById("s-pass").value.trim(),d=document.getElementById("s-apikey").value.trim();if(t)a.hf_token=t;if(s)a.password=s;if(d)a.api_key=d;try{await r("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(a)}),e.banner="Updated .env credentials.",await p()}catch(i){e.banner=i.message,l()}}),document.getElementById("btn-save-server")?.addEventListener("click",async()=>{let a=document.getElementById("s-host").value.trim(),t=parseInt(document.getElementById("s-port").value,10);try{let s=await r("/api/v1/settings",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({host:a,port:t})});if(s.rebound&&s.port){let d=!s.host||s.host==="0.0.0.0"||s.host==="::"?window.location.hostname:s.host,i=`${window.location.protocol}//${d}:${s.port}/settings`;e.banner=`Rebinding to ${i} ...`,l(),setTimeout(()=>{window.location.href=i},650)}else e.banner="Server address unchanged.",l()}catch(s){e.banner=s.message,l()}})}p().catch(()=>{});g();

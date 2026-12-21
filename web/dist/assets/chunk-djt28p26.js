import{t,r,F,e,s,a,n,i}from"/assets/chunk-jmkjhf4c.js";var et=3,S=1000;function ct(o){if(o?.supported_dense_rates&&o.supported_dense_rates.length>0)return[...o.supported_dense_rates].sort((l,g)=>l-g).map((l)=>l.toFixed(1));if(o?.rate_gib)return Object.keys(o.rate_gib).sort((l,g)=>parseFloat(l)-parseFloat(g));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var R=!1,A=!1,z="";function B(o,l,g){return Math.max(l,Math.min(g,o))}function ut(o,l){if(l&&((l.moe_gb??0)>0||(l.moe_frac??0)>0))return"moe";if(!o)return"dense";if(o.kind==="water_drafter")return"drafter";let g=`${o.model_type||""} ${o.arch||""} ${o.name||""}`.toLowerCase();if(g.includes("draft")||g.includes("mtp"))return"drafter";if(g.includes("moe"))return"moe";return"dense"}function P(o){if(o>=1048576)return"1M";if(o>=1024)return`${Math.round(o/1024)}K`;return String(o)}function at(o,l,g){if(!o)return"Water-Quant";let m=(o.name.includes("/")?o.name.split("/").pop()||o.name:o.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),w=l?.avg_bpw??l?.avg_dense_bpw??e.qDense,G=g==="two_sided"?"-2s":"";return`${m}-Water-${w.toFixed(1)}bpw${G}`}function gt(o){let l=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${o}|${l}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function st(o,l,g){let c=g-l;if(c<=0.000001)return S;return Math.round(B((o-l)/c,0,1)*S)}function mt(o,l,g){if(o<=0)return l;if(o>=S)return g;return l+o/S*(g-l)}function nt(o,l){let g=o?.gpu_weights_gb??null,c=o?.runtime_overhead_gb??0,m=o?.headroom_gb??0,w=o?.desired_kv_gb??0,G=o?.desired_context??0,y=o?.runtime_vram_gb??(g!==null?g+c+w:null),T=o?.dense_gb!==void 0?o.dense_gb:o?.rate_gib?Object.values(o.rate_gib).reduce((b,L)=>b+(L||0),0):0,d=o?.moe_gb||0,u=o?.moe_rate_used??et,h=o?.embed_gb||0,q=o?.other_gpu_gb||0,v=y!==null?y+m:null,x=Math.max(l,v??1,1),M=v!==null&&l>0&&v>l,f=v!==null&&l>0?Math.max(0,l-v):0,_=[{key:"dense",label:"Dense",val:T,cls:"seg-dense"},{key:"moe",label:`MoE ${u.toFixed(1)}b`,val:d,cls:"seg-moe"},{key:"embed",label:"Embed BF16",val:h,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:q,cls:"seg-other"},{key:"cuda",label:"CUDA",val:c,cls:"seg-cuda"},{key:"kv",label:G>0?`KV (${P(G)})`:"KV",val:w,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:m,cls:"seg-headroom"}].filter((b)=>b.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-big-stats mono">
        <span class="q-big-val ${M?"err":""}">${y!==null?`${y.toFixed(2)} GiB`:"..."}</span>
        <span class="q-big-sub muted">${l>0?`of ${l.toFixed(0)} GiB GPU VRAM${m>0?` (+${m.toFixed(1)}G headroom)`:""}`:""}</span>
      </div>
      <div class="q-stack-bar ${M?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${_.map((b)=>`<div class="q-stack-seg ${b.cls}" style="width:${(b.val/x*100).toFixed(2)}%;" title="${b.label}: ${b.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${_.map((b)=>`<span class="q-dist-item"><span class="q-dist-swatch ${b.cls}"></span>${b.label}: <strong>${b.val.toFixed(2)}G</strong></span>`).join("")}
        ${l>0&&v!==null?`<span class="q-dist-item ${M?"err":""}"><span class="q-dist-swatch seg-free"></span>${M?`Over VRAM: <strong>+${(v-l).toFixed(2)}G</strong>`:`Free for KV: <strong>${f.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function it(o,l){let g=o?.native_max_context||0;if(!o||g<=0)return"";let c=o.max_context||0,m=g>=262144?4096:1024,w=B(e.qDesiredCtx,0,g),G=w/g*100,y=B(c/g*100,0,100),T=w>c&&c>0,d=o.desired_kv_gb??0,u=w>0?`${P(w)} tok (+${d.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Desired Context Window ${r("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. The marker shows the maximum context that fits in remaining GPU VRAM.")}</label>
        <span class="mono q-rail-readout ${T?"warn":""}" id="q-desired-ctx-val">${t(u)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${c>0?`<div class="q-rail-safe" style="width:${y.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${T?"warn":""}" id="q-desired-ctx-fill" style="width:${G.toFixed(2)}%;"></div>
          ${c>0?`<span class="q-rail-stop" style="left:${y.toFixed(2)}%;" title="Max fittable on ${l.toFixed(0)} GiB GPU: ${c.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${g}" step="${m}" value="${w}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>0</span>
        ${c>0?`<span class="q-safe-tag">fits ${P(c)} on ${l.toFixed(0)}G</span>`:""}
        <span>${P(g)} native</span>
      </div>
    </div>`}function ot(o){if(!o||!o.rate_counts||!o.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let l=ct(o),g=l.reduce((m,w)=>m+(o.rate_counts?.[w]||0),0);if(g<=0)return"";let c=l.map((m)=>{let w=o.rate_counts?.[m]||0,G=o.rate_gib?.[m]||0,y=w/g*100;return{r:m,cnt:w,gib:G,pct:y}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${r("Optimal per-fusion-group bit allocation solved by bisection on a single Lagrange multiplier (Water/Allocation/Lagrangian.lean & EnergyDensity.lean). Higher energy-density blocks automatically receive more bits.")}</span>
        <span>avg <strong>${(o.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${c.filter((m)=>m.cnt>0).map((m)=>`<div class="q-dist-seg r-${m.r.replace(".","")}" style="width:${m.pct.toFixed(2)}%;" title="${m.r} bpw: ${m.cnt} tensors (${m.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${c.map((m)=>`<span class="q-dist-item ${m.cnt===0?"empty":""}"><span class="q-dist-swatch r-${m.r.replace(".","")}"></span>${m.r==="16.0"?"16b BF16":`${m.r}b`}: <strong>${m.cnt}</strong> <span class="muted">(${m.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function dt(o){if(!o)return"";let l=o.native_max_context||0,g=o.bf16_max_context||0,c=o.bf16_kv_gb||0,m=o.k4v2_max_context||0,w=o.k4v2_kv_gb||0,G=Boolean(o.supports_quant_kv),y=o.max_context||0,T=l>0?B(g/l*100,0,100):0,d=G&&l>0&&m>g?B((m-g)/l*100,0,100-T):0,u=l>0?Math.round(y/l*100):0,h=l>0?`
      <div class="q-dist-block">
        <div class="q-dist-head mono">
          <span>CONTEXT FIT ${r("Maximum sequence length that fits in remaining GPU VRAM after weights and CUDA overhead, compared against the model's native context ceiling.")}</span>
          <span><strong>${y.toLocaleString()}</strong> / ${l.toLocaleString()} tok (${u}%)</span>
        </div>
        <div class="q-stack-bar" aria-label="Context fit against native max">
          ${T>0?`<div class="q-stack-seg seg-ctx-bf16" style="width:${T.toFixed(2)}%;" title="BF16 KV: ${g.toLocaleString()} tok (${c.toFixed(2)} GiB)"></div>`:""}
          ${d>0?`<div class="q-stack-seg seg-ctx-k4v2" style="width:${d.toFixed(2)}%;" title="Water K4V2 Packed: ${m.toLocaleString()} tok (${w.toFixed(2)} GiB)"></div>`:""}
        </div>
        <div class="q-dist-legend mono">
          <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${P(g)}</strong> <span class="muted">(${c.toFixed(2)}G)</span></span>
          ${G?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${P(m)}</strong> <span class="muted">(${w.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
          <span class="q-dist-item muted">Native Max: <strong>${P(l)}</strong></span>
        </div>
      </div>`:"",q=o.est_output_gb||0,v=o.gpu_weights_gb??q,x=o.vision_gb||0,M=o.cpu_table_gb||0,f=o.source_size_gb||0,_=f>0?Math.max(0,Math.round((1-q/f)*100)):0,b=Math.max(q,0.01),L=[{label:"GPU Weights",val:v,cls:"seg-dense"},{label:"Vision (on-demand)",val:x,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:M,cls:"seg-cpu"}].filter((I)=>I.val>0.005),C=`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${q.toFixed(2)} GiB</strong>${f>0?` <span class="muted">(${_}% smaller than ${f.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${L.map((I)=>`<div class="q-stack-seg ${I.cls}" style="width:${(I.val/b*100).toFixed(2)}%;" title="${I.label}: ${I.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${L.map((I)=>`<span class="q-dist-item"><span class="q-dist-swatch ${I.cls}"></span>${I.label}: <strong>${I.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`;return h+C}function rt(){let o=e.preflight;if(!o)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">PACKING RIG EST.</span>
      <span class="q-budget-v">
        <strong>${o.est_peak_ram_gb.toFixed(1)} GiB RAM</strong>
        <span class="muted">+</span>
        <strong>${o.est_peak_vram_gb.toFixed(1)} GiB VRAM</strong>
        <span class="muted">|</span>
        <strong>~${o.est_duration_min.toFixed(0)} min</strong>
      </span>
    </div>
    ${o.warnings.length>0?`<div class="inline-msg ${o.severity==="critical"?"err":"warn"}">${o.warnings.map((l)=>`<div>${t(l)}</div>`).join("")}</div>`:""}`}function tt(o,l,g,c,m,w,G,y,T,d=!1){let u=Math.max(1,m-c),h=B(g,c,m),q=(h-c)/u*100,v=G!==void 0&&G>=c&&G<=m,x=v?(G-c)/u*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${o}">${l}</label>
        <span class="mono q-rail-readout ${d?"warn":""}" id="${o}-val">${t(w)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${v?`<div class="q-rail-safe" style="width:${x.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${d?"warn":""}" id="${o}-fill" style="width:${q.toFixed(2)}%;"></div>
          ${v?`<span class="q-rail-stop" style="left:${x.toFixed(2)}%;" title="${t(y||"")}"></span>`:""}
        </div>
        <input id="${o}" class="q-range" type="range" min="${c}" max="${m}" step="1" value="${Math.round(h)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${c}</span>
        ${v&&T?`<span class="q-safe-tag">${t(T)}</span>`:""}
        <span>${m}</span>
      </div>
    </div>`}function k(){let o=e.snap;if(!o)return'<div class="muted mono">Loading...</div>';let l=o.models.filter((p)=>p.kind==="base_bf16"),g=l.find((p)=>p.path===e.qSource)||l[0],c=e.preflight,m=ut(g,c),w=g?.size_gb||0,G=at(g,c,e.qMode),y=R&&e.qOut?e.qOut:G,T=o.models.some((p)=>p.name.toLowerCase()===y.toLowerCase()),d=Math.max(1,o.hardware.cpu_cores||1),u=Math.max(1,Math.ceil(o.hardware.ram_total_gb||1)),h=Math.max(0,Math.floor((o.hardware.ram_total_gb||0)-(o.hardware.ram_used_gb||0))),q=o.hardware.vram_total_gb||0,v=Math.max(0,q-(o.hardware.vram_used_gb||0)),x=o.hardware.disk_free_gb||0,M=c?.gpu_weights_gb??null,f=c?.est_output_gb??null,_=c?.min_gpu_gb??8,b=c?.max_gpu_gb??16,L=e.qTargetGib!==null?B(e.qTargetGib,_,b):M??_+0.75*Math.max(0.01,b-_),C=st(L,_,b),I=C/S*100,H=f!==null&&x>0&&f>x?f-x:0;return`
    <div class="quant-split">
      <div class="q-form-col">
        <div class="q-bay">
          <div class="q-source-head">
            <label for="q-source">Source Chassis (BF16 / FP16) ${r("Packs directly from full-precision base weights. Tensor roles (embeddings, PLE CPU tables, vision towers, routers, MoE experts, dense linears) are parsed directly from safetensors headers.")}</label>
            <span class="q-arch-badge mono ${m}">${m.toUpperCase()}</span>
          </div>
          ${l.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source">
                  ${l.map((p)=>`<option value="${t(p.path)}" ${p.path===g?.path?"selected":""}>${t(p.name)} (${p.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
          <div class="q-out-bar">
            <div class="q-out-meta">
              <span class="q-out-k mono">OUTPUT</span>
              ${R?`<input id="q-out" type="text" class="q-out-input mono" value="${t(y)}" placeholder="${t(G)}" />`:`<span id="q-out-auto" class="mono q-out-val" title="${t(y)}">${t(y)}</span>`}
            </div>
            <div class="q-out-actions">
              ${T?'<span class="q-exists-tag mono">EXISTS</span>':""}
              <button type="button" class="text-action" id="q-toggle-out">${R?"Auto":"Edit"}</button>
            </div>
          </div>
        </div>

        <div class="q-controls-panel q-bay">
          <div class="q-master-head">
            <div class="q-master-title">
              <span class="q-alloc-k mono">RUNTIME GPU VRAM</span>
              <span class="mono q-avg-chip" id="q-rate-summary" title="Effective GPU-resident bits per parameter including BF16 embeddings, routers, norms, scales, and padding">${c?`${(c.avg_bpw??0).toFixed(2)} bpw eff`:"..."}</span>
            </div>
            <span class="mono muted" style="font-size:11px;" id="q-ctx-chip">
              ${c&&c.max_context?`fits ${P(c.max_context)} / ${P(c.native_max_context||c.max_context)} native`:""}
            </span>
          </div>

          <div id="q-vram-bar-slot">${nt(c,q)}</div>

          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${r("Drag smoothly across the model's exact packable GPU weight range. Water solves Everett's single-multiplier Lagrangian across vertical-fusion groups to hit your exact byte budget with minimum distortion. Effective bpw counts all GPU-resident weights (quantized + BF16 embeddings/routers/norms + scales/padding).")}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${L.toFixed(2)} GiB${c?` (${(c.avg_bpw??0).toFixed(2)} bpw | ${(c.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
            </div>
            <div class="q-rail-wrap">
              <div class="q-rail-track" aria-hidden="true">
                <div class="q-rail-fill" id="q-target-gib-fill" style="width:${I.toFixed(2)}%;"></div>
              </div>
              <input
                id="q-target-gib"
                class="q-range"
                type="range"
                min="0"
                max="${S}"
                step="1"
                value="${C}"
                ${!c||b<=_?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${_.toFixed(2)} GiB${c?.min_avg_bpw?` (${c.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${b.toFixed(2)} GiB${c?.max_avg_bpw?` (${c.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${it(c,q)}</div>

          <div id="q-dist-slot">${ot(c)}</div>
          <div id="q-ctx-disk-slot">${dt(c)}</div>

          <div class="q-mode-row">
            <div class="q-mode-label">
              <span>Transform ${r("Fast Decode uses a one-sided RHT with fused Tensor Core decode kernels; Max Quality uses a two-sided RHT for lower distortion. Routed MoE experts use the fused 3.0 bpw one-sided kernel.")}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Transform mode">
              <button type="button" class="seg-btn ${e.qMode==="one_sided"?"active":""}" data-qmode="one_sided">Fast Decode</button>
              <button type="button" class="seg-btn ${e.qMode==="two_sided"?"active":""}" data-qmode="two_sided">Max Quality</button>
            </div>
          </div>
        </div>

        <div class="q-bay">
          <div class="q-alloc-bar">
            <div class="q-alloc-head">
              <span class="q-alloc-k mono">PACKING RIG</span>
              <span class="mono muted q-alloc-summary">${A?"Manual override":`Auto (${d} cores | ${h} GiB RAM free | ${v.toFixed(1)} GiB VRAM free)`}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Packing resource allocation">
              <button type="button" class="seg-btn ${!A?"active":""}" data-qalloc="auto">Auto</button>
              <button type="button" class="seg-btn ${A?"active":""}" data-qalloc="manual">Manual</button>
            </div>
          </div>

          ${A?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${tt("q-threads","CPU Threads",B(e.qThreads,1,d),1,d,`${Math.round(B(e.qThreads,1,d))}`)}
                    ${tt("q-ram","RAM Cap",B(e.qMaxRam,1,u),1,u,`${Math.round(B(e.qMaxRam,1,u))} GiB`,h,`Free RAM: ${h} GiB`,`free ${h} GiB`,e.qMaxRam>h)}
                  </div>
                  <div class="q-accel-row">
                    <label class="q-accel-toggle">
                      <input id="q-gpu" type="checkbox" ${e.qGpu?"checked":""} />
                      <span>GPU acceleration</span>
                    </label>
                    <span class="mono muted q-accel-chip">${t(o.hardware.gpu_name)} | ${v.toFixed(1)} GiB free</span>
                  </div>
                </div>`:""}
        </div>

        <div id="q-preflight-slot" class="q-preflight-slot">${rt()}</div>

        <div class="q-actions-row">
          <button class="or-button" id="btn-start-quant" ${l.length===0||H>0?"disabled":""}>Start Pack</button>
          ${H>0?`<span class="inline-msg err">Insufficient disk: short ${H.toFixed(2)} GiB</span>`:""}
          ${e.quantErr?`<span class="inline-msg err">${t(e.quantErr)}</span>`:""}
          ${e.quantMsg?`<span class="inline-msg ok">${t(e.quantMsg)}</span>`:""}
        </div>
      </div>

      <div class="quant-right q-bay">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span class="mono" style="letter-spacing:0.08em;text-transform:uppercase;font-size:11px;">Job Queue &amp; Preview</span>
          <span class="mono muted" style="font-size:11px;">${o.jobs.length} total</span>
        </div>
        ${o.jobs.length===0?`<div class="q-preview-card mono">
                <div class="q-preview-row">
                  <span class="muted">BASE</span>
                  <strong>${w.toFixed(2)} GiB BF16</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">GPU WEIGHTS</span>
                  <strong class="q-accent-txt" id="q-prev-gpu">${M!==null?`${M.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">DISK PACKED</span>
                  <strong id="q-prev-out">${f!==null?`${f.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-linked-divider"></div>
                <div class="q-preview-row">
                  <span class="muted">DISK AFTER</span>
                  <strong id="q-prev-disk">${f!==null?`${Math.max(0,x-f).toFixed(1)} GiB free`:`${x.toFixed(1)} GiB free`}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">QUEUE</span>
                  <span class="muted">Idle, ready to pack</span>
                </div>
              </div>`:o.jobs.map((p)=>{let O=Math.round((p.progress||0)*100),U=p.status==="running"?"busy":p.status==="completed"?"ok":p.status==="paused"?"warn":p.status==="failed"?"err":"";return`
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${t(p.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${U}"></span>${t(p.status)} ${O}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${O}%;"></div></div>
              <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span>${t(p.message)}</span>
                <span class="nowrap">shards: ${p.completed_shards??0}${p.total_shards?`/${p.total_shards}`:""} | ETA: ${F(p.eta_s)}</span>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                ${p.status==="running"&&p.checkpointable?`<button class="or-button secondary sm" data-jact="pause" data-jid="${t(p.id)}">Pause</button>`:""}
                ${p.status==="paused"?`<button class="or-button sm" data-jact="resume" data-jid="${t(p.id)}">Resume</button>`:""}
                ${p.status==="running"||p.status==="paused"?`<button class="or-button danger sm" data-jid="${t(p.id)}" data-jact="cancel">Cancel</button>`:""}
                ${p.status==="completed"&&p.output_path?`<button class="text-action" data-janalyze="${t(p.output_path)}">Analyze</button>`:""}
              </div>
            </div>`}).join("")}
      </div>
    </div>
  `}function E(o){let l=e.snap,g=l?.models.filter((d)=>d.kind==="base_bf16")||[];if(!e.qSource&&g[0])e.qSource=g[0].path;if(e.qMoe=et,!A&&l)e.qThreads=Math.max(1,l.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0))),e.qGpu=(l.hardware.vram_total_gb||0)-(l.hardware.vram_used_gb||0)>0;let c=()=>g.find((d)=>d.path===e.qSource)||g[0],m=()=>{let d=c();if(R){let u=document.getElementById("q-out");if(u)e.qOut=u.value.trim();if(e.qOut)return e.qOut}return at(d,e.preflight,e.qMode)},w=()=>{let d=document.getElementById("q-desired-ctx");if(!d)return;d.addEventListener("input",(u)=>{let h=e.preflight,q=h?.native_max_context||0;if(!h||q<=0)return;let v=B(parseInt(u.target.value,10)||0,0,q);e.qDesiredCtx=v;let x=v/q*100,M=h.max_context||0,f=v>M&&M>0,_=document.getElementById("q-desired-ctx-fill");if(_)_.style.width=`${x.toFixed(2)}%`,_.classList.toggle("warn",f);let b=document.getElementById("q-desired-ctx-val");if(b)b.textContent=v>0?`${P(v)} tok (...)`:"0 tok (+0.00 GiB KV)",b.classList.toggle("warn",f);i()},{signal:o})};w();let G=()=>{let d=e.preflight,u=l?.hardware.vram_total_gb||0,h=document.getElementById("q-preflight-slot");if(h)h.innerHTML=rt();let q=document.getElementById("q-vram-bar-slot");if(q)q.innerHTML=nt(d,u);let v=document.getElementById("q-desired-ctx-slot"),x=document.getElementById("q-desired-ctx");if(v&&document.activeElement!==x)v.innerHTML=it(d,u),w();else if(d&&x){let D=document.getElementById("q-desired-ctx-val"),Y=d.desired_context??e.qDesiredCtx,lt=d.desired_kv_gb??0;if(D)D.textContent=Y>0?`${P(Y)} tok (+${lt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let M=document.getElementById("q-dist-slot");if(M)M.innerHTML=ot(d);let f=document.getElementById("q-ctx-disk-slot");if(f)f.innerHTML=dt(d);if(!d||!l)return;let _=d.min_gpu_gb??8,b=d.max_gpu_gb??16,L=d.gpu_weights_gb??d.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<_-0.0001||e.qTargetGib>b+0.0001)e.qTargetGib=B(L,_,b);let C=document.getElementById("q-target-gib"),I=st(e.qTargetGib,_,b);if(C){if(C.disabled=b<=_,document.activeElement!==C)C.value=String(I)}let H=I/S*100,p=document.getElementById("q-target-gib-fill");if(p)p.style.width=`${H.toFixed(2)}%`;let O=document.getElementById("q-target-gib-val");if(O)O.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(d.avg_bpw??0).toFixed(2)} bpw | ${(d.avg_dense_bpw??0).toFixed(1)}b dense)`;let U=document.getElementById("q-min-lbl");if(U)U.textContent=`${_.toFixed(2)} GiB${d.min_avg_bpw?` (${d.min_avg_bpw.toFixed(2)} bpw)`:""}`;let N=document.getElementById("q-max-lbl");if(N)N.textContent=`${b.toFixed(2)} GiB${d.max_avg_bpw?` (${d.max_avg_bpw.toFixed(2)} bpw)`:""}`;let K=l.hardware.disk_free_gb||0,Q=document.getElementById("q-rate-summary");if(Q)Q.textContent=`${(d.avg_bpw??0).toFixed(2)} bpw eff`;let W=document.getElementById("q-ctx-chip");if(W)W.textContent=d.max_context?`fits ${P(d.max_context)} / ${P(d.native_max_context||d.max_context)} native`:"";let V=m();if(!R){e.qOut=V;let D=document.getElementById("q-out-auto");if(D)D.textContent=V,D.title=V}let j=document.getElementById("q-prev-gpu");if(j)j.textContent=`${L.toFixed(2)} GiB`;let J=document.getElementById("q-prev-out");if(J)J.textContent=`${d.est_output_gb.toFixed(2)} GiB`;let X=document.getElementById("q-prev-disk");if(X)X.textContent=`${Math.max(0,K-d.est_output_gb).toFixed(1)} GiB free`;let Z=document.getElementById("btn-start-quant");if(Z)Z.disabled=g.length===0||K>0&&d.est_output_gb>K},y=(d,u,h,q,v,x=!1)=>{let M=document.getElementById(`${d}-fill`),f=document.getElementById(`${d}-val`),_=B((u-h)/Math.max(0.05,q-h)*100,0,100);if(M)M.style.width=`${_.toFixed(2)}%`,M.classList.toggle("warn",x);if(f)f.textContent=v,f.classList.toggle("warn",x)};if(document.getElementById("q-source")?.addEventListener("change",(d)=>{e.qSource=d.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,z="",i(),s()},{signal:o}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(R=!R,R&&!e.qOut)e.qOut=m();s()},{signal:o}),document.getElementById("q-target-gib")?.addEventListener("input",(d)=>{let u=e.preflight;if(!u)return;let h=u.min_gpu_gb??8,q=u.max_gpu_gb??16,v=B(parseInt(d.target.value,10)||0,0,S);e.qTargetGib=mt(v,h,q);let x=v/S,M=x*100,f=document.getElementById("q-target-gib-fill");if(f)f.style.width=`${M.toFixed(2)}%`;let _=document.getElementById("q-target-gib-val");if(_){let b=u.min_avg_bpw!==void 0&&u.max_avg_bpw!==void 0?u.min_avg_bpw+x*(u.max_avg_bpw-u.min_avg_bpw):u.avg_bpw;_.textContent=b!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${b.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:o}),document.querySelectorAll("[data-qmode]").forEach((d)=>{d.addEventListener("click",()=>{e.qMode=d.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((u)=>u.classList.toggle("active",u===d)),i()},{signal:o})}),document.querySelectorAll("[data-qalloc]").forEach((d)=>{d.addEventListener("click",()=>{let u=d.dataset.qalloc==="manual";if(u===A)return;if(A=u,!A&&l)e.qThreads=Math.max(1,l.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0))),e.qGpu=(l.hardware.vram_total_gb||0)-(l.hardware.vram_used_gb||0)>0,i();s()},{signal:o})}),document.getElementById("q-threads")?.addEventListener("input",(d)=>{if(!l)return;let u=Math.max(1,l.hardware.cpu_cores||1);e.qThreads=B(parseInt(d.target.value,10)||1,1,u),y("q-threads",e.qThreads,1,u,`${e.qThreads}`),i()},{signal:o}),document.getElementById("q-ram")?.addEventListener("input",(d)=>{if(!l)return;let u=Math.max(1,Math.ceil(l.hardware.ram_total_gb||1)),h=Math.max(0,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0)));e.qMaxRam=B(parseFloat(d.target.value)||1,1,u),y("q-ram",e.qMaxRam,1,u,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>h),i()},{signal:o}),document.getElementById("q-gpu")?.addEventListener("change",(d)=>{e.qGpu=d.target.checked,i()},{signal:o}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:o}),window.addEventListener("water:preflight",G,{signal:o}),e.qSource){let d=m();if(!R)e.qOut=d;let u=gt(d);if(u!==z&&!e.preflight)z=u,i()}let T=async(d=!1)=>{let u=m();e.qOut=u;let h=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:u,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:h,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:d})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(q){if(q.busy&&q.lease?.state==="serving"&&!d)e.confirmModal={title:"Unload serving model",body:`Unload ${q.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await T(!0)}},s();else e.quantErr=q.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>T(!1),{signal:o}),document.querySelectorAll("[data-jact]").forEach((d)=>{d.addEventListener("click",async()=>{let u=d.dataset.jact,h=d.dataset.jid,q=async(v=!1)=>{try{await a(`/api/v1/jobs/${h}/${u}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:v})}),e.quantErr="",await n()}catch(x){if(u==="resume"&&x.busy&&x.lease?.state==="serving"&&!v)e.confirmModal={title:"Unload serving model",body:`Unload ${x.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await q(!0)}},s();else e.quantErr=x.message,s()}};await q(!1)},{signal:o})}),document.querySelectorAll("[data-janalyze]").forEach((d)=>{d.addEventListener("click",()=>{let u=d.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(u)}`},{signal:o})})}
export{k,E};

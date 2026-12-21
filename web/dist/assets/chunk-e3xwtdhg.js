import{t,o,F,e,s,a,n,i}from"/assets/chunk-crawj9n2.js";var ot=3,L=1000;function bt(d){if(d?.supported_dense_rates&&d.supported_dense_rates.length>0)return[...d.supported_dense_rates].sort((l,g)=>l-g).map((l)=>l.toFixed(1));if(d?.rate_gib)return Object.keys(d.rate_gib).sort((l,g)=>parseFloat(l)-parseFloat(g));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var C=!1,A=!1,Q="",U=!1,H="";function T(d,l,g){return Math.max(l,Math.min(g,d))}function vt(d,l){if(l&&((l.moe_gb??0)>0||(l.moe_frac??0)>0))return"moe";if(!d)return"dense";if(d.kind==="water_drafter")return"drafter";let g=`${d.model_type||""} ${d.arch||""} ${d.name||""}`.toLowerCase();if(g.includes("draft")||g.includes("mtp"))return"drafter";if(g.includes("moe"))return"moe";return"dense"}function I(d){if(d>=1048576)return"1M";if(d>=1024)return`${Math.round(d/1024)}K`;return String(d)}function dt(d,l,g){if(!d)return"Water-Quant";let m=(d.name.includes("/")?d.name.split("/").pop()||d.name:d.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),y=l?.avg_bpw??l?.avg_dense_bpw??e.qDense,x=g==="two_sided"?"-2s":"";return`${m}-Water-${y.toFixed(1)}bpw${x}`}function qt(d){let l=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${d}|${l}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function rt(d,l,g){let u=g-l;if(u<=0.000001)return L;return Math.round(T((d-l)/u,0,1)*L)}function $t(d,l,g){if(d<=0)return l;if(d>=L)return g;return l+d/L*(g-l)}function lt(d,l){let g=d?.gpu_weights_gb??null,u=d?.runtime_overhead_gb??0,m=d?.headroom_gb??0,y=d?.desired_kv_gb??0,x=d?.desired_context??0,G=d?.runtime_vram_gb??(g!==null?g+u+y:null),P=d?.dense_gb!==void 0?d.dense_gb:d?.rate_gib?Object.values(d.rate_gib).reduce((q,B)=>q+(B||0),0):0,f=d?.moe_gb||0,r=d?.moe_rate_used??ot,c=d?.embed_gb||0,v=d?.other_gpu_gb||0,b=G!==null?G+m:null,h=Math.max(l,b??1,1),_=b!==null&&l>0&&b>l,M=b!==null&&l>0?Math.max(0,l-b):0,w=[{key:"dense",label:"Dense",val:P,cls:"seg-dense"},{key:"moe",label:`MoE ${r.toFixed(1)}b`,val:f,cls:"seg-moe"},{key:"embed",label:"Embed BF16",val:c,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:v,cls:"seg-other"},{key:"cuda",label:"CUDA",val:u,cls:"seg-cuda"},{key:"kv",label:x>0?`KV (${I(x)})`:"KV",val:y,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:m,cls:"seg-headroom"}].filter((q)=>q.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-big-stats mono">
        <span class="q-big-val ${_?"err":""}">${G!==null?`${G.toFixed(2)} GiB`:"..."}</span>
        <span class="q-big-sub muted">${l>0?`of ${l.toFixed(0)} GiB GPU VRAM${m>0?` (+${m.toFixed(1)}G headroom)`:""}`:""}</span>
      </div>
      <div class="q-stack-bar ${_?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${w.map((q)=>`<div class="q-stack-seg ${q.cls}" style="width:${(q.val/h*100).toFixed(2)}%;" title="${q.label}: ${q.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${w.map((q)=>`<span class="q-dist-item"><span class="q-dist-swatch ${q.cls}"></span>${q.label}: <strong>${q.val.toFixed(2)}G</strong></span>`).join("")}
        ${l>0&&b!==null?`<span class="q-dist-item ${_?"err":""}"><span class="q-dist-swatch seg-free"></span>${_?`Over VRAM: <strong>+${(b-l).toFixed(2)}G</strong>`:`Free for KV: <strong>${M.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function ct(d,l){let g=d?.native_max_context||0;if(!d||g<=0)return"";let u=d.max_context||0,m=d.bf16_max_context||0,y=d.bf16_kv_gb||0,x=d.k4v2_max_context||0,G=d.k4v2_kv_gb||0,P=Boolean(d.supports_quant_kv),f=T(m/g*100,0,100),r=P&&x>m?T((x-m)/g*100,0,100-f):0,c=g>=262144?4096:1024,v=T(e.qDesiredCtx,0,g),b=v/g*100,h=T(u/g*100,0,100),_=v>u&&u>0,M=d.desired_kv_gb??0,w=Math.round(h),q=v>0?`${I(v)} tok (+${M.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${o("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${_?"warn":""}" id="q-desired-ctx-val">${t(q)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${f>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${f.toFixed(2)}%;"></div>`:""}
          ${r>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${f.toFixed(2)}%;width:${r.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${_?"warn":""}" id="q-desired-ctx-fill" style="width:${b.toFixed(2)}%;"></div>
          ${u>0?`<span class="q-rail-stop" style="left:${h.toFixed(2)}%;" title="Max fittable on ${l.toFixed(0)} GiB GPU: ${u.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${g}" step="${c}" value="${v}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${I(m)}</strong> <span class="muted">(${y.toFixed(2)}G)</span></span>
        ${P?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${I(x)}</strong> <span class="muted">(${G.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${u>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${I(u)} on ${l.toFixed(0)}G (${w}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${I(g)}</strong></span>
      </div>
    </div>`}function ut(d){if(!d||!d.rate_counts||!d.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let l=bt(d),g=l.reduce((m,y)=>m+(d.rate_counts?.[y]||0),0);if(g<=0)return"";let u=l.map((m)=>{let y=d.rate_counts?.[m]||0,x=d.rate_gib?.[m]||0,G=y/g*100;return{r:m,cnt:y,gib:x,pct:G}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${o("Optimal per-fusion-group bit allocation solved by bisection on a single Lagrange multiplier (Water/Allocation/Lagrangian.lean & EnergyDensity.lean). Higher energy-density blocks automatically receive more bits.")}</span>
        <span>avg <strong>${(d.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${u.filter((m)=>m.cnt>0).map((m)=>`<div class="q-dist-seg r-${m.r.replace(".","")}" style="width:${m.pct.toFixed(2)}%;" title="${m.r} bpw: ${m.cnt} tensors (${m.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${u.map((m)=>`<span class="q-dist-item ${m.cnt===0?"empty":""}"><span class="q-dist-swatch r-${m.r.replace(".","")}"></span>${m.r==="16.0"?"16b BF16":`${m.r}b`}: <strong>${m.cnt}</strong> <span class="muted">(${m.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function gt(d){if(!d)return"";let l=d.est_output_gb||0,g=d.gpu_weights_gb??l,u=d.vision_gb||0,m=d.cpu_table_gb||0,y=d.source_size_gb||0,x=y>0?Math.max(0,Math.round((1-l/y)*100)):0,G=Math.max(l,0.01),P=[{label:"GPU Weights",val:g,cls:"seg-dense"},{label:"Vision (on-demand)",val:u,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:m,cls:"seg-cpu"}].filter((f)=>f.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${l.toFixed(2)} GiB</strong>${y>0?` <span class="muted">(${x}% smaller than ${y.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${P.map((f)=>`<div class="q-stack-seg ${f.cls}" style="width:${(f.val/G*100).toFixed(2)}%;" title="${f.label}: ${f.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${P.map((f)=>`<span class="q-dist-item"><span class="q-dist-swatch ${f.cls}"></span>${f.label}: <strong>${f.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function z(d,l){if(!d)return"";if(U)return`
      <div class="q-budget-line mono">
        <span class="q-budget-k">EST. DECODE SPEED</span>
        <span class="q-budget-v muted">Measuring HBM &amp; Water kernels on ${t(l||"GPU")}...</span>
      </div>`;if(d.hw_calibrated&&d.est_tok_s!==void 0){let g=d.speedup_vs_bf16!==void 0?`${d.speedup_vs_bf16.toFixed(2)}x vs BF16`:"",u=d.hbm_bw_gbs!==void 0?`${d.hbm_bw_gbs.toFixed(0)} GB/s HBM`:"";return`
      <div class="q-budget-line mono">
        <span class="q-budget-k">EST. DECODE SPEED ${o("Single-user greedy decode estimate from measured HBM bandwidth and synthesized Water CUDA kernels on this GPU (cached in ~/.cache/ohrats-water/hw_bench.json). Updates live with weight budget and desired context.")}</span>
        <span class="q-budget-v">
          <strong class="q-accent-txt">~${d.est_tok_s.toFixed(1)} tok/s</strong>
          ${g?`<span class="muted">|</span> <strong>${t(g)}</strong>`:""}
          ${u?`<span class="muted">| ${t(u)}</span>`:""}
          <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
        </span>
      </div>
      ${H?`<div class="inline-msg err">${t(H)}</div>`:""}`}return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${o("Run a ~2s micro-benchmark of HBM and Water synthesized CUDA kernels on this GPU (no model weights loaded) to predict decode tok/s and speedup vs BF16.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${t(l||"GPU")}</span>
        <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Calibrate GPU (~2s)</button>
      </span>
    </div>
    ${H?`<div class="inline-msg err">${t(H)}</div>`:""}`}function mt(){let d=e.preflight;if(!d)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">PACKING RIG EST.</span>
      <span class="q-budget-v">
        <strong>${d.est_peak_ram_gb.toFixed(1)} GiB RAM</strong>
        <span class="muted">+</span>
        <strong>${d.est_peak_vram_gb.toFixed(1)} GiB VRAM</strong>
        <span class="muted">|</span>
        <strong>~${d.est_duration_min.toFixed(0)} min</strong>
      </span>
    </div>
    ${d.warnings.length>0?`<div class="inline-msg ${d.severity==="critical"?"err":"warn"}">${d.warnings.map((l)=>`<div>${t(l)}</div>`).join("")}</div>`:""}`}function it(d,l,g,u,m,y,x,G,P,f=!1){let r=Math.max(1,m-u),c=T(g,u,m),v=(c-u)/r*100,b=x!==void 0&&x>=u&&x<=m,h=b?(x-u)/r*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${d}">${l}</label>
        <span class="mono q-rail-readout ${f?"warn":""}" id="${d}-val">${t(y)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${b?`<div class="q-rail-safe" style="width:${h.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${f?"warn":""}" id="${d}-fill" style="width:${v.toFixed(2)}%;"></div>
          ${b?`<span class="q-rail-stop" style="left:${h.toFixed(2)}%;" title="${t(G||"")}"></span>`:""}
        </div>
        <input id="${d}" class="q-range" type="range" min="${u}" max="${m}" step="1" value="${Math.round(c)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${u}</span>
        ${b&&P?`<span class="q-safe-tag">${t(P)}</span>`:""}
        <span>${m}</span>
      </div>
    </div>`}function k(){let d=e.snap;if(!d)return'<div class="muted mono">Loading...</div>';let l=d.models.filter((p)=>p.kind==="base_bf16"),g=l.find((p)=>p.path===e.qSource)||l[0],u=e.preflight,m=vt(g,u),y=g?.size_gb||0,x=dt(g,u,e.qMode),G=C&&e.qOut?e.qOut:x,P=d.models.some((p)=>p.name.toLowerCase()===G.toLowerCase()),f=Math.max(1,d.hardware.cpu_cores||1),r=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),c=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),v=d.hardware.vram_total_gb||0,b=Math.max(0,v-(d.hardware.vram_used_gb||0)),h=d.hardware.disk_free_gb||0,_=u?.gpu_weights_gb??null,M=u?.est_output_gb??null,w=u?.min_gpu_gb??8,q=u?.max_gpu_gb??16,B=e.qTargetGib!==null?T(e.qTargetGib,w,q):_??w+0.75*Math.max(0.01,q-w),S=rt(B,w,q),O=S/L*100,R=M!==null&&h>0&&M>h?M-h:0;return`
    <div class="quant-split">
      <div class="q-form-col">
        <div class="q-bay">
          <div class="q-source-head">
            <label for="q-source">Source Chassis (BF16 / FP16) ${o("Packs directly from full-precision base weights. Tensor roles (embeddings, PLE CPU tables, vision towers, routers, MoE experts, dense linears) are parsed directly from safetensors headers.")}</label>
            <span class="q-arch-badge mono ${m}">${m.toUpperCase()}</span>
          </div>
          ${l.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source">
                  ${l.map((p)=>`<option value="${t(p.path)}" ${p.path===g?.path?"selected":""}>${t(p.name)} (${p.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
          <div class="q-out-bar">
            <div class="q-out-meta">
              <span class="q-out-k mono">OUTPUT</span>
              ${C?`<input id="q-out" type="text" class="q-out-input mono" value="${t(G)}" placeholder="${t(x)}" />`:`<span id="q-out-auto" class="mono q-out-val" title="${t(G)}">${t(G)}</span>`}
            </div>
            <div class="q-out-actions">
              ${P?'<span class="q-exists-tag mono">EXISTS</span>':""}
              <button type="button" class="text-action" id="q-toggle-out">${C?"Auto":"Edit"}</button>
            </div>
          </div>
        </div>

        <div class="q-controls-panel q-bay">
          <div class="q-master-head">
            <div class="q-master-title">
              <span class="q-alloc-k mono">RUNTIME GPU VRAM</span>
              <span class="mono q-avg-chip" id="q-rate-summary" title="Effective GPU-resident bits per parameter including BF16 embeddings, routers, norms, scales, and padding">${u?`${(u.avg_bpw??0).toFixed(2)} bpw eff`:"..."}</span>
            </div>
            <span class="mono muted" style="font-size:11px;" id="q-ctx-chip">
              ${u&&u.max_context?`fits ${I(u.max_context)} / ${I(u.native_max_context||u.max_context)} native`:""}
            </span>
          </div>

          <div id="q-vram-bar-slot">${lt(u,v)}</div>

          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${o("Drag smoothly across the model's exact packable GPU weight range. Water solves Everett's single-multiplier Lagrangian across vertical-fusion groups to hit your exact byte budget with minimum distortion. Effective bpw counts all GPU-resident weights (quantized + BF16 embeddings/routers/norms + scales/padding).")}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${B.toFixed(2)} GiB${u?` (${(u.avg_bpw??0).toFixed(2)} bpw | ${(u.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
            </div>
            <div class="q-rail-wrap">
              <div class="q-rail-track" aria-hidden="true">
                <div class="q-rail-fill" id="q-target-gib-fill" style="width:${O.toFixed(2)}%;"></div>
              </div>
              <input
                id="q-target-gib"
                class="q-range"
                type="range"
                min="0"
                max="${L}"
                step="1"
                value="${S}"
                ${!u||q<=w?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${w.toFixed(2)} GiB${u?.min_avg_bpw?` (${u.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${q.toFixed(2)} GiB${u?.max_avg_bpw?` (${u.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${ct(u,v)}</div>
          <div id="q-speed-slot">${z(u,d.hardware.gpu_name)}</div>

          <div id="q-dist-slot">${ut(u)}</div>
          <div id="q-ctx-disk-slot">${gt(u)}</div>

          <div class="q-mode-row">
            <div class="q-mode-label">
              <span>Transform ${o("Fast Decode uses a one-sided RHT with fused Tensor Core decode kernels; Max Quality uses a two-sided RHT for lower distortion. Routed MoE experts use the fused 3.0 bpw one-sided kernel.")}</span>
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
              <span class="mono muted q-alloc-summary">${A?"Manual override":`Auto (${f} cores | ${c} GiB RAM free | ${b.toFixed(1)} GiB VRAM free)`}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Packing resource allocation">
              <button type="button" class="seg-btn ${!A?"active":""}" data-qalloc="auto">Auto</button>
              <button type="button" class="seg-btn ${A?"active":""}" data-qalloc="manual">Manual</button>
            </div>
          </div>

          ${A?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${it("q-threads","CPU Threads",T(e.qThreads,1,f),1,f,`${Math.round(T(e.qThreads,1,f))}`)}
                    ${it("q-ram","RAM Cap",T(e.qMaxRam,1,r),1,r,`${Math.round(T(e.qMaxRam,1,r))} GiB`,c,`Free RAM: ${c} GiB`,`free ${c} GiB`,e.qMaxRam>c)}
                  </div>
                  <div class="q-accel-row">
                    <label class="q-accel-toggle">
                      <input id="q-gpu" type="checkbox" ${e.qGpu?"checked":""} />
                      <span>GPU acceleration</span>
                    </label>
                    <span class="mono muted q-accel-chip">${t(d.hardware.gpu_name)} | ${b.toFixed(1)} GiB free</span>
                  </div>
                </div>`:""}
        </div>

        <div id="q-preflight-slot" class="q-preflight-slot">${mt()}</div>

        <div class="q-actions-row">
          <button class="or-button" id="btn-start-quant" ${l.length===0||R>0?"disabled":""}>Start Pack</button>
          ${R>0?`<span class="inline-msg err">Insufficient disk: short ${R.toFixed(2)} GiB</span>`:""}
          ${e.quantErr?`<span class="inline-msg err">${t(e.quantErr)}</span>`:""}
          ${e.quantMsg?`<span class="inline-msg ok">${t(e.quantMsg)}</span>`:""}
        </div>
      </div>

      <div class="quant-right q-bay">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span class="mono" style="letter-spacing:0.08em;text-transform:uppercase;font-size:11px;">Job Queue &amp; Preview</span>
          <span class="mono muted" style="font-size:11px;">${d.jobs.length} total</span>
        </div>
        ${d.jobs.length===0?`<div class="q-preview-card mono">
                <div class="q-preview-row">
                  <span class="muted">BASE</span>
                  <strong>${y.toFixed(2)} GiB BF16</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">GPU WEIGHTS</span>
                  <strong class="q-accent-txt" id="q-prev-gpu">${_!==null?`${_.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">DISK PACKED</span>
                  <strong id="q-prev-out">${M!==null?`${M.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-linked-divider"></div>
                <div class="q-preview-row">
                  <span class="muted">DISK AFTER</span>
                  <strong id="q-prev-disk">${M!==null?`${Math.max(0,h-M).toFixed(1)} GiB free`:`${h.toFixed(1)} GiB free`}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">QUEUE</span>
                  <span class="muted">Idle, ready to pack</span>
                </div>
              </div>`:d.jobs.map((p)=>{let K=Math.round((p.progress||0)*100),V=p.status==="running"?"busy":p.status==="completed"?"ok":p.status==="paused"?"warn":p.status==="failed"?"err":"";return`
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${t(p.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${V}"></span>${t(p.status)} ${K}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${K}%;"></div></div>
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
  `}function E(d){let l=e.snap,g=l?.models.filter((r)=>r.kind==="base_bf16")||[];if(!e.qSource&&g[0])e.qSource=g[0].path;if(e.qMoe=ot,!A&&l)e.qThreads=Math.max(1,l.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0))),e.qGpu=(l.hardware.vram_total_gb||0)-(l.hardware.vram_used_gb||0)>0;let u=()=>g.find((r)=>r.path===e.qSource)||g[0],m=()=>{let r=u();if(C){let c=document.getElementById("q-out");if(c)e.qOut=c.value.trim();if(e.qOut)return e.qOut}return dt(r,e.preflight,e.qMode)},y=()=>{let r=document.getElementById("q-desired-ctx");if(!r)return;r.addEventListener("input",(c)=>{let v=e.preflight,b=v?.native_max_context||0;if(!v||b<=0)return;let h=T(parseInt(c.target.value,10)||0,0,b);e.qDesiredCtx=h;let _=h/b*100,M=v.max_context||0,w=h>M&&M>0,q=document.getElementById("q-desired-ctx-fill");if(q)q.style.width=`${_.toFixed(2)}%`,q.classList.toggle("warn",w);let B=document.getElementById("q-desired-ctx-val");if(B)B.textContent=h>0?`${I(h)} tok (...)`:"0 tok (+0.00 GiB KV)",B.classList.toggle("warn",w);i()},{signal:d})},x=()=>{let r=document.getElementById("btn-calibrate-gpu");if(!r)return;r.addEventListener("click",async()=>{if(U)return;U=!0,H="";let c=document.getElementById("q-speed-slot");if(c)c.innerHTML=z(e.preflight,l?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),U=!1,i()}catch(v){if(U=!1,H=v.message||"GPU calibration failed.",c)c.innerHTML=z(e.preflight,l?.hardware.gpu_name||""),x()}},{signal:d})};x(),y();let G=()=>{let r=e.preflight,c=l?.hardware.vram_total_gb||0,v=document.getElementById("q-preflight-slot");if(v)v.innerHTML=mt();let b=document.getElementById("q-vram-bar-slot");if(b)b.innerHTML=lt(r,c);let h=document.getElementById("q-speed-slot");if(h)h.innerHTML=z(r,l?.hardware.gpu_name||""),x();let _=document.getElementById("q-desired-ctx-slot"),M=document.getElementById("q-desired-ctx");if(_&&document.activeElement!==M)_.innerHTML=ct(r,c),y();else if(r&&M){let D=document.getElementById("q-desired-ctx-val"),nt=r.desired_context??e.qDesiredCtx,pt=r.desired_kv_gb??0;if(D)D.textContent=nt>0?`${I(nt)} tok (+${pt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let w=document.getElementById("q-dist-slot");if(w)w.innerHTML=ut(r);let q=document.getElementById("q-ctx-disk-slot");if(q)q.innerHTML=gt(r);if(!r||!l)return;let B=r.min_gpu_gb??8,S=r.max_gpu_gb??16,O=r.gpu_weights_gb??r.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<B-0.0001||e.qTargetGib>S+0.0001)e.qTargetGib=T(O,B,S);let R=document.getElementById("q-target-gib"),p=rt(e.qTargetGib,B,S);if(R){if(R.disabled=S<=B,document.activeElement!==R)R.value=String(p)}let K=p/L*100,V=document.getElementById("q-target-gib-fill");if(V)V.style.width=`${K.toFixed(2)}%`;let j=document.getElementById("q-target-gib-val");if(j)j.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(r.avg_bpw??0).toFixed(2)} bpw | ${(r.avg_dense_bpw??0).toFixed(1)}b dense)`;let J=document.getElementById("q-min-lbl");if(J)J.textContent=`${B.toFixed(2)} GiB${r.min_avg_bpw?` (${r.min_avg_bpw.toFixed(2)} bpw)`:""}`;let X=document.getElementById("q-max-lbl");if(X)X.textContent=`${S.toFixed(2)} GiB${r.max_avg_bpw?` (${r.max_avg_bpw.toFixed(2)} bpw)`:""}`;let N=l.hardware.disk_free_gb||0,Z=document.getElementById("q-rate-summary");if(Z)Z.textContent=`${(r.avg_bpw??0).toFixed(2)} bpw eff`;let Y=document.getElementById("q-ctx-chip");if(Y)Y.textContent=r.max_context?`fits ${I(r.max_context)} / ${I(r.native_max_context||r.max_context)} native`:"";let W=m();if(!C){e.qOut=W;let D=document.getElementById("q-out-auto");if(D)D.textContent=W,D.title=W}let tt=document.getElementById("q-prev-gpu");if(tt)tt.textContent=`${O.toFixed(2)} GiB`;let et=document.getElementById("q-prev-out");if(et)et.textContent=`${r.est_output_gb.toFixed(2)} GiB`;let at=document.getElementById("q-prev-disk");if(at)at.textContent=`${Math.max(0,N-r.est_output_gb).toFixed(1)} GiB free`;let st=document.getElementById("btn-start-quant");if(st)st.disabled=g.length===0||N>0&&r.est_output_gb>N},P=(r,c,v,b,h,_=!1)=>{let M=document.getElementById(`${r}-fill`),w=document.getElementById(`${r}-val`),q=T((c-v)/Math.max(0.05,b-v)*100,0,100);if(M)M.style.width=`${q.toFixed(2)}%`,M.classList.toggle("warn",_);if(w)w.textContent=h,w.classList.toggle("warn",_)};if(document.getElementById("q-source")?.addEventListener("change",(r)=>{e.qSource=r.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,Q="",i(),s()},{signal:d}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(C=!C,C&&!e.qOut)e.qOut=m();s()},{signal:d}),document.getElementById("q-target-gib")?.addEventListener("input",(r)=>{let c=e.preflight;if(!c)return;let v=c.min_gpu_gb??8,b=c.max_gpu_gb??16,h=T(parseInt(r.target.value,10)||0,0,L);e.qTargetGib=$t(h,v,b);let _=h/L,M=_*100,w=document.getElementById("q-target-gib-fill");if(w)w.style.width=`${M.toFixed(2)}%`;let q=document.getElementById("q-target-gib-val");if(q){let B=c.min_avg_bpw!==void 0&&c.max_avg_bpw!==void 0?c.min_avg_bpw+_*(c.max_avg_bpw-c.min_avg_bpw):c.avg_bpw;q.textContent=B!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${B.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:d}),document.querySelectorAll("[data-qmode]").forEach((r)=>{r.addEventListener("click",()=>{e.qMode=r.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((c)=>c.classList.toggle("active",c===r)),i()},{signal:d})}),document.querySelectorAll("[data-qalloc]").forEach((r)=>{r.addEventListener("click",()=>{let c=r.dataset.qalloc==="manual";if(c===A)return;if(A=c,!A&&l)e.qThreads=Math.max(1,l.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0))),e.qGpu=(l.hardware.vram_total_gb||0)-(l.hardware.vram_used_gb||0)>0,i();s()},{signal:d})}),document.getElementById("q-threads")?.addEventListener("input",(r)=>{if(!l)return;let c=Math.max(1,l.hardware.cpu_cores||1);e.qThreads=T(parseInt(r.target.value,10)||1,1,c),P("q-threads",e.qThreads,1,c,`${e.qThreads}`),i()},{signal:d}),document.getElementById("q-ram")?.addEventListener("input",(r)=>{if(!l)return;let c=Math.max(1,Math.ceil(l.hardware.ram_total_gb||1)),v=Math.max(0,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0)));e.qMaxRam=T(parseFloat(r.target.value)||1,1,c),P("q-ram",e.qMaxRam,1,c,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>v),i()},{signal:d}),document.getElementById("q-gpu")?.addEventListener("change",(r)=>{e.qGpu=r.target.checked,i()},{signal:d}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:d}),window.addEventListener("water:preflight",G,{signal:d}),e.qSource){let r=m();if(!C)e.qOut=r;let c=qt(r);if(c!==Q&&!e.preflight)Q=c,i()}let f=async(r=!1)=>{let c=m();e.qOut=c;let v=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:c,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:v,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:r})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(b){if(b.busy&&b.lease?.state==="serving"&&!r)e.confirmModal={title:"Unload serving model",body:`Unload ${b.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await f(!0)}},s();else e.quantErr=b.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>f(!1),{signal:d}),document.querySelectorAll("[data-jact]").forEach((r)=>{r.addEventListener("click",async()=>{let c=r.dataset.jact,v=r.dataset.jid,b=async(h=!1)=>{try{await a(`/api/v1/jobs/${v}/${c}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:h})}),e.quantErr="",await n()}catch(_){if(c==="resume"&&_.busy&&_.lease?.state==="serving"&&!h)e.confirmModal={title:"Unload serving model",body:`Unload ${_.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await b(!0)}},s();else e.quantErr=_.message,s()}};await b(!1)},{signal:d})}),document.querySelectorAll("[data-janalyze]").forEach((r)=>{r.addEventListener("click",()=>{let c=r.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(c)}`},{signal:d})})}
export{k,E};

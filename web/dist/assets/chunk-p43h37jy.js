import{t,o,F,e,s,a,n,i}from"/assets/chunk-vp0edpjn.js";var ot=3,R=1000;function bt(d){if(d?.supported_dense_rates&&d.supported_dense_rates.length>0)return[...d.supported_dense_rates].sort((r,g)=>r-g).map((r)=>r.toFixed(1));if(d?.rate_gib)return Object.keys(d.rate_gib).sort((r,g)=>parseFloat(r)-parseFloat(g));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var S=!1,D=!1,Q="",O=!1,H="";function T(d,r,g){return Math.max(r,Math.min(g,d))}function vt(d,r){if(r&&((r.moe_gb??0)>0||(r.moe_frac??0)>0))return"moe";if(!d)return"dense";if(d.kind==="water_drafter")return"drafter";let g=`${d.model_type||""} ${d.arch||""} ${d.name||""}`.toLowerCase();if(g.includes("draft")||g.includes("mtp"))return"drafter";if(g.includes("moe"))return"moe";return"dense"}function C(d){if(d>=1048576)return"1M";if(d>=1024)return`${Math.round(d/1024)}K`;return String(d)}function dt(d,r,g){if(!d)return"Water-Quant";let m=(d.name.includes("/")?d.name.split("/").pop()||d.name:d.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),x=r?.avg_bpw??r?.avg_dense_bpw??e.qDense,y=g==="two_sided"?"-2s":"";return`${m}-Water-${x.toFixed(1)}bpw${y}`}function qt(d){let r=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${d}|${r}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function rt(d,r,g){let c=g-r;if(c<=0.000001)return R;return Math.round(T((d-r)/c,0,1)*R)}function $t(d,r,g){if(d<=0)return r;if(d>=R)return g;return r+d/R*(g-r)}function lt(d,r){let g=d?.gpu_weights_gb??null,c=d?.runtime_overhead_gb??0,m=d?.headroom_gb??0,x=d?.desired_kv_gb??0,y=d?.desired_context??0,M=d?.runtime_vram_gb??(g!==null?g+c+x:null),P=d?.dense_gb!==void 0?d.dense_gb:d?.rate_gib?Object.values(d.rate_gib).reduce((q,G)=>q+(G||0),0):0,B=d?.moe_gb||0,l=d?.moe_rate_used??ot,u=d?.embed_gb||0,v=d?.other_gpu_gb||0,b=M!==null?M+m:null,h=Math.max(r,b??1,1),f=b!==null&&r>0&&b>r,_=b!==null&&r>0?Math.max(0,r-b):0,w=[{key:"dense",label:"Dense",val:P,cls:"seg-dense"},{key:"moe",label:`MoE ${l.toFixed(1)}b`,val:B,cls:"seg-moe"},{key:"embed",label:"Embed BF16",val:u,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:v,cls:"seg-other"},{key:"cuda",label:"CUDA",val:c,cls:"seg-cuda"},{key:"kv",label:y>0?`KV (${C(y)})`:"KV",val:x,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:m,cls:"seg-headroom"}].filter((q)=>q.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-big-stats mono">
        <span class="q-big-val ${f?"err":""}">${M!==null?`${M.toFixed(2)} GiB`:"..."}</span>
        <span class="q-big-sub muted">${r>0?`of ${r.toFixed(0)} GiB GPU VRAM${m>0?` (+${m.toFixed(1)}G headroom)`:""}`:""}</span>
      </div>
      <div class="q-stack-bar ${f?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${w.map((q)=>`<div class="q-stack-seg ${q.cls}" style="width:${(q.val/h*100).toFixed(2)}%;" title="${q.label}: ${q.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${w.map((q)=>`<span class="q-dist-item"><span class="q-dist-swatch ${q.cls}"></span>${q.label}: <strong>${q.val.toFixed(2)}G</strong></span>`).join("")}
        ${r>0&&b!==null?`<span class="q-dist-item ${f?"err":""}"><span class="q-dist-swatch seg-free"></span>${f?`Over VRAM: <strong>+${(b-r).toFixed(2)}G</strong>`:`Free for KV: <strong>${_.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function ct(d,r){let g=d?.native_max_context||0;if(!d||g<=0)return"";let c=d.max_context||0,m=g>=262144?4096:1024,x=T(e.qDesiredCtx,0,g),y=x/g*100,M=T(c/g*100,0,100),P=x>c&&c>0,B=d.desired_kv_gb??0,l=x>0?`${C(x)} tok (+${B.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Desired Context Window ${o("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. The marker shows the maximum context that fits in remaining GPU VRAM.")}</label>
        <span class="mono q-rail-readout ${P?"warn":""}" id="q-desired-ctx-val">${t(l)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${c>0?`<div class="q-rail-safe" style="width:${M.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${P?"warn":""}" id="q-desired-ctx-fill" style="width:${y.toFixed(2)}%;"></div>
          ${c>0?`<span class="q-rail-stop" style="left:${M.toFixed(2)}%;" title="Max fittable on ${r.toFixed(0)} GiB GPU: ${c.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${g}" step="${m}" value="${x}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>0</span>
        ${c>0?`<span class="q-safe-tag">fits ${C(c)} on ${r.toFixed(0)}G</span>`:""}
        <span>${C(g)} native</span>
      </div>
    </div>`}function ut(d){if(!d||!d.rate_counts||!d.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let r=bt(d),g=r.reduce((m,x)=>m+(d.rate_counts?.[x]||0),0);if(g<=0)return"";let c=r.map((m)=>{let x=d.rate_counts?.[m]||0,y=d.rate_gib?.[m]||0,M=x/g*100;return{r:m,cnt:x,gib:y,pct:M}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${o("Optimal per-fusion-group bit allocation solved by bisection on a single Lagrange multiplier (Water/Allocation/Lagrangian.lean & EnergyDensity.lean). Higher energy-density blocks automatically receive more bits.")}</span>
        <span>avg <strong>${(d.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${c.filter((m)=>m.cnt>0).map((m)=>`<div class="q-dist-seg r-${m.r.replace(".","")}" style="width:${m.pct.toFixed(2)}%;" title="${m.r} bpw: ${m.cnt} tensors (${m.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${c.map((m)=>`<span class="q-dist-item ${m.cnt===0?"empty":""}"><span class="q-dist-swatch r-${m.r.replace(".","")}"></span>${m.r==="16.0"?"16b BF16":`${m.r}b`}: <strong>${m.cnt}</strong> <span class="muted">(${m.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function gt(d){if(!d)return"";let r=d.native_max_context||0,g=d.bf16_max_context||0,c=d.bf16_kv_gb||0,m=d.k4v2_max_context||0,x=d.k4v2_kv_gb||0,y=Boolean(d.supports_quant_kv),M=d.max_context||0,P=r>0?T(g/r*100,0,100):0,B=y&&r>0&&m>g?T((m-g)/r*100,0,100-P):0,l=r>0?Math.round(M/r*100):0,u=r>0?`
      <div class="q-dist-block">
        <div class="q-dist-head mono">
          <span>CONTEXT FIT ${o("Maximum sequence length that fits in remaining GPU VRAM after weights and CUDA overhead, compared against the model's native context ceiling.")}</span>
          <span><strong>${M.toLocaleString()}</strong> / ${r.toLocaleString()} tok (${l}%)</span>
        </div>
        <div class="q-stack-bar" aria-label="Context fit against native max">
          ${P>0?`<div class="q-stack-seg seg-ctx-bf16" style="width:${P.toFixed(2)}%;" title="BF16 KV: ${g.toLocaleString()} tok (${c.toFixed(2)} GiB)"></div>`:""}
          ${B>0?`<div class="q-stack-seg seg-ctx-k4v2" style="width:${B.toFixed(2)}%;" title="Water K4V2 Packed: ${m.toLocaleString()} tok (${x.toFixed(2)} GiB)"></div>`:""}
        </div>
        <div class="q-dist-legend mono">
          <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${C(g)}</strong> <span class="muted">(${c.toFixed(2)}G)</span></span>
          ${y?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${C(m)}</strong> <span class="muted">(${x.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
          <span class="q-dist-item muted">Native Max: <strong>${C(r)}</strong></span>
        </div>
      </div>`:"",v=d.est_output_gb||0,b=d.gpu_weights_gb??v,h=d.vision_gb||0,f=d.cpu_table_gb||0,_=d.source_size_gb||0,w=_>0?Math.max(0,Math.round((1-v/_)*100)):0,q=Math.max(v,0.01),G=[{label:"GPU Weights",val:b,cls:"seg-dense"},{label:"Vision (on-demand)",val:h,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:f,cls:"seg-cpu"}].filter((I)=>I.val>0.005),L=`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${v.toFixed(2)} GiB</strong>${_>0?` <span class="muted">(${w}% smaller than ${_.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${G.map((I)=>`<div class="q-stack-seg ${I.cls}" style="width:${(I.val/q*100).toFixed(2)}%;" title="${I.label}: ${I.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${G.map((I)=>`<span class="q-dist-item"><span class="q-dist-swatch ${I.cls}"></span>${I.label}: <strong>${I.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`;return u+L}function z(d,r){if(!d)return"";if(O)return`
      <div class="q-budget-line mono">
        <span class="q-budget-k">EST. DECODE SPEED</span>
        <span class="q-budget-v muted">Measuring HBM &amp; Water kernels on ${t(r||"GPU")}...</span>
      </div>`;if(d.hw_calibrated&&d.est_tok_s!==void 0){let g=d.speedup_vs_bf16!==void 0?`${d.speedup_vs_bf16.toFixed(2)}x vs BF16`:"",c=d.hbm_bw_gbs!==void 0?`${d.hbm_bw_gbs.toFixed(0)} GB/s HBM`:"";return`
      <div class="q-budget-line mono">
        <span class="q-budget-k">EST. DECODE SPEED ${o("Single-user greedy decode estimate from measured HBM bandwidth and synthesized Water CUDA kernels on this GPU (cached in ~/.cache/ohrats-water/hw_bench.json). Updates live with weight budget and desired context.")}</span>
        <span class="q-budget-v">
          <strong class="q-accent-txt">~${d.est_tok_s.toFixed(1)} tok/s</strong>
          ${g?`<span class="muted">|</span> <strong>${t(g)}</strong>`:""}
          ${c?`<span class="muted">| ${t(c)}</span>`:""}
          <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
        </span>
      </div>
      ${H?`<div class="inline-msg err">${t(H)}</div>`:""}`}return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${o("Run a ~2s micro-benchmark of HBM and Water synthesized CUDA kernels on this GPU (no model weights loaded) to predict decode tok/s and speedup vs BF16.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${t(r||"GPU")}</span>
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
    ${d.warnings.length>0?`<div class="inline-msg ${d.severity==="critical"?"err":"warn"}">${d.warnings.map((r)=>`<div>${t(r)}</div>`).join("")}</div>`:""}`}function it(d,r,g,c,m,x,y,M,P,B=!1){let l=Math.max(1,m-c),u=T(g,c,m),v=(u-c)/l*100,b=y!==void 0&&y>=c&&y<=m,h=b?(y-c)/l*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${d}">${r}</label>
        <span class="mono q-rail-readout ${B?"warn":""}" id="${d}-val">${t(x)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${b?`<div class="q-rail-safe" style="width:${h.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${B?"warn":""}" id="${d}-fill" style="width:${v.toFixed(2)}%;"></div>
          ${b?`<span class="q-rail-stop" style="left:${h.toFixed(2)}%;" title="${t(M||"")}"></span>`:""}
        </div>
        <input id="${d}" class="q-range" type="range" min="${c}" max="${m}" step="1" value="${Math.round(u)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${c}</span>
        ${b&&P?`<span class="q-safe-tag">${t(P)}</span>`:""}
        <span>${m}</span>
      </div>
    </div>`}function k(){let d=e.snap;if(!d)return'<div class="muted mono">Loading...</div>';let r=d.models.filter((p)=>p.kind==="base_bf16"),g=r.find((p)=>p.path===e.qSource)||r[0],c=e.preflight,m=vt(g,c),x=g?.size_gb||0,y=dt(g,c,e.qMode),M=S&&e.qOut?e.qOut:y,P=d.models.some((p)=>p.name.toLowerCase()===M.toLowerCase()),B=Math.max(1,d.hardware.cpu_cores||1),l=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),u=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),v=d.hardware.vram_total_gb||0,b=Math.max(0,v-(d.hardware.vram_used_gb||0)),h=d.hardware.disk_free_gb||0,f=c?.gpu_weights_gb??null,_=c?.est_output_gb??null,w=c?.min_gpu_gb??8,q=c?.max_gpu_gb??16,G=e.qTargetGib!==null?T(e.qTargetGib,w,q):f??w+0.75*Math.max(0.01,q-w),L=rt(G,w,q),I=L/R*100,A=_!==null&&h>0&&_>h?_-h:0;return`
    <div class="quant-split">
      <div class="q-form-col">
        <div class="q-bay">
          <div class="q-source-head">
            <label for="q-source">Source Chassis (BF16 / FP16) ${o("Packs directly from full-precision base weights. Tensor roles (embeddings, PLE CPU tables, vision towers, routers, MoE experts, dense linears) are parsed directly from safetensors headers.")}</label>
            <span class="q-arch-badge mono ${m}">${m.toUpperCase()}</span>
          </div>
          ${r.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source">
                  ${r.map((p)=>`<option value="${t(p.path)}" ${p.path===g?.path?"selected":""}>${t(p.name)} (${p.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
          <div class="q-out-bar">
            <div class="q-out-meta">
              <span class="q-out-k mono">OUTPUT</span>
              ${S?`<input id="q-out" type="text" class="q-out-input mono" value="${t(M)}" placeholder="${t(y)}" />`:`<span id="q-out-auto" class="mono q-out-val" title="${t(M)}">${t(M)}</span>`}
            </div>
            <div class="q-out-actions">
              ${P?'<span class="q-exists-tag mono">EXISTS</span>':""}
              <button type="button" class="text-action" id="q-toggle-out">${S?"Auto":"Edit"}</button>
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
              ${c&&c.max_context?`fits ${C(c.max_context)} / ${C(c.native_max_context||c.max_context)} native`:""}
            </span>
          </div>

          <div id="q-vram-bar-slot">${lt(c,v)}</div>

          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${o("Drag smoothly across the model's exact packable GPU weight range. Water solves Everett's single-multiplier Lagrangian across vertical-fusion groups to hit your exact byte budget with minimum distortion. Effective bpw counts all GPU-resident weights (quantized + BF16 embeddings/routers/norms + scales/padding).")}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${G.toFixed(2)} GiB${c?` (${(c.avg_bpw??0).toFixed(2)} bpw | ${(c.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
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
                max="${R}"
                step="1"
                value="${L}"
                ${!c||q<=w?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${w.toFixed(2)} GiB${c?.min_avg_bpw?` (${c.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${q.toFixed(2)} GiB${c?.max_avg_bpw?` (${c.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${ct(c,v)}</div>
          <div id="q-speed-slot">${z(c,d.hardware.gpu_name)}</div>

          <div id="q-dist-slot">${ut(c)}</div>
          <div id="q-ctx-disk-slot">${gt(c)}</div>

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
              <span class="mono muted q-alloc-summary">${D?"Manual override":`Auto (${B} cores | ${u} GiB RAM free | ${b.toFixed(1)} GiB VRAM free)`}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Packing resource allocation">
              <button type="button" class="seg-btn ${!D?"active":""}" data-qalloc="auto">Auto</button>
              <button type="button" class="seg-btn ${D?"active":""}" data-qalloc="manual">Manual</button>
            </div>
          </div>

          ${D?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${it("q-threads","CPU Threads",T(e.qThreads,1,B),1,B,`${Math.round(T(e.qThreads,1,B))}`)}
                    ${it("q-ram","RAM Cap",T(e.qMaxRam,1,l),1,l,`${Math.round(T(e.qMaxRam,1,l))} GiB`,u,`Free RAM: ${u} GiB`,`free ${u} GiB`,e.qMaxRam>u)}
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
          <button class="or-button" id="btn-start-quant" ${r.length===0||A>0?"disabled":""}>Start Pack</button>
          ${A>0?`<span class="inline-msg err">Insufficient disk: short ${A.toFixed(2)} GiB</span>`:""}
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
                  <strong>${x.toFixed(2)} GiB BF16</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">GPU WEIGHTS</span>
                  <strong class="q-accent-txt" id="q-prev-gpu">${f!==null?`${f.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">DISK PACKED</span>
                  <strong id="q-prev-out">${_!==null?`${_.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-linked-divider"></div>
                <div class="q-preview-row">
                  <span class="muted">DISK AFTER</span>
                  <strong id="q-prev-disk">${_!==null?`${Math.max(0,h-_).toFixed(1)} GiB free`:`${h.toFixed(1)} GiB free`}</strong>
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
  `}function E(d){let r=e.snap,g=r?.models.filter((l)=>l.kind==="base_bf16")||[];if(!e.qSource&&g[0])e.qSource=g[0].path;if(e.qMoe=ot,!D&&r)e.qThreads=Math.max(1,r.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((r.hardware.ram_total_gb||0)-(r.hardware.ram_used_gb||0))),e.qGpu=(r.hardware.vram_total_gb||0)-(r.hardware.vram_used_gb||0)>0;let c=()=>g.find((l)=>l.path===e.qSource)||g[0],m=()=>{let l=c();if(S){let u=document.getElementById("q-out");if(u)e.qOut=u.value.trim();if(e.qOut)return e.qOut}return dt(l,e.preflight,e.qMode)},x=()=>{let l=document.getElementById("q-desired-ctx");if(!l)return;l.addEventListener("input",(u)=>{let v=e.preflight,b=v?.native_max_context||0;if(!v||b<=0)return;let h=T(parseInt(u.target.value,10)||0,0,b);e.qDesiredCtx=h;let f=h/b*100,_=v.max_context||0,w=h>_&&_>0,q=document.getElementById("q-desired-ctx-fill");if(q)q.style.width=`${f.toFixed(2)}%`,q.classList.toggle("warn",w);let G=document.getElementById("q-desired-ctx-val");if(G)G.textContent=h>0?`${C(h)} tok (...)`:"0 tok (+0.00 GiB KV)",G.classList.toggle("warn",w);i()},{signal:d})},y=()=>{let l=document.getElementById("btn-calibrate-gpu");if(!l)return;l.addEventListener("click",async()=>{if(O)return;O=!0,H="";let u=document.getElementById("q-speed-slot");if(u)u.innerHTML=z(e.preflight,r?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),O=!1,i()}catch(v){if(O=!1,H=v.message||"GPU calibration failed.",u)u.innerHTML=z(e.preflight,r?.hardware.gpu_name||""),y()}},{signal:d})};y(),x();let M=()=>{let l=e.preflight,u=r?.hardware.vram_total_gb||0,v=document.getElementById("q-preflight-slot");if(v)v.innerHTML=mt();let b=document.getElementById("q-vram-bar-slot");if(b)b.innerHTML=lt(l,u);let h=document.getElementById("q-speed-slot");if(h)h.innerHTML=z(l,r?.hardware.gpu_name||""),y();let f=document.getElementById("q-desired-ctx-slot"),_=document.getElementById("q-desired-ctx");if(f&&document.activeElement!==_)f.innerHTML=ct(l,u),x();else if(l&&_){let U=document.getElementById("q-desired-ctx-val"),nt=l.desired_context??e.qDesiredCtx,pt=l.desired_kv_gb??0;if(U)U.textContent=nt>0?`${C(nt)} tok (+${pt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let w=document.getElementById("q-dist-slot");if(w)w.innerHTML=ut(l);let q=document.getElementById("q-ctx-disk-slot");if(q)q.innerHTML=gt(l);if(!l||!r)return;let G=l.min_gpu_gb??8,L=l.max_gpu_gb??16,I=l.gpu_weights_gb??l.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<G-0.0001||e.qTargetGib>L+0.0001)e.qTargetGib=T(I,G,L);let A=document.getElementById("q-target-gib"),p=rt(e.qTargetGib,G,L);if(A){if(A.disabled=L<=G,document.activeElement!==A)A.value=String(p)}let K=p/R*100,V=document.getElementById("q-target-gib-fill");if(V)V.style.width=`${K.toFixed(2)}%`;let j=document.getElementById("q-target-gib-val");if(j)j.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(l.avg_bpw??0).toFixed(2)} bpw | ${(l.avg_dense_bpw??0).toFixed(1)}b dense)`;let J=document.getElementById("q-min-lbl");if(J)J.textContent=`${G.toFixed(2)} GiB${l.min_avg_bpw?` (${l.min_avg_bpw.toFixed(2)} bpw)`:""}`;let X=document.getElementById("q-max-lbl");if(X)X.textContent=`${L.toFixed(2)} GiB${l.max_avg_bpw?` (${l.max_avg_bpw.toFixed(2)} bpw)`:""}`;let N=r.hardware.disk_free_gb||0,Z=document.getElementById("q-rate-summary");if(Z)Z.textContent=`${(l.avg_bpw??0).toFixed(2)} bpw eff`;let Y=document.getElementById("q-ctx-chip");if(Y)Y.textContent=l.max_context?`fits ${C(l.max_context)} / ${C(l.native_max_context||l.max_context)} native`:"";let W=m();if(!S){e.qOut=W;let U=document.getElementById("q-out-auto");if(U)U.textContent=W,U.title=W}let tt=document.getElementById("q-prev-gpu");if(tt)tt.textContent=`${I.toFixed(2)} GiB`;let et=document.getElementById("q-prev-out");if(et)et.textContent=`${l.est_output_gb.toFixed(2)} GiB`;let at=document.getElementById("q-prev-disk");if(at)at.textContent=`${Math.max(0,N-l.est_output_gb).toFixed(1)} GiB free`;let st=document.getElementById("btn-start-quant");if(st)st.disabled=g.length===0||N>0&&l.est_output_gb>N},P=(l,u,v,b,h,f=!1)=>{let _=document.getElementById(`${l}-fill`),w=document.getElementById(`${l}-val`),q=T((u-v)/Math.max(0.05,b-v)*100,0,100);if(_)_.style.width=`${q.toFixed(2)}%`,_.classList.toggle("warn",f);if(w)w.textContent=h,w.classList.toggle("warn",f)};if(document.getElementById("q-source")?.addEventListener("change",(l)=>{e.qSource=l.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,Q="",i(),s()},{signal:d}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(S=!S,S&&!e.qOut)e.qOut=m();s()},{signal:d}),document.getElementById("q-target-gib")?.addEventListener("input",(l)=>{let u=e.preflight;if(!u)return;let v=u.min_gpu_gb??8,b=u.max_gpu_gb??16,h=T(parseInt(l.target.value,10)||0,0,R);e.qTargetGib=$t(h,v,b);let f=h/R,_=f*100,w=document.getElementById("q-target-gib-fill");if(w)w.style.width=`${_.toFixed(2)}%`;let q=document.getElementById("q-target-gib-val");if(q){let G=u.min_avg_bpw!==void 0&&u.max_avg_bpw!==void 0?u.min_avg_bpw+f*(u.max_avg_bpw-u.min_avg_bpw):u.avg_bpw;q.textContent=G!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${G.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:d}),document.querySelectorAll("[data-qmode]").forEach((l)=>{l.addEventListener("click",()=>{e.qMode=l.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((u)=>u.classList.toggle("active",u===l)),i()},{signal:d})}),document.querySelectorAll("[data-qalloc]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.qalloc==="manual";if(u===D)return;if(D=u,!D&&r)e.qThreads=Math.max(1,r.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((r.hardware.ram_total_gb||0)-(r.hardware.ram_used_gb||0))),e.qGpu=(r.hardware.vram_total_gb||0)-(r.hardware.vram_used_gb||0)>0,i();s()},{signal:d})}),document.getElementById("q-threads")?.addEventListener("input",(l)=>{if(!r)return;let u=Math.max(1,r.hardware.cpu_cores||1);e.qThreads=T(parseInt(l.target.value,10)||1,1,u),P("q-threads",e.qThreads,1,u,`${e.qThreads}`),i()},{signal:d}),document.getElementById("q-ram")?.addEventListener("input",(l)=>{if(!r)return;let u=Math.max(1,Math.ceil(r.hardware.ram_total_gb||1)),v=Math.max(0,Math.floor((r.hardware.ram_total_gb||0)-(r.hardware.ram_used_gb||0)));e.qMaxRam=T(parseFloat(l.target.value)||1,1,u),P("q-ram",e.qMaxRam,1,u,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>v),i()},{signal:d}),document.getElementById("q-gpu")?.addEventListener("change",(l)=>{e.qGpu=l.target.checked,i()},{signal:d}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:d}),window.addEventListener("water:preflight",M,{signal:d}),e.qSource){let l=m();if(!S)e.qOut=l;let u=qt(l);if(u!==Q&&!e.preflight)Q=u,i()}let B=async(l=!1)=>{let u=m();e.qOut=u;let v=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:u,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:v,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:l})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(b){if(b.busy&&b.lease?.state==="serving"&&!l)e.confirmModal={title:"Unload serving model",body:`Unload ${b.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await B(!0)}},s();else e.quantErr=b.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>B(!1),{signal:d}),document.querySelectorAll("[data-jact]").forEach((l)=>{l.addEventListener("click",async()=>{let u=l.dataset.jact,v=l.dataset.jid,b=async(h=!1)=>{try{await a(`/api/v1/jobs/${v}/${u}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:h})}),e.quantErr="",await n()}catch(f){if(u==="resume"&&f.busy&&f.lease?.state==="serving"&&!h)e.confirmModal={title:"Unload serving model",body:`Unload ${f.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await b(!0)}},s();else e.quantErr=f.message,s()}};await b(!1)},{signal:d})}),document.querySelectorAll("[data-janalyze]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(u)}`},{signal:d})})}
export{k,E};

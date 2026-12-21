import{t,o,C,e,s,a,n,i}from"/assets/chunk-8jbvc537.js";var ot=3,A=1000;function bt(r){if(r?.supported_dense_rates&&r.supported_dense_rates.length>0)return[...r.supported_dense_rates].sort((d,g)=>d-g).map((d)=>d.toFixed(1));if(r?.rate_gib)return Object.keys(r.rate_gib).sort((d,g)=>parseFloat(d)-parseFloat(g));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var R=!1,U=!1,Q="",V=!1,D="";function P(r,d,g){return Math.max(d,Math.min(g,r))}function vt(r,d){if(d?.is_drafter)return"drafter";if(d&&((d.moe_gb??0)>0||(d.moe_frac??0)>0))return"moe";if(!r)return"dense";if(r.kind==="water_drafter")return"drafter";let g=`${r.model_type||""} ${r.arch||""} ${r.name||""}`.toLowerCase();if(g.includes("draft")||g.includes("mtp")||g.includes("dflash")||g.includes("eagle")||g.includes("medusa"))return"drafter";if(g.includes("moe"))return"moe";return"dense"}function L(r){if(r>=1048576)return"1M";if(r>=1024)return`${Math.round(r/1024)}K`;return String(r)}function rt(r,d,g){if(!r)return"Water-Quant";let p=(r.name.includes("/")?r.name.split("/").pop()||r.name:r.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),M=d?.avg_bpw??d?.avg_dense_bpw??e.qDense,_=g==="two_sided"?"-2s":"";return`${p}-Water-${M.toFixed(1)}bpw${_}`}function $t(r){let d=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${r}|${d}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function dt(r,d,g){let c=g-d;if(c<=0.000001)return A;return Math.round(P((r-d)/c,0,1)*A)}function ht(r,d,g){if(r<=0)return d;if(r>=A)return g;return d+r/A*(g-d)}function lt(r,d){let g=r?.gpu_weights_gb??null,c=r?.runtime_overhead_gb??0,p=r?.headroom_gb??0,M=r?.desired_kv_gb??0,_=r?.desired_context??0,F=r?.runtime_vram_gb??(g!==null?g+c+M:null),G=r?.dense_gb!==void 0?r.dense_gb:r?.rate_gib?Object.values(r.rate_gib).reduce((h,T)=>h+(T||0),0):0,q=r?.moe_gb||0,l=r?.moe_rate_used??ot,u=r?.embed_gb||0,v=r?.other_gpu_gb||0,m=F!==null?F+p:null,x=Math.max(d,m??1,1),f=m!==null&&d>0&&m>d,w=m!==null&&d>0?Math.max(0,d-m):0,y=[{key:"dense",label:"Dense",val:G,cls:"seg-dense"},{key:"moe",label:`MoE ${l.toFixed(1)}b`,val:q,cls:"seg-moe"},{key:"embed",label:"Embed BF16",val:u,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:v,cls:"seg-other"},{key:"cuda",label:"CUDA",val:c,cls:"seg-cuda"},{key:"kv",label:_>0?`KV (${L(_)})`:"KV",val:M,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:p,cls:"seg-headroom"}].filter((h)=>h.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-big-stats mono">
        <span class="q-big-val ${f?"err":""}">${F!==null?r?.is_drafter?`+${F.toFixed(2)} GiB`:`${F.toFixed(2)} GiB`:"..."}</span>
        <span class="q-big-sub muted">${r?.is_drafter?`add-on drafter VRAM (shares target CUDA &amp; KV on ${d.toFixed(0)} GiB GPU)`:d>0?`of ${d.toFixed(0)} GiB GPU VRAM${p>0?` (+${p.toFixed(1)}G headroom)`:""}`:""}</span>
      </div>
      <div class="q-stack-bar ${f?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${y.map((h)=>`<div class="q-stack-seg ${h.cls}" style="width:${(h.val/x*100).toFixed(2)}%;" title="${h.label}: ${h.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${y.map((h)=>`<span class="q-dist-item"><span class="q-dist-swatch ${h.cls}"></span>${h.label}: <strong>${h.val.toFixed(2)}G</strong></span>`).join("")}
        ${d>0&&m!==null?`<span class="q-dist-item ${f?"err":""}"><span class="q-dist-swatch seg-free"></span>${f?`Over VRAM: <strong>+${(m-d).toFixed(2)}G</strong>`:`Free for KV: <strong>${w.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function ct(r,d){if(!r||r.is_drafter)return"";let g=r.native_max_context||0;if(g<=0)return"";let c=r.max_context||0,p=r.bf16_max_context||0,M=r.bf16_kv_gb||0,_=r.k4v2_max_context||0,F=r.k4v2_kv_gb||0,G=Boolean(r.supports_quant_kv),q=P(p/g*100,0,100),l=G&&_>p?P((_-p)/g*100,0,100-q):0,u=g>=262144?4096:1024,v=P(e.qDesiredCtx,0,g),m=v/g*100,x=P(c/g*100,0,100),f=v>c&&c>0,w=r.desired_kv_gb??0,y=Math.round(x),h=v>0?`${L(v)} tok (+${w.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${o("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${f?"warn":""}" id="q-desired-ctx-val">${t(h)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${q>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${q.toFixed(2)}%;"></div>`:""}
          ${l>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${q.toFixed(2)}%;width:${l.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${f?"warn":""}" id="q-desired-ctx-fill" style="width:${m.toFixed(2)}%;"></div>
          ${c>0?`<span class="q-rail-stop" style="left:${x.toFixed(2)}%;" title="Max fittable on ${d.toFixed(0)} GiB GPU: ${c.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${g}" step="${u}" value="${v}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${L(p)}</strong> <span class="muted">(${M.toFixed(2)}G)</span></span>
        ${G?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${L(_)}</strong> <span class="muted">(${F.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${c>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${L(c)} on ${d.toFixed(0)}G (${y}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${L(g)}</strong></span>
      </div>
    </div>`}function ut(r){if(!r||!r.rate_counts||!r.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let d=bt(r),g=d.reduce((p,M)=>p+(r.rate_counts?.[M]||0),0);if(g<=0)return"";let c=d.map((p)=>{let M=r.rate_counts?.[p]||0,_=r.rate_gib?.[p]||0,F=M/g*100;return{r:p,cnt:M,gib:_,pct:F}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${o("Optimal per-fusion-group bit allocation solved by bisection on a single Lagrange multiplier (Water/Allocation/Lagrangian.lean & EnergyDensity.lean). Higher energy-density blocks automatically receive more bits.")}</span>
        <span>avg <strong>${(r.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${c.filter((p)=>p.cnt>0).map((p)=>`<div class="q-dist-seg r-${p.r.replace(".","")}" style="width:${p.pct.toFixed(2)}%;" title="${p.r} bpw: ${p.cnt} tensors (${p.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${c.map((p)=>`<span class="q-dist-item ${p.cnt===0?"empty":""}"><span class="q-dist-swatch r-${p.r.replace(".","")}"></span>${p.r==="16.0"?"16b BF16":`${p.r}b`}: <strong>${p.cnt}</strong> <span class="muted">(${p.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function gt(r){if(!r)return"";let d=r.est_output_gb||0,g=r.gpu_weights_gb??d,c=r.vision_gb||0,p=r.cpu_table_gb||0,M=r.source_size_gb||0,_=M>0?Math.max(0,Math.round((1-d/M)*100)):0,F=Math.max(d,0.01),G=[{label:"GPU Weights",val:g,cls:"seg-dense"},{label:"Vision (on-demand)",val:c,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:p,cls:"seg-cpu"}].filter((q)=>q.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${d.toFixed(2)} GiB</strong>${M>0?` <span class="muted">(${_}% smaller than ${M.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${G.map((q)=>`<div class="q-stack-seg ${q.cls}" style="width:${(q.val/F*100).toFixed(2)}%;" title="${q.label}: ${q.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${G.map((q)=>`<span class="q-dist-item"><span class="q-dist-swatch ${q.cls}"></span>${q.label}: <strong>${q.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function qt(r){let d=r.speed_curve;if(!d||d.length<2)return"";let g=480,c=64,p=6,M=6,_=8,F=8,G=Math.min(...d.map((B)=>B.gpu_gb??0)),q=Math.max(...d.map((B)=>B.gpu_gb??0)),l=Math.max(0.0001,q-G),u=r.bf16_tok_s??0,v=d.map((B)=>B.tok_s??0);if(u>0)v.push(u);if(r.est_tok_s!==void 0)v.push(r.est_tok_s);let m=Math.max(0,Math.min(...v)*0.85),f=Math.max(m+1,Math.max(...v)*1.08)-m,w=(B)=>p+(B-G)/l*(g-p-M),y=(B)=>_+(1-(B-m)/f)*(c-_-F),h=d.map((B)=>`${w(B.gpu_gb??G).toFixed(1)},${y(B.tok_s??m).toFixed(1)}`).join(" "),T=`${w(d[0].gpu_gb??G).toFixed(1)},${c-F} ${h} ${w(d[d.length-1].gpu_gb??q).toFixed(1)},${c-F}`,S=w(r.gpu_weights_gb??G),H=y(r.est_tok_s??m),I=u>0?y(u):-1,b=Math.max(...d.map((B)=>B.tok_s??0)),O=Math.min(...d.map((B)=>B.tok_s??0));return`
    <div style="margin-top:6px;">
      <svg viewBox="0 0 ${g} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;border:1px solid var(--or-border-soft);background:transparent;" aria-label="Decode speed versus GPU weights">
        ${I>=_&&I<=c-F?`<line x1="${p}" y1="${I.toFixed(1)}" x2="${g-M}" y2="${I.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" />`:""}
        <polygon points="${T}" fill="var(--or-accent)" fill-opacity="0.10" />
        <polyline points="${h}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
        <line x1="${S.toFixed(1)}" y1="${_}" x2="${S.toFixed(1)}" y2="${c-F}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" />
        <circle cx="${S.toFixed(1)}" cy="${H.toFixed(1)}" r="3.5" fill="var(--or-accent)" stroke="var(--or-bg)" stroke-width="1.2" />
      </svg>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${b.toFixed(1)} tok/s (${G.toFixed(1)}G)</span>
        ${u>0?`<span class="muted">BF16 ref: ${u.toFixed(1)} tok/s</span>`:""}
        <span>${O.toFixed(1)} tok/s (${q.toFixed(1)}G)</span>
      </div>
    </div>`}function z(r,d){if(!r)return"";if(V)return`
      <div class="q-budget-line mono">
        <span class="q-budget-k">EST. DECODE SPEED</span>
        <span class="q-budget-v muted">Measuring HBM &amp; Water kernels on ${t(d||"GPU")}...</span>
      </div>`;if(r.hw_calibrated&&r.is_drafter&&r.draft_step_ms!==void 0){let g=r.speedup_vs_bf16!==void 0?`${r.speedup_vs_bf16.toFixed(2)}x vs BF16`:"",c=r.hbm_bw_gbs!==void 0?`${r.hbm_bw_gbs.toFixed(0)} GB/s HBM`:"";return`
      <div class="q-dist-block">
        <div class="q-budget-line mono">
          <span class="q-budget-k">EST. DRAFT STEP ${o("Estimated weight-read + layer latency per parallel speculative draft block on this GPU. Drafters run once per speculative round alongside a target model rather than standalone 1-token autoregressive decode.")}</span>
          <span class="q-budget-v">
            <strong class="q-accent-txt">~${r.draft_step_ms.toFixed(2)} ms / draft step</strong>
            ${g?`<span class="muted">|</span> <strong>${t(g)}</strong>`:""}
            ${c?`<span class="muted">| ${t(c)}</span>`:""}
            <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
          </span>
        </div>
        ${D?`<div class="inline-msg err">${t(D)}</div>`:""}
      </div>`}if(r.hw_calibrated&&r.est_tok_s!==void 0){let g=r.speedup_vs_bf16!==void 0?`${r.speedup_vs_bf16.toFixed(2)}x vs BF16`:"",c=r.hbm_bw_gbs!==void 0?`${r.hbm_bw_gbs.toFixed(0)} GB/s HBM`:"";return`
      <div class="q-dist-block">
        <div class="q-budget-line mono">
          <span class="q-budget-k">EST. DECODE SPEED ${o("Single-user greedy decode estimate from measured HBM bandwidth and synthesized Water CUDA kernels on this GPU (auto-calibrated on startup, cached in ~/.cache/ohrats-water/hw_bench.json). Updates live with weight budget and desired context.")}</span>
          <span class="q-budget-v">
            <strong class="q-accent-txt">~${r.est_tok_s.toFixed(1)} tok/s</strong>
            ${g?`<span class="muted">|</span> <strong>${t(g)}</strong>`:""}
            ${c?`<span class="muted">| ${t(c)}</span>`:""}
            <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
          </span>
        </div>
        ${qt(r)}
        ${D?`<div class="inline-msg err">${t(D)}</div>`:""}
      </div>`}return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${o("Automatically calibrates on server startup when the GPU is idle (~2s, zero model weights loaded), or click to measure now.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${t(d||"GPU")}</span>
        <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Calibrate GPU (~2s)</button>
      </span>
    </div>
    ${D?`<div class="inline-msg err">${t(D)}</div>`:""}`}function pt(){let r=e.preflight;if(!r)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">PACKING RIG EST.</span>
      <span class="q-budget-v">
        <strong>${r.est_peak_ram_gb.toFixed(1)} GiB RAM</strong>
        <span class="muted">+</span>
        <strong>${r.est_peak_vram_gb.toFixed(1)} GiB VRAM</strong>
        <span class="muted">|</span>
        <strong>~${r.est_duration_min.toFixed(0)} min</strong>
      </span>
    </div>
    ${r.warnings.length>0?`<div class="inline-msg ${r.severity==="critical"?"err":"warn"}">${r.warnings.map((d)=>`<div>${t(d)}</div>`).join("")}</div>`:""}`}function it(r,d,g,c,p,M,_,F,G,q=!1){let l=Math.max(1,p-c),u=P(g,c,p),v=(u-c)/l*100,m=_!==void 0&&_>=c&&_<=p,x=m?(_-c)/l*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${r}">${d}</label>
        <span class="mono q-rail-readout ${q?"warn":""}" id="${r}-val">${t(M)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${m?`<div class="q-rail-safe" style="width:${x.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${q?"warn":""}" id="${r}-fill" style="width:${v.toFixed(2)}%;"></div>
          ${m?`<span class="q-rail-stop" style="left:${x.toFixed(2)}%;" title="${t(F||"")}"></span>`:""}
        </div>
        <input id="${r}" class="q-range" type="range" min="${c}" max="${p}" step="1" value="${Math.round(u)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${c}</span>
        ${m&&G?`<span class="q-safe-tag">${t(G)}</span>`:""}
        <span>${p}</span>
      </div>
    </div>`}function k(){let r=e.snap;if(!r)return'<div class="muted mono">Loading...</div>';let d=r.models.filter((b)=>b.kind==="base_bf16"),g=d.find((b)=>b.path===e.qSource)||d[0],c=e.preflight,p=vt(g,c),M=g?.size_gb||0,_=rt(g,c,e.qMode),F=R&&e.qOut?e.qOut:_,G=r.models.some((b)=>b.name.toLowerCase()===F.toLowerCase()),q=Math.max(1,r.hardware.cpu_cores||1),l=Math.max(1,Math.ceil(r.hardware.ram_total_gb||1)),u=Math.max(0,Math.floor((r.hardware.ram_total_gb||0)-(r.hardware.ram_used_gb||0))),v=r.hardware.vram_total_gb||0,m=Math.max(0,v-(r.hardware.vram_used_gb||0)),x=r.hardware.disk_free_gb||0,f=c?.gpu_weights_gb??null,w=c?.est_output_gb??null,y=c?.min_gpu_gb??8,h=c?.max_gpu_gb??16,T=e.qTargetGib!==null?P(e.qTargetGib,y,h):f??y+0.75*Math.max(0.01,h-y),S=dt(T,y,h),H=S/A*100,I=w!==null&&x>0&&w>x?w-x:0;return`
    <div class="quant-split">
      <div class="q-form-col">
        <div class="q-bay">
          <div class="q-source-head">
            <label for="q-source">Source Chassis (BF16 / FP16) ${o("Packs directly from full-precision base weights. Tensor roles (embeddings, PLE CPU tables, vision towers, routers, MoE experts, dense linears) are parsed directly from safetensors headers.")}</label>
            <span class="q-arch-badge mono ${p}">${p.toUpperCase()}</span>
          </div>
          ${d.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source">
                  ${d.map((b)=>`<option value="${t(b.path)}" ${b.path===g?.path?"selected":""}>${t(b.name)} (${b.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
          <div class="q-out-bar">
            <div class="q-out-meta">
              <span class="q-out-k mono">OUTPUT</span>
              ${R?`<input id="q-out" type="text" class="q-out-input mono" value="${t(F)}" placeholder="${t(_)}" />`:`<span id="q-out-auto" class="mono q-out-val" title="${t(F)}">${t(F)}</span>`}
            </div>
            <div class="q-out-actions">
              ${G?'<span class="q-exists-tag mono">EXISTS</span>':""}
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
              ${c?.is_drafter?"speculative drafter (shares target KV)":c&&c.max_context?`fits ${L(c.max_context)} / ${L(c.native_max_context||c.max_context)} native`:""}
            </span>
          </div>

          <div id="q-vram-bar-slot">${lt(c,v)}</div>

          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${o("Drag smoothly across the model's exact packable GPU weight range. Water solves Everett's single-multiplier Lagrangian across vertical-fusion groups to hit your exact byte budget with minimum distortion. Effective bpw counts all GPU-resident weights (quantized + BF16 embeddings/routers/norms + scales/padding).")}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${T.toFixed(2)} GiB${c?` (${(c.avg_bpw??0).toFixed(2)} bpw | ${(c.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
            </div>
            <div class="q-rail-wrap">
              <div class="q-rail-track" aria-hidden="true">
                <div class="q-rail-fill" id="q-target-gib-fill" style="width:${H.toFixed(2)}%;"></div>
              </div>
              <input
                id="q-target-gib"
                class="q-range"
                type="range"
                min="0"
                max="${A}"
                step="1"
                value="${S}"
                ${!c||h<=y?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${y.toFixed(2)} GiB${c?.min_avg_bpw?` (${c.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${h.toFixed(2)} GiB${c?.max_avg_bpw?` (${c.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${ct(c,v)}</div>
          <div id="q-speed-slot">${z(c,r.hardware.gpu_name)}</div>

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
              <span class="mono muted q-alloc-summary">${U?"Manual override":`Auto (${q} cores | ${u} GiB RAM free | ${m.toFixed(1)} GiB VRAM free)`}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Packing resource allocation">
              <button type="button" class="seg-btn ${!U?"active":""}" data-qalloc="auto">Auto</button>
              <button type="button" class="seg-btn ${U?"active":""}" data-qalloc="manual">Manual</button>
            </div>
          </div>

          ${U?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${it("q-threads","CPU Threads",P(e.qThreads,1,q),1,q,`${Math.round(P(e.qThreads,1,q))}`)}
                    ${it("q-ram","RAM Cap",P(e.qMaxRam,1,l),1,l,`${Math.round(P(e.qMaxRam,1,l))} GiB`,u,`Free RAM: ${u} GiB`,`free ${u} GiB`,e.qMaxRam>u)}
                  </div>
                  <div class="q-accel-row">
                    <label class="q-accel-toggle">
                      <input id="q-gpu" type="checkbox" ${e.qGpu?"checked":""} />
                      <span>GPU acceleration</span>
                    </label>
                    <span class="mono muted q-accel-chip">${t(r.hardware.gpu_name)} | ${m.toFixed(1)} GiB free</span>
                  </div>
                </div>`:""}
        </div>

        <div id="q-preflight-slot" class="q-preflight-slot">${pt()}</div>

        <div class="q-actions-row">
          <button class="or-button" id="btn-start-quant" ${d.length===0||I>0?"disabled":""}>Start Pack</button>
          ${I>0?`<span class="inline-msg err">Insufficient disk: short ${I.toFixed(2)} GiB</span>`:""}
          ${e.quantErr?`<span class="inline-msg err">${t(e.quantErr)}</span>`:""}
          ${e.quantMsg?`<span class="inline-msg ok">${t(e.quantMsg)}</span>`:""}
        </div>
      </div>

      <div class="quant-right q-bay">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span class="mono" style="letter-spacing:0.08em;text-transform:uppercase;font-size:11px;">Job Queue &amp; Preview</span>
          <span class="mono muted" style="font-size:11px;">${r.jobs.length} total</span>
        </div>
        ${r.jobs.length===0?`<div class="q-preview-card mono">
                <div class="q-preview-row">
                  <span class="muted">BASE</span>
                  <strong>${M.toFixed(2)} GiB BF16</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">GPU WEIGHTS</span>
                  <strong class="q-accent-txt" id="q-prev-gpu">${f!==null?`${f.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">DISK PACKED</span>
                  <strong id="q-prev-out">${w!==null?`${w.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-linked-divider"></div>
                <div class="q-preview-row">
                  <span class="muted">DISK AFTER</span>
                  <strong id="q-prev-disk">${w!==null?`${Math.max(0,x-w).toFixed(1)} GiB free`:`${x.toFixed(1)} GiB free`}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">QUEUE</span>
                  <span class="muted">Idle, ready to pack</span>
                </div>
              </div>`:r.jobs.map((b)=>{let O=Math.round((b.progress||0)*100),B=b.status==="running"?"busy":b.status==="completed"?"ok":b.status==="paused"?"warn":b.status==="failed"?"err":"";return`
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${t(b.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${B}"></span>${t(b.status)} ${O}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${O}%;"></div></div>
              <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span>${t(b.message)}</span>
                <span class="nowrap">shards: ${b.completed_shards??0}${b.total_shards?`/${b.total_shards}`:""} | ETA: ${C(b.eta_s)}</span>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                ${b.status==="running"&&b.checkpointable?`<button class="or-button secondary sm" data-jact="pause" data-jid="${t(b.id)}">Pause</button>`:""}
                ${b.status==="paused"?`<button class="or-button sm" data-jact="resume" data-jid="${t(b.id)}">Resume</button>`:""}
                ${b.status==="running"||b.status==="paused"?`<button class="or-button danger sm" data-jid="${t(b.id)}" data-jact="cancel">Cancel</button>`:""}
                ${b.status==="completed"&&b.output_path?`<button class="text-action" data-janalyze="${t(b.output_path)}">Analyze</button>`:""}
              </div>
            </div>`}).join("")}
      </div>
    </div>
  `}function E(r){let d=e.snap,g=d?.models.filter((l)=>l.kind==="base_bf16")||[];if(!e.qSource&&g[0])e.qSource=g[0].path;if(e.qMoe=ot,!U&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0;let c=()=>g.find((l)=>l.path===e.qSource)||g[0],p=()=>{let l=c();if(R){let u=document.getElementById("q-out");if(u)e.qOut=u.value.trim();if(e.qOut)return e.qOut}return rt(l,e.preflight,e.qMode)},M=()=>{let l=document.getElementById("q-desired-ctx");if(!l)return;l.addEventListener("input",(u)=>{let v=e.preflight,m=v?.native_max_context||0;if(!v||m<=0)return;let x=P(parseInt(u.target.value,10)||0,0,m);e.qDesiredCtx=x;let f=x/m*100,w=v.max_context||0,y=x>w&&w>0,h=document.getElementById("q-desired-ctx-fill");if(h)h.style.width=`${f.toFixed(2)}%`,h.classList.toggle("warn",y);let T=document.getElementById("q-desired-ctx-val");if(T)T.textContent=x>0?`${L(x)} tok (...)`:"0 tok (+0.00 GiB KV)",T.classList.toggle("warn",y);i()},{signal:r})},_=()=>{let l=document.getElementById("btn-calibrate-gpu");if(!l)return;l.addEventListener("click",async()=>{if(V)return;V=!0,D="";let u=document.getElementById("q-speed-slot");if(u)u.innerHTML=z(e.preflight,d?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),V=!1,i()}catch(v){if(V=!1,D=v.message||"GPU calibration failed.",u)u.innerHTML=z(e.preflight,d?.hardware.gpu_name||""),_()}},{signal:r})};_(),M();let F=()=>{let l=e.preflight,u=d?.hardware.vram_total_gb||0,v=document.getElementById("q-preflight-slot");if(v)v.innerHTML=pt();let m=document.getElementById("q-vram-bar-slot");if(m)m.innerHTML=lt(l,u);let x=document.getElementById("q-speed-slot");if(x)x.innerHTML=z(l,d?.hardware.gpu_name||""),_();let f=document.getElementById("q-desired-ctx-slot"),w=document.getElementById("q-desired-ctx");if(f&&document.activeElement!==w)f.innerHTML=ct(l,u),M();else if(l&&w){let K=document.getElementById("q-desired-ctx-val"),nt=l.desired_context??e.qDesiredCtx,mt=l.desired_kv_gb??0;if(K)K.textContent=nt>0?`${L(nt)} tok (+${mt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let y=document.getElementById("q-dist-slot");if(y)y.innerHTML=ut(l);let h=document.getElementById("q-ctx-disk-slot");if(h)h.innerHTML=gt(l);if(!l||!d)return;let T=l.min_gpu_gb??8,S=l.max_gpu_gb??16,H=l.gpu_weights_gb??l.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<T-0.0001||e.qTargetGib>S+0.0001)e.qTargetGib=P(H,T,S);let I=document.getElementById("q-target-gib"),b=dt(e.qTargetGib,T,S);if(I){if(I.disabled=S<=T,document.activeElement!==I)I.value=String(b)}let O=b/A*100,B=document.getElementById("q-target-gib-fill");if(B)B.style.width=`${O.toFixed(2)}%`;let j=document.getElementById("q-target-gib-val");if(j)j.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(l.avg_bpw??0).toFixed(2)} bpw | ${(l.avg_dense_bpw??0).toFixed(1)}b dense)`;let J=document.getElementById("q-min-lbl");if(J)J.textContent=`${T.toFixed(2)} GiB${l.min_avg_bpw?` (${l.min_avg_bpw.toFixed(2)} bpw)`:""}`;let X=document.getElementById("q-max-lbl");if(X)X.textContent=`${S.toFixed(2)} GiB${l.max_avg_bpw?` (${l.max_avg_bpw.toFixed(2)} bpw)`:""}`;let N=d.hardware.disk_free_gb||0,Y=document.getElementById("q-rate-summary");if(Y)Y.textContent=`${(l.avg_bpw??0).toFixed(2)} bpw eff`;let Z=document.getElementById("q-ctx-chip");if(Z)Z.textContent=l.is_drafter?"speculative drafter (shares target KV)":l.max_context?`fits ${L(l.max_context)} / ${L(l.native_max_context||l.max_context)} native`:"";let W=p();if(!R){e.qOut=W;let K=document.getElementById("q-out-auto");if(K)K.textContent=W,K.title=W}let tt=document.getElementById("q-prev-gpu");if(tt)tt.textContent=`${H.toFixed(2)} GiB`;let et=document.getElementById("q-prev-out");if(et)et.textContent=`${l.est_output_gb.toFixed(2)} GiB`;let st=document.getElementById("q-prev-disk");if(st)st.textContent=`${Math.max(0,N-l.est_output_gb).toFixed(1)} GiB free`;let at=document.getElementById("btn-start-quant");if(at)at.disabled=g.length===0||N>0&&l.est_output_gb>N},G=(l,u,v,m,x,f=!1)=>{let w=document.getElementById(`${l}-fill`),y=document.getElementById(`${l}-val`),h=P((u-v)/Math.max(0.05,m-v)*100,0,100);if(w)w.style.width=`${h.toFixed(2)}%`,w.classList.toggle("warn",f);if(y)y.textContent=x,y.classList.toggle("warn",f)};if(document.getElementById("q-source")?.addEventListener("change",(l)=>{e.qSource=l.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,Q="",i(),s()},{signal:r}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(R=!R,R&&!e.qOut)e.qOut=p();s()},{signal:r}),document.getElementById("q-target-gib")?.addEventListener("input",(l)=>{let u=e.preflight;if(!u)return;let v=u.min_gpu_gb??8,m=u.max_gpu_gb??16,x=P(parseInt(l.target.value,10)||0,0,A);e.qTargetGib=ht(x,v,m);let f=x/A,w=f*100,y=document.getElementById("q-target-gib-fill");if(y)y.style.width=`${w.toFixed(2)}%`;let h=document.getElementById("q-target-gib-val");if(h){let T=u.min_avg_bpw!==void 0&&u.max_avg_bpw!==void 0?u.min_avg_bpw+f*(u.max_avg_bpw-u.min_avg_bpw):u.avg_bpw;h.textContent=T!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${T.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:r}),document.querySelectorAll("[data-qmode]").forEach((l)=>{l.addEventListener("click",()=>{e.qMode=l.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((u)=>u.classList.toggle("active",u===l)),i()},{signal:r})}),document.querySelectorAll("[data-qalloc]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.qalloc==="manual";if(u===U)return;if(U=u,!U&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0,i();s()},{signal:r})}),document.getElementById("q-threads")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,d.hardware.cpu_cores||1);e.qThreads=P(parseInt(l.target.value,10)||1,1,u),G("q-threads",e.qThreads,1,u,`${e.qThreads}`),i()},{signal:r}),document.getElementById("q-ram")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),v=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0)));e.qMaxRam=P(parseFloat(l.target.value)||1,1,u),G("q-ram",e.qMaxRam,1,u,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>v),i()},{signal:r}),document.getElementById("q-gpu")?.addEventListener("change",(l)=>{e.qGpu=l.target.checked,i()},{signal:r}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:r}),window.addEventListener("water:preflight",F,{signal:r}),e.qSource){let l=p();if(!R)e.qOut=l;let u=$t(l);if(u!==Q&&!e.preflight)Q=u,i()}let q=async(l=!1)=>{let u=p();e.qOut=u;let v=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:u,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:v,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:l})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(m){if(m.busy&&m.lease?.state==="serving"&&!l)e.confirmModal={title:"Unload serving model",body:`Unload ${m.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await q(!0)}},s();else e.quantErr=m.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>q(!1),{signal:r}),document.querySelectorAll("[data-jact]").forEach((l)=>{l.addEventListener("click",async()=>{let u=l.dataset.jact,v=l.dataset.jid,m=async(x=!1)=>{try{await a(`/api/v1/jobs/${v}/${u}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:x})}),e.quantErr="",await n()}catch(f){if(u==="resume"&&f.busy&&f.lease?.state==="serving"&&!x)e.confirmModal={title:"Unload serving model",body:`Unload ${f.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await m(!0)}},s();else e.quantErr=f.message,s()}};await m(!1)},{signal:r})}),document.querySelectorAll("[data-janalyze]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(u)}`},{signal:r})})}
export{k,E};

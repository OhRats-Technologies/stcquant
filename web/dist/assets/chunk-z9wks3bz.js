import{t,o,C,e,s,a,n,i}from"/assets/chunk-5k99xwht.js";var ot=3,U=1000;function bt(r){if(r?.supported_dense_rates&&r.supported_dense_rates.length>0)return[...r.supported_dense_rates].sort((d,p)=>d-p).map((d)=>d.toFixed(1));if(r?.rate_gib)return Object.keys(r.rate_gib).sort((d,p)=>parseFloat(d)-parseFloat(p));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var A=!1,K=!1,J="",z=!1,O="";function L(r,d,p){return Math.max(d,Math.min(p,r))}function vt(r,d){if(d?.is_drafter)return"drafter";if(d&&((d.moe_gb??0)>0||(d.moe_frac??0)>0))return"moe";if(!r)return"dense";if(r.kind==="water_drafter")return"drafter";let p=`${r.model_type||""} ${r.arch||""} ${r.name||""}`.toLowerCase();if(p.includes("draft")||p.includes("mtp")||p.includes("dflash")||p.includes("eagle")||p.includes("medusa"))return"drafter";if(p.includes("moe"))return"moe";return"dense"}function D(r){if(r>=1048576)return"1M";if(r>=1024)return`${Math.round(r/1024)}K`;return String(r)}function rt(r,d,p){if(!r)return"Water-Quant";let g=(r.name.includes("/")?r.name.split("/").pop()||r.name:r.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),M=d?.avg_bpw??d?.avg_dense_bpw??e.qDense,f=p==="two_sided"?"-2s":"";return`${g}-Water-${M.toFixed(1)}bpw${f}`}function $t(r){let d=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${r}|${d}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function dt(r,d,p){let c=p-d;if(c<=0.000001)return U;return Math.round(L((r-d)/c,0,1)*U)}function ht(r,d,p){if(r<=0)return d;if(r>=U)return p;return d+r/U*(p-d)}function lt(r,d){let p=r?.gpu_weights_gb??null,c=r?.runtime_overhead_gb??0,g=r?.headroom_gb??0,M=r?.desired_kv_gb??0,f=r?.desired_context??0,q=r?.runtime_vram_gb??(p!==null?p+c+M:null),F=r?.dense_gb!==void 0?r.dense_gb:r?.rate_gib?Object.values(r.rate_gib).reduce((h,B)=>h+(B||0),0):0,x=r?.moe_gb||0,l=r?.moe_rate_used??ot,u=r?.embed_gb||0,b=r?.other_gpu_gb||0,m=q!==null?q+g:null,_=Math.max(d,m??1,1),y=m!==null&&d>0&&m>d,G=m!==null&&d>0?Math.max(0,d-m):0,w=[{key:"dense",label:"Dense",val:F,cls:"seg-dense"},{key:"moe",label:`MoE ${l.toFixed(1)}b`,val:x,cls:"seg-moe"},{key:"embed",label:"Embed BF16",val:u,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:b,cls:"seg-other"},{key:"cuda",label:"CUDA",val:c,cls:"seg-cuda"},{key:"kv",label:f>0?`KV (${D(f)})`:"KV",val:M,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:g,cls:"seg-headroom"}].filter((h)=>h.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-big-stats mono">
        <span class="q-big-val ${y?"err":""}">${q!==null?r?.is_drafter?`+${q.toFixed(2)} GiB`:`${q.toFixed(2)} GiB`:"..."}</span>
        <span class="q-big-sub muted">${r?.is_drafter?`add-on drafter VRAM (shares target CUDA &amp; KV on ${d.toFixed(0)} GiB GPU)`:d>0?`of ${d.toFixed(0)} GiB GPU VRAM${g>0?` (+${g.toFixed(1)}G headroom)`:""}`:""}</span>
      </div>
      <div class="q-stack-bar ${y?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${w.map((h)=>`<div class="q-stack-seg ${h.cls}" style="width:${(h.val/_*100).toFixed(2)}%;" title="${h.label}: ${h.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${w.map((h)=>`<span class="q-dist-item"><span class="q-dist-swatch ${h.cls}"></span>${h.label}: <strong>${h.val.toFixed(2)}G</strong></span>`).join("")}
        ${d>0&&m!==null?`<span class="q-dist-item ${y?"err":""}"><span class="q-dist-swatch seg-free"></span>${y?`Over VRAM: <strong>+${(m-d).toFixed(2)}G</strong>`:`Free for KV: <strong>${G.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function ct(r,d){if(!r||r.is_drafter)return"";let p=r.native_max_context||0;if(p<=0)return"";let c=r.max_context||0,g=r.bf16_max_context||0,M=r.bf16_kv_gb||0,f=r.k4v2_max_context||0,q=r.k4v2_kv_gb||0,F=Boolean(r.supports_quant_kv),x=L(g/p*100,0,100),l=F&&f>g?L((f-g)/p*100,0,100-x):0,u=L(e.qDesiredCtx,0,p),b=u/p*100,m=L(c/p*100,0,100),_=u>c&&c>0,y=r.desired_kv_gb??0,G=Math.round(m),w=u>0?`${u.toLocaleString()} tok (+${y.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${o("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${_?"warn":""}" id="q-desired-ctx-val">${t(w)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${x>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${x.toFixed(2)}%;"></div>`:""}
          ${l>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${x.toFixed(2)}%;width:${l.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${_?"warn":""}" id="q-desired-ctx-fill" style="width:${b.toFixed(2)}%;"></div>
          ${c>0?`<span class="q-rail-stop" style="left:${m.toFixed(2)}%;" title="Max fittable on ${d.toFixed(0)} GiB GPU: ${c.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${p}" step="1" value="${u}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${D(g)}</strong> <span class="muted">(${M.toFixed(2)}G)</span></span>
        ${F?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${D(f)}</strong> <span class="muted">(${q.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${c>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${D(c)} on ${d.toFixed(0)}G (${G}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${D(p)}</strong></span>
      </div>
    </div>`}function ut(r){if(!r||!r.rate_counts||!r.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let d=bt(r),p=d.reduce((g,M)=>g+(r.rate_counts?.[M]||0),0);if(p<=0)return"";let c=d.map((g)=>{let M=r.rate_counts?.[g]||0,f=r.rate_gib?.[g]||0,q=M/p*100;return{r:g,cnt:M,gib:f,pct:q}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${o("Optimal per-fusion-group bit allocation solved by bisection on a single Lagrange multiplier (Water/Allocation/Lagrangian.lean & EnergyDensity.lean). Higher energy-density blocks automatically receive more bits.")}</span>
        <span>avg <strong>${(r.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${c.filter((g)=>g.cnt>0).map((g)=>`<div class="q-dist-seg r-${g.r.replace(".","")}" style="width:${g.pct.toFixed(2)}%;" title="${g.r} bpw: ${g.cnt} tensors (${g.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${c.map((g)=>`<span class="q-dist-item ${g.cnt===0?"empty":""}"><span class="q-dist-swatch r-${g.r.replace(".","")}"></span>${g.r==="16.0"?"16b BF16":`${g.r}b`}: <strong>${g.cnt}</strong> <span class="muted">(${g.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function pt(r){if(!r)return"";let d=r.est_output_gb||0,p=r.gpu_weights_gb??d,c=r.vision_gb||0,g=r.cpu_table_gb||0,M=r.source_size_gb||0,f=M>0?Math.max(0,Math.round((1-d/M)*100)):0,q=Math.max(d,0.01),F=[{label:"GPU Weights",val:p,cls:"seg-dense"},{label:"Vision (on-demand)",val:c,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:g,cls:"seg-cpu"}].filter((x)=>x.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${d.toFixed(2)} GiB</strong>${M>0?` <span class="muted">(${f}% smaller than ${M.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${F.map((x)=>`<div class="q-stack-seg ${x.cls}" style="width:${(x.val/q*100).toFixed(2)}%;" title="${x.label}: ${x.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${F.map((x)=>`<span class="q-dist-item"><span class="q-dist-swatch ${x.cls}"></span>${x.label}: <strong>${x.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function xt(r){let d=r.speed_curve;if(!d||d.length<2)return"";let p=480,c=64,g=6,M=6,f=8,q=8,F=Math.min(...d.map((T)=>T.gpu_gb??0)),x=Math.max(...d.map((T)=>T.gpu_gb??0)),l=Math.max(0.0001,x-F),u=r.bf16_tok_s??0,b=d.map((T)=>T.tok_s??0);if(u>0)b.push(u);if(r.est_tok_s!==void 0)b.push(r.est_tok_s);let m=Math.max(0,Math.min(...b)*0.85),y=Math.max(m+1,Math.max(...b)*1.08)-m,G=(T)=>g+(T-F)/l*(p-g-M),w=(T)=>f+(1-(T-m)/y)*(c-f-q),h=d.map((T)=>`${G(T.gpu_gb??F).toFixed(1)},${w(T.tok_s??m).toFixed(1)}`).join(" "),B=`${G(d[0].gpu_gb??F).toFixed(1)},${c-q} ${h} ${G(d[d.length-1].gpu_gb??x).toFixed(1)},${c-q}`,I=G(r.gpu_weights_gb??F),H=w(r.est_tok_s??m),S=u>0?w(u):-1,v=Math.max(...d.map((T)=>T.tok_s??0)),R=Math.min(...d.map((T)=>T.tok_s??0));return`
    <div style="margin-top:6px;">
      <svg viewBox="0 0 ${p} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;border:1px solid var(--or-border-soft);background:transparent;" aria-label="Decode speed versus GPU weights">
        ${S>=f&&S<=c-q?`<line x1="${g}" y1="${S.toFixed(1)}" x2="${p-M}" y2="${S.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" />`:""}
        <polygon points="${B}" fill="var(--or-accent)" fill-opacity="0.10" />
        <polyline points="${h}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
        <line x1="${I.toFixed(1)}" y1="${f}" x2="${I.toFixed(1)}" y2="${c-q}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" />
        <circle cx="${I.toFixed(1)}" cy="${H.toFixed(1)}" r="3.5" fill="var(--or-accent)" stroke="var(--or-bg)" stroke-width="1.2" />
      </svg>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${v.toFixed(1)} tok/s (${F.toFixed(1)}G)</span>
        ${u>0?`<span class="muted">BF16 ref: ${u.toFixed(1)} tok/s</span>`:""}
        <span>${R.toFixed(1)} tok/s (${x.toFixed(1)}G)</span>
      </div>
    </div>`}function _t(r){let d=r.speed_curve;if(!d||d.length<2)return"";let p=480,c=64,g=6,M=6,f=8,q=8,F=Math.min(...d.map((P)=>P.gpu_gb??0)),x=Math.max(...d.map((P)=>P.gpu_gb??0)),l=Math.max(0.0001,x-F),u=(P)=>P&&P>0?1000/P:0,b=r.bf16_tok_s&&r.bf16_tok_s>0?r.bf16_tok_s:0,m=u(r.draft_step_ms),_=d.map((P)=>u(P.step_ms));if(b>0)_.push(b);if(m>0)_.push(m);let y=Math.max(0,Math.min(..._)*0.85),w=Math.max(y+1,Math.max(..._)*1.08)-y,h=(P)=>g+(P-F)/l*(p-g-M),B=(P)=>f+(1-(P-y)/w)*(c-f-q),I=d.map((P)=>`${h(P.gpu_gb??F).toFixed(1)},${B(u(P.step_ms)).toFixed(1)}`).join(" "),H=`${h(d[0].gpu_gb??F).toFixed(1)},${c-q} ${I} ${h(d[d.length-1].gpu_gb??x).toFixed(1)},${c-q}`,S=h(r.gpu_weights_gb??F),v=B(m),R=b>0?B(b):-1,T=Math.max(...d.map((P)=>u(P.step_ms))),N=Math.min(...d.map((P)=>u(P.step_ms)));return`
    <div style="margin-top:6px;">
      <svg viewBox="0 0 ${p} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;border:1px solid var(--or-border-soft);background:transparent;" aria-label="Draft steps per second versus GPU weights">
        ${R>=f&&R<=c-q?`<line x1="${g}" y1="${R.toFixed(1)}" x2="${p-M}" y2="${R.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" />`:""}
        <polygon points="${H}" fill="var(--or-accent)" fill-opacity="0.10" />
        <polyline points="${I}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
        <line x1="${S.toFixed(1)}" y1="${f}" x2="${S.toFixed(1)}" y2="${c-q}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" />
        <circle cx="${S.toFixed(1)}" cy="${v.toFixed(1)}" r="3.5" fill="var(--or-accent)" stroke="var(--or-bg)" stroke-width="1.2" />
      </svg>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${Math.round(T).toLocaleString()} steps/s (${F.toFixed(2)}G)</span>
        ${b>0?`<span class="muted">BF16 ref: ${Math.round(b).toLocaleString()} steps/s</span>`:""}
        <span>${Math.round(N).toLocaleString()} steps/s (${x.toFixed(2)}G)</span>
      </div>
    </div>`}function W(r,d){if(!r)return"";if(z)return`
      <div class="q-budget-line mono">
        <span class="q-budget-k">EST. DECODE SPEED</span>
        <span class="q-budget-v muted">Measuring HBM &amp; Water kernels on ${t(d||"GPU")}...</span>
      </div>`;if(r.hw_calibrated&&r.is_drafter&&r.draft_step_ms!==void 0&&r.draft_step_ms>0){let p=1000/r.draft_step_ms,c=r.speedup_vs_bf16!==void 0?`${r.speedup_vs_bf16.toFixed(2)}x vs BF16`:"",g=r.hbm_bw_gbs!==void 0?`${r.hbm_bw_gbs.toFixed(0)} GB/s HBM`:"";return`
      <div class="q-dist-block">
        <div class="q-budget-line mono">
          <span class="q-budget-k">EST. DRAFT SPEED ${o("Estimated parallel speculative draft steps per second on this GPU (1000 / step_ms). Each draft step proposes a parallel token block alongside the target model.")}</span>
          <span class="q-budget-v">
            <strong class="q-accent-txt">~${Math.round(p).toLocaleString()} draft steps/s</strong>
            ${c?`<span class="muted">|</span> <strong>${t(c)}</strong>`:""}
            ${g?`<span class="muted">| ${t(g)}</span>`:""}
            <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
          </span>
        </div>
        ${_t(r)}
        ${O?`<div class="inline-msg err">${t(O)}</div>`:""}
      </div>`}if(r.hw_calibrated&&r.est_tok_s!==void 0){let p=r.speedup_vs_bf16!==void 0?`${r.speedup_vs_bf16.toFixed(2)}x vs BF16`:"",c=r.hbm_bw_gbs!==void 0?`${r.hbm_bw_gbs.toFixed(0)} GB/s HBM`:"";return`
      <div class="q-dist-block">
        <div class="q-budget-line mono">
          <span class="q-budget-k">EST. DECODE SPEED ${o("Single-user greedy decode estimate from measured HBM bandwidth and synthesized Water CUDA kernels on this GPU (auto-calibrated on startup, cached in ~/.cache/ohrats-water/hw_bench.json). Updates live with weight budget and desired context.")}</span>
          <span class="q-budget-v">
            <strong class="q-accent-txt">~${r.est_tok_s.toFixed(1)} tok/s</strong>
            ${p?`<span class="muted">|</span> <strong>${t(p)}</strong>`:""}
            ${c?`<span class="muted">| ${t(c)}</span>`:""}
            <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
          </span>
        </div>
        ${xt(r)}
        ${O?`<div class="inline-msg err">${t(O)}</div>`:""}
      </div>`}return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${o("Automatically calibrates on server startup when the GPU is idle (~2s, zero model weights loaded), or click to measure now.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${t(d||"GPU")}</span>
        <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Calibrate GPU (~2s)</button>
      </span>
    </div>
    ${O?`<div class="inline-msg err">${t(O)}</div>`:""}`}function gt(){let r=e.preflight;if(!r)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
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
    ${r.warnings.length>0?`<div class="inline-msg ${r.severity==="critical"?"err":"warn"}">${r.warnings.map((d)=>`<div>${t(d)}</div>`).join("")}</div>`:""}`}function it(r,d,p,c,g,M,f,q,F,x=!1){let l=Math.max(1,g-c),u=L(p,c,g),b=(u-c)/l*100,m=f!==void 0&&f>=c&&f<=g,_=m?(f-c)/l*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${r}">${d}</label>
        <span class="mono q-rail-readout ${x?"warn":""}" id="${r}-val">${t(M)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${m?`<div class="q-rail-safe" style="width:${_.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${x?"warn":""}" id="${r}-fill" style="width:${b.toFixed(2)}%;"></div>
          ${m?`<span class="q-rail-stop" style="left:${_.toFixed(2)}%;" title="${t(q||"")}"></span>`:""}
        </div>
        <input id="${r}" class="q-range" type="range" min="${c}" max="${g}" step="1" value="${Math.round(u)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${c}</span>
        ${m&&F?`<span class="q-safe-tag">${t(F)}</span>`:""}
        <span>${g}</span>
      </div>
    </div>`}function k(){let r=e.snap;if(!r)return'<div class="muted mono">Loading...</div>';let d=r.models.filter((v)=>v.kind==="base_bf16"),p=d.find((v)=>v.path===e.qSource)||d[0],c=e.preflight,g=vt(p,c),M=p?.size_gb||0,f=rt(p,c,e.qMode),q=A&&e.qOut?e.qOut:f,F=r.models.some((v)=>v.name.toLowerCase()===q.toLowerCase()),x=Math.max(1,r.hardware.cpu_cores||1),l=Math.max(1,Math.ceil(r.hardware.ram_total_gb||1)),u=Math.max(0,Math.floor((r.hardware.ram_total_gb||0)-(r.hardware.ram_used_gb||0))),b=r.hardware.vram_total_gb||0,m=Math.max(0,b-(r.hardware.vram_used_gb||0)),_=r.hardware.disk_free_gb||0,y=c?.gpu_weights_gb??null,G=c?.est_output_gb??null,w=c?.min_gpu_gb??8,h=c?.max_gpu_gb??16,B=e.qTargetGib!==null?L(e.qTargetGib,w,h):y??w+0.75*Math.max(0.01,h-w),I=dt(B,w,h),H=I/U*100,S=G!==null&&_>0&&G>_?G-_:0;return`
    <div class="quant-split">
      <div class="q-form-col">
        <div class="q-bay">
          <div class="q-source-head">
            <label for="q-source">Source Chassis (BF16 / FP16) ${o("Packs directly from full-precision base weights. Tensor roles (embeddings, PLE CPU tables, vision towers, routers, MoE experts, dense linears) are parsed directly from safetensors headers.")}</label>
            <span class="q-arch-badge mono ${g}">${g.toUpperCase()}</span>
          </div>
          ${d.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source">
                  ${d.map((v)=>`<option value="${t(v.path)}" ${v.path===p?.path?"selected":""}>${t(v.name)} (${v.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
          <div class="q-out-bar">
            <div class="q-out-meta">
              <span class="q-out-k mono">OUTPUT</span>
              ${A?`<input id="q-out" type="text" class="q-out-input mono" value="${t(q)}" placeholder="${t(f)}" />`:`<span id="q-out-auto" class="mono q-out-val" title="${t(q)}">${t(q)}</span>`}
            </div>
            <div class="q-out-actions">
              ${F?'<span class="q-exists-tag mono">EXISTS</span>':""}
              <button type="button" class="text-action" id="q-toggle-out">${A?"Auto":"Edit"}</button>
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
              ${c?.is_drafter?"speculative drafter (shares target KV)":c&&c.max_context?`fits ${D(c.max_context)} / ${D(c.native_max_context||c.max_context)} native`:""}
            </span>
          </div>

          <div id="q-vram-bar-slot">${lt(c,b)}</div>

          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${o("Drag smoothly across the model's exact packable GPU weight range. Water solves Everett's single-multiplier Lagrangian across vertical-fusion groups to hit your exact byte budget with minimum distortion. Effective bpw counts all GPU-resident weights (quantized + BF16 embeddings/routers/norms + scales/padding).")}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${B.toFixed(2)} GiB${c?` (${(c.avg_bpw??0).toFixed(2)} bpw | ${(c.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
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
                max="${U}"
                step="1"
                value="${I}"
                ${!c||h<=w?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${w.toFixed(2)} GiB${c?.min_avg_bpw?` (${c.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${h.toFixed(2)} GiB${c?.max_avg_bpw?` (${c.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${ct(c,b)}</div>
          <div id="q-speed-slot">${W(c,r.hardware.gpu_name)}</div>

          <div id="q-dist-slot">${ut(c)}</div>
          <div id="q-ctx-disk-slot">${pt(c)}</div>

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
              <span class="mono muted q-alloc-summary">${K?"Manual override":`Auto (${x} cores | ${u} GiB RAM free | ${m.toFixed(1)} GiB VRAM free)`}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Packing resource allocation">
              <button type="button" class="seg-btn ${!K?"active":""}" data-qalloc="auto">Auto</button>
              <button type="button" class="seg-btn ${K?"active":""}" data-qalloc="manual">Manual</button>
            </div>
          </div>

          ${K?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${it("q-threads","CPU Threads",L(e.qThreads,1,x),1,x,`${Math.round(L(e.qThreads,1,x))}`)}
                    ${it("q-ram","RAM Cap",L(e.qMaxRam,1,l),1,l,`${Math.round(L(e.qMaxRam,1,l))} GiB`,u,`Free RAM: ${u} GiB`,`free ${u} GiB`,e.qMaxRam>u)}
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

        <div id="q-preflight-slot" class="q-preflight-slot">${gt()}</div>

        <div class="q-actions-row">
          <button class="or-button" id="btn-start-quant" ${d.length===0||S>0?"disabled":""}>Start Pack</button>
          ${S>0?`<span class="inline-msg err">Insufficient disk: short ${S.toFixed(2)} GiB</span>`:""}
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
                  <strong class="q-accent-txt" id="q-prev-gpu">${y!==null?`${y.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">DISK PACKED</span>
                  <strong id="q-prev-out">${G!==null?`${G.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-linked-divider"></div>
                <div class="q-preview-row">
                  <span class="muted">DISK AFTER</span>
                  <strong id="q-prev-disk">${G!==null?`${Math.max(0,_-G).toFixed(1)} GiB free`:`${_.toFixed(1)} GiB free`}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">QUEUE</span>
                  <span class="muted">Idle, ready to pack</span>
                </div>
              </div>`:r.jobs.map((v)=>{let R=Math.round((v.progress||0)*100),T=v.status==="running"?"busy":v.status==="completed"?"ok":v.status==="paused"?"warn":v.status==="failed"?"err":"";return`
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${t(v.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${T}"></span>${t(v.status)} ${R}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${R}%;"></div></div>
              <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span>${t(v.message)}</span>
                <span class="nowrap">shards: ${v.completed_shards??0}${v.total_shards?`/${v.total_shards}`:""} | ETA: ${C(v.eta_s)}</span>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap;">
                ${v.status==="running"&&v.checkpointable?`<button class="or-button secondary sm" data-jact="pause" data-jid="${t(v.id)}">Pause</button>`:""}
                ${v.status==="paused"?`<button class="or-button sm" data-jact="resume" data-jid="${t(v.id)}">Resume</button>`:""}
                ${v.status==="running"||v.status==="paused"?`<button class="or-button danger sm" data-jid="${t(v.id)}" data-jact="cancel">Cancel</button>`:""}
                ${v.status==="completed"&&v.output_path?`<button class="text-action" data-janalyze="${t(v.output_path)}">Analyze</button>`:""}
              </div>
            </div>`}).join("")}
      </div>
    </div>
  `}function E(r){let d=e.snap,p=d?.models.filter((l)=>l.kind==="base_bf16")||[];if(!e.qSource&&p[0])e.qSource=p[0].path;if(e.qMoe=ot,!K&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0;let c=()=>p.find((l)=>l.path===e.qSource)||p[0],g=()=>{let l=c();if(A){let u=document.getElementById("q-out");if(u)e.qOut=u.value.trim();if(e.qOut)return e.qOut}return rt(l,e.preflight,e.qMode)},M=()=>{let l=document.getElementById("q-desired-ctx");if(!l)return;l.addEventListener("input",(u)=>{let b=e.preflight,m=b?.native_max_context||0;if(!b||m<=0)return;let _=L(parseInt(u.target.value,10)||0,0,m);e.qDesiredCtx=_;let y=_/m*100,G=b.max_context||0,w=_>G&&G>0,h=document.getElementById("q-desired-ctx-fill");if(h)h.style.width=`${y.toFixed(2)}%`,h.classList.toggle("warn",w);let B=document.getElementById("q-desired-ctx-val");if(B)B.textContent=_>0?`${_.toLocaleString()} tok (...)`:"0 tok (+0.00 GiB KV)",B.classList.toggle("warn",w);i()},{signal:r})},f=()=>{let l=document.getElementById("btn-calibrate-gpu");if(!l)return;l.addEventListener("click",async()=>{if(z)return;z=!0,O="";let u=document.getElementById("q-speed-slot");if(u)u.innerHTML=W(e.preflight,d?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),z=!1,i()}catch(b){if(z=!1,O=b.message||"GPU calibration failed.",u)u.innerHTML=W(e.preflight,d?.hardware.gpu_name||""),f()}},{signal:r})};f(),M();let q=()=>{let l=e.preflight,u=d?.hardware.vram_total_gb||0,b=document.getElementById("q-preflight-slot");if(b)b.innerHTML=gt();let m=document.getElementById("q-vram-bar-slot");if(m)m.innerHTML=lt(l,u);let _=document.getElementById("q-speed-slot");if(_)_.innerHTML=W(l,d?.hardware.gpu_name||""),f();let y=document.getElementById("q-desired-ctx-slot"),G=document.getElementById("q-desired-ctx");if(y&&document.activeElement!==G)y.innerHTML=ct(l,u),M();else if(l&&G){let V=document.getElementById("q-desired-ctx-val"),nt=l.desired_context??e.qDesiredCtx,mt=l.desired_kv_gb??0;if(V)V.textContent=nt>0?`${nt.toLocaleString()} tok (+${mt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let w=document.getElementById("q-dist-slot");if(w)w.innerHTML=ut(l);let h=document.getElementById("q-ctx-disk-slot");if(h)h.innerHTML=pt(l);if(!l||!d)return;let B=l.min_gpu_gb??8,I=l.max_gpu_gb??16,H=l.gpu_weights_gb??l.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<B-0.0001||e.qTargetGib>I+0.0001)e.qTargetGib=L(H,B,I);let S=document.getElementById("q-target-gib"),v=dt(e.qTargetGib,B,I);if(S){if(S.disabled=I<=B,document.activeElement!==S)S.value=String(v)}let R=v/U*100,T=document.getElementById("q-target-gib-fill");if(T)T.style.width=`${R.toFixed(2)}%`;let N=document.getElementById("q-target-gib-val");if(N)N.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(l.avg_bpw??0).toFixed(2)} bpw | ${(l.avg_dense_bpw??0).toFixed(1)}b dense)`;let P=document.getElementById("q-min-lbl");if(P)P.textContent=`${B.toFixed(2)} GiB${l.min_avg_bpw?` (${l.min_avg_bpw.toFixed(2)} bpw)`:""}`;let Y=document.getElementById("q-max-lbl");if(Y)Y.textContent=`${I.toFixed(2)} GiB${l.max_avg_bpw?` (${l.max_avg_bpw.toFixed(2)} bpw)`:""}`;let Q=d.hardware.disk_free_gb||0,X=document.getElementById("q-rate-summary");if(X)X.textContent=`${(l.avg_bpw??0).toFixed(2)} bpw eff`;let Z=document.getElementById("q-ctx-chip");if(Z)Z.textContent=l.is_drafter?"speculative drafter (shares target KV)":l.max_context?`fits ${D(l.max_context)} / ${D(l.native_max_context||l.max_context)} native`:"";let j=g();if(!A){e.qOut=j;let V=document.getElementById("q-out-auto");if(V)V.textContent=j,V.title=j}let tt=document.getElementById("q-prev-gpu");if(tt)tt.textContent=`${H.toFixed(2)} GiB`;let et=document.getElementById("q-prev-out");if(et)et.textContent=`${l.est_output_gb.toFixed(2)} GiB`;let st=document.getElementById("q-prev-disk");if(st)st.textContent=`${Math.max(0,Q-l.est_output_gb).toFixed(1)} GiB free`;let at=document.getElementById("btn-start-quant");if(at)at.disabled=p.length===0||Q>0&&l.est_output_gb>Q},F=(l,u,b,m,_,y=!1)=>{let G=document.getElementById(`${l}-fill`),w=document.getElementById(`${l}-val`),h=L((u-b)/Math.max(0.05,m-b)*100,0,100);if(G)G.style.width=`${h.toFixed(2)}%`,G.classList.toggle("warn",y);if(w)w.textContent=_,w.classList.toggle("warn",y)};if(document.getElementById("q-source")?.addEventListener("change",(l)=>{e.qSource=l.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,J="",i(),s()},{signal:r}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(A=!A,A&&!e.qOut)e.qOut=g();s()},{signal:r}),document.getElementById("q-target-gib")?.addEventListener("input",(l)=>{let u=e.preflight;if(!u)return;let b=u.min_gpu_gb??8,m=u.max_gpu_gb??16,_=L(parseInt(l.target.value,10)||0,0,U);e.qTargetGib=ht(_,b,m);let y=_/U,G=y*100,w=document.getElementById("q-target-gib-fill");if(w)w.style.width=`${G.toFixed(2)}%`;let h=document.getElementById("q-target-gib-val");if(h){let B=u.min_avg_bpw!==void 0&&u.max_avg_bpw!==void 0?u.min_avg_bpw+y*(u.max_avg_bpw-u.min_avg_bpw):u.avg_bpw;h.textContent=B!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${B.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:r}),document.querySelectorAll("[data-qmode]").forEach((l)=>{l.addEventListener("click",()=>{e.qMode=l.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((u)=>u.classList.toggle("active",u===l)),i()},{signal:r})}),document.querySelectorAll("[data-qalloc]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.qalloc==="manual";if(u===K)return;if(K=u,!K&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0,i();s()},{signal:r})}),document.getElementById("q-threads")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,d.hardware.cpu_cores||1);e.qThreads=L(parseInt(l.target.value,10)||1,1,u),F("q-threads",e.qThreads,1,u,`${e.qThreads}`),i()},{signal:r}),document.getElementById("q-ram")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),b=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0)));e.qMaxRam=L(parseFloat(l.target.value)||1,1,u),F("q-ram",e.qMaxRam,1,u,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>b),i()},{signal:r}),document.getElementById("q-gpu")?.addEventListener("change",(l)=>{e.qGpu=l.target.checked,i()},{signal:r}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:r}),window.addEventListener("water:preflight",q,{signal:r}),e.qSource){let l=g();if(!A)e.qOut=l;let u=$t(l);if(u!==J&&!e.preflight)J=u,i()}let x=async(l=!1)=>{let u=g();e.qOut=u;let b=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:u,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:b,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:l})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(m){if(m.busy&&m.lease?.state==="serving"&&!l)e.confirmModal={title:"Unload serving model",body:`Unload ${m.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await x(!0)}},s();else e.quantErr=m.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>x(!1),{signal:r}),document.querySelectorAll("[data-jact]").forEach((l)=>{l.addEventListener("click",async()=>{let u=l.dataset.jact,b=l.dataset.jid,m=async(_=!1)=>{try{await a(`/api/v1/jobs/${b}/${u}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:_})}),e.quantErr="",await n()}catch(y){if(u==="resume"&&y.busy&&y.lease?.state==="serving"&&!_)e.confirmModal={title:"Unload serving model",body:`Unload ${y.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await m(!0)}},s();else e.quantErr=y.message,s()}};await m(!1)},{signal:r})}),document.querySelectorAll("[data-janalyze]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(u)}`},{signal:r})})}
export{k,E};

import{t,o,C,e,s,a,n,i}from"/assets/chunk-gkp45ged.js";var ot=3,A=1000;function bt(r){if(r?.supported_dense_rates&&r.supported_dense_rates.length>0)return[...r.supported_dense_rates].sort((d,g)=>d-g).map((d)=>d.toFixed(1));if(r?.rate_gib)return Object.keys(r.rate_gib).sort((d,g)=>parseFloat(d)-parseFloat(g));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var R=!1,O=!1,Q="",V=!1,H="";function S(r,d,g){return Math.max(d,Math.min(g,r))}function vt(r,d){if(d?.is_drafter)return"drafter";if(d&&((d.moe_gb??0)>0||(d.moe_frac??0)>0))return"moe";if(!r)return"dense";if(r.kind==="water_drafter")return"drafter";let g=`${r.model_type||""} ${r.arch||""} ${r.name||""}`.toLowerCase();if(g.includes("draft")||g.includes("mtp")||g.includes("dflash")||g.includes("eagle")||g.includes("medusa"))return"drafter";if(g.includes("moe"))return"moe";return"dense"}function L(r){if(r>=1048576)return"1M";if(r>=1024)return`${Math.round(r/1024)}K`;return String(r)}function rt(r,d,g){if(!r)return"Water-Quant";let p=(r.name.includes("/")?r.name.split("/").pop()||r.name:r.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),G=d?.avg_bpw??d?.avg_dense_bpw??e.qDense,f=g==="two_sided"?"-2s":"";return`${p}-Water-${G.toFixed(1)}bpw${f}`}function $t(r){let d=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${r}|${d}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function dt(r,d,g){let c=g-d;if(c<=0.000001)return A;return Math.round(S((r-d)/c,0,1)*A)}function xt(r,d,g){if(r<=0)return d;if(r>=A)return g;return d+r/A*(g-d)}function lt(r,d){let g=r?.gpu_weights_gb??null,c=r?.runtime_overhead_gb??0,p=r?.headroom_gb??0,G=r?.desired_kv_gb??0,f=r?.desired_context??0,y=r?.runtime_vram_gb??(g!==null?g+c+G:null),B=r?.dense_gb!==void 0?r.dense_gb:r?.rate_gib?Object.values(r.rate_gib).reduce((x,T)=>x+(T||0),0):0,_=r?.moe_gb||0,l=r?.moe_rate_used??ot,u=r?.embed_gb||0,b=r?.other_gpu_gb||0,m=y!==null?y+p:null,w=Math.max(d,m??1,1),F=m!==null&&d>0&&m>d,q=m!==null&&d>0?Math.max(0,d-m):0,M=[{key:"dense",label:"Dense",val:B,cls:"seg-dense"},{key:"moe",label:`MoE ${l.toFixed(1)}b`,val:_,cls:"seg-moe"},{key:"embed",label:"Embed BF16",val:u,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:b,cls:"seg-other"},{key:"cuda",label:"CUDA",val:c,cls:"seg-cuda"},{key:"kv",label:f>0?`KV (${L(f)})`:"KV",val:G,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:p,cls:"seg-headroom"}].filter((x)=>x.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-big-stats mono">
        <span class="q-big-val ${F?"err":""}">${y!==null?r?.is_drafter?`+${y.toFixed(2)} GiB`:`${y.toFixed(2)} GiB`:"..."}</span>
        <span class="q-big-sub muted">${r?.is_drafter?`add-on drafter VRAM (shares target CUDA &amp; KV on ${d.toFixed(0)} GiB GPU)`:d>0?`of ${d.toFixed(0)} GiB GPU VRAM${p>0?` (+${p.toFixed(1)}G headroom)`:""}`:""}</span>
      </div>
      <div class="q-stack-bar ${F?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${M.map((x)=>`<div class="q-stack-seg ${x.cls}" style="width:${(x.val/w*100).toFixed(2)}%;" title="${x.label}: ${x.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${M.map((x)=>`<span class="q-dist-item"><span class="q-dist-swatch ${x.cls}"></span>${x.label}: <strong>${x.val.toFixed(2)}G</strong></span>`).join("")}
        ${d>0&&m!==null?`<span class="q-dist-item ${F?"err":""}"><span class="q-dist-swatch seg-free"></span>${F?`Over VRAM: <strong>+${(m-d).toFixed(2)}G</strong>`:`Free for KV: <strong>${q.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function ct(r,d){if(!r||r.is_drafter)return"";let g=r.native_max_context||0;if(g<=0)return"";let c=r.max_context||0,p=r.bf16_max_context||0,G=r.bf16_kv_gb||0,f=r.k4v2_max_context||0,y=r.k4v2_kv_gb||0,B=Boolean(r.supports_quant_kv),_=S(p/g*100,0,100),l=B&&f>p?S((f-p)/g*100,0,100-_):0,u=g>=262144?4096:1024,b=S(e.qDesiredCtx,0,g),m=b/g*100,w=S(c/g*100,0,100),F=b>c&&c>0,q=r.desired_kv_gb??0,M=Math.round(w),x=b>0?`${L(b)} tok (+${q.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${o("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${F?"warn":""}" id="q-desired-ctx-val">${t(x)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${_>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${_.toFixed(2)}%;"></div>`:""}
          ${l>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${_.toFixed(2)}%;width:${l.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${F?"warn":""}" id="q-desired-ctx-fill" style="width:${m.toFixed(2)}%;"></div>
          ${c>0?`<span class="q-rail-stop" style="left:${w.toFixed(2)}%;" title="Max fittable on ${d.toFixed(0)} GiB GPU: ${c.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${g}" step="${u}" value="${b}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${L(p)}</strong> <span class="muted">(${G.toFixed(2)}G)</span></span>
        ${B?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${L(f)}</strong> <span class="muted">(${y.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${c>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${L(c)} on ${d.toFixed(0)}G (${M}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${L(g)}</strong></span>
      </div>
    </div>`}function ut(r){if(!r||!r.rate_counts||!r.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let d=bt(r),g=d.reduce((p,G)=>p+(r.rate_counts?.[G]||0),0);if(g<=0)return"";let c=d.map((p)=>{let G=r.rate_counts?.[p]||0,f=r.rate_gib?.[p]||0,y=G/g*100;return{r:p,cnt:G,gib:f,pct:y}});return`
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
    </div>`}function gt(r){if(!r)return"";let d=r.est_output_gb||0,g=r.gpu_weights_gb??d,c=r.vision_gb||0,p=r.cpu_table_gb||0,G=r.source_size_gb||0,f=G>0?Math.max(0,Math.round((1-d/G)*100)):0,y=Math.max(d,0.01),B=[{label:"GPU Weights",val:g,cls:"seg-dense"},{label:"Vision (on-demand)",val:c,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:p,cls:"seg-cpu"}].filter((_)=>_.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${d.toFixed(2)} GiB</strong>${G>0?` <span class="muted">(${f}% smaller than ${G.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${B.map((_)=>`<div class="q-stack-seg ${_.cls}" style="width:${(_.val/y*100).toFixed(2)}%;" title="${_.label}: ${_.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${B.map((_)=>`<span class="q-dist-item"><span class="q-dist-swatch ${_.cls}"></span>${_.label}: <strong>${_.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function ht(r){let d=r.speed_curve;if(!d||d.length<2)return"";let g=480,c=64,p=6,G=6,f=8,y=8,B=Math.min(...d.map((h)=>h.gpu_gb??0)),_=Math.max(...d.map((h)=>h.gpu_gb??0)),l=Math.max(0.0001,_-B),u=r.bf16_tok_s??0,b=d.map((h)=>h.tok_s??0);if(u>0)b.push(u);if(r.est_tok_s!==void 0)b.push(r.est_tok_s);let m=Math.max(0,Math.min(...b)*0.85),F=Math.max(m+1,Math.max(...b)*1.08)-m,q=(h)=>p+(h-B)/l*(g-p-G),M=(h)=>f+(1-(h-m)/F)*(c-f-y),x=d.map((h)=>`${q(h.gpu_gb??B).toFixed(1)},${M(h.tok_s??m).toFixed(1)}`).join(" "),T=`${q(d[0].gpu_gb??B).toFixed(1)},${c-y} ${x} ${q(d[d.length-1].gpu_gb??_).toFixed(1)},${c-y}`,I=q(r.gpu_weights_gb??B),D=M(r.est_tok_s??m),P=u>0?M(u):-1,v=Math.max(...d.map((h)=>h.tok_s??0)),U=Math.min(...d.map((h)=>h.tok_s??0));return`
    <div style="margin-top:6px;">
      <svg viewBox="0 0 ${g} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;border:1px solid var(--or-border-soft);background:transparent;" aria-label="Decode speed versus GPU weights">
        ${P>=f&&P<=c-y?`<line x1="${p}" y1="${P.toFixed(1)}" x2="${g-G}" y2="${P.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" />`:""}
        <polygon points="${T}" fill="var(--or-accent)" fill-opacity="0.10" />
        <polyline points="${x}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
        <line x1="${I.toFixed(1)}" y1="${f}" x2="${I.toFixed(1)}" y2="${c-y}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" />
        <circle cx="${I.toFixed(1)}" cy="${D.toFixed(1)}" r="3.5" fill="var(--or-accent)" stroke="var(--or-bg)" stroke-width="1.2" />
      </svg>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${v.toFixed(1)} tok/s (${B.toFixed(1)}G)</span>
        ${u>0?`<span class="muted">BF16 ref: ${u.toFixed(1)} tok/s</span>`:""}
        <span>${U.toFixed(1)} tok/s (${_.toFixed(1)}G)</span>
      </div>
    </div>`}function _t(r){let d=r.speed_curve;if(!d||d.length<2)return"";let g=480,c=64,p=6,G=6,f=8,y=8,B=Math.min(...d.map((h)=>h.gpu_gb??0)),_=Math.max(...d.map((h)=>h.gpu_gb??0)),l=Math.max(0.0001,_-B),u=r.bf16_tok_s&&r.bf16_tok_s>0?1000/r.bf16_tok_s:0,b=d.map((h)=>h.step_ms??0);if(u>0)b.push(u);if(r.draft_step_ms!==void 0)b.push(r.draft_step_ms);let m=Math.max(0,Math.min(...b)*0.85),F=Math.max(m+0.05,Math.max(...b)*1.08)-m,q=(h)=>p+(h-B)/l*(g-p-G),M=(h)=>f+(1-(h-m)/F)*(c-f-y),x=d.map((h)=>`${q(h.gpu_gb??B).toFixed(1)},${M(h.step_ms??m).toFixed(1)}`).join(" "),T=`${q(d[0].gpu_gb??B).toFixed(1)},${c-y} ${x} ${q(d[d.length-1].gpu_gb??_).toFixed(1)},${c-y}`,I=q(r.gpu_weights_gb??B),D=M(r.draft_step_ms??m),P=u>0?M(u):-1,v=Math.min(...d.map((h)=>h.step_ms??0)),U=Math.max(...d.map((h)=>h.step_ms??0));return`
    <div style="margin-top:6px;">
      <svg viewBox="0 0 ${g} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;border:1px solid var(--or-border-soft);background:transparent;" aria-label="Draft step latency versus GPU weights">
        ${P>=f&&P<=c-y?`<line x1="${p}" y1="${P.toFixed(1)}" x2="${g-G}" y2="${P.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" />`:""}
        <polygon points="${T}" fill="var(--or-accent)" fill-opacity="0.10" />
        <polyline points="${x}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
        <line x1="${I.toFixed(1)}" y1="${f}" x2="${I.toFixed(1)}" y2="${c-y}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" />
        <circle cx="${I.toFixed(1)}" cy="${D.toFixed(1)}" r="3.5" fill="var(--or-accent)" stroke="var(--or-bg)" stroke-width="1.2" />
      </svg>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${v.toFixed(2)} ms (${B.toFixed(2)}G)</span>
        ${u>0?`<span class="muted">BF16 ref: ${u.toFixed(2)} ms</span>`:""}
        <span>${U.toFixed(2)} ms (${_.toFixed(2)}G)</span>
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
        ${_t(r)}
        ${H?`<div class="inline-msg err">${t(H)}</div>`:""}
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
        ${ht(r)}
        ${H?`<div class="inline-msg err">${t(H)}</div>`:""}
      </div>`}return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${o("Automatically calibrates on server startup when the GPU is idle (~2s, zero model weights loaded), or click to measure now.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${t(d||"GPU")}</span>
        <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Calibrate GPU (~2s)</button>
      </span>
    </div>
    ${H?`<div class="inline-msg err">${t(H)}</div>`:""}`}function pt(){let r=e.preflight;if(!r)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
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
    ${r.warnings.length>0?`<div class="inline-msg ${r.severity==="critical"?"err":"warn"}">${r.warnings.map((d)=>`<div>${t(d)}</div>`).join("")}</div>`:""}`}function it(r,d,g,c,p,G,f,y,B,_=!1){let l=Math.max(1,p-c),u=S(g,c,p),b=(u-c)/l*100,m=f!==void 0&&f>=c&&f<=p,w=m?(f-c)/l*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${r}">${d}</label>
        <span class="mono q-rail-readout ${_?"warn":""}" id="${r}-val">${t(G)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${m?`<div class="q-rail-safe" style="width:${w.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${_?"warn":""}" id="${r}-fill" style="width:${b.toFixed(2)}%;"></div>
          ${m?`<span class="q-rail-stop" style="left:${w.toFixed(2)}%;" title="${t(y||"")}"></span>`:""}
        </div>
        <input id="${r}" class="q-range" type="range" min="${c}" max="${p}" step="1" value="${Math.round(u)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${c}</span>
        ${m&&B?`<span class="q-safe-tag">${t(B)}</span>`:""}
        <span>${p}</span>
      </div>
    </div>`}function k(){let r=e.snap;if(!r)return'<div class="muted mono">Loading...</div>';let d=r.models.filter((v)=>v.kind==="base_bf16"),g=d.find((v)=>v.path===e.qSource)||d[0],c=e.preflight,p=vt(g,c),G=g?.size_gb||0,f=rt(g,c,e.qMode),y=R&&e.qOut?e.qOut:f,B=r.models.some((v)=>v.name.toLowerCase()===y.toLowerCase()),_=Math.max(1,r.hardware.cpu_cores||1),l=Math.max(1,Math.ceil(r.hardware.ram_total_gb||1)),u=Math.max(0,Math.floor((r.hardware.ram_total_gb||0)-(r.hardware.ram_used_gb||0))),b=r.hardware.vram_total_gb||0,m=Math.max(0,b-(r.hardware.vram_used_gb||0)),w=r.hardware.disk_free_gb||0,F=c?.gpu_weights_gb??null,q=c?.est_output_gb??null,M=c?.min_gpu_gb??8,x=c?.max_gpu_gb??16,T=e.qTargetGib!==null?S(e.qTargetGib,M,x):F??M+0.75*Math.max(0.01,x-M),I=dt(T,M,x),D=I/A*100,P=q!==null&&w>0&&q>w?q-w:0;return`
    <div class="quant-split">
      <div class="q-form-col">
        <div class="q-bay">
          <div class="q-source-head">
            <label for="q-source">Source Chassis (BF16 / FP16) ${o("Packs directly from full-precision base weights. Tensor roles (embeddings, PLE CPU tables, vision towers, routers, MoE experts, dense linears) are parsed directly from safetensors headers.")}</label>
            <span class="q-arch-badge mono ${p}">${p.toUpperCase()}</span>
          </div>
          ${d.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source">
                  ${d.map((v)=>`<option value="${t(v.path)}" ${v.path===g?.path?"selected":""}>${t(v.name)} (${v.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
          <div class="q-out-bar">
            <div class="q-out-meta">
              <span class="q-out-k mono">OUTPUT</span>
              ${R?`<input id="q-out" type="text" class="q-out-input mono" value="${t(y)}" placeholder="${t(f)}" />`:`<span id="q-out-auto" class="mono q-out-val" title="${t(y)}">${t(y)}</span>`}
            </div>
            <div class="q-out-actions">
              ${B?'<span class="q-exists-tag mono">EXISTS</span>':""}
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

          <div id="q-vram-bar-slot">${lt(c,b)}</div>

          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${o("Drag smoothly across the model's exact packable GPU weight range. Water solves Everett's single-multiplier Lagrangian across vertical-fusion groups to hit your exact byte budget with minimum distortion. Effective bpw counts all GPU-resident weights (quantized + BF16 embeddings/routers/norms + scales/padding).")}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${T.toFixed(2)} GiB${c?` (${(c.avg_bpw??0).toFixed(2)} bpw | ${(c.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
            </div>
            <div class="q-rail-wrap">
              <div class="q-rail-track" aria-hidden="true">
                <div class="q-rail-fill" id="q-target-gib-fill" style="width:${D.toFixed(2)}%;"></div>
              </div>
              <input
                id="q-target-gib"
                class="q-range"
                type="range"
                min="0"
                max="${A}"
                step="1"
                value="${I}"
                ${!c||x<=M?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${M.toFixed(2)} GiB${c?.min_avg_bpw?` (${c.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${x.toFixed(2)} GiB${c?.max_avg_bpw?` (${c.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${ct(c,b)}</div>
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
              <span class="mono muted q-alloc-summary">${O?"Manual override":`Auto (${_} cores | ${u} GiB RAM free | ${m.toFixed(1)} GiB VRAM free)`}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Packing resource allocation">
              <button type="button" class="seg-btn ${!O?"active":""}" data-qalloc="auto">Auto</button>
              <button type="button" class="seg-btn ${O?"active":""}" data-qalloc="manual">Manual</button>
            </div>
          </div>

          ${O?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${it("q-threads","CPU Threads",S(e.qThreads,1,_),1,_,`${Math.round(S(e.qThreads,1,_))}`)}
                    ${it("q-ram","RAM Cap",S(e.qMaxRam,1,l),1,l,`${Math.round(S(e.qMaxRam,1,l))} GiB`,u,`Free RAM: ${u} GiB`,`free ${u} GiB`,e.qMaxRam>u)}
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
          <button class="or-button" id="btn-start-quant" ${d.length===0||P>0?"disabled":""}>Start Pack</button>
          ${P>0?`<span class="inline-msg err">Insufficient disk: short ${P.toFixed(2)} GiB</span>`:""}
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
                  <strong>${G.toFixed(2)} GiB BF16</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">GPU WEIGHTS</span>
                  <strong class="q-accent-txt" id="q-prev-gpu">${F!==null?`${F.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">DISK PACKED</span>
                  <strong id="q-prev-out">${q!==null?`${q.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-linked-divider"></div>
                <div class="q-preview-row">
                  <span class="muted">DISK AFTER</span>
                  <strong id="q-prev-disk">${q!==null?`${Math.max(0,w-q).toFixed(1)} GiB free`:`${w.toFixed(1)} GiB free`}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">QUEUE</span>
                  <span class="muted">Idle, ready to pack</span>
                </div>
              </div>`:r.jobs.map((v)=>{let U=Math.round((v.progress||0)*100),h=v.status==="running"?"busy":v.status==="completed"?"ok":v.status==="paused"?"warn":v.status==="failed"?"err":"";return`
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${t(v.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${h}"></span>${t(v.status)} ${U}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${U}%;"></div></div>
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
  `}function E(r){let d=e.snap,g=d?.models.filter((l)=>l.kind==="base_bf16")||[];if(!e.qSource&&g[0])e.qSource=g[0].path;if(e.qMoe=ot,!O&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0;let c=()=>g.find((l)=>l.path===e.qSource)||g[0],p=()=>{let l=c();if(R){let u=document.getElementById("q-out");if(u)e.qOut=u.value.trim();if(e.qOut)return e.qOut}return rt(l,e.preflight,e.qMode)},G=()=>{let l=document.getElementById("q-desired-ctx");if(!l)return;l.addEventListener("input",(u)=>{let b=e.preflight,m=b?.native_max_context||0;if(!b||m<=0)return;let w=S(parseInt(u.target.value,10)||0,0,m);e.qDesiredCtx=w;let F=w/m*100,q=b.max_context||0,M=w>q&&q>0,x=document.getElementById("q-desired-ctx-fill");if(x)x.style.width=`${F.toFixed(2)}%`,x.classList.toggle("warn",M);let T=document.getElementById("q-desired-ctx-val");if(T)T.textContent=w>0?`${L(w)} tok (...)`:"0 tok (+0.00 GiB KV)",T.classList.toggle("warn",M);i()},{signal:r})},f=()=>{let l=document.getElementById("btn-calibrate-gpu");if(!l)return;l.addEventListener("click",async()=>{if(V)return;V=!0,H="";let u=document.getElementById("q-speed-slot");if(u)u.innerHTML=z(e.preflight,d?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),V=!1,i()}catch(b){if(V=!1,H=b.message||"GPU calibration failed.",u)u.innerHTML=z(e.preflight,d?.hardware.gpu_name||""),f()}},{signal:r})};f(),G();let y=()=>{let l=e.preflight,u=d?.hardware.vram_total_gb||0,b=document.getElementById("q-preflight-slot");if(b)b.innerHTML=pt();let m=document.getElementById("q-vram-bar-slot");if(m)m.innerHTML=lt(l,u);let w=document.getElementById("q-speed-slot");if(w)w.innerHTML=z(l,d?.hardware.gpu_name||""),f();let F=document.getElementById("q-desired-ctx-slot"),q=document.getElementById("q-desired-ctx");if(F&&document.activeElement!==q)F.innerHTML=ct(l,u),G();else if(l&&q){let K=document.getElementById("q-desired-ctx-val"),nt=l.desired_context??e.qDesiredCtx,mt=l.desired_kv_gb??0;if(K)K.textContent=nt>0?`${L(nt)} tok (+${mt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let M=document.getElementById("q-dist-slot");if(M)M.innerHTML=ut(l);let x=document.getElementById("q-ctx-disk-slot");if(x)x.innerHTML=gt(l);if(!l||!d)return;let T=l.min_gpu_gb??8,I=l.max_gpu_gb??16,D=l.gpu_weights_gb??l.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<T-0.0001||e.qTargetGib>I+0.0001)e.qTargetGib=S(D,T,I);let P=document.getElementById("q-target-gib"),v=dt(e.qTargetGib,T,I);if(P){if(P.disabled=I<=T,document.activeElement!==P)P.value=String(v)}let U=v/A*100,h=document.getElementById("q-target-gib-fill");if(h)h.style.width=`${U.toFixed(2)}%`;let j=document.getElementById("q-target-gib-val");if(j)j.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(l.avg_bpw??0).toFixed(2)} bpw | ${(l.avg_dense_bpw??0).toFixed(1)}b dense)`;let J=document.getElementById("q-min-lbl");if(J)J.textContent=`${T.toFixed(2)} GiB${l.min_avg_bpw?` (${l.min_avg_bpw.toFixed(2)} bpw)`:""}`;let Y=document.getElementById("q-max-lbl");if(Y)Y.textContent=`${I.toFixed(2)} GiB${l.max_avg_bpw?` (${l.max_avg_bpw.toFixed(2)} bpw)`:""}`;let N=d.hardware.disk_free_gb||0,X=document.getElementById("q-rate-summary");if(X)X.textContent=`${(l.avg_bpw??0).toFixed(2)} bpw eff`;let Z=document.getElementById("q-ctx-chip");if(Z)Z.textContent=l.is_drafter?"speculative drafter (shares target KV)":l.max_context?`fits ${L(l.max_context)} / ${L(l.native_max_context||l.max_context)} native`:"";let W=p();if(!R){e.qOut=W;let K=document.getElementById("q-out-auto");if(K)K.textContent=W,K.title=W}let tt=document.getElementById("q-prev-gpu");if(tt)tt.textContent=`${D.toFixed(2)} GiB`;let et=document.getElementById("q-prev-out");if(et)et.textContent=`${l.est_output_gb.toFixed(2)} GiB`;let st=document.getElementById("q-prev-disk");if(st)st.textContent=`${Math.max(0,N-l.est_output_gb).toFixed(1)} GiB free`;let at=document.getElementById("btn-start-quant");if(at)at.disabled=g.length===0||N>0&&l.est_output_gb>N},B=(l,u,b,m,w,F=!1)=>{let q=document.getElementById(`${l}-fill`),M=document.getElementById(`${l}-val`),x=S((u-b)/Math.max(0.05,m-b)*100,0,100);if(q)q.style.width=`${x.toFixed(2)}%`,q.classList.toggle("warn",F);if(M)M.textContent=w,M.classList.toggle("warn",F)};if(document.getElementById("q-source")?.addEventListener("change",(l)=>{e.qSource=l.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,Q="",i(),s()},{signal:r}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(R=!R,R&&!e.qOut)e.qOut=p();s()},{signal:r}),document.getElementById("q-target-gib")?.addEventListener("input",(l)=>{let u=e.preflight;if(!u)return;let b=u.min_gpu_gb??8,m=u.max_gpu_gb??16,w=S(parseInt(l.target.value,10)||0,0,A);e.qTargetGib=xt(w,b,m);let F=w/A,q=F*100,M=document.getElementById("q-target-gib-fill");if(M)M.style.width=`${q.toFixed(2)}%`;let x=document.getElementById("q-target-gib-val");if(x){let T=u.min_avg_bpw!==void 0&&u.max_avg_bpw!==void 0?u.min_avg_bpw+F*(u.max_avg_bpw-u.min_avg_bpw):u.avg_bpw;x.textContent=T!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${T.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:r}),document.querySelectorAll("[data-qmode]").forEach((l)=>{l.addEventListener("click",()=>{e.qMode=l.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((u)=>u.classList.toggle("active",u===l)),i()},{signal:r})}),document.querySelectorAll("[data-qalloc]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.qalloc==="manual";if(u===O)return;if(O=u,!O&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0,i();s()},{signal:r})}),document.getElementById("q-threads")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,d.hardware.cpu_cores||1);e.qThreads=S(parseInt(l.target.value,10)||1,1,u),B("q-threads",e.qThreads,1,u,`${e.qThreads}`),i()},{signal:r}),document.getElementById("q-ram")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),b=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0)));e.qMaxRam=S(parseFloat(l.target.value)||1,1,u),B("q-ram",e.qMaxRam,1,u,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>b),i()},{signal:r}),document.getElementById("q-gpu")?.addEventListener("change",(l)=>{e.qGpu=l.target.checked,i()},{signal:r}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:r}),window.addEventListener("water:preflight",y,{signal:r}),e.qSource){let l=p();if(!R)e.qOut=l;let u=$t(l);if(u!==Q&&!e.preflight)Q=u,i()}let _=async(l=!1)=>{let u=p();e.qOut=u;let b=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:u,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:b,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:l})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(m){if(m.busy&&m.lease?.state==="serving"&&!l)e.confirmModal={title:"Unload serving model",body:`Unload ${m.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await _(!0)}},s();else e.quantErr=m.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>_(!1),{signal:r}),document.querySelectorAll("[data-jact]").forEach((l)=>{l.addEventListener("click",async()=>{let u=l.dataset.jact,b=l.dataset.jid,m=async(w=!1)=>{try{await a(`/api/v1/jobs/${b}/${u}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:w})}),e.quantErr="",await n()}catch(F){if(u==="resume"&&F.busy&&F.lease?.state==="serving"&&!w)e.confirmModal={title:"Unload serving model",body:`Unload ${F.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await m(!0)}},s();else e.quantErr=F.message,s()}};await m(!1)},{signal:r})}),document.querySelectorAll("[data-janalyze]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(u)}`},{signal:r})})}
export{k,E};

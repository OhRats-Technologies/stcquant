import{t,o,C,e,s,a,n,i}from"/assets/chunk-aay4s52m.js";var rt=3,O=1000;function ht(r){if(r?.supported_dense_rates&&r.supported_dense_rates.length>0)return[...r.supported_dense_rates].sort((d,p)=>d-p).map((d)=>d.toFixed(1));if(r?.rate_gib)return Object.keys(r.rate_gib).sort((d,p)=>parseFloat(d)-parseFloat(p));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var D=!1,V=!1,J="",z=!1,K="";function R(r,d,p){return Math.max(d,Math.min(p,r))}function $t(r,d){if(d?.is_drafter)return"drafter";if(d&&((d.moe_gb??0)>0||(d.moe_frac??0)>0))return"moe";if(!r)return"dense";if(r.kind==="water_drafter")return"drafter";let p=`${r.model_type||""} ${r.arch||""} ${r.name||""}`.toLowerCase();if(p.includes("draft")||p.includes("mtp")||p.includes("dflash")||p.includes("eagle")||p.includes("medusa"))return"drafter";if(p.includes("moe"))return"moe";return"dense"}function U(r){if(r>=1048576)return"1M";if(r>=1024)return`${Math.round(r/1024)}K`;return String(r)}function dt(r,d,p){if(!r)return"Water-Quant";let g=(r.name.includes("/")?r.name.split("/").pop()||r.name:r.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),h=d?.avg_bpw??d?.avg_dense_bpw??e.qDense,f=p==="two_sided"?"-2s":"";return`${g}-Water-${h.toFixed(1)}bpw${f}`}function xt(r){let d=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${r}|${d}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function lt(r,d,p){let c=p-d;if(c<=0.000001)return O;return Math.round(R((r-d)/c,0,1)*O)}function _t(r,d,p){if(r<=0)return d;if(r>=O)return p;return d+r/O*(p-d)}function ct(r,d){let p=r?.gpu_weights_gb??null,c=r?.runtime_overhead_gb??0,g=r?.headroom_gb??0,h=r?.desired_kv_gb??0,f=r?.desired_context??0,y=r?.runtime_vram_gb??(p!==null?p+c+h:null),G=r?.dense_gb!==void 0?r.dense_gb:r?.rate_gib?Object.values(r.rate_gib).reduce((_,T)=>_+(T||0),0):0,q=r?.moe_gb||0,l=r?.moe_rate_used??rt,u=r?.embed_gb||0,v=r?.other_gpu_gb||0,m=y!==null?y+g:null,x=Math.max(d,m??1,1),M=m!==null&&d>0&&m>d,F=m!==null&&d>0?Math.max(0,d-m):0,w=[{key:"dense",label:"Dense",val:G,cls:"seg-dense"},{key:"moe",label:`MoE ${l.toFixed(1)}b`,val:q,cls:"seg-moe"},{key:"embed",label:"Embed BF16",val:u,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:v,cls:"seg-other"},{key:"cuda",label:"CUDA",val:c,cls:"seg-cuda"},{key:"kv",label:f>0?`KV (${U(f)})`:"KV",val:h,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:g,cls:"seg-headroom"}].filter((_)=>_.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-big-stats mono">
        <span class="q-big-val ${M?"err":""}">${y!==null?r?.is_drafter?`+${y.toFixed(2)} GiB`:`${y.toFixed(2)} GiB`:"..."}</span>
        <span class="q-big-sub muted">${r?.is_drafter?`add-on drafter VRAM (shares target CUDA &amp; KV on ${d.toFixed(0)} GiB GPU)`:d>0?`of ${d.toFixed(0)} GiB GPU VRAM${g>0?` (+${g.toFixed(1)}G headroom)`:""}`:""}</span>
      </div>
      <div class="q-stack-bar ${M?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${w.map((_)=>`<div class="q-stack-seg ${_.cls}" style="width:${(_.val/x*100).toFixed(2)}%;" title="${_.label}: ${_.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${w.map((_)=>`<span class="q-dist-item"><span class="q-dist-swatch ${_.cls}"></span>${_.label}: <strong>${_.val.toFixed(2)}G</strong></span>`).join("")}
        ${d>0&&m!==null?`<span class="q-dist-item ${M?"err":""}"><span class="q-dist-swatch seg-free"></span>${M?`Over VRAM: <strong>+${(m-d).toFixed(2)}G</strong>`:`Free for KV: <strong>${F.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function ut(r,d){if(!r||r.is_drafter)return"";let p=r.native_max_context||0;if(p<=0)return"";let c=r.max_context||0,g=r.bf16_max_context||0,h=r.bf16_kv_gb||0,f=r.k4v2_max_context||0,y=r.k4v2_kv_gb||0,G=Boolean(r.supports_quant_kv),q=R(g/p*100,0,100),l=G&&f>g?R((f-g)/p*100,0,100-q):0,u=R(e.qDesiredCtx,0,p),v=u/p*100,m=R(c/p*100,0,100),x=u>c&&c>0,M=r.desired_kv_gb??0,F=Math.round(m),w=u>0?`${u.toLocaleString()} tok (+${M.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${o("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${x?"warn":""}" id="q-desired-ctx-val">${t(w)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${q>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${q.toFixed(2)}%;"></div>`:""}
          ${l>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${q.toFixed(2)}%;width:${l.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${x?"warn":""}" id="q-desired-ctx-fill" style="width:${v.toFixed(2)}%;"></div>
          ${c>0?`<span class="q-rail-stop" style="left:${m.toFixed(2)}%;" title="Max fittable on ${d.toFixed(0)} GiB GPU: ${c.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${p}" step="1" value="${u}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${U(g)}</strong> <span class="muted">(${h.toFixed(2)}G)</span></span>
        ${G?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${U(f)}</strong> <span class="muted">(${y.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${c>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${U(c)} on ${d.toFixed(0)}G (${F}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${U(p)}</strong></span>
      </div>
    </div>`}function pt(r){if(!r||!r.rate_counts||!r.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let d=ht(r),p=d.reduce((g,h)=>g+(r.rate_counts?.[h]||0),0);if(p<=0)return"";let c=d.map((g)=>{let h=r.rate_counts?.[g]||0,f=r.rate_gib?.[g]||0,y=h/p*100;return{r:g,cnt:h,gib:f,pct:y}});return`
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
    </div>`}function gt(r){if(!r)return"";let d=r.est_output_gb||0,p=r.gpu_weights_gb??d,c=r.vision_gb||0,g=r.cpu_table_gb||0,h=r.source_size_gb||0,f=h>0?Math.max(0,Math.round((1-d/h)*100)):0,y=Math.max(d,0.01),G=[{label:"GPU Weights",val:p,cls:"seg-dense"},{label:"Vision (on-demand)",val:c,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:g,cls:"seg-cpu"}].filter((q)=>q.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${d.toFixed(2)} GiB</strong>${h>0?` <span class="muted">(${f}% smaller than ${h.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${G.map((q)=>`<div class="q-stack-seg ${q.cls}" style="width:${(q.val/y*100).toFixed(2)}%;" title="${q.label}: ${q.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${G.map((q)=>`<span class="q-dist-item"><span class="q-dist-swatch ${q.cls}"></span>${q.label}: <strong>${q.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function ft(r){let d=r.speed_curve;if(!d||d.length<2)return"";let p=480,c=64,g=6,h=6,f=8,y=8,G=Math.min(...d.map((S)=>S.gpu_gb??0)),q=Math.max(...d.map((S)=>S.gpu_gb??0)),l=Math.max(0.0001,q-G),u=r.bf16_tok_s??0,v=d.map((S)=>S.tok_s??0);if(u>0)v.push(u);if(r.est_tok_s!==void 0)v.push(r.est_tok_s);let m=Math.max(0,Math.min(...v)*0.85),M=Math.max(m+1,Math.max(...v)*1.08)-m,F=(S)=>g+(S-G)/l*(p-g-h),w=(S)=>f+(1-(S-m)/M)*(c-f-y),_=d.map((S)=>`${F(S.gpu_gb??G).toFixed(1)},${w(S.tok_s??m).toFixed(1)}`).join(" "),T=`${F(d[0].gpu_gb??G).toFixed(1)},${c-y} ${_} ${F(d[d.length-1].gpu_gb??q).toFixed(1)},${c-y}`,P=F(r.gpu_weights_gb??G),H=w(r.est_tok_s??m),I=u>0?w(u):-1,b=Math.max(...d.map((S)=>S.tok_s??0)),A=Math.min(...d.map((S)=>S.tok_s??0));return`
    <div style="margin-top:6px;">
      <svg viewBox="0 0 ${p} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;border:1px solid var(--or-border-soft);background:transparent;" aria-label="Decode speed versus GPU weights">
        ${I>=f&&I<=c-y?`<line x1="${g}" y1="${I.toFixed(1)}" x2="${p-h}" y2="${I.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" />`:""}
        <polygon points="${T}" fill="var(--or-accent)" fill-opacity="0.10" />
        <polyline points="${_}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
        <line x1="${P.toFixed(1)}" y1="${f}" x2="${P.toFixed(1)}" y2="${c-y}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" />
        <circle cx="${P.toFixed(1)}" cy="${H.toFixed(1)}" r="3.5" fill="var(--or-accent)" stroke="var(--or-bg)" stroke-width="1.2" />
      </svg>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${b.toFixed(1)} tok/s (${G.toFixed(1)}G)</span>
        ${u>0?`<span class="muted">BF16 ref: ${u.toFixed(1)} tok/s</span>`:""}
        <span>${A.toFixed(1)} tok/s (${q.toFixed(1)}G)</span>
      </div>
    </div>`}function qt(r){let d=r.speed_curve;if(!d||d.length<2)return"";let p=480,c=64,g=6,h=6,f=8,y=8,G=Math.min(...d.map((B)=>B.gpu_gb??0)),q=Math.max(...d.map((B)=>B.gpu_gb??0)),l=Math.max(0.0001,q-G),u=(B)=>B&&B>0?1000/B:0,v=r.bf16_tok_s&&r.bf16_tok_s>0?r.bf16_tok_s:0,m=u(r.draft_step_ms),x=d.map((B)=>u(B.step_ms));if(v>0)x.push(v);if(m>0)x.push(m);let M=Math.max(0,Math.min(...x)*0.85),w=Math.max(M+1,Math.max(...x)*1.08)-M,_=(B)=>g+(B-G)/l*(p-g-h),T=(B)=>f+(1-(B-M)/w)*(c-f-y),P=d.map((B)=>`${_(B.gpu_gb??G).toFixed(1)},${T(u(B.step_ms)).toFixed(1)}`).join(" "),H=`${_(d[0].gpu_gb??G).toFixed(1)},${c-y} ${P} ${_(d[d.length-1].gpu_gb??q).toFixed(1)},${c-y}`,I=_(r.gpu_weights_gb??G),b=T(m),A=v>0?T(v):-1,S=Math.max(...d.map((B)=>u(B.step_ms))),W=Math.min(...d.map((B)=>u(B.step_ms)));return`
    <div style="margin-top:6px;">
      <svg viewBox="0 0 ${p} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;border:1px solid var(--or-border-soft);background:transparent;" aria-label="Draft steps per second versus GPU weights">
        ${A>=f&&A<=c-y?`<line x1="${g}" y1="${A.toFixed(1)}" x2="${p-h}" y2="${A.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" />`:""}
        <polygon points="${H}" fill="var(--or-accent)" fill-opacity="0.10" />
        <polyline points="${P}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
        <line x1="${I.toFixed(1)}" y1="${f}" x2="${I.toFixed(1)}" y2="${c-y}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" />
        <circle cx="${I.toFixed(1)}" cy="${b.toFixed(1)}" r="3.5" fill="var(--or-accent)" stroke="var(--or-bg)" stroke-width="1.2" />
      </svg>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${Math.round(S).toLocaleString()} steps/s (${G.toFixed(2)}G)</span>
        ${v>0?`<span class="muted">BF16 ref: ${Math.round(v).toLocaleString()} steps/s</span>`:""}
        <span>${Math.round(W).toLocaleString()} steps/s (${q.toFixed(2)}G)</span>
      </div>
    </div>`}function Q(r,d){if(!r)return"";if(z)return`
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
        ${qt(r)}
        ${K?`<div class="inline-msg err">${t(K)}</div>`:""}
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
        ${ft(r)}
        ${K?`<div class="inline-msg err">${t(K)}</div>`:""}
      </div>`}return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${o("Automatically calibrates on server startup when the GPU is idle (~2s, zero model weights loaded), or click to measure now.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${t(d||"GPU")}</span>
        <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Calibrate GPU (~2s)</button>
      </span>
    </div>
    ${K?`<div class="inline-msg err">${t(K)}</div>`:""}`}function mt(r){if(!r||r.weight_snr_db===void 0)return"";let d=r.weight_snr_db,p=r.shannon_gap_db??0,c=r.uniform_mse_gain_pct??0,g=r.kkt_moe_gap_bpw??0,h=r.speed_curve?.filter((y)=>y.snr_db!==void 0)||[],f="";if(h.length>=2){let m=Math.min(...h.map((L)=>L.gpu_gb??0)),x=Math.max(...h.map((L)=>L.gpu_gb??0)),M=Math.max(0.0001,x-m),F=h.map((L)=>Math.min(50,L.snr_db??0));F.push(Math.min(50,d));let w=Math.max(0,Math.min(...F)-1.5),T=Math.max(w+2,Math.max(...F)+1.5)-w,P=(L)=>6+(L-m)/M*468,H=(L)=>8+(1-(Math.min(50,L)-w)/T)*40,I=h.map((L)=>`${P(L.gpu_gb??m).toFixed(1)},${H(L.snr_db??w).toFixed(1)}`).join(" "),b=`${P(h[0].gpu_gb??m).toFixed(1)},48 ${I} ${P(h[h.length-1].gpu_gb??x).toFixed(1)},48`,A=P(r.gpu_weights_gb??m),S=H(d),W=Math.min(...h.map((L)=>L.snr_db??0)),B=Math.max(...h.map((L)=>L.snr_db??0));f=`
      <div style="margin-top:6px;">
        <svg viewBox="0 0 480 56" preserveAspectRatio="none" style="width:100%;height:50px;display:block;border:1px solid var(--or-border-soft);background:transparent;" aria-label="Weight SNR dB versus GPU weights">
          <polygon points="${b}" fill="var(--or-positive)" fill-opacity="0.10" />
          <polyline points="${I}" fill="none" stroke="var(--or-positive)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${A.toFixed(1)}" y1="8" x2="${A.toFixed(1)}" y2="48" stroke="var(--or-positive)" stroke-opacity="0.35" stroke-width="1" />
          <circle cx="${A.toFixed(1)}" cy="${S.toFixed(1)}" r="3.5" fill="var(--or-positive)" stroke="var(--or-bg)" stroke-width="1.2" />
        </svg>
        <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
          <span>${W.toFixed(1)} dB (${m.toFixed(1)}G)</span>
          <span class="muted">higher SNR = lower weight error</span>
          <span>${B>=59?"Lossless":`${B.toFixed(1)} dB`} (${x.toFixed(1)}G)</span>
        </div>
      </div>`}return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>RATE-DISTORTION LAWS ${o("Exact mathematical estimates from Water/Allocation/EnergyDensity.lean & Water/Codec/OperatingPoints.lean. Weight SNR = -10 log10(weighted MSE); Shannon Gap = dB above Gaussian 4^(-R) limit; Everett Gain = % MSE saved vs uniform allocation at the exact same byte budget.")}</span>
        <span>${r.fisher_calibrated&&r.kl_pred!==void 0?`Pred KL: <strong>${r.kl_pred.toFixed(4)}</strong>`:'<span class="muted">Prior: E=1 (structural)</span>'}</span>
      </div>
      <div class="q-dist-legend mono">
        <span class="q-dist-item">Weight SNR: <strong>${d>=59?"Lossless":`${d.toFixed(1)} dB`}</strong></span>
        <span class="q-dist-item">Shannon Gap: <strong>+${p.toFixed(2)} dB</strong></span>
        ${c>0.1?`<span class="q-dist-item">Everett vs Uniform: <strong>-${c.toFixed(1)}% MSE</strong></span>`:""}
        ${g>0.05?`<span class="q-dist-item">KKT MoE Gap: <strong>+${g.toFixed(2)} bpw</strong></span>`:""}
      </div>
      ${f}
    </div>`}function bt(){let r=e.preflight;if(!r)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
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
    ${r.warnings.length>0?`<div class="inline-msg ${r.severity==="critical"?"err":"warn"}">${r.warnings.map((d)=>`<div>${t(d)}</div>`).join("")}</div>`:""}`}function ot(r,d,p,c,g,h,f,y,G,q=!1){let l=Math.max(1,g-c),u=R(p,c,g),v=(u-c)/l*100,m=f!==void 0&&f>=c&&f<=g,x=m?(f-c)/l*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${r}">${d}</label>
        <span class="mono q-rail-readout ${q?"warn":""}" id="${r}-val">${t(h)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${m?`<div class="q-rail-safe" style="width:${x.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${q?"warn":""}" id="${r}-fill" style="width:${v.toFixed(2)}%;"></div>
          ${m?`<span class="q-rail-stop" style="left:${x.toFixed(2)}%;" title="${t(y||"")}"></span>`:""}
        </div>
        <input id="${r}" class="q-range" type="range" min="${c}" max="${g}" step="1" value="${Math.round(u)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${c}</span>
        ${m&&G?`<span class="q-safe-tag">${t(G)}</span>`:""}
        <span>${g}</span>
      </div>
    </div>`}function k(){let r=e.snap;if(!r)return'<div class="muted mono">Loading...</div>';let d=r.models.filter((b)=>b.kind==="base_bf16"),p=d.find((b)=>b.path===e.qSource)||d[0],c=e.preflight,g=$t(p,c),h=p?.size_gb||0,f=dt(p,c,e.qMode),y=D&&e.qOut?e.qOut:f,G=r.models.some((b)=>b.name.toLowerCase()===y.toLowerCase()),q=Math.max(1,r.hardware.cpu_cores||1),l=Math.max(1,Math.ceil(r.hardware.ram_total_gb||1)),u=Math.max(0,Math.floor((r.hardware.ram_total_gb||0)-(r.hardware.ram_used_gb||0))),v=r.hardware.vram_total_gb||0,m=Math.max(0,v-(r.hardware.vram_used_gb||0)),x=r.hardware.disk_free_gb||0,M=c?.gpu_weights_gb??null,F=c?.est_output_gb??null,w=c?.min_gpu_gb??8,_=c?.max_gpu_gb??16,T=e.qTargetGib!==null?R(e.qTargetGib,w,_):M??w+0.75*Math.max(0.01,_-w),P=lt(T,w,_),H=P/O*100,I=F!==null&&x>0&&F>x?F-x:0;return`
    <div class="quant-split">
      <div class="q-form-col">
        <div class="q-bay">
          <div class="q-source-head">
            <label for="q-source">Source Chassis (BF16 / FP16) ${o("Packs directly from full-precision base weights. Tensor roles (embeddings, PLE CPU tables, vision towers, routers, MoE experts, dense linears) are parsed directly from safetensors headers.")}</label>
            <span class="q-arch-badge mono ${g}">${g.toUpperCase()}</span>
          </div>
          ${d.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source">
                  ${d.map((b)=>`<option value="${t(b.path)}" ${b.path===p?.path?"selected":""}>${t(b.name)} (${b.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
          <div class="q-out-bar">
            <div class="q-out-meta">
              <span class="q-out-k mono">OUTPUT</span>
              ${D?`<input id="q-out" type="text" class="q-out-input mono" value="${t(y)}" placeholder="${t(f)}" />`:`<span id="q-out-auto" class="mono q-out-val" title="${t(y)}">${t(y)}</span>`}
            </div>
            <div class="q-out-actions">
              ${G?'<span class="q-exists-tag mono">EXISTS</span>':""}
              <button type="button" class="text-action" id="q-toggle-out">${D?"Auto":"Edit"}</button>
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
              ${c?.is_drafter?"speculative drafter (shares target KV)":c&&c.max_context?`fits ${U(c.max_context)} / ${U(c.native_max_context||c.max_context)} native`:""}
            </span>
          </div>

          <div id="q-vram-bar-slot">${ct(c,v)}</div>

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
                max="${O}"
                step="1"
                value="${P}"
                ${!c||_<=w?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${w.toFixed(2)} GiB${c?.min_avg_bpw?` (${c.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${_.toFixed(2)} GiB${c?.max_avg_bpw?` (${c.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${ut(c,v)}</div>
          <div id="q-speed-slot">${Q(c,r.hardware.gpu_name)}</div>
          <div id="q-laws-slot">${mt(c)}</div>

          <div id="q-dist-slot">${pt(c)}</div>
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
              <span class="mono muted q-alloc-summary">${V?"Manual override":`Auto (${q} cores | ${u} GiB RAM free | ${m.toFixed(1)} GiB VRAM free)`}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Packing resource allocation">
              <button type="button" class="seg-btn ${!V?"active":""}" data-qalloc="auto">Auto</button>
              <button type="button" class="seg-btn ${V?"active":""}" data-qalloc="manual">Manual</button>
            </div>
          </div>

          ${V?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${ot("q-threads","CPU Threads",R(e.qThreads,1,q),1,q,`${Math.round(R(e.qThreads,1,q))}`)}
                    ${ot("q-ram","RAM Cap",R(e.qMaxRam,1,l),1,l,`${Math.round(R(e.qMaxRam,1,l))} GiB`,u,`Free RAM: ${u} GiB`,`free ${u} GiB`,e.qMaxRam>u)}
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

        <div id="q-preflight-slot" class="q-preflight-slot">${bt()}</div>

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
                  <strong>${h.toFixed(2)} GiB BF16</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">GPU WEIGHTS</span>
                  <strong class="q-accent-txt" id="q-prev-gpu">${M!==null?`${M.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">DISK PACKED</span>
                  <strong id="q-prev-out">${F!==null?`${F.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-linked-divider"></div>
                <div class="q-preview-row">
                  <span class="muted">DISK AFTER</span>
                  <strong id="q-prev-disk">${F!==null?`${Math.max(0,x-F).toFixed(1)} GiB free`:`${x.toFixed(1)} GiB free`}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">QUEUE</span>
                  <span class="muted">Idle, ready to pack</span>
                </div>
              </div>`:r.jobs.map((b)=>{let A=Math.round((b.progress||0)*100),S=b.status==="running"?"busy":b.status==="completed"?"ok":b.status==="paused"?"warn":b.status==="failed"?"err":"";return`
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${t(b.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${S}"></span>${t(b.status)} ${A}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${A}%;"></div></div>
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
  `}function E(r){let d=e.snap,p=d?.models.filter((l)=>l.kind==="base_bf16")||[];if(!e.qSource&&p[0])e.qSource=p[0].path;if(e.qMoe=rt,!V&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0;let c=()=>p.find((l)=>l.path===e.qSource)||p[0],g=()=>{let l=c();if(D){let u=document.getElementById("q-out");if(u)e.qOut=u.value.trim();if(e.qOut)return e.qOut}return dt(l,e.preflight,e.qMode)},h=()=>{let l=document.getElementById("q-desired-ctx");if(!l)return;l.addEventListener("input",(u)=>{let v=e.preflight,m=v?.native_max_context||0;if(!v||m<=0)return;let x=R(parseInt(u.target.value,10)||0,0,m);e.qDesiredCtx=x;let M=x/m*100,F=v.max_context||0,w=x>F&&F>0,_=document.getElementById("q-desired-ctx-fill");if(_)_.style.width=`${M.toFixed(2)}%`,_.classList.toggle("warn",w);let T=document.getElementById("q-desired-ctx-val");if(T)T.textContent=x>0?`${x.toLocaleString()} tok (...)`:"0 tok (+0.00 GiB KV)",T.classList.toggle("warn",w);i()},{signal:r})},f=()=>{let l=document.getElementById("btn-calibrate-gpu");if(!l)return;l.addEventListener("click",async()=>{if(z)return;z=!0,K="";let u=document.getElementById("q-speed-slot");if(u)u.innerHTML=Q(e.preflight,d?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),z=!1,i()}catch(v){if(z=!1,K=v.message||"GPU calibration failed.",u)u.innerHTML=Q(e.preflight,d?.hardware.gpu_name||""),f()}},{signal:r})};f(),h();let y=()=>{let l=e.preflight,u=d?.hardware.vram_total_gb||0,v=document.getElementById("q-preflight-slot");if(v)v.innerHTML=bt();let m=document.getElementById("q-vram-bar-slot");if(m)m.innerHTML=ct(l,u);let x=document.getElementById("q-speed-slot");if(x)x.innerHTML=Q(l,d?.hardware.gpu_name||""),f();let M=document.getElementById("q-laws-slot");if(M)M.innerHTML=mt(l);let F=document.getElementById("q-desired-ctx-slot"),w=document.getElementById("q-desired-ctx");if(F&&document.activeElement!==w)F.innerHTML=ut(l,u),h();else if(l&&w){let N=document.getElementById("q-desired-ctx-val"),it=l.desired_context??e.qDesiredCtx,vt=l.desired_kv_gb??0;if(N)N.textContent=it>0?`${it.toLocaleString()} tok (+${vt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let _=document.getElementById("q-dist-slot");if(_)_.innerHTML=pt(l);let T=document.getElementById("q-ctx-disk-slot");if(T)T.innerHTML=gt(l);if(!l||!d)return;let P=l.min_gpu_gb??8,H=l.max_gpu_gb??16,I=l.gpu_weights_gb??l.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<P-0.0001||e.qTargetGib>H+0.0001)e.qTargetGib=R(I,P,H);let b=document.getElementById("q-target-gib"),A=lt(e.qTargetGib,P,H);if(b){if(b.disabled=H<=P,document.activeElement!==b)b.value=String(A)}let S=A/O*100,W=document.getElementById("q-target-gib-fill");if(W)W.style.width=`${S.toFixed(2)}%`;let B=document.getElementById("q-target-gib-val");if(B)B.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(l.avg_bpw??0).toFixed(2)} bpw | ${(l.avg_dense_bpw??0).toFixed(1)}b dense)`;let L=document.getElementById("q-min-lbl");if(L)L.textContent=`${P.toFixed(2)} GiB${l.min_avg_bpw?` (${l.min_avg_bpw.toFixed(2)} bpw)`:""}`;let X=document.getElementById("q-max-lbl");if(X)X.textContent=`${H.toFixed(2)} GiB${l.max_avg_bpw?` (${l.max_avg_bpw.toFixed(2)} bpw)`:""}`;let j=d.hardware.disk_free_gb||0,Z=document.getElementById("q-rate-summary");if(Z)Z.textContent=`${(l.avg_bpw??0).toFixed(2)} bpw eff`;let tt=document.getElementById("q-ctx-chip");if(tt)tt.textContent=l.is_drafter?"speculative drafter (shares target KV)":l.max_context?`fits ${U(l.max_context)} / ${U(l.native_max_context||l.max_context)} native`:"";let Y=g();if(!D){e.qOut=Y;let N=document.getElementById("q-out-auto");if(N)N.textContent=Y,N.title=Y}let et=document.getElementById("q-prev-gpu");if(et)et.textContent=`${I.toFixed(2)} GiB`;let st=document.getElementById("q-prev-out");if(st)st.textContent=`${l.est_output_gb.toFixed(2)} GiB`;let at=document.getElementById("q-prev-disk");if(at)at.textContent=`${Math.max(0,j-l.est_output_gb).toFixed(1)} GiB free`;let nt=document.getElementById("btn-start-quant");if(nt)nt.disabled=p.length===0||j>0&&l.est_output_gb>j},G=(l,u,v,m,x,M=!1)=>{let F=document.getElementById(`${l}-fill`),w=document.getElementById(`${l}-val`),_=R((u-v)/Math.max(0.05,m-v)*100,0,100);if(F)F.style.width=`${_.toFixed(2)}%`,F.classList.toggle("warn",M);if(w)w.textContent=x,w.classList.toggle("warn",M)};if(document.getElementById("q-source")?.addEventListener("change",(l)=>{e.qSource=l.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,J="",i(),s()},{signal:r}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(D=!D,D&&!e.qOut)e.qOut=g();s()},{signal:r}),document.getElementById("q-target-gib")?.addEventListener("input",(l)=>{let u=e.preflight;if(!u)return;let v=u.min_gpu_gb??8,m=u.max_gpu_gb??16,x=R(parseInt(l.target.value,10)||0,0,O);e.qTargetGib=_t(x,v,m);let M=x/O,F=M*100,w=document.getElementById("q-target-gib-fill");if(w)w.style.width=`${F.toFixed(2)}%`;let _=document.getElementById("q-target-gib-val");if(_){let T=u.min_avg_bpw!==void 0&&u.max_avg_bpw!==void 0?u.min_avg_bpw+M*(u.max_avg_bpw-u.min_avg_bpw):u.avg_bpw;_.textContent=T!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${T.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:r}),document.querySelectorAll("[data-qmode]").forEach((l)=>{l.addEventListener("click",()=>{e.qMode=l.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((u)=>u.classList.toggle("active",u===l)),i()},{signal:r})}),document.querySelectorAll("[data-qalloc]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.qalloc==="manual";if(u===V)return;if(V=u,!V&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0,i();s()},{signal:r})}),document.getElementById("q-threads")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,d.hardware.cpu_cores||1);e.qThreads=R(parseInt(l.target.value,10)||1,1,u),G("q-threads",e.qThreads,1,u,`${e.qThreads}`),i()},{signal:r}),document.getElementById("q-ram")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),v=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0)));e.qMaxRam=R(parseFloat(l.target.value)||1,1,u),G("q-ram",e.qMaxRam,1,u,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>v),i()},{signal:r}),document.getElementById("q-gpu")?.addEventListener("change",(l)=>{e.qGpu=l.target.checked,i()},{signal:r}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:r}),window.addEventListener("water:preflight",y,{signal:r}),e.qSource){let l=g();if(!D)e.qOut=l;let u=xt(l);if(u!==J&&!e.preflight)J=u,i()}let q=async(l=!1)=>{let u=g();e.qOut=u;let v=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:u,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:v,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:l})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(m){if(m.busy&&m.lease?.state==="serving"&&!l)e.confirmModal={title:"Unload serving model",body:`Unload ${m.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await q(!0)}},s();else e.quantErr=m.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>q(!1),{signal:r}),document.querySelectorAll("[data-jact]").forEach((l)=>{l.addEventListener("click",async()=>{let u=l.dataset.jact,v=l.dataset.jid,m=async(x=!1)=>{try{await a(`/api/v1/jobs/${v}/${u}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:x})}),e.quantErr="",await n()}catch(M){if(u==="resume"&&M.busy&&M.lease?.state==="serving"&&!x)e.confirmModal={title:"Unload serving model",body:`Unload ${M.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await m(!0)}},s();else e.quantErr=M.message,s()}};await m(!1)},{signal:r})}),document.querySelectorAll("[data-janalyze]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(u)}`},{signal:r})})}
export{k,E};

import{t,o,f,H,e,s,a,n,i}from"/assets/chunk-xa0tf0pd.js";var xt="https://github.com/OhRats-Technologies/stcquant/blob/main/Water",J=(r,d)=>`<a href="${xt}/${r}" target="_blank" rel="noopener noreferrer">${d}</a>`,lt=3,V=1000;function _t(r){if(r?.supported_dense_rates&&r.supported_dense_rates.length>0)return[...r.supported_dense_rates].sort((d,p)=>d-p).map((d)=>d.toFixed(1));if(r?.rate_gib)return Object.keys(r.rate_gib).sort((d,p)=>parseFloat(d)-parseFloat(p));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var O=!1,z=!1,tt="",X=!1,W="";function L(r,d,p){return Math.max(d,Math.min(p,r))}function ft(r,d){if(d?.is_drafter)return"drafter";if(d&&((d.moe_gb??0)>0||(d.moe_frac??0)>0))return"moe";if(!r)return"dense";if(r.kind==="water_drafter")return"drafter";let p=`${r.model_type||""} ${r.arch||""} ${r.name||""}`.toLowerCase();if(p.includes("draft")||p.includes("mtp")||p.includes("dflash")||p.includes("eagle")||p.includes("medusa"))return"drafter";if(p.includes("moe"))return"moe";return"dense"}function K(r){if(r>=1048576)return"1M";if(r>=1024)return`${Math.round(r/1024)}K`;return String(r)}function ct(r,d,p){if(!r)return"Water-Quant";let g=(r.name.includes("/")?r.name.split("/").pop()||r.name:r.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),v=d?.avg_bpw??d?.avg_dense_bpw??e.qDense,w=p==="two_sided"?"-2s":"";return`${g}-Water-${v.toFixed(1)}bpw${w}`}function qt(r){let d=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${r}|${d}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function ut(r,d,p){let c=p-d;if(c<=0.000001)return V;return Math.round(L((r-d)/c,0,1)*V)}function yt(r,d,p){if(r<=0)return d;if(r>=V)return p;return d+r/V*(p-d)}function pt(r,d){let p=r?.gpu_weights_gb??null,c=r?.runtime_overhead_gb??0,g=r?.headroom_gb??0,v=r?.desired_kv_gb??0,w=r?.desired_context??0,F=r?.runtime_vram_gb??(p!==null?p+c+v:null),G=r?.dense_gb!==void 0?r.dense_gb:r?.rate_gib?Object.values(r.rate_gib).reduce((q,R)=>q+(R||0),0):0,k=r?.moe_gb||0,l=r?.moe_rate_used??lt,u=r?.embed_gb||0,h=r?.other_gpu_gb||0,m=F!==null?F+g:null,x=Math.max(d,m??1,1),M=m!==null&&d>0&&m>d,B=m!==null&&d>0?Math.max(0,d-m):0,y=[{key:"dense",label:"Dense",val:G,cls:"seg-dense"},{key:"moe",label:`MoE ${l.toFixed(1)}b`,val:k,cls:"seg-moe"},{key:"embed",label:"Embed BF16",val:u,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:h,cls:"seg-other"},{key:"cuda",label:"CUDA",val:c,cls:"seg-cuda"},{key:"kv",label:w>0?`KV (${K(w)})`:"KV",val:v,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:g,cls:"seg-headroom"}].filter((q)=>q.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-big-stats mono">
        <span class="q-big-val ${M?"err":""}">${F!==null?r?.is_drafter?`+${F.toFixed(2)} GiB`:`${F.toFixed(2)} GiB`:"..."}</span>
        <span class="q-big-sub muted">${r?.is_drafter?`add-on drafter VRAM (shares target CUDA &amp; KV on ${d.toFixed(0)} GiB GPU)`:d>0?`of ${d.toFixed(0)} GiB GPU VRAM${g>0?` (+${g.toFixed(1)}G headroom)`:""}`:""}</span>
      </div>
      <div class="q-stack-bar ${M?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${y.map((q)=>`<div class="q-stack-seg ${q.cls}" style="width:${(q.val/x*100).toFixed(2)}%;" title="${q.label}: ${q.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${y.map((q)=>`<span class="q-dist-item"><span class="q-dist-swatch ${q.cls}"></span>${q.label}: <strong>${q.val.toFixed(2)}G</strong></span>`).join("")}
        ${d>0&&m!==null?`<span class="q-dist-item ${M?"err":""}"><span class="q-dist-swatch seg-free"></span>${M?`Over VRAM: <strong>+${(m-d).toFixed(2)}G</strong>`:`Free for KV: <strong>${B.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function gt(r,d){if(!r||r.is_drafter)return"";let p=r.native_max_context||0;if(p<=0)return"";let c=r.max_context||0,g=r.bf16_max_context||0,v=r.bf16_kv_gb||0,w=r.k4v2_max_context||0,F=r.k4v2_kv_gb||0,G=Boolean(r.supports_quant_kv),k=L(g/p*100,0,100),l=G&&w>g?L((w-g)/p*100,0,100-k):0,u=L(e.qDesiredCtx,0,p),h=u/p*100,m=L(c/p*100,0,100),x=u>c&&c>0,M=r.desired_kv_gb??0,B=Math.round(m),y=u>0?`${u.toLocaleString()} tok (+${M.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${o("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${x?"warn":""}" id="q-desired-ctx-val">${t(y)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${k>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${k.toFixed(2)}%;"></div>`:""}
          ${l>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${k.toFixed(2)}%;width:${l.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${x?"warn":""}" id="q-desired-ctx-fill" style="width:${h.toFixed(2)}%;"></div>
          ${c>0?`<span class="q-rail-stop" style="left:${m.toFixed(2)}%;" title="Max fittable on ${d.toFixed(0)} GiB GPU: ${c.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${p}" step="1" value="${u}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${K(g)}</strong> <span class="muted">(${v.toFixed(2)}G)</span></span>
        ${G?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${K(w)}</strong> <span class="muted">(${F.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${c>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${K(c)} on ${d.toFixed(0)}G (${B}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${K(p)}</strong></span>
      </div>
    </div>`}function mt(r){if(!r||!r.rate_counts||!r.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let d=_t(r),p=d.reduce((g,v)=>g+(r.rate_counts?.[v]||0),0);if(p<=0)return"";let c=d.map((g)=>{let v=r.rate_counts?.[g]||0,w=r.rate_gib?.[g]||0,F=v/p*100;return{r:g,cnt:v,gib:w,pct:F}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${f(`
          <span class="tip-title">Single-Multiplier Bit Allocation</span>
          <span>Every fusion group independently picks its optimal operating point at one shared slope &mu;:</span>
          <span class="tip-math">r<sub>g</sub>*(&mu;) = argmin<sub>r</sub> [ E<sub>g</sub> D(r) + &mu; B<sub>g</sub>(r) ]</span>
          <span>Higher energy-density blocks (small N<sub>g</sub>, dense trunk, down projections) automatically receive more bits than large MoE expert banks.</span>
          <span class="tip-links">${J("Allocation/Lagrangian.lean","Lagrangian.lean")} ${J("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
        `)}</span>
        <span>avg <strong>${(r.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${c.filter((g)=>g.cnt>0).map((g)=>`<div class="q-dist-seg r-${g.r.replace(".","")}" style="width:${g.pct.toFixed(2)}%;" title="${g.r} bpw: ${g.cnt} tensors (${g.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${c.map((g)=>`<span class="q-dist-item ${g.cnt===0?"empty":""}"><span class="q-dist-swatch r-${g.r.replace(".","")}"></span>${g.r==="16.0"?"16b BF16":`${g.r}b`}: <strong>${g.cnt}</strong> <span class="muted">(${g.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function bt(r){if(!r)return"";let d=r.est_output_gb||0,p=r.gpu_weights_gb??d,c=r.vision_gb||0,g=r.cpu_table_gb||0,v=r.source_size_gb||0,w=v>0?Math.max(0,Math.round((1-d/v)*100)):0,F=Math.max(d,0.01),G=[{label:"GPU Weights",val:p,cls:"seg-dense"},{label:"Vision (on-demand)",val:c,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:g,cls:"seg-cpu"}].filter((k)=>k.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${d.toFixed(2)} GiB</strong>${v>0?` <span class="muted">(${w}% smaller than ${v.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${G.map((k)=>`<div class="q-stack-seg ${k.cls}" style="width:${(k.val/F*100).toFixed(2)}%;" title="${k.label}: ${k.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${G.map((k)=>`<span class="q-dist-item"><span class="q-dist-swatch ${k.cls}"></span>${k.label}: <strong>${k.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function wt(r){let d=r.speed_curve;if(!d||d.length<2)return"";let p=480,c=64,g=6,v=6,w=8,F=8,G=Math.min(...d.map((T)=>T.gpu_gb??0)),k=Math.max(...d.map((T)=>T.gpu_gb??0)),l=Math.max(0.0001,k-G),u=r.bf16_tok_s??0,h=d.map((T)=>T.tok_s??0);if(u>0)h.push(u);if(r.est_tok_s!==void 0)h.push(r.est_tok_s);let m=Math.max(0,Math.min(...h)*0.85),M=Math.max(m+1,Math.max(...h)*1.08)-m,B=(T)=>g+(T-G)/l*(p-g-v),y=(T)=>w+(1-(T-m)/M)*(c-w-F),q=d.map((T)=>`${B(T.gpu_gb??G).toFixed(1)},${y(T.tok_s??m).toFixed(1)}`).join(" "),R=`${B(d[0].gpu_gb??G).toFixed(1)},${c-F} ${q} ${B(d[d.length-1].gpu_gb??k).toFixed(1)},${c-F}`,I=B(r.gpu_weights_gb??G),D=y(r.est_tok_s??m),C=L(((r.gpu_weights_gb??G)-G)/l,0,1)*100,b=L(1-((r.est_tok_s??m)-m)/M,0,1)*100,A=u>0?y(u):-1,U=Math.max(...d.map((T)=>T.tok_s??0)),N=Math.min(...d.map((T)=>T.tok_s??0));return`
    <div style="margin-top:6px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${p} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;background:transparent;" aria-label="Decode speed versus GPU weights">
          ${A>=w&&A<=c-F?`<line x1="${g}" y1="${A.toFixed(1)}" x2="${p-v}" y2="${A.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />`:""}
          <polygon points="${R}" fill="var(--or-accent)" fill-opacity="0.10" />
          <polyline points="${q}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${I.toFixed(1)}" y1="${w}" x2="${I.toFixed(1)}" y2="${c-F}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.25+C*0.975).toFixed(2)}%;top:${(12.5+b*0.75).toFixed(2)}%;background:var(--or-accent);"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${U.toFixed(1)} tok/s (${G.toFixed(1)}G)</span>
        ${u>0?`<span class="muted">BF16 ref: ${u.toFixed(1)} tok/s</span>`:""}
        <span>${N.toFixed(1)} tok/s (${k.toFixed(1)}G)</span>
      </div>
    </div>`}function kt(r){let d=r.speed_curve;if(!d||d.length<2)return"";let p=480,c=64,g=6,v=6,w=8,F=8,G=Math.min(...d.map((S)=>S.gpu_gb??0)),k=Math.max(...d.map((S)=>S.gpu_gb??0)),l=Math.max(0.0001,k-G),u=(S)=>S&&S>0?1000/S:0,h=r.bf16_tok_s&&r.bf16_tok_s>0?r.bf16_tok_s:0,m=u(r.draft_step_ms),x=d.map((S)=>u(S.step_ms));if(h>0)x.push(h);if(m>0)x.push(m);let M=Math.max(0,Math.min(...x)*0.85),y=Math.max(M+1,Math.max(...x)*1.08)-M,q=(S)=>g+(S-G)/l*(p-g-v),R=(S)=>w+(1-(S-M)/y)*(c-w-F),I=d.map((S)=>`${q(S.gpu_gb??G).toFixed(1)},${R(u(S.step_ms)).toFixed(1)}`).join(" "),D=`${q(d[0].gpu_gb??G).toFixed(1)},${c-F} ${I} ${q(d[d.length-1].gpu_gb??k).toFixed(1)},${c-F}`,C=q(r.gpu_weights_gb??G),b=L(((r.gpu_weights_gb??G)-G)/l,0,1)*100,A=L(1-(m-M)/y,0,1)*100,U=h>0?R(h):-1,N=Math.max(...d.map((S)=>u(S.step_ms))),T=Math.min(...d.map((S)=>u(S.step_ms)));return`
    <div style="margin-top:6px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${p} ${c}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;background:transparent;" aria-label="Draft steps per second versus GPU weights">
          ${U>=w&&U<=c-F?`<line x1="${g}" y1="${U.toFixed(1)}" x2="${p-v}" y2="${U.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />`:""}
          <polygon points="${D}" fill="var(--or-accent)" fill-opacity="0.10" />
          <polyline points="${I}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${C.toFixed(1)}" y1="${w}" x2="${C.toFixed(1)}" y2="${c-F}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.25+b*0.975).toFixed(2)}%;top:${(12.5+A*0.75).toFixed(2)}%;background:var(--or-accent);"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${Math.round(N).toLocaleString()} steps/s (${G.toFixed(2)}G)</span>
        ${h>0?`<span class="muted">BF16 ref: ${Math.round(h).toLocaleString()} steps/s</span>`:""}
        <span>${Math.round(T).toLocaleString()} steps/s (${k.toFixed(2)}G)</span>
      </div>
    </div>`}function Y(r,d){if(!r)return"";if(X)return`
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
        ${kt(r)}
        ${W?`<div class="inline-msg err">${t(W)}</div>`:""}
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
        ${wt(r)}
        ${W?`<div class="inline-msg err">${t(W)}</div>`:""}
      </div>`}return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${o("Automatically calibrates on server startup when the GPU is idle (~2s, zero model weights loaded), or click to measure now.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${t(d||"GPU")}</span>
        <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Calibrate GPU (~2s)</button>
      </span>
    </div>
    ${W?`<div class="inline-msg err">${t(W)}</div>`:""}`}function vt(r){if(!r||r.weight_snr_db===void 0)return"";let d=r.weight_snr_db,p=r.shannon_gap_db??0,c=r.uniform_mse_gain_pct??0,g=r.kkt_moe_gap_bpw??0,v=r.speed_curve?.filter((F)=>F.snr_db!==void 0)||[],w="";if(v.length>=2){let m=Math.min(...v.map((P)=>P.gpu_gb??0)),x=Math.max(...v.map((P)=>P.gpu_gb??0)),M=Math.max(0.0001,x-m),B=v.map((P)=>Math.min(50,P.snr_db??0));v.forEach((P)=>{if(P.uniform_snr_db!==void 0)B.push(Math.min(50,P.uniform_snr_db))}),B.push(Math.min(50,d));let y=Math.max(0,Math.min(...B)-1.5),R=Math.max(y+2,Math.max(...B)+1.5)-y,I=(P)=>6+(P-m)/M*468,D=(P)=>8+(1-(Math.min(50,P)-y)/R)*40,C=v.map((P)=>`${I(P.gpu_gb??m).toFixed(1)},${D(P.snr_db??y).toFixed(1)}`).join(" "),b=v.every((P)=>P.uniform_snr_db!==void 0)?v.map((P)=>`${I(P.gpu_gb??m).toFixed(1)},${D(P.uniform_snr_db??y).toFixed(1)}`).join(" "):"",A=`${I(v[0].gpu_gb??m).toFixed(1)},48 ${C} ${I(v[v.length-1].gpu_gb??x).toFixed(1)},48`,U=I(r.gpu_weights_gb??m),N=L(((r.gpu_weights_gb??m)-m)/M,0,1)*100,T=L(1-(Math.min(50,d)-y)/R,0,1)*100,S=Math.min(...v.map((P)=>P.snr_db??0)),j=Math.max(...v.map((P)=>P.snr_db??0));w=`
      <div style="margin-top:6px;">
        <div class="q-curve-wrap">
          <svg viewBox="0 0 480 56" preserveAspectRatio="none" style="width:100%;height:50px;display:block;background:transparent;" aria-label="Weight SNR dB versus GPU weights">
            ${b?`<polyline points="${b}" fill="none" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1.2" vector-effect="non-scaling-stroke" />`:""}
            <polygon points="${A}" fill="var(--or-positive)" fill-opacity="0.10" />
            <polyline points="${C}" fill="none" stroke="var(--or-positive)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
            <line x1="${U.toFixed(1)}" y1="8" x2="${U.toFixed(1)}" y2="48" stroke="var(--or-positive)" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
          </svg>
          <span class="q-curve-dot" style="left:${(1.25+N*0.975).toFixed(2)}%;top:${(14.3+T*0.714).toFixed(2)}%;background:var(--or-positive);"></span>
        </div>
        <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
          <span>${S.toFixed(1)} dB (${m.toFixed(1)}G)</span>
          <span class="muted">solid: Everett | dashed: Uniform</span>
          <span>${j>=59?"Lossless":`${j.toFixed(1)} dB`} (${x.toFixed(1)}G)</span>
        </div>
      </div>`}return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>RATE-DISTORTION LAWS ${f(`
          <span class="tip-title">Formally Verified Rate-Distortion Laws</span>
          <span class="tip-row"><strong>Weight SNR (dB)</strong>Signal-to-noise ratio of packed weights (higher = cleaner):</span>
          <span class="tip-math">SNR = &minus;10 log<sub>10</sub>(D<sub>Everett</sub>)</span>
          <span class="tip-row"><strong>Shannon Gap</strong>Overhead of quantized (&lt;16b) tensors above the Gaussian rate-distortion limit 4<sup>&minus;R</sup>.</span>
          <span class="tip-row"><strong>Everett vs Uniform</strong>Exact MSE reduction from allocating bits by energy density instead of one uniform rate at the same byte budget (solid vs dashed curve).</span>
          <span class="tip-links">${J("Allocation/EnergyDensity.lean","EnergyDensity.lean")} ${J("Codec/OperatingPoints.lean","OperatingPoints.lean")}</span>
        `)}</span>
        <span>${r.fisher_calibrated&&r.kl_pred!==void 0?`Pred KL: <strong>${r.kl_pred.toFixed(4)}</strong>`:'<span class="muted">Prior: E=1 (structural)</span>'}</span>
      </div>
      <div class="q-dist-legend mono">
        <span class="q-dist-item">Weight SNR: <strong>${d>=59?"Lossless":`${d.toFixed(1)} dB`}</strong></span>
        ${p>0.01?`<span class="q-dist-item">Shannon Gap: <strong>+${p.toFixed(2)} dB</strong></span>`:""}
        ${c>0.1?`<span class="q-dist-item">Everett vs Uniform: <strong>-${c.toFixed(1)}% MSE</strong></span>`:""}
        ${g>0.05?`<span class="q-dist-item">KKT MoE Gap: <strong>+${g.toFixed(2)} bpw</strong></span>`:""}
      </div>
      ${w}
    </div>`}function ht(){let r=e.preflight;if(!r)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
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
    ${r.warnings.length>0?`<div class="inline-msg ${r.severity==="critical"?"err":"warn"}">${r.warnings.map((d)=>`<div>${t(d)}</div>`).join("")}</div>`:""}`}function dt(r,d,p,c,g,v,w,F,G,k=!1){let l=Math.max(1,g-c),u=L(p,c,g),h=(u-c)/l*100,m=w!==void 0&&w>=c&&w<=g,x=m?(w-c)/l*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${r}">${d}</label>
        <span class="mono q-rail-readout ${k?"warn":""}" id="${r}-val">${t(v)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${m?`<div class="q-rail-safe" style="width:${x.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${k?"warn":""}" id="${r}-fill" style="width:${h.toFixed(2)}%;"></div>
          ${m?`<span class="q-rail-stop" style="left:${x.toFixed(2)}%;" title="${t(F||"")}"></span>`:""}
        </div>
        <input id="${r}" class="q-range" type="range" min="${c}" max="${g}" step="1" value="${Math.round(u)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${c}</span>
        ${m&&G?`<span class="q-safe-tag">${t(G)}</span>`:""}
        <span>${g}</span>
      </div>
    </div>`}function E(){let r=e.snap;if(!r)return'<div class="muted mono">Loading...</div>';let d=r.models.filter((b)=>b.kind==="base_bf16"),p=d.find((b)=>b.path===e.qSource)||d[0],c=e.preflight,g=ft(p,c),v=p?.size_gb||0,w=ct(p,c,e.qMode),F=O&&e.qOut?e.qOut:w,G=r.models.some((b)=>b.name.toLowerCase()===F.toLowerCase()),k=Math.max(1,r.hardware.cpu_cores||1),l=Math.max(1,Math.ceil(r.hardware.ram_total_gb||1)),u=Math.max(0,Math.floor((r.hardware.ram_total_gb||0)-(r.hardware.ram_used_gb||0))),h=r.hardware.vram_total_gb||0,m=Math.max(0,h-(r.hardware.vram_used_gb||0)),x=r.hardware.disk_free_gb||0,M=c?.gpu_weights_gb??null,B=c?.est_output_gb??null,y=c?.min_gpu_gb??8,q=c?.max_gpu_gb??16,R=e.qTargetGib!==null?L(e.qTargetGib,y,q):M??y+0.75*Math.max(0.01,q-y),I=ut(R,y,q),D=I/V*100,C=B!==null&&x>0&&B>x?B-x:0;return`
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
              ${O?`<input id="q-out" type="text" class="q-out-input mono" value="${t(F)}" placeholder="${t(w)}" />`:`<span id="q-out-auto" class="mono q-out-val" title="${t(F)}">${t(F)}</span>`}
            </div>
            <div class="q-out-actions">
              ${G?'<span class="q-exists-tag mono">EXISTS</span>':""}
              <button type="button" class="text-action" id="q-toggle-out">${O?"Auto":"Edit"}</button>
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
              ${c?.is_drafter?"speculative drafter (shares target KV)":c&&c.max_context?`fits ${K(c.max_context)} / ${K(c.native_max_context||c.max_context)} native`:""}
            </span>
          </div>

          <div id="q-vram-bar-slot">${pt(c,h)}</div>

          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${o("Drag smoothly across the model's exact packable GPU weight range. Water solves Everett's single-multiplier Lagrangian across vertical-fusion groups to hit your exact byte budget with minimum distortion. Effective bpw counts all GPU-resident weights (quantized + BF16 embeddings/routers/norms + scales/padding).")}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${R.toFixed(2)} GiB${c?` (${(c.avg_bpw??0).toFixed(2)} bpw | ${(c.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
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
                max="${V}"
                step="1"
                value="${I}"
                ${!c||q<=y?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${y.toFixed(2)} GiB${c?.min_avg_bpw?` (${c.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${q.toFixed(2)} GiB${c?.max_avg_bpw?` (${c.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${gt(c,h)}</div>
          <div id="q-speed-slot">${Y(c,r.hardware.gpu_name)}</div>
          <div id="q-laws-slot">${vt(c)}</div>

          <div id="q-dist-slot">${mt(c)}</div>
          <div id="q-ctx-disk-slot">${bt(c)}</div>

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
              <span class="mono muted q-alloc-summary">${z?"Manual override":`Auto (${k} cores | ${u} GiB RAM free | ${m.toFixed(1)} GiB VRAM free)`}</span>
            </div>
            <div class="seg-group" role="group" aria-label="Packing resource allocation">
              <button type="button" class="seg-btn ${!z?"active":""}" data-qalloc="auto">Auto</button>
              <button type="button" class="seg-btn ${z?"active":""}" data-qalloc="manual">Manual</button>
            </div>
          </div>

          ${z?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${dt("q-threads","CPU Threads",L(e.qThreads,1,k),1,k,`${Math.round(L(e.qThreads,1,k))}`)}
                    ${dt("q-ram","RAM Cap",L(e.qMaxRam,1,l),1,l,`${Math.round(L(e.qMaxRam,1,l))} GiB`,u,`Free RAM: ${u} GiB`,`free ${u} GiB`,e.qMaxRam>u)}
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

        <div id="q-preflight-slot" class="q-preflight-slot">${ht()}</div>

        <div class="q-actions-row">
          <button class="or-button" id="btn-start-quant" ${d.length===0||C>0?"disabled":""}>Start Pack</button>
          ${C>0?`<span class="inline-msg err">Insufficient disk: short ${C.toFixed(2)} GiB</span>`:""}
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
                  <strong>${v.toFixed(2)} GiB BF16</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">GPU WEIGHTS</span>
                  <strong class="q-accent-txt" id="q-prev-gpu">${M!==null?`${M.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">DISK PACKED</span>
                  <strong id="q-prev-out">${B!==null?`${B.toFixed(2)} GiB`:"..."}</strong>
                </div>
                <div class="q-linked-divider"></div>
                <div class="q-preview-row">
                  <span class="muted">DISK AFTER</span>
                  <strong id="q-prev-disk">${B!==null?`${Math.max(0,x-B).toFixed(1)} GiB free`:`${x.toFixed(1)} GiB free`}</strong>
                </div>
                <div class="q-preview-row">
                  <span class="muted">QUEUE</span>
                  <span class="muted">Idle, ready to pack</span>
                </div>
              </div>`:r.jobs.map((b)=>{let A=Math.round((b.progress||0)*100),U=b.status==="running"?"busy":b.status==="completed"?"ok":b.status==="paused"?"warn":b.status==="failed"?"err":"";return`
            <div class="job-row">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                <span style="font-weight:600;font-size:13px;">${t(b.title)}</span>
                <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${U}"></span>${t(b.status)} ${A}%</span>
              </div>
              <div class="prog-track"><div class="prog-fill" style="width:${A}%;"></div></div>
              <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span>${t(b.message)}</span>
                <span class="nowrap">shards: ${b.completed_shards??0}${b.total_shards?`/${b.total_shards}`:""} | ETA: ${H(b.eta_s)}</span>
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
  `}function _(r){let d=e.snap,p=d?.models.filter((l)=>l.kind==="base_bf16")||[];if(!e.qSource&&p[0])e.qSource=p[0].path;if(e.qMoe=lt,!z&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0;let c=()=>p.find((l)=>l.path===e.qSource)||p[0],g=()=>{let l=c();if(O){let u=document.getElementById("q-out");if(u)e.qOut=u.value.trim();if(e.qOut)return e.qOut}return ct(l,e.preflight,e.qMode)},v=()=>{let l=document.getElementById("q-desired-ctx");if(!l)return;l.addEventListener("input",(u)=>{let h=e.preflight,m=h?.native_max_context||0;if(!h||m<=0)return;let x=L(parseInt(u.target.value,10)||0,0,m);e.qDesiredCtx=x;let M=x/m*100,B=h.max_context||0,y=x>B&&B>0,q=document.getElementById("q-desired-ctx-fill");if(q)q.style.width=`${M.toFixed(2)}%`,q.classList.toggle("warn",y);let R=document.getElementById("q-desired-ctx-val");if(R)R.textContent=x>0?`${x.toLocaleString()} tok (...)`:"0 tok (+0.00 GiB KV)",R.classList.toggle("warn",y);i()},{signal:r})},w=()=>{let l=document.getElementById("btn-calibrate-gpu");if(!l)return;l.addEventListener("click",async()=>{if(X)return;X=!0,W="";let u=document.getElementById("q-speed-slot");if(u)u.innerHTML=Y(e.preflight,d?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),X=!1,i()}catch(h){if(X=!1,W=h.message||"GPU calibration failed.",u)u.innerHTML=Y(e.preflight,d?.hardware.gpu_name||""),w()}},{signal:r})};w(),v();let F=()=>{let l=e.preflight,u=d?.hardware.vram_total_gb||0,h=document.getElementById("q-preflight-slot");if(h)h.innerHTML=ht();let m=document.getElementById("q-vram-bar-slot");if(m)m.innerHTML=pt(l,u);let x=document.getElementById("q-speed-slot");if(x)x.innerHTML=Y(l,d?.hardware.gpu_name||""),w();let M=document.getElementById("q-laws-slot");if(M)M.innerHTML=vt(l);let B=document.getElementById("q-desired-ctx-slot"),y=document.getElementById("q-desired-ctx");if(B&&document.activeElement!==y)B.innerHTML=gt(l,u),v();else if(l&&y){let Q=document.getElementById("q-desired-ctx-val"),rt=l.desired_context??e.qDesiredCtx,$t=l.desired_kv_gb??0;if(Q)Q.textContent=rt>0?`${rt.toLocaleString()} tok (+${$t.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let q=document.getElementById("q-dist-slot");if(q)q.innerHTML=mt(l);let R=document.getElementById("q-ctx-disk-slot");if(R)R.innerHTML=bt(l);if(!l||!d)return;let I=l.min_gpu_gb??8,D=l.max_gpu_gb??16,C=l.gpu_weights_gb??l.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<I-0.0001||e.qTargetGib>D+0.0001)e.qTargetGib=L(C,I,D);let b=document.getElementById("q-target-gib"),A=ut(e.qTargetGib,I,D);if(b){if(b.disabled=D<=I,document.activeElement!==b)b.value=String(A)}let U=A/V*100,N=document.getElementById("q-target-gib-fill");if(N)N.style.width=`${U.toFixed(2)}%`;let T=document.getElementById("q-target-gib-val");if(T)T.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(l.avg_bpw??0).toFixed(2)} bpw | ${(l.avg_dense_bpw??0).toFixed(1)}b dense)`;let S=document.getElementById("q-min-lbl");if(S)S.textContent=`${I.toFixed(2)} GiB${l.min_avg_bpw?` (${l.min_avg_bpw.toFixed(2)} bpw)`:""}`;let j=document.getElementById("q-max-lbl");if(j)j.textContent=`${D.toFixed(2)} GiB${l.max_avg_bpw?` (${l.max_avg_bpw.toFixed(2)} bpw)`:""}`;let P=d.hardware.disk_free_gb||0,et=document.getElementById("q-rate-summary");if(et)et.textContent=`${(l.avg_bpw??0).toFixed(2)} bpw eff`;let st=document.getElementById("q-ctx-chip");if(st)st.textContent=l.is_drafter?"speculative drafter (shares target KV)":l.max_context?`fits ${K(l.max_context)} / ${K(l.native_max_context||l.max_context)} native`:"";let Z=g();if(!O){e.qOut=Z;let Q=document.getElementById("q-out-auto");if(Q)Q.textContent=Z,Q.title=Z}let at=document.getElementById("q-prev-gpu");if(at)at.textContent=`${C.toFixed(2)} GiB`;let nt=document.getElementById("q-prev-out");if(nt)nt.textContent=`${l.est_output_gb.toFixed(2)} GiB`;let it=document.getElementById("q-prev-disk");if(it)it.textContent=`${Math.max(0,P-l.est_output_gb).toFixed(1)} GiB free`;let ot=document.getElementById("btn-start-quant");if(ot)ot.disabled=p.length===0||P>0&&l.est_output_gb>P},G=(l,u,h,m,x,M=!1)=>{let B=document.getElementById(`${l}-fill`),y=document.getElementById(`${l}-val`),q=L((u-h)/Math.max(0.05,m-h)*100,0,100);if(B)B.style.width=`${q.toFixed(2)}%`,B.classList.toggle("warn",M);if(y)y.textContent=x,y.classList.toggle("warn",M)};if(document.getElementById("q-source")?.addEventListener("change",(l)=>{e.qSource=l.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,tt="",i(),s()},{signal:r}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(O=!O,O&&!e.qOut)e.qOut=g();s()},{signal:r}),document.getElementById("q-target-gib")?.addEventListener("input",(l)=>{let u=e.preflight;if(!u)return;let h=u.min_gpu_gb??8,m=u.max_gpu_gb??16,x=L(parseInt(l.target.value,10)||0,0,V);e.qTargetGib=yt(x,h,m);let M=x/V,B=M*100,y=document.getElementById("q-target-gib-fill");if(y)y.style.width=`${B.toFixed(2)}%`;let q=document.getElementById("q-target-gib-val");if(q){let R=u.min_avg_bpw!==void 0&&u.max_avg_bpw!==void 0?u.min_avg_bpw+M*(u.max_avg_bpw-u.min_avg_bpw):u.avg_bpw;q.textContent=R!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${R.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:r}),document.querySelectorAll("[data-qmode]").forEach((l)=>{l.addEventListener("click",()=>{e.qMode=l.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((u)=>u.classList.toggle("active",u===l)),i()},{signal:r})}),document.querySelectorAll("[data-qalloc]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.qalloc==="manual";if(u===z)return;if(z=u,!z&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0,i();s()},{signal:r})}),document.getElementById("q-threads")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,d.hardware.cpu_cores||1);e.qThreads=L(parseInt(l.target.value,10)||1,1,u),G("q-threads",e.qThreads,1,u,`${e.qThreads}`),i()},{signal:r}),document.getElementById("q-ram")?.addEventListener("input",(l)=>{if(!d)return;let u=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),h=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0)));e.qMaxRam=L(parseFloat(l.target.value)||1,1,u),G("q-ram",e.qMaxRam,1,u,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>h),i()},{signal:r}),document.getElementById("q-gpu")?.addEventListener("change",(l)=>{e.qGpu=l.target.checked,i()},{signal:r}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:r}),window.addEventListener("water:preflight",F,{signal:r}),e.qSource){let l=g();if(!O)e.qOut=l;let u=qt(l);if(u!==tt&&!e.preflight)tt=u,i()}let k=async(l=!1)=>{let u=g();e.qOut=u;let h=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:u,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:h,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:l})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(m){if(m.busy&&m.lease?.state==="serving"&&!l)e.confirmModal={title:"Unload serving model",body:`Unload ${m.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await k(!0)}},s();else e.quantErr=m.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>k(!1),{signal:r}),document.querySelectorAll("[data-jact]").forEach((l)=>{l.addEventListener("click",async()=>{let u=l.dataset.jact,h=l.dataset.jid,m=async(x=!1)=>{try{await a(`/api/v1/jobs/${h}/${u}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:x})}),e.quantErr="",await n()}catch(M){if(u==="resume"&&M.busy&&M.lease?.state==="serving"&&!x)e.confirmModal={title:"Unload serving model",body:`Unload ${M.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await m(!0)}},s();else e.quantErr=M.message,s()}};await m(!1)},{signal:r})}),document.querySelectorAll("[data-janalyze]").forEach((l)=>{l.addEventListener("click",()=>{let u=l.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(u)}`},{signal:r})})}
export{E,_};

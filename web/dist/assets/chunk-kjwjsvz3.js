import{t,r,h,C,e,s,a,n,i}from"/assets/chunk-0wzhv3yn.js";var ft="https://github.com/OhRats-Technologies/stcquant/blob/main/Water",Q=(o,d)=>`<a href="${ft}/${o}" target="_blank" rel="noopener noreferrer">${d}</a>`,ct=3,K=1000;function qt(o){if(o?.supported_dense_rates&&o.supported_dense_rates.length>0)return[...o.supported_dense_rates].sort((d,p)=>d-p).map((d)=>d.toFixed(1));if(o?.rate_gib)return Object.keys(o.rate_gib).sort((d,p)=>parseFloat(d)-parseFloat(p));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var U=!1,N=!1,et="",Y=!1,V="";function R(o,d,p){return Math.max(d,Math.min(p,o))}function yt(o,d){if(d?.is_drafter)return"drafter";if(d&&((d.moe_gb??0)>0||(d.moe_frac??0)>0))return"moe";if(!o)return"dense";if(o.kind==="water_drafter")return"drafter";let p=`${o.model_type||""} ${o.arch||""} ${o.name||""}`.toLowerCase();if(p.includes("draft")||p.includes("mtp")||p.includes("dflash")||p.includes("eagle")||p.includes("medusa"))return"drafter";if(p.includes("moe"))return"moe";return"dense"}function z(o){if(o>=1048576)return"1M";if(o>=1024)return`${Math.round(o/1024)}K`;return String(o)}function ut(o,d,p){if(!o)return"Water-Quant";let g=(o.name.includes("/")?o.name.split("/").pop()||o.name:o.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),v=d?.avg_bpw??d?.avg_dense_bpw??e.qDense,y=p==="two_sided"?"-2s":"";return`${g}-Water-${v.toFixed(1)}bpw${y}`}function wt(o){let d=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${o}|${d}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function pt(o,d,p){let u=p-d;if(u<=0.000001)return K;return Math.round(R((o-d)/u,0,1)*K)}function kt(o,d,p){if(o<=0)return d;if(o>=K)return p;return d+o/K*(p-d)}function gt(o,d){let p=o?.gpu_weights_gb??null,u=o?.runtime_overhead_gb??0,g=o?.headroom_gb??0,v=o?.desired_kv_gb??0,y=o?.runtime_vram_gb??(p!==null?p+u+v:null),G=y!==null?y+g:null,M=G!==null&&d>0&&G>d,k=y!==null?o?.is_drafter?`+${y.toFixed(2)} GiB`:`${y.toFixed(2)} GiB`:"...",l=o?.is_drafter?`add-on (${(o.avg_bpw??0).toFixed(2)} bpw eff)`:`${d>0?`of ${d.toFixed(0)}G`:""} | ${(o?.avg_bpw??0).toFixed(2)} bpw eff`,c="...",b="calibrating GPU...",m="accent";if(o?.hw_calibrated){if(o.is_drafter&&o.draft_step_ms&&o.draft_step_ms>0)c=`~${Math.round(1000/o.draft_step_ms).toLocaleString()}/s`,b=`draft steps | ${(o.speedup_vs_bf16??1).toFixed(2)}x vs BF16`;else if(o.est_tok_s!==void 0)c=`~${o.est_tok_s.toFixed(1)} tok/s`,b=`${(o.speedup_vs_bf16??1).toFixed(2)}x vs BF16 | ${(o.hbm_bw_gbs??0).toFixed(0)} GB/s`}else if(o)c="Uncalibrated",b="click Calibrate GPU",m="";let x=o?.weight_snr_db,F=x!==void 0?x>=59?"Lossless":`${x.toFixed(1)} dB`:"...",B=o?.uniform_mse_gain_pct??0,w=o?.fisher_calibrated&&o.kl_pred!==void 0?`Pred KL ${o.kl_pred.toFixed(4)}`:B>0.1?`-${B.toFixed(1)}% MSE vs uniform`:`Shannon +${(o?.shannon_gap_db??0).toFixed(2)} dB`,f=o?.est_output_gb,S=o?.source_size_gb||0,I=f!==void 0&&S>0?Math.max(0,Math.round((1-f/S)*100)):0,H=f!==void 0?`${f.toFixed(2)} GiB`:"...",D=S>0?`${I}% smaller than ${S.toFixed(1)}G`:"packed output";return`
    <div class="q-hud-stats">
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${o?.is_drafter?"ADD-ON VRAM":"RUNTIME VRAM"}</span>
        <span class="q-hud-stat-v ${M?"err":""}">${k}</span>
        <span class="q-hud-stat-sub">${l}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${o?.is_drafter?"DRAFT SPEED":"DECODE SPEED"}</span>
        <span class="q-hud-stat-v ${m}">${c}</span>
        <span class="q-hud-stat-sub">${b}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">WEIGHT SNR</span>
        <span class="q-hud-stat-v pos">${F}</span>
        <span class="q-hud-stat-sub">${w}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">DISK PACKED</span>
        <span class="q-hud-stat-v">${H}</span>
        <span class="q-hud-stat-sub">${D}</span>
      </div>
    </div>`}function mt(o,d){let p=o?.gpu_weights_gb??null,u=o?.runtime_overhead_gb??0,g=o?.headroom_gb??0,v=o?.desired_kv_gb??0,y=o?.desired_context??0,G=o?.runtime_vram_gb??(p!==null?p+u+v:null),M=o?.dense_gb!==void 0?o.dense_gb:o?.rate_gib?Object.values(o.rate_gib).reduce((f,S)=>f+(S||0),0):0,k=o?.moe_gb||0,l=o?.moe_rate_used??ct,c=o?.embed_gb||0,b=o?.other_gpu_gb||0,m=G!==null?G+g:null,x=Math.max(d,m??1,1),F=m!==null&&d>0&&m>d,B=m!==null&&d>0?Math.max(0,d-m):0,w=[{key:"dense",label:"Dense",val:M,cls:"seg-dense"},{key:"moe",label:`MoE ${l.toFixed(1)}b`,val:k,cls:"seg-moe"},{key:"embed",label:"Embed",val:c,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:b,cls:"seg-other"},{key:"cuda",label:"CUDA",val:u,cls:"seg-cuda"},{key:"kv",label:y>0?`KV (${z(y)})`:"KV",val:v,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:g,cls:"seg-headroom"}].filter((f)=>f.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-stack-bar ${F?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${w.map((f)=>`<div class="q-stack-seg ${f.cls}" style="width:${(f.val/x*100).toFixed(2)}%;" title="${f.label}: ${f.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${w.map((f)=>`<span class="q-dist-item"><span class="q-dist-swatch ${f.cls}"></span>${f.label}: <strong>${f.val.toFixed(2)}G</strong></span>`).join("")}
        ${d>0&&m!==null?`<span class="q-dist-item ${F?"err":""}"><span class="q-dist-swatch seg-free"></span>${F?`Over VRAM: <strong>+${(m-d).toFixed(2)}G</strong>`:`Free: <strong>${B.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function bt(o,d){if(!o||o.is_drafter)return"";let p=o.native_max_context||0;if(p<=0)return"";let u=o.max_context||0,g=o.bf16_max_context||0,v=o.bf16_kv_gb||0,y=o.k4v2_max_context||0,G=o.k4v2_kv_gb||0,M=Boolean(o.supports_quant_kv),k=R(g/p*100,0,100),l=M&&y>g?R((y-g)/p*100,0,100-k):0,c=R(e.qDesiredCtx,0,p),b=c/p*100,m=R(u/p*100,0,100),x=c>u&&u>0,F=o.desired_kv_gb??0,B=Math.round(m),w=c>0?`${c.toLocaleString()} tok (+${F.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${r("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${x?"warn":""}" id="q-desired-ctx-val">${t(w)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${k>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${k.toFixed(2)}%;"></div>`:""}
          ${l>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${k.toFixed(2)}%;width:${l.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${x?"warn":""}" id="q-desired-ctx-fill" style="width:${b.toFixed(2)}%;"></div>
          ${u>0?`<span class="q-rail-stop" style="left:${m.toFixed(2)}%;" title="Max fittable on ${d.toFixed(0)} GiB GPU: ${u.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${p}" step="1" value="${c}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${z(g)}</strong> <span class="muted">(${v.toFixed(2)}G)</span></span>
        ${M?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${z(y)}</strong> <span class="muted">(${G.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${u>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${z(u)} on ${d.toFixed(0)}G (${B}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${z(p)}</strong></span>
      </div>
    </div>`}function vt(o){if(!o||!o.rate_counts||!o.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let d=qt(o),p=d.reduce((g,v)=>g+(o.rate_counts?.[v]||0),0);if(p<=0)return"";let u=d.map((g)=>{let v=o.rate_counts?.[g]||0,y=o.rate_gib?.[g]||0,G=v/p*100;return{r:g,cnt:v,gib:y,pct:G}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${h(`
          <span class="tip-title">Single-Multiplier Bit Allocation</span>
          <span>Every fusion group independently picks its optimal operating point at one shared slope &mu;:</span>
          <span class="tip-math">r<sub>g</sub>*(&mu;) = argmin<sub>r</sub> [ E<sub>g</sub> D(r) + &mu; B<sub>g</sub>(r) ]</span>
          <span>Higher energy-density blocks (small N<sub>g</sub>, dense trunk, down projections) automatically receive more bits than large MoE expert banks.</span>
          <span class="tip-links">${Q("Allocation/Lagrangian.lean","Lagrangian.lean")} ${Q("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
        `)}</span>
        <span>avg <strong>${(o.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${u.filter((g)=>g.cnt>0).map((g)=>`<div class="q-dist-seg r-${g.r.replace(".","")}" style="width:${g.pct.toFixed(2)}%;" title="${g.r} bpw: ${g.cnt} tensors (${g.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${u.filter((g)=>g.cnt>0).map((g)=>`<span class="q-dist-item"><span class="q-dist-swatch r-${g.r.replace(".","")}"></span>${g.r==="16.0"?"16b":`${g.r}b`}: <strong>${g.cnt}</strong> <span class="muted">(${g.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function ht(o){if(!o)return"";let d=o.est_output_gb||0,p=o.gpu_weights_gb??d,u=o.vision_gb||0,g=o.cpu_table_gb||0,v=o.source_size_gb||0,y=v>0?Math.max(0,Math.round((1-d/v)*100)):0,G=Math.max(d,0.01),M=[{label:"GPU Weights",val:p,cls:"seg-dense"},{label:"Vision (on-demand)",val:u,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:g,cls:"seg-cpu"}].filter((k)=>k.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${d.toFixed(2)} GiB</strong>${v>0?` <span class="muted">(${y}% smaller than ${v.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${M.map((k)=>`<div class="q-stack-seg ${k.cls}" style="width:${(k.val/G*100).toFixed(2)}%;" title="${k.label}: ${k.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${M.map((k)=>`<span class="q-dist-item"><span class="q-dist-swatch ${k.cls}"></span>${k.label}: <strong>${k.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function Mt(o){let d=o.speed_curve;if(!d||d.length<2)return"";let p=480,u=64,g=6,v=6,y=8,G=8,M=Math.min(...d.map((L)=>L.gpu_gb??0)),k=Math.max(...d.map((L)=>L.gpu_gb??0)),l=Math.max(0.0001,k-M),c=o.bf16_tok_s??0,b=d.map((L)=>L.tok_s??0);if(c>0)b.push(c);if(o.est_tok_s!==void 0)b.push(o.est_tok_s);let m=Math.max(0,Math.min(...b)*0.85),F=Math.max(m+1,Math.max(...b)*1.08)-m,B=(L)=>g+(L-M)/l*(p-g-v),w=(L)=>y+(1-(L-m)/F)*(u-y-G),f=d.map((L)=>`${B(L.gpu_gb??M).toFixed(1)},${w(L.tok_s??m).toFixed(1)}`).join(" "),S=`${B(d[0].gpu_gb??M).toFixed(1)},${u-G} ${f} ${B(d[d.length-1].gpu_gb??k).toFixed(1)},${u-G}`,I=B(o.gpu_weights_gb??M),H=w(o.est_tok_s??m),D=R(((o.gpu_weights_gb??M)-M)/l,0,1)*100,q=R(1-((o.est_tok_s??m)-m)/F,0,1)*100,A=c>0?w(c):-1,O=Math.max(...d.map((L)=>L.tok_s??0)),W=Math.min(...d.map((L)=>L.tok_s??0));return`
    <div style="margin-top:6px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${p} ${u}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;background:transparent;" aria-label="Decode speed versus GPU weights">
          ${A>=y&&A<=u-G?`<line x1="${g}" y1="${A.toFixed(1)}" x2="${p-v}" y2="${A.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />`:""}
          <polygon points="${S}" fill="var(--or-accent)" fill-opacity="0.10" />
          <polyline points="${f}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${I.toFixed(1)}" y1="${y}" x2="${I.toFixed(1)}" y2="${u-G}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.25+D*0.975).toFixed(2)}%;top:${(12.5+q*0.75).toFixed(2)}%;background:var(--or-accent);"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${O.toFixed(1)} tok/s (${M.toFixed(1)}G)</span>
        ${c>0?`<span class="muted">BF16 ref: ${c.toFixed(1)} tok/s</span>`:""}
        <span>${W.toFixed(1)} tok/s (${k.toFixed(1)}G)</span>
      </div>
    </div>`}function Et(o){let d=o.speed_curve;if(!d||d.length<2)return"";let p=480,u=64,g=6,v=6,y=8,G=8,M=Math.min(...d.map((P)=>P.gpu_gb??0)),k=Math.max(...d.map((P)=>P.gpu_gb??0)),l=Math.max(0.0001,k-M),c=(P)=>P&&P>0?1000/P:0,b=o.bf16_tok_s&&o.bf16_tok_s>0?o.bf16_tok_s:0,m=c(o.draft_step_ms),x=d.map((P)=>c(P.step_ms));if(b>0)x.push(b);if(m>0)x.push(m);let F=Math.max(0,Math.min(...x)*0.85),w=Math.max(F+1,Math.max(...x)*1.08)-F,f=(P)=>g+(P-M)/l*(p-g-v),S=(P)=>y+(1-(P-F)/w)*(u-y-G),I=d.map((P)=>`${f(P.gpu_gb??M).toFixed(1)},${S(c(P.step_ms)).toFixed(1)}`).join(" "),H=`${f(d[0].gpu_gb??M).toFixed(1)},${u-G} ${I} ${f(d[d.length-1].gpu_gb??k).toFixed(1)},${u-G}`,D=f(o.gpu_weights_gb??M),q=R(((o.gpu_weights_gb??M)-M)/l,0,1)*100,A=R(1-(m-F)/w,0,1)*100,O=b>0?S(b):-1,W=Math.max(...d.map((P)=>c(P.step_ms))),L=Math.min(...d.map((P)=>c(P.step_ms)));return`
    <div style="margin-top:6px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${p} ${u}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;background:transparent;" aria-label="Draft steps per second versus GPU weights">
          ${O>=y&&O<=u-G?`<line x1="${g}" y1="${O.toFixed(1)}" x2="${p-v}" y2="${O.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />`:""}
          <polygon points="${H}" fill="var(--or-accent)" fill-opacity="0.10" />
          <polyline points="${I}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${D.toFixed(1)}" y1="${y}" x2="${D.toFixed(1)}" y2="${u-G}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.25+q*0.975).toFixed(2)}%;top:${(12.5+A*0.75).toFixed(2)}%;background:var(--or-accent);"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${Math.round(W).toLocaleString()} steps/s (${M.toFixed(2)}G)</span>
        ${b>0?`<span class="muted">BF16 ref: ${Math.round(b).toLocaleString()} steps/s</span>`:""}
        <span>${Math.round(L).toLocaleString()} steps/s (${k.toFixed(2)}G)</span>
      </div>
    </div>`}function J(o,d){if(!o)return"";if(Y)return`
      <div class="q-budget-line mono">
        <span class="q-budget-k">EST. DECODE SPEED</span>
        <span class="q-budget-v muted">Measuring HBM &amp; Water kernels on ${t(d||"GPU")}...</span>
      </div>`;if(o.hw_calibrated&&o.is_drafter&&o.draft_step_ms!==void 0&&o.draft_step_ms>0){let p=1000/o.draft_step_ms,u=o.speedup_vs_bf16!==void 0?`${o.speedup_vs_bf16.toFixed(2)}x vs BF16`:"",g=o.hbm_bw_gbs!==void 0?`${o.hbm_bw_gbs.toFixed(0)} GB/s HBM`:"";return`
      <div class="q-dist-block">
        <div class="q-budget-line mono">
          <span class="q-budget-k">EST. DRAFT SPEED ${r("Estimated parallel speculative draft steps per second on this GPU (1000 / step_ms). Each draft step proposes a parallel token block alongside the target model.")}</span>
          <span class="q-budget-v">
            <strong class="q-accent-txt">~${Math.round(p).toLocaleString()} draft steps/s</strong>
            ${u?`<span class="muted">|</span> <strong>${t(u)}</strong>`:""}
            ${g?`<span class="muted">| ${t(g)}</span>`:""}
            <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
          </span>
        </div>
        ${Et(o)}
        ${V?`<div class="inline-msg err">${t(V)}</div>`:""}
      </div>`}if(o.hw_calibrated&&o.est_tok_s!==void 0){let p=o.speedup_vs_bf16!==void 0?`${o.speedup_vs_bf16.toFixed(2)}x vs BF16`:"",u=o.hbm_bw_gbs!==void 0?`${o.hbm_bw_gbs.toFixed(0)} GB/s HBM`:"";return`
      <div class="q-dist-block">
        <div class="q-budget-line mono">
          <span class="q-budget-k">EST. DECODE SPEED ${r("Single-user greedy decode estimate from measured HBM bandwidth and synthesized Water CUDA kernels on this GPU (auto-calibrated on startup, cached in ~/.cache/ohrats-water/hw_bench.json). Updates live with weight budget and desired context.")}</span>
          <span class="q-budget-v">
            <strong class="q-accent-txt">~${o.est_tok_s.toFixed(1)} tok/s</strong>
            ${p?`<span class="muted">|</span> <strong>${t(p)}</strong>`:""}
            ${u?`<span class="muted">| ${t(u)}</span>`:""}
            <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
          </span>
        </div>
        ${Mt(o)}
        ${V?`<div class="inline-msg err">${t(V)}</div>`:""}
      </div>`}return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${r("Automatically calibrates on server startup when the GPU is idle (~2s, zero model weights loaded), or click to measure now.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${t(d||"GPU")}</span>
        <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Calibrate GPU (~2s)</button>
      </span>
    </div>
    ${V?`<div class="inline-msg err">${t(V)}</div>`:""}`}function _t(o){if(!o||o.weight_snr_db===void 0)return"";let d=o.weight_snr_db,p=o.shannon_gap_db??0,u=o.uniform_mse_gain_pct??0,g=o.kkt_moe_gap_bpw??0,v=o.speed_curve?.filter((G)=>G.snr_db!==void 0)||[],y="";if(v.length>=2){let m=Math.min(...v.map((T)=>T.gpu_gb??0)),x=Math.max(...v.map((T)=>T.gpu_gb??0)),F=Math.max(0.0001,x-m),B=v.map((T)=>Math.min(50,T.snr_db??0));v.forEach((T)=>{if(T.uniform_snr_db!==void 0)B.push(Math.min(50,T.uniform_snr_db))}),B.push(Math.min(50,d));let w=Math.max(0,Math.min(...B)-1.5),S=Math.max(w+2,Math.max(...B)+1.5)-w,I=(T)=>6+(T-m)/F*468,H=(T)=>8+(1-(Math.min(50,T)-w)/S)*40,D=v.map((T)=>`${I(T.gpu_gb??m).toFixed(1)},${H(T.snr_db??w).toFixed(1)}`).join(" "),q=v.every((T)=>T.uniform_snr_db!==void 0)?v.map((T)=>`${I(T.gpu_gb??m).toFixed(1)},${H(T.uniform_snr_db??w).toFixed(1)}`).join(" "):"",A=`${I(v[0].gpu_gb??m).toFixed(1)},48 ${D} ${I(v[v.length-1].gpu_gb??x).toFixed(1)},48`,O=I(o.gpu_weights_gb??m),W=R(((o.gpu_weights_gb??m)-m)/F,0,1)*100,L=R(1-(Math.min(50,d)-w)/S,0,1)*100,P=Math.min(...v.map((T)=>T.snr_db??0)),X=Math.max(...v.map((T)=>T.snr_db??0));y=`
      <div style="margin-top:6px;">
        <div class="q-curve-wrap">
          <svg viewBox="0 0 480 56" preserveAspectRatio="none" style="width:100%;height:50px;display:block;background:transparent;" aria-label="Weight SNR dB versus GPU weights">
            ${q?`<polyline points="${q}" fill="none" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1.2" vector-effect="non-scaling-stroke" />`:""}
            <polygon points="${A}" fill="var(--or-positive)" fill-opacity="0.10" />
            <polyline points="${D}" fill="none" stroke="var(--or-positive)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
            <line x1="${O.toFixed(1)}" y1="8" x2="${O.toFixed(1)}" y2="48" stroke="var(--or-positive)" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
          </svg>
          <span class="q-curve-dot" style="left:${(1.25+W*0.975).toFixed(2)}%;top:${(14.3+L*0.714).toFixed(2)}%;background:var(--or-positive);"></span>
        </div>
        <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
          <span>${P.toFixed(1)} dB (${m.toFixed(1)}G)</span>
          <span class="muted">solid: Everett | dashed: Uniform</span>
          <span>${X>=59?"Lossless":`${X.toFixed(1)} dB`} (${x.toFixed(1)}G)</span>
        </div>
      </div>`}return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>RATE-DISTORTION LAWS ${h(`
          <span class="tip-title">Formally Verified Rate-Distortion Laws</span>
          <span class="tip-row"><strong>Weight SNR (dB)</strong>Signal-to-noise ratio of packed weights (higher = cleaner):</span>
          <span class="tip-math">SNR = &minus;10 log<sub>10</sub>(D<sub>Everett</sub>)</span>
          <span class="tip-row"><strong>Shannon Gap</strong>Overhead of quantized (&lt;16b) tensors above the Gaussian rate-distortion limit 4<sup>&minus;R</sup>.</span>
          <span class="tip-row"><strong>Everett vs Uniform</strong>Exact MSE reduction from allocating bits by energy density instead of one uniform rate at the same byte budget (solid vs dashed curve).</span>
          <span class="tip-links">${Q("Allocation/EnergyDensity.lean","EnergyDensity.lean")} ${Q("Codec/OperatingPoints.lean","OperatingPoints.lean")}</span>
        `)}</span>
        <span>${o.fisher_calibrated&&o.kl_pred!==void 0?`Pred KL: <strong>${o.kl_pred.toFixed(4)}</strong>`:'<span class="muted">Prior: E=1 (structural)</span>'}</span>
      </div>
      <div class="q-dist-legend mono">
        <span class="q-dist-item">Weight SNR: <strong>${d>=59?"Lossless":`${d.toFixed(1)} dB`}</strong></span>
        ${p>0.01?`<span class="q-dist-item">Shannon Gap: <strong>+${p.toFixed(2)} dB</strong></span>`:""}
        ${u>0.1?`<span class="q-dist-item">Everett vs Uniform: <strong>-${u.toFixed(1)}% MSE</strong></span>`:""}
        ${g>0.05?`<span class="q-dist-item">KKT MoE Gap: <strong>+${g.toFixed(2)} bpw</strong></span>`:""}
      </div>
      ${y}
    </div>`}function $t(){let o=e.preflight;if(!o)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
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
    ${o.warnings.length>0?`<div class="inline-msg ${o.severity==="critical"?"err":"warn"}">${o.warnings.map((d)=>`<div>${t(d)}</div>`).join("")}</div>`:""}`}function lt(o,d,p,u,g,v,y,G,M,k=!1){let l=Math.max(1,g-u),c=R(p,u,g),b=(c-u)/l*100,m=y!==void 0&&y>=u&&y<=g,x=m?(y-u)/l*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${o}">${d}</label>
        <span class="mono q-rail-readout ${k?"warn":""}" id="${o}-val">${t(v)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${m?`<div class="q-rail-safe" style="width:${x.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${k?"warn":""}" id="${o}-fill" style="width:${b.toFixed(2)}%;"></div>
          ${m?`<span class="q-rail-stop" style="left:${x.toFixed(2)}%;" title="${t(G||"")}"></span>`:""}
        </div>
        <input id="${o}" class="q-range" type="range" min="${u}" max="${g}" step="1" value="${Math.round(c)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${u}</span>
        ${m&&M?`<span class="q-safe-tag">${t(M)}</span>`:""}
        <span>${g}</span>
      </div>
    </div>`}function _(){let o=e.snap;if(!o)return'<div class="muted mono">Loading...</div>';let d=o.models.filter((q)=>q.kind==="base_bf16"),p=d.find((q)=>q.path===e.qSource)||d[0],u=e.preflight,g=yt(p,u),v=p?.size_gb||0,y=ut(p,u,e.qMode),G=U&&e.qOut?e.qOut:y,M=o.models.some((q)=>q.name.toLowerCase()===G.toLowerCase()),k=Math.max(1,o.hardware.cpu_cores||1),l=Math.max(1,Math.ceil(o.hardware.ram_total_gb||1)),c=Math.max(0,Math.floor((o.hardware.ram_total_gb||0)-(o.hardware.ram_used_gb||0))),b=o.hardware.vram_total_gb||0,m=Math.max(0,b-(o.hardware.vram_used_gb||0)),x=o.hardware.disk_free_gb||0,F=u?.gpu_weights_gb??null,B=u?.est_output_gb??null,w=u?.min_gpu_gb??8,f=u?.max_gpu_gb??16,S=e.qTargetGib!==null?R(e.qTargetGib,w,f):F??w+0.75*Math.max(0.01,f-w),I=pt(S,w,f),H=I/K*100,D=B!==null&&x>0&&B>x?B-x:0;return`
    <div class="q-hud-root">
      <div class="q-hud-top">
        <div class="q-hud-source">
          <span class="q-arch-badge mono ${g}">${g.toUpperCase()}</span>
          ${d.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source" aria-label="Source model">
                  ${d.map((q)=>`<option value="${t(q.path)}" ${q.path===p?.path?"selected":""}>${t(q.name)} (${q.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
        </div>
        <div class="q-hud-out mono">
          <span class="muted">OUT</span>
          ${U?`<input id="q-out" type="text" class="q-out-input mono" value="${t(G)}" placeholder="${t(y)}" />`:`<span id="q-out-auto" class="q-out-val" title="${t(G)}">${t(G)}</span>`}
          ${M?'<span class="q-exists-tag">EXISTS</span>':""}
          <button type="button" class="text-action" id="q-toggle-out">${U?"Auto":"Edit"}</button>
        </div>
      </div>

      <div id="q-hud-stats-slot">${gt(u,b)}</div>
      <div id="q-vram-bar-slot">${mt(u,b)}</div>

      <div class="q-hud-grid">
        <div class="q-hud-col">
          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${h(`
                <span class="tip-title">Continuous GPU Weight Budget</span>
                <span>Drag smoothly across the model's full packable range (1.0 to 16.0 bpw). Water solves Everett's single-multiplier Lagrangian jointly over dense fusion groups and routed MoE experts.</span>
                <span class="tip-links">${Q("Allocation/Lagrangian.lean","Lagrangian.lean")} ${Q("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
              `)}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${S.toFixed(2)} GiB${u?` (${(u.avg_bpw??0).toFixed(2)} bpw | ${(u.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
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
                max="${K}"
                step="1"
                value="${I}"
                ${!u||f<=w?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${w.toFixed(2)} GiB${u?.min_avg_bpw?` (${u.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${f.toFixed(2)} GiB${u?.max_avg_bpw?` (${u.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${bt(u,b)}</div>
          <div id="q-dist-slot">${vt(u)}</div>

          <div class="q-hud-controls-row">
            <div class="q-hud-ctrl-group">
              <span class="q-alloc-k mono">TRANSFORM ${r("Fast Decode: 1-sided RHT with fused Tensor Core decode. Max Quality: 2-sided RHT for lower distortion.")}</span>
              <div class="seg-group" role="group" aria-label="Transform mode">
                <button type="button" class="seg-btn ${e.qMode==="one_sided"?"active":""}" data-qmode="one_sided">Fast Decode</button>
                <button type="button" class="seg-btn ${e.qMode==="two_sided"?"active":""}" data-qmode="two_sided">Max Quality</button>
              </div>
            </div>
            <div class="q-hud-ctrl-group">
              <span class="q-alloc-k mono">RIG</span>
              <div class="seg-group" role="group" aria-label="Packing resource allocation">
                <button type="button" class="seg-btn ${!N?"active":""}" data-qalloc="auto">Auto</button>
                <button type="button" class="seg-btn ${N?"active":""}" data-qalloc="manual">Manual</button>
              </div>
            </div>
          </div>

          ${N?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${lt("q-threads","CPU Threads",R(e.qThreads,1,k),1,k,`${Math.round(R(e.qThreads,1,k))}`)}
                    ${lt("q-ram","RAM Cap",R(e.qMaxRam,1,l),1,l,`${Math.round(R(e.qMaxRam,1,l))} GiB`,c,`Free RAM: ${c} GiB`,`free ${c} GiB`,e.qMaxRam>c)}
                  </div>
                  <div class="q-accel-row">
                    <label class="q-accel-toggle">
                      <input id="q-gpu" type="checkbox" ${e.qGpu?"checked":""} />
                      <span>GPU acceleration</span>
                    </label>
                    <span class="mono muted q-accel-chip">${t(o.hardware.gpu_name)} | ${m.toFixed(1)} GiB free</span>
                  </div>
                </div>`:""}

          <div id="q-preflight-slot" class="q-preflight-slot">${$t()}</div>

          <div class="q-hud-cta">
            <button class="or-button" id="btn-start-quant" ${d.length===0||D>0?"disabled":""}>Start Pack</button>
            <span class="mono muted" style="font-size:11.5px;" id="q-prev-disk">${B!==null?`${Math.max(0,x-B).toFixed(1)} GiB disk free after`:`${x.toFixed(1)} GiB disk free`}</span>
            ${D>0?`<span class="inline-msg err">Short ${D.toFixed(2)} GiB disk</span>`:""}
            ${e.quantErr?`<span class="inline-msg err">${t(e.quantErr)}</span>`:""}
            ${e.quantMsg?`<span class="inline-msg ok">${t(e.quantMsg)}</span>`:""}
          </div>
        </div>

        <div class="q-hud-col q-hud-col-right">
          <div class="q-hud-graphs">
            <div id="q-speed-slot">${J(u,o.hardware.gpu_name)}</div>
            <div id="q-laws-slot">${_t(u)}</div>
          </div>
          <div id="q-ctx-disk-slot">${ht(u)}</div>

          <div class="q-hud-sec">
            <div class="q-hud-sec-head">
              <span>PACK QUEUE</span>
              <span class="muted">${o.jobs.length===0?"Idle":`${o.jobs.length} total`}</span>
            </div>
            ${o.jobs.length===0?`<div class="mono muted" style="font-size:11.5px;">Ready to pack. Base: ${v.toFixed(1)} GiB BF16.</div>`:o.jobs.map((q)=>{let A=Math.round((q.progress||0)*100),O=q.status==="running"?"busy":q.status==="completed"?"ok":q.status==="paused"?"warn":q.status==="failed"?"err":"";return`
                <div class="job-row">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                    <span style="font-weight:600;font-size:13px;">${t(q.title)}</span>
                    <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${O}"></span>${t(q.status)} ${A}%</span>
                  </div>
                  <div class="prog-track"><div class="prog-fill" style="width:${A}%;"></div></div>
                  <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <span>${t(q.message)}</span>
                    <span class="nowrap">shards: ${q.completed_shards??0}${q.total_shards?`/${q.total_shards}`:""} | ETA: ${C(q.eta_s)}</span>
                  </div>
                  <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    ${q.status==="running"&&q.checkpointable?`<button class="or-button secondary sm" data-jact="pause" data-jid="${t(q.id)}">Pause</button>`:""}
                    ${q.status==="paused"?`<button class="or-button sm" data-jact="resume" data-jid="${t(q.id)}">Resume</button>`:""}
                    ${q.status==="running"||q.status==="paused"?`<button class="or-button danger sm" data-jid="${t(q.id)}" data-jact="cancel">Cancel</button>`:""}
                    ${q.status==="completed"&&q.output_path?`<button class="text-action" data-janalyze="${t(q.output_path)}">Analyze</button>`:""}
                  </div>
                </div>`}).join("")}
          </div>
        </div>
      </div>
    </div>
  `}function E(o){let d=e.snap,p=d?.models.filter((l)=>l.kind==="base_bf16")||[];if(!e.qSource&&p[0])e.qSource=p[0].path;if(e.qMoe=ct,!N&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0;let u=()=>p.find((l)=>l.path===e.qSource)||p[0],g=()=>{let l=u();if(U){let c=document.getElementById("q-out");if(c)e.qOut=c.value.trim();if(e.qOut)return e.qOut}return ut(l,e.preflight,e.qMode)},v=()=>{let l=document.getElementById("q-desired-ctx");if(!l)return;l.addEventListener("input",(c)=>{let b=e.preflight,m=b?.native_max_context||0;if(!b||m<=0)return;let x=R(parseInt(c.target.value,10)||0,0,m);e.qDesiredCtx=x;let F=x/m*100,B=b.max_context||0,w=x>B&&B>0,f=document.getElementById("q-desired-ctx-fill");if(f)f.style.width=`${F.toFixed(2)}%`,f.classList.toggle("warn",w);let S=document.getElementById("q-desired-ctx-val");if(S)S.textContent=x>0?`${x.toLocaleString()} tok (...)`:"0 tok (+0.00 GiB KV)",S.classList.toggle("warn",w);i()},{signal:o})},y=()=>{let l=document.getElementById("btn-calibrate-gpu");if(!l)return;l.addEventListener("click",async()=>{if(Y)return;Y=!0,V="";let c=document.getElementById("q-speed-slot");if(c)c.innerHTML=J(e.preflight,d?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),Y=!1,i()}catch(b){if(Y=!1,V=b.message||"GPU calibration failed.",c)c.innerHTML=J(e.preflight,d?.hardware.gpu_name||""),y()}},{signal:o})};y(),v();let G=()=>{let l=e.preflight,c=d?.hardware.vram_total_gb||0,b=document.getElementById("q-preflight-slot");if(b)b.innerHTML=$t();let m=document.getElementById("q-hud-stats-slot");if(m)m.innerHTML=gt(l,c);let x=document.getElementById("q-vram-bar-slot");if(x)x.innerHTML=mt(l,c);let F=document.getElementById("q-speed-slot");if(F)F.innerHTML=J(l,d?.hardware.gpu_name||""),y();let B=document.getElementById("q-laws-slot");if(B)B.innerHTML=_t(l);let w=document.getElementById("q-desired-ctx-slot"),f=document.getElementById("q-desired-ctx");if(w&&document.activeElement!==f)w.innerHTML=bt(l,c),v();else if(l&&f){let j=document.getElementById("q-desired-ctx-val"),dt=l.desired_context??e.qDesiredCtx,xt=l.desired_kv_gb??0;if(j)j.textContent=dt>0?`${dt.toLocaleString()} tok (+${xt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let S=document.getElementById("q-dist-slot");if(S)S.innerHTML=vt(l);let I=document.getElementById("q-ctx-disk-slot");if(I)I.innerHTML=ht(l);if(!l||!d)return;let H=l.min_gpu_gb??8,D=l.max_gpu_gb??16,q=l.gpu_weights_gb??l.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<H-0.0001||e.qTargetGib>D+0.0001)e.qTargetGib=R(q,H,D);let A=document.getElementById("q-target-gib"),O=pt(e.qTargetGib,H,D);if(A){if(A.disabled=D<=H,document.activeElement!==A)A.value=String(O)}let W=O/K*100,L=document.getElementById("q-target-gib-fill");if(L)L.style.width=`${W.toFixed(2)}%`;let P=document.getElementById("q-target-gib-val");if(P)P.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(l.avg_bpw??0).toFixed(2)} bpw | ${(l.avg_dense_bpw??0).toFixed(1)}b dense)`;let X=document.getElementById("q-min-lbl");if(X)X.textContent=`${H.toFixed(2)} GiB${l.min_avg_bpw?` (${l.min_avg_bpw.toFixed(2)} bpw)`:""}`;let T=document.getElementById("q-max-lbl");if(T)T.textContent=`${D.toFixed(2)} GiB${l.max_avg_bpw?` (${l.max_avg_bpw.toFixed(2)} bpw)`:""}`;let Z=d.hardware.disk_free_gb||0,st=document.getElementById("q-rate-summary");if(st)st.textContent=`${(l.avg_bpw??0).toFixed(2)} bpw eff`;let at=document.getElementById("q-ctx-chip");if(at)at.textContent=l.is_drafter?"speculative drafter (shares target KV)":l.max_context?`fits ${z(l.max_context)} / ${z(l.native_max_context||l.max_context)} native`:"";let tt=g();if(!U){e.qOut=tt;let j=document.getElementById("q-out-auto");if(j)j.textContent=tt,j.title=tt}let nt=document.getElementById("q-prev-gpu");if(nt)nt.textContent=`${q.toFixed(2)} GiB`;let it=document.getElementById("q-prev-out");if(it)it.textContent=`${l.est_output_gb.toFixed(2)} GiB`;let ot=document.getElementById("q-prev-disk");if(ot)ot.textContent=`${Math.max(0,Z-l.est_output_gb).toFixed(1)} GiB free`;let rt=document.getElementById("btn-start-quant");if(rt)rt.disabled=p.length===0||Z>0&&l.est_output_gb>Z},M=(l,c,b,m,x,F=!1)=>{let B=document.getElementById(`${l}-fill`),w=document.getElementById(`${l}-val`),f=R((c-b)/Math.max(0.05,m-b)*100,0,100);if(B)B.style.width=`${f.toFixed(2)}%`,B.classList.toggle("warn",F);if(w)w.textContent=x,w.classList.toggle("warn",F)};if(document.getElementById("q-source")?.addEventListener("change",(l)=>{e.qSource=l.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,et="",i(),s()},{signal:o}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(U=!U,U&&!e.qOut)e.qOut=g();s()},{signal:o}),document.getElementById("q-target-gib")?.addEventListener("input",(l)=>{let c=e.preflight;if(!c)return;let b=c.min_gpu_gb??8,m=c.max_gpu_gb??16,x=R(parseInt(l.target.value,10)||0,0,K);e.qTargetGib=kt(x,b,m);let F=x/K,B=F*100,w=document.getElementById("q-target-gib-fill");if(w)w.style.width=`${B.toFixed(2)}%`;let f=document.getElementById("q-target-gib-val");if(f){let S=c.min_avg_bpw!==void 0&&c.max_avg_bpw!==void 0?c.min_avg_bpw+F*(c.max_avg_bpw-c.min_avg_bpw):c.avg_bpw;f.textContent=S!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${S.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}i()},{signal:o}),document.querySelectorAll("[data-qmode]").forEach((l)=>{l.addEventListener("click",()=>{e.qMode=l.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((c)=>c.classList.toggle("active",c===l)),i()},{signal:o})}),document.querySelectorAll("[data-qalloc]").forEach((l)=>{l.addEventListener("click",()=>{let c=l.dataset.qalloc==="manual";if(c===N)return;if(N=c,!N&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0,i();s()},{signal:o})}),document.getElementById("q-threads")?.addEventListener("input",(l)=>{if(!d)return;let c=Math.max(1,d.hardware.cpu_cores||1);e.qThreads=R(parseInt(l.target.value,10)||1,1,c),M("q-threads",e.qThreads,1,c,`${e.qThreads}`),i()},{signal:o}),document.getElementById("q-ram")?.addEventListener("input",(l)=>{if(!d)return;let c=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),b=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0)));e.qMaxRam=R(parseFloat(l.target.value)||1,1,c),M("q-ram",e.qMaxRam,1,c,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>b),i()},{signal:o}),document.getElementById("q-gpu")?.addEventListener("change",(l)=>{e.qGpu=l.target.checked,i()},{signal:o}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:o}),window.addEventListener("water:preflight",G,{signal:o}),e.qSource){let l=g();if(!U)e.qOut=l;let c=wt(l);if(c!==et&&!e.preflight)et=c,i()}let k=async(l=!1)=>{let c=g();e.qOut=c;let b=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:c,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:b,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:l})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(m){if(m.busy&&m.lease?.state==="serving"&&!l)e.confirmModal={title:"Unload serving model",body:`Unload ${m.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await k(!0)}},s();else e.quantErr=m.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>k(!1),{signal:o}),document.querySelectorAll("[data-jact]").forEach((l)=>{l.addEventListener("click",async()=>{let c=l.dataset.jact,b=l.dataset.jid,m=async(x=!1)=>{try{await a(`/api/v1/jobs/${b}/${c}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:x})}),e.quantErr="",await n()}catch(F){if(c==="resume"&&F.busy&&F.lease?.state==="serving"&&!x)e.confirmModal={title:"Unload serving model",body:`Unload ${F.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await m(!0)}},s();else e.quantErr=F.message,s()}};await m(!1)},{signal:o})}),document.querySelectorAll("[data-janalyze]").forEach((l)=>{l.addEventListener("click",()=>{let c=l.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(c)}`},{signal:o})})}
export{_,E};

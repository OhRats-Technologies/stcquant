import{t,r,u,H,e,s,a,n,i}from"/assets/chunk-k7fjrr9h.js";var ft="https://github.com/OhRats-Technologies/water/blob/main/Water",W=(o,d)=>`<a href="${ft}/${o}" target="_blank" rel="noopener noreferrer">${d}</a>`,gt=3,z=1000;function qt(o){if(o?.supported_dense_rates&&o.supported_dense_rates.length>0)return[...o.supported_dense_rates].sort((d,m)=>d-m).map((d)=>d.toFixed(1));if(o?.rate_gib)return Object.keys(o.rate_gib).sort((d,m)=>parseFloat(d)-parseFloat(m));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var N=!1,Q=!1,rt="",st=!1,dt="";function R(o,d,m){return Math.max(d,Math.min(m,o))}function yt(o,d){if(d?.is_drafter)return"drafter";if(d&&((d.moe_gb??0)>0||(d.moe_frac??0)>0))return"moe";if(!o)return"dense";if(o.kind==="water_drafter")return"drafter";let m=`${o.model_type||""} ${o.arch||""} ${o.name||""}`.toLowerCase();if(m.includes("draft")||m.includes("mtp")||m.includes("dflash")||m.includes("eagle")||m.includes("medusa"))return"drafter";if(m.includes("moe"))return"moe";return"dense"}function X(o){if(o>=1048576)return"1M";if(o>=1024)return`${Math.round(o/1024)}K`;return String(o)}function pt(o,d,m){if(!o)return"Water-Quant";let p=(o.name.includes("/")?o.name.split("/").pop()||o.name:o.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),q=m==="two_sided"?"-2s":"";if((d?.moe_gib??0)>0){let P=d?.avg_moe_bpw??e.qMoe,w=d?.avg_dense_bpw??e.qDense;return`${p}-Water-m${P.toFixed(1)}d${w.toFixed(1)}${q}`}let B=d?.avg_dense_bpw??d?.avg_bpw??e.qDense;return`${p}-Water-${B.toFixed(1)}b${q}`}function kt(o){let d=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${o}|${d}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function mt(o,d,m){let g=m-d;if(g<=0.000001)return z;return Math.round(R((o-d)/g,0,1)*z)}function wt(o,d,m){if(o<=0)return d;if(o>=z)return m;return d+o/z*(m-d)}function lt(o,d){let m=o?.gpu_weights_gb??null,g=o?.runtime_overhead_gb??0,p=o?.headroom_gb??0,q=o?.desired_kv_gb??0,h=o?.runtime_vram_gb??(m!==null?m+g+q:null),B=h!==null?h+p:null,P=B!==null&&d>0&&B>d,w=h!==null?o?.is_drafter?`+${h.toFixed(2)} GiB`:`${h.toFixed(2)} GiB`:"...",l=o?.is_drafter?`add-on (${(o.avg_bpw??0).toFixed(2)} bpw eff)`:`${d>0?`of ${d.toFixed(0)}G`:""} | ${(o?.avg_bpw??0).toFixed(2)} bpw eff`,c="...",x="calibrating GPU...",v="accent";if(o?.hw_calibrated){if(o.is_drafter&&o.draft_step_ms&&o.draft_step_ms>0)c=`~${Math.round(1000/o.draft_step_ms).toLocaleString()}/s`,x=`draft steps | ${(o.speedup_vs_bf16??1).toFixed(2)}x vs BF16`;else if(o.est_tok_s!==void 0){c=`~${o.est_tok_s.toFixed(1)} tok/s`;let b=o.est_prefill_tok_s!==void 0?`prefill ~${Math.round(o.est_prefill_tok_s).toLocaleString()} tok/s`:`${(o.hbm_bw_gbs??0).toFixed(0)} GB/s`;x=`${(o.speedup_vs_bf16??1).toFixed(2)}x vs BF16 | ${b}`}}else if(o)c="Uncalibrated",x="click Calibrate GPU",v="";let y=o?.weight_snr_db,G=y!==void 0?y>=59?"Lossless":`${y.toFixed(1)} dB`:"...",S=o?.uniform_mse_gain_pct??0,M=o?.fisher_calibrated&&o.kl_pred!==void 0?`Pred KL ${o.kl_pred.toFixed(4)}`:S>0.1?`-${S.toFixed(1)}% MSE vs uniform`:`Shannon +${(o?.shannon_gap_db??0).toFixed(2)} dB`,f=o?.est_output_gb,_=o?.source_size_gb||0,D=f!==void 0&&_>0?Math.max(0,Math.round((1-f/_)*100)):0,F=f!==void 0?`${f.toFixed(2)} GiB`:"...",L=_>0?`${D}% smaller than ${_.toFixed(1)}G`:"packed output";return`
    <div class="q-hud-stats">
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${o?.is_drafter?"ADD-ON VRAM":"RUNTIME VRAM"}</span>
        <span class="q-hud-stat-v ${P?"err":""}">${w}</span>
        <span class="q-hud-stat-sub">${l}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${o?.is_drafter?"DRAFT SPEED":"DECODE SPEED"}</span>
        <span class="q-hud-stat-v ${v}">${c}</span>
        <span class="q-hud-stat-sub">${x}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">WEIGHT SNR</span>
        <span class="q-hud-stat-v pos">${G}</span>
        <span class="q-hud-stat-sub">${M}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">DISK PACKED</span>
        <span class="q-hud-stat-v">${F}</span>
        <span class="q-hud-stat-sub">${L}</span>
      </div>
    </div>`}function bt(o,d){let m=o?.gpu_weights_gb??null,g=o?.runtime_overhead_gb??0,p=o?.headroom_gb??0,q=o?.desired_kv_gb??0,h=o?.desired_context??0,B=o?.runtime_vram_gb??(m!==null?m+g+q:null),P=o?.dense_gb!==void 0?o.dense_gb:o?.rate_gib?Object.values(o.rate_gib).reduce((f,_)=>f+(_||0),0):0,w=o?.moe_gb||0,l=o?.moe_rate_used??gt,c=o?.embed_gb||0,x=o?.other_gpu_gb||0,v=B!==null?B+p:null,y=Math.max(d,v??1,1),G=v!==null&&d>0&&v>d,S=v!==null&&d>0?Math.max(0,d-v):0,M=[{key:"dense",label:"Dense",val:P,cls:"seg-dense"},{key:"moe",label:`MoE ${l.toFixed(1)}b`,val:w,cls:"seg-moe"},{key:"embed",label:"Embed",val:c,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:x,cls:"seg-other"},{key:"cuda",label:"CUDA",val:g,cls:"seg-cuda"},{key:"kv",label:h>0?`KV (${X(h)})`:"KV",val:q,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:p,cls:"seg-headroom"}].filter((f)=>f.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-stack-bar ${G?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${M.map((f)=>`<div class="q-stack-seg ${f.cls}" style="width:${(f.val/y*100).toFixed(2)}%;" title="${f.label}: ${f.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${M.map((f)=>`<span class="q-dist-item"><span class="q-dist-swatch ${f.cls}"></span>${f.label}: <strong>${f.val.toFixed(2)}G</strong></span>`).join("")}
        ${d>0&&v!==null?`<span class="q-dist-item ${G?"err":""}"><span class="q-dist-swatch seg-free"></span>${G?`Over VRAM: <strong>+${(v-d).toFixed(2)}G</strong>`:`Free: <strong>${S.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function _t(o,d){if(!o||o.is_drafter)return"";let m=o.native_max_context||0;if(m<=0)return"";let g=o.max_context||0,p=o.bf16_max_context||0,q=o.bf16_kv_gb||0,h=o.k4v2_max_context||0,B=o.k4v2_kv_gb||0,P=Boolean(o.supports_quant_kv),w=R(p/m*100,0,100),l=P&&h>p?R((h-p)/m*100,0,100-w):0,c=R(e.qDesiredCtx,0,m),x=c/m*100,v=R(g/m*100,0,100),y=c>g&&g>0,G=o.desired_kv_gb??0,S=Math.round(v),M=c>0?`${c.toLocaleString()} tok (+${G.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${r("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${y?"warn":""}" id="q-desired-ctx-val">${t(M)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${w>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${w.toFixed(2)}%;"></div>`:""}
          ${l>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${w.toFixed(2)}%;width:${l.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${y?"warn":""}" id="q-desired-ctx-fill" style="width:${x.toFixed(2)}%;"></div>
          ${g>0?`<span class="q-rail-stop" style="left:${v.toFixed(2)}%;" title="Max fittable on ${d.toFixed(0)} GiB GPU: ${g.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${m}" step="1" value="${c}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${X(p)}</strong> <span class="muted">(${q.toFixed(2)}G)</span></span>
        ${P?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${X(h)}</strong> <span class="muted">(${B.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${g>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${X(g)} on ${d.toFixed(0)}G (${S}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${X(m)}</strong></span>
      </div>
    </div>`}function ht(o){if(!o||!o.rate_counts||!o.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let d=qt(o),m=d.reduce((p,q)=>p+(o.rate_counts?.[q]||0),0);if(m<=0)return"";let g=d.map((p)=>{let q=o.rate_counts?.[p]||0,h=o.rate_gib?.[p]||0,B=q/m*100;return{r:p,cnt:q,gib:h,pct:B}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${u(`
          <span class="tip-title">Single-Multiplier Bit Allocation</span>
          <span>Every fusion group independently picks its optimal operating point at one shared slope &mu;:</span>
          <span class="tip-math">r<sub>g</sub>*(&mu;) = argmin<sub>r</sub> [ E<sub>g</sub> D(r) + &mu; B<sub>g</sub>(r) ]</span>
          <span>Higher energy-density blocks (small N<sub>g</sub>, dense trunk, down projections) automatically receive more bits than large MoE expert banks.</span>
          <span class="tip-links">${W("Allocation/Lagrangian.lean","Lagrangian.lean")} ${W("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
        `)}</span>
        <span>avg <strong>${(o.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${g.filter((p)=>p.cnt>0).map((p)=>`<div class="q-dist-seg r-${p.r.replace(".","")}" style="width:${p.pct.toFixed(2)}%;" title="${p.r} bpw: ${p.cnt} tensors (${p.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${g.filter((p)=>p.cnt>0).map((p)=>`<span class="q-dist-item"><span class="q-dist-swatch r-${p.r.replace(".","")}"></span>${p.r==="16.0"?"16b":`${p.r}b`}: <strong>${p.cnt}</strong> <span class="muted">(${p.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function vt(o){if(!o)return"";let d=o.est_output_gb||0,m=o.gpu_weights_gb??d,g=o.vision_gb||0,p=o.cpu_table_gb||0,q=o.source_size_gb||0,h=q>0?Math.max(0,Math.round((1-d/q)*100)):0,B=Math.max(d,0.01),P=[{label:"GPU Weights",val:m,cls:"seg-dense"},{label:"Vision (on-demand)",val:g,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:p,cls:"seg-cpu"}].filter((w)=>w.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${d.toFixed(2)} GiB</strong>${q>0?` <span class="muted">(${h}% smaller than ${q.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${P.map((w)=>`<div class="q-stack-seg ${w.cls}" style="width:${(w.val/B*100).toFixed(2)}%;" title="${w.label}: ${w.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${P.map((w)=>`<span class="q-dist-item"><span class="q-dist-swatch ${w.cls}"></span>${w.label}: <strong>${w.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function A(o,d,m){if(!o||o.length===0)return;if(d<=(o[0].gpu_gb??0))return o[0][m];let g=o[o.length-1];if(d>=(g.gpu_gb??0))return g[m];for(let p=0;p<o.length-1;p++){let q=o[p],h=o[p+1],B=q.gpu_gb??0,P=h.gpu_gb??0;if(d>=B&&d<=P){let w=P>B?(d-B)/(P-B):0,l=q[m],c=h[m];if(l===void 0||c===void 0)return l??c;return l+w*(c-l)}}return g[m]}function et(o,d,m,g,p,q,h,B,P,w,l){if(o.length<2||!o.some((T)=>T[d]!==void 0))return"";let c=280,x=50,v=4,y=4,G=7,S=7,M=(T)=>B!==void 0?Math.min(B,T):T,f=Math.min(...o.map((T)=>T.gpu_gb??0)),_=Math.max(...o.map((T)=>T.gpu_gb??0)),D=Math.max(0.0001,_-f),F=o.map((T)=>M(T[d]??0));if(h)o.forEach((T)=>{if(T[h]!==void 0)F.push(M(T[h]))});if(q!==void 0&&q>0)F.push(M(q));F.push(M(g));let L=Math.min(...F),b=Math.max(...F),C=Math.max(0.25,(b-L)*0.12),I=Math.max(0,L-C),V=Math.max(I+0.5,b+C)-I,O=(T)=>v+(T-f)/D*(c-v-y),U=(T)=>G+(1-(M(T)-I)/V)*(x-G-S),K=o.map((T)=>`${O(T.gpu_gb??f).toFixed(1)},${U(T[d]??I).toFixed(1)}`).join(" "),tt=h&&o.every((T)=>T[h]!==void 0)?o.map((T)=>`${O(T.gpu_gb??f).toFixed(1)},${U(T[h]??I).toFixed(1)}`).join(" "):"",at=`${O(o[0].gpu_gb??f).toFixed(1)},${x-S} ${K} ${O(o[o.length-1].gpu_gb??_).toFixed(1)},${x-S}`,J=O(m),it=R((m-f)/D,0,1)*100,ot=R(1-(M(g)-I)/V,0,1)*100,j=q!==void 0&&q>0?U(q):-1;return`
    <div style="margin-top:4px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${c} ${x}" preserveAspectRatio="none" style="width:100%;height:46px;display:block;background:transparent;">
          ${j>=G&&j<=x-S?`<line x1="${v}" y1="${j.toFixed(1)}" x2="${c-y}" y2="${j.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />`:""}
          ${tt?`<polyline points="${tt}" fill="none" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1.2" vector-effect="non-scaling-stroke" />`:""}
          <polygon points="${at}" fill="${p}" fill-opacity="0.10" />
          <polyline points="${K}" fill="none" stroke="${p}" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${J.toFixed(1)}" y1="${G}" x2="${J.toFixed(1)}" y2="${x-S}" stroke="${p}" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.4+it*0.972).toFixed(2)}%;top:${(14+ot*0.72).toFixed(2)}%;background:${p};"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:2px;font-size:10px;" aria-hidden="true">
        <span>${P||""}</span>
        ${w?`<span class="muted">${w}</span>`:""}
        <span>${l||""}</span>
      </div>
    </div>`}function nt(o,d,m){if(!o)return"";let g=o.speed_curve||[],p=m??o.gpu_weights_gb??0,q="";if(st)q='<div class="q-hud-sec"><div class="q-hud-sec-head"><span>SPEED</span><span class="muted">Measuring...</span></div></div>';else if(!o.hw_calibrated)q=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>${o.is_drafter?"DRAFT SPEED":"DECODE SPEED"}</span>
          <button type="button" class="text-action" id="btn-calibrate-gpu">Calibrate GPU (~2s)</button>
        </div>
        <div class="mono muted" style="font-size:11px;">Not calibrated on ${t(d||"GPU")}</div>
        ${dt?`<div class="inline-msg err">${t(dt)}</div>`:""}
      </div>`;else if(o.is_drafter){let _=m!==void 0?A(g,p,"step_ms")??o.draft_step_ms??1:o.draft_step_ms??1,D=_>0?1000/_:0,F=g.map((C)=>({...C,sps:C.step_ms&&C.step_ms>0?1000/C.step_ms:0})),L=F.length?Math.max(...F.map((C)=>C.sps)):D,b=F.length?Math.min(...F.map((C)=>C.sps)):D;q=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DRAFT SPEED ${u(`<span class="tip-title">Draft Steps / Sec</span><span>Parallel speculative draft steps per second (1000 / step_ms) measured on this GPU.</span><span class="tip-links">${W("Speculative/ThroughputWall.lean","ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${Math.round(D).toLocaleString()}/s</strong> <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${et(F,"sps",p,D,"var(--or-accent)",o.bf16_tok_s,void 0,void 0,`${Math.round(L).toLocaleString()}/s`,o.bf16_tok_s?`BF16 ${Math.round(o.bf16_tok_s)}`:"",`${Math.round(b).toLocaleString()}/s`)}
      </div>`}else{let _=m!==void 0?A(g,p,"tok_s")??o.est_tok_s??0:o.est_tok_s??0,D=g.length?Math.max(...g.map((b)=>b.tok_s??0)):_,F=g.length?Math.min(...g.map((b)=>b.tok_s??0)):_,L=o.est_prefill_tok_s!==void 0?` <span class="muted" style="font-size:10px;margin-left:4px;">PF ~${Math.round(o.est_prefill_tok_s).toLocaleString()}</span>`:"";q=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DECODE SPEED ${u(`<span class="tip-title">Hardware-Calibrated Decode</span><span>Greedy decode ceiling from measured HBM &amp; synthesized Water CUDA kernels (${(o.hbm_bw_gbs??0).toFixed(0)} GB/s HBM).</span><span class="tip-links">${W("Speculative/ThroughputWall.lean","ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${_.toFixed(1)} tok/s</strong>${L} <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${et(g,"tok_s",p,_,"var(--or-accent)",o.bf16_tok_s,void 0,void 0,`${D.toFixed(0)} tok/s`,o.bf16_tok_s?`BF16 ${o.bf16_tok_s.toFixed(0)}`:"",`${F.toFixed(0)} tok/s`)}
      </div>`}let h=m!==void 0?A(g,p,"snr_db")??o.weight_snr_db??0:o.weight_snr_db??0,B=g.length?Math.min(...g.map((_)=>_.snr_db??0)):h,P=g.length?Math.max(...g.map((_)=>_.snr_db??0)):h,w=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>WEIGHT SNR ${u(`<span class="tip-title">Weight Signal-to-Noise Ratio</span><span class="tip-math">SNR = &minus;10 log<sub>10</sub>(D<sub>Everett</sub>)</span><span>Solid green = Everett allocation; dashed = uniform rate at the same bytes.</span><span class="tip-links">${W("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:var(--or-positive);">${h>=59?"Lossless":`${h.toFixed(1)} dB`}</strong>
      </div>
      ${et(g,"snr_db",p,h,"var(--or-positive)",void 0,"uniform_snr_db",50,`${B.toFixed(1)} dB`,"vs Uniform",P>=59?"Lossless":`${P.toFixed(1)} dB`)}
    </div>`,l=m!==void 0?A(g,p,"shannon_gap_db")??o.shannon_gap_db??0:o.shannon_gap_db??0,c=g.length?Math.min(...g.map((_)=>_.shannon_gap_db??0)):l,x=g.length?Math.max(...g.map((_)=>_.shannon_gap_db??0)):l,v=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>SHANNON GAP ${u(`<span class="tip-title">Gap to Gaussian Limit</span><span class="tip-math">&Delta; = 10 log<sub>10</sub>(D / 4<sup>&minus;R</sup>)</span><span>Codec overhead of quantized (&lt;16b) weights above the theoretical Gaussian lower bound.</span><span class="tip-links">${W("Codec/OperatingPoints.lean","OperatingPoints.lean")}</span>`)}</span>
        <strong>+${l.toFixed(2)} dB</strong>
      </div>
      ${et(g,"shannon_gap_db",p,l,"#c48a3a",void 0,void 0,void 0,`+${c.toFixed(1)} dB`,"4^-R bound",`+${x.toFixed(1)} dB`)}
    </div>`,y=g.map((_)=>{if(_.gain_pct!==void 0)return _;if(_.snr_db!==void 0&&_.uniform_snr_db!==void 0){let D=_.snr_db-_.uniform_snr_db,F=Math.max(0,(1-Math.pow(10,-D/10))*100);return{..._,gain_pct:F}}return _}),G=m!==void 0?A(y,p,"gain_pct")??o.uniform_mse_gain_pct??0:o.uniform_mse_gain_pct??0,S=y.some((_)=>_.gain_pct!==void 0)?Math.max(...y.map((_)=>_.gain_pct??0)):G,M=o.kkt_moe_gap_bpw&&o.kkt_moe_gap_bpw>0.05?`KKT +${o.kkt_moe_gap_bpw.toFixed(1)}b`:"vs Uniform",f=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>EVERETT GAIN ${u(`<span class="tip-title">Heterogeneous Gain vs Uniform</span><span>Percentage of weight MSE saved by Everett's single-multiplier allocation vs uniform rate at the exact same byte budget.</span><span class="tip-links">${W("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:#4f94b8;">-${G.toFixed(1)}% MSE</strong>
      </div>
      ${et(y,"gain_pct",p,G,"#4f94b8",void 0,void 0,void 0,"0%",M,`-${S.toFixed(0)}%`)}
    </div>`;return`<div class="q-hud-graphs">${q}${w}${v}${f}</div>`}function $t(){let o=e.preflight;if(!o)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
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
    ${o.warnings.length>0?`<div class="inline-msg ${o.severity==="critical"?"err":"warn"}">${o.warnings.map((d)=>`<div>${t(d)}</div>`).join("")}</div>`:""}`}function ut(o,d,m,g,p,q,h,B,P,w=!1){let l=Math.max(1,p-g),c=R(m,g,p),x=(c-g)/l*100,v=h!==void 0&&h>=g&&h<=p,y=v?(h-g)/l*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${o}">${d}</label>
        <span class="mono q-rail-readout ${w?"warn":""}" id="${o}-val">${t(q)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${v?`<div class="q-rail-safe" style="width:${y.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${w?"warn":""}" id="${o}-fill" style="width:${x.toFixed(2)}%;"></div>
          ${v?`<span class="q-rail-stop" style="left:${y.toFixed(2)}%;" title="${t(B||"")}"></span>`:""}
        </div>
        <input id="${o}" class="q-range" type="range" min="${g}" max="${p}" step="1" value="${Math.round(c)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${g}</span>
        ${v&&P?`<span class="q-safe-tag">${t(P)}</span>`:""}
        <span>${p}</span>
      </div>
    </div>`}function k(){let o=e.snap;if(!o)return'<div class="muted mono">Loading...</div>';let d=o.models.filter((b)=>b.kind==="base_bf16"),m=d.find((b)=>b.path===e.qSource)||d[0],g=e.preflight,p=yt(m,g),q=m?.size_gb||0,h=pt(m,g,e.qMode),B=N&&e.qOut?e.qOut:h,P=o.models.some((b)=>b.name.toLowerCase()===B.toLowerCase()),w=Math.max(1,o.hardware.cpu_cores||1),l=Math.max(1,Math.ceil(o.hardware.ram_total_gb||1)),c=Math.max(0,Math.floor((o.hardware.ram_total_gb||0)-(o.hardware.ram_used_gb||0))),x=o.hardware.vram_total_gb||0,v=Math.max(0,x-(o.hardware.vram_used_gb||0)),y=o.hardware.disk_free_gb||0,G=g?.gpu_weights_gb??null,S=g?.est_output_gb??null,M=g?.min_gpu_gb??8,f=g?.max_gpu_gb??16,_=e.qTargetGib!==null?R(e.qTargetGib,M,f):G??M+0.75*Math.max(0.01,f-M),D=mt(_,M,f),F=D/z*100,L=S!==null&&y>0&&S>y?S-y:0;return`
    <div class="q-hud-root">
      <div class="q-hud-top">
        <div class="q-hud-source">
          <span class="q-arch-badge mono ${p}">${p.toUpperCase()}</span>
          ${d.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source" aria-label="Source model">
                  ${d.map((b)=>`<option value="${t(b.path)}" ${b.path===m?.path?"selected":""}>${t(b.name)} (${b.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
        </div>
        <div class="q-hud-out mono">
          <span class="muted">OUT</span>
          ${N?`<input id="q-out" type="text" class="q-out-input mono" value="${t(B)}" placeholder="${t(h)}" />`:`<span id="q-out-auto" class="q-out-val" title="${t(B)}">${t(B)}</span>`}
          ${P?'<span class="q-exists-tag">EXISTS</span>':""}
          <button type="button" class="text-action" id="q-toggle-out">${N?"Auto":"Edit"}</button>
        </div>
      </div>

      <div id="q-hud-stats-slot">${lt(g,x)}</div>
      <div id="q-vram-bar-slot">${bt(g,x)}</div>

      <div class="q-hud-grid">
        <div class="q-hud-col">
          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${u(`
                <span class="tip-title">Continuous GPU Weight Budget</span>
                <span>Drag smoothly across the model's full packable range (1.0 to 16.0 bpw). Water solves Everett's single-multiplier Lagrangian jointly over dense fusion groups and routed MoE experts.</span>
                <span class="tip-links">${W("Allocation/Lagrangian.lean","Lagrangian.lean")} ${W("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
              `)}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${_.toFixed(2)} GiB${g?` (${(g.avg_bpw??0).toFixed(2)} bpw | ${(g.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
            </div>
            <div class="q-rail-wrap">
              <div class="q-rail-track" aria-hidden="true">
                <div class="q-rail-fill" id="q-target-gib-fill" style="width:${F.toFixed(2)}%;"></div>
              </div>
              <input
                id="q-target-gib"
                class="q-range"
                type="range"
                min="0"
                max="${z}"
                step="1"
                value="${D}"
                ${!g||f<=M?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${M.toFixed(2)} GiB${g?.min_avg_bpw?` (${g.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${f.toFixed(2)} GiB${g?.max_avg_bpw?` (${g.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${_t(g,x)}</div>
          <div id="q-dist-slot">${ht(g)}</div>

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
                <button type="button" class="seg-btn ${!Q?"active":""}" data-qalloc="auto">Auto</button>
                <button type="button" class="seg-btn ${Q?"active":""}" data-qalloc="manual">Manual</button>
              </div>
            </div>
          </div>

          ${Q?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${ut("q-threads","CPU Threads",R(e.qThreads,1,w),1,w,`${Math.round(R(e.qThreads,1,w))}`)}
                    ${ut("q-ram","RAM Cap",R(e.qMaxRam,1,l),1,l,`${Math.round(R(e.qMaxRam,1,l))} GiB`,c,`Free RAM: ${c} GiB`,`free ${c} GiB`,e.qMaxRam>c)}
                  </div>
                  <div class="q-accel-row">
                    <label class="q-accel-toggle">
                      <input id="q-gpu" type="checkbox" ${e.qGpu?"checked":""} />
                      <span>GPU acceleration</span>
                    </label>
                    <span class="mono muted q-accel-chip">${t(o.hardware.gpu_name)} | ${v.toFixed(1)} GiB free</span>
                  </div>
                </div>`:""}

          <div id="q-preflight-slot" class="q-preflight-slot">${$t()}</div>

          <div class="q-hud-cta">
            <button class="or-button" id="btn-start-quant" ${d.length===0||L>0?"disabled":""}>Start Pack</button>
            <span class="mono muted" style="font-size:11.5px;" id="q-prev-disk">${S!==null?`${Math.max(0,y-S).toFixed(1)} GiB disk free after`:`${y.toFixed(1)} GiB disk free`}</span>
            ${L>0?`<span class="inline-msg err">Short ${L.toFixed(2)} GiB disk</span>`:""}
            ${e.quantErr?`<span class="inline-msg err">${t(e.quantErr)}</span>`:""}
            ${e.quantMsg?`<span class="inline-msg ok">${t(e.quantMsg)}</span>`:""}
          </div>
        </div>

        <div class="q-hud-col q-hud-col-right">
          <div id="q-graphs-slot">${nt(g,o.hardware.gpu_name)}</div>
          <div id="q-ctx-disk-slot">${vt(g)}</div>

          <div class="q-hud-sec">
            <div class="q-hud-sec-head">
              <span>PACK QUEUE</span>
              <span class="muted">${o.jobs.length===0?"Idle":`${o.jobs.length} total`}</span>
            </div>
            ${o.jobs.length===0?`<div class="mono muted" style="font-size:11.5px;">Ready to pack. Base: ${q.toFixed(1)} GiB BF16.</div>`:o.jobs.map((b)=>{let C=Math.round((b.progress||0)*100),I=b.status==="running"?"busy":b.status==="completed"?"ok":b.status==="paused"?"warn":b.status==="failed"?"err":"";return`
                <div class="job-row">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                    <span style="font-weight:600;font-size:13px;">${t(b.title)}</span>
                    <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${I}"></span>${t(b.status)} ${C}%</span>
                  </div>
                  <div class="prog-track"><div class="prog-fill" style="width:${C}%;"></div></div>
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
      </div>
    </div>
  `}function E(o){let d=e.snap,m=d?.models.filter((l)=>l.kind==="base_bf16")||[];if(!e.qSource&&m[0])e.qSource=m[0].path;if(e.qMoe=gt,!Q&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0;let g=()=>m.find((l)=>l.path===e.qSource)||m[0],p=()=>{let l=g();if(N){let c=document.getElementById("q-out");if(c)e.qOut=c.value.trim();if(e.qOut)return e.qOut}return pt(l,e.preflight,e.qMode)},q=()=>{let l=document.getElementById("q-desired-ctx");if(!l)return;l.addEventListener("input",(c)=>{let x=e.preflight,v=x?.native_max_context||0;if(!x||v<=0)return;let y=R(parseInt(c.target.value,10)||0,0,v);e.qDesiredCtx=y;let G=y/v*100,S=x.max_context||0,M=y>S&&S>0,f=document.getElementById("q-desired-ctx-fill");if(f)f.style.width=`${G.toFixed(2)}%`,f.classList.toggle("warn",M);let _=document.getElementById("q-desired-ctx-val");if(_)_.textContent=y>0?`${y.toLocaleString()} tok (...)`:"0 tok (+0.00 GiB KV)",_.classList.toggle("warn",M);i()},{signal:o})},h=()=>{let l=document.getElementById("btn-calibrate-gpu");if(!l)return;l.addEventListener("click",async()=>{if(st)return;st=!0,dt="";let c=document.getElementById("q-graphs-slot");if(c)c.innerHTML=nt(e.preflight,d?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),st=!1,i()}catch(x){if(st=!1,dt=x.message||"GPU calibration failed.",c)c.innerHTML=nt(e.preflight,d?.hardware.gpu_name||""),h()}},{signal:o})};h(),q();let B=()=>{let l=e.preflight,c=d?.hardware.vram_total_gb||0,x=document.getElementById("q-preflight-slot");if(x)x.innerHTML=$t();let v=document.getElementById("q-hud-stats-slot");if(v)v.innerHTML=lt(l,c);let y=document.getElementById("q-vram-bar-slot");if(y)y.innerHTML=bt(l,c);let G=document.getElementById("q-graphs-slot");if(G)G.innerHTML=nt(l,d?.hardware.gpu_name||""),h();let S=document.getElementById("q-desired-ctx-slot"),M=document.getElementById("q-desired-ctx");if(S&&document.activeElement!==M)S.innerHTML=_t(l,c),q();else if(l&&M){let Y=document.getElementById("q-desired-ctx-val"),ct=l.desired_context??e.qDesiredCtx,xt=l.desired_kv_gb??0;if(Y)Y.textContent=ct>0?`${ct.toLocaleString()} tok (+${xt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let f=document.getElementById("q-dist-slot");if(f)f.innerHTML=ht(l);let _=document.getElementById("q-ctx-disk-slot");if(_)_.innerHTML=vt(l);if(!l||!d)return;let D=l.min_gpu_gb??8,F=l.max_gpu_gb??16,L=l.gpu_weights_gb??l.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<D-0.0001||e.qTargetGib>F+0.0001)e.qTargetGib=R(L,D,F);let b=document.getElementById("q-target-gib"),C=mt(e.qTargetGib,D,F);if(b){if(b.disabled=F<=D,document.activeElement!==b)b.value=String(C)}let I=C/z*100,Z=document.getElementById("q-target-gib-fill");if(Z)Z.style.width=`${I.toFixed(2)}%`;let V=document.getElementById("q-target-gib-val");if(V)V.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(l.avg_bpw??0).toFixed(2)} bpw | ${(l.avg_dense_bpw??0).toFixed(1)}b dense)`;let O=document.getElementById("q-min-lbl");if(O)O.textContent=`${D.toFixed(2)} GiB${l.min_avg_bpw?` (${l.min_avg_bpw.toFixed(2)} bpw)`:""}`;let U=document.getElementById("q-max-lbl");if(U)U.textContent=`${F.toFixed(2)} GiB${l.max_avg_bpw?` (${l.max_avg_bpw.toFixed(2)} bpw)`:""}`;let K=d.hardware.disk_free_gb||0,tt=document.getElementById("q-rate-summary");if(tt)tt.textContent=`${(l.avg_bpw??0).toFixed(2)} bpw eff`;let at=document.getElementById("q-ctx-chip");if(at)at.textContent=l.is_drafter?"speculative drafter (shares target KV)":l.max_context?`fits ${X(l.max_context)} / ${X(l.native_max_context||l.max_context)} native`:"";let J=p();if(!N){e.qOut=J;let Y=document.getElementById("q-out-auto");if(Y)Y.textContent=J,Y.title=J}let it=document.getElementById("q-prev-gpu");if(it)it.textContent=`${L.toFixed(2)} GiB`;let ot=document.getElementById("q-prev-out");if(ot)ot.textContent=`${l.est_output_gb.toFixed(2)} GiB`;let j=document.getElementById("q-prev-disk");if(j)j.textContent=`${Math.max(0,K-l.est_output_gb).toFixed(1)} GiB free`;let T=document.getElementById("btn-start-quant");if(T)T.disabled=m.length===0||K>0&&l.est_output_gb>K},P=(l,c,x,v,y,G=!1)=>{let S=document.getElementById(`${l}-fill`),M=document.getElementById(`${l}-val`),f=R((c-x)/Math.max(0.05,v-x)*100,0,100);if(S)S.style.width=`${f.toFixed(2)}%`,S.classList.toggle("warn",G);if(M)M.textContent=y,M.classList.toggle("warn",G)};if(document.getElementById("q-source")?.addEventListener("change",(l)=>{e.qSource=l.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,rt="",i(),s()},{signal:o}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(N=!N,N&&!e.qOut)e.qOut=p();s()},{signal:o}),document.getElementById("q-target-gib")?.addEventListener("input",(l)=>{let c=e.preflight;if(!c)return;let x=c.min_gpu_gb??8,v=c.max_gpu_gb??16,y=R(parseInt(l.target.value,10)||0,0,z);e.qTargetGib=wt(y,x,v);let G=y/z,S=G*100,M=document.getElementById("q-target-gib-fill");if(M)M.style.width=`${S.toFixed(2)}%`;let f=document.getElementById("q-target-gib-val");if(f){let F=c.min_avg_bpw!==void 0&&c.max_avg_bpw!==void 0?c.min_avg_bpw+G*(c.max_avg_bpw-c.min_avg_bpw):c.avg_bpw;f.textContent=F!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${F.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}let _=document.getElementById("q-graphs-slot");if(_&&c.speed_curve&&c.speed_curve.length>=2)_.innerHTML=nt(c,d?.hardware.gpu_name||"",e.qTargetGib);let D=document.getElementById("q-hud-stats-slot");if(D&&c.speed_curve&&c.speed_curve.length>=2){let F=c.speed_curve,L=e.qTargetGib,b=A(F,L,"bpw")??c.avg_bpw,C=A(F,L,"snr_db")??c.weight_snr_db,I=A(F,L,"gain_pct")??c.uniform_mse_gain_pct,Z=A(F,L,"shannon_gap_db")??c.shannon_gap_db,V=A(F,L,"tok_s")??c.est_tok_s,O=A(F,L,"step_ms")??c.draft_step_ms,U=L-(c.gpu_weights_gb??L),K={...c,gpu_weights_gb:L,runtime_vram_gb:(c.runtime_vram_gb??L)+U,est_output_gb:Math.max(0,(c.est_output_gb??L)+U),avg_bpw:b,weight_snr_db:C,uniform_mse_gain_pct:I,shannon_gap_db:Z,est_tok_s:V,draft_step_ms:O};D.innerHTML=lt(K,d?.hardware.vram_total_gb||0)}i()},{signal:o}),document.querySelectorAll("[data-qmode]").forEach((l)=>{l.addEventListener("click",()=>{e.qMode=l.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((c)=>c.classList.toggle("active",c===l)),i()},{signal:o})}),document.querySelectorAll("[data-qalloc]").forEach((l)=>{l.addEventListener("click",()=>{let c=l.dataset.qalloc==="manual";if(c===Q)return;if(Q=c,!Q&&d)e.qThreads=Math.max(1,d.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0))),e.qGpu=(d.hardware.vram_total_gb||0)-(d.hardware.vram_used_gb||0)>0,i();s()},{signal:o})}),document.getElementById("q-threads")?.addEventListener("input",(l)=>{if(!d)return;let c=Math.max(1,d.hardware.cpu_cores||1);e.qThreads=R(parseInt(l.target.value,10)||1,1,c),P("q-threads",e.qThreads,1,c,`${e.qThreads}`),i()},{signal:o}),document.getElementById("q-ram")?.addEventListener("input",(l)=>{if(!d)return;let c=Math.max(1,Math.ceil(d.hardware.ram_total_gb||1)),x=Math.max(0,Math.floor((d.hardware.ram_total_gb||0)-(d.hardware.ram_used_gb||0)));e.qMaxRam=R(parseFloat(l.target.value)||1,1,c),P("q-ram",e.qMaxRam,1,c,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>x),i()},{signal:o}),document.getElementById("q-gpu")?.addEventListener("change",(l)=>{e.qGpu=l.target.checked,i()},{signal:o}),document.getElementById("q-out")?.addEventListener("input",()=>{i()},{signal:o}),window.addEventListener("water:preflight",B,{signal:o}),e.qSource){let l=p();if(!N)e.qOut=l;let c=kt(l);if(c!==rt&&!e.preflight)rt=c,i()}let w=async(l=!1)=>{let c=p();e.qOut=c;let x=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:c,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:x,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:l})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(v){if(v.busy&&v.lease?.state==="serving"&&!l)e.confirmModal={title:"Unload serving model",body:`Unload ${v.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await w(!0)}},s();else e.quantErr=v.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>w(!1),{signal:o}),document.querySelectorAll("[data-jact]").forEach((l)=>{l.addEventListener("click",async()=>{let c=l.dataset.jact,x=l.dataset.jid,v=async(y=!1)=>{try{await a(`/api/v1/jobs/${x}/${c}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:y})}),e.quantErr="",await n()}catch(G){if(c==="resume"&&G.busy&&G.lease?.state==="serving"&&!y)e.confirmModal={title:"Unload serving model",body:`Unload ${G.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await v(!0)}},s();else e.quantErr=G.message,s()}};await v(!1)},{signal:o})}),document.querySelectorAll("[data-janalyze]").forEach((l)=>{l.addEventListener("click",()=>{let c=l.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(c)}`},{signal:o})})}
export{k,E};

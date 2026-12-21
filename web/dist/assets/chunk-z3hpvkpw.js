import{t,i,u,H,e,s,a,n,r}from"/assets/chunk-6mntadf0.js";var ft="https://github.com/OhRats-Technologies/stcquant/blob/main/Water",U=(o,l)=>`<a href="${ft}/${o}" target="_blank" rel="noopener noreferrer">${l}</a>`,gt=3,N=1000;function qt(o){if(o?.supported_dense_rates&&o.supported_dense_rates.length>0)return[...o.supported_dense_rates].sort((l,m)=>l-m).map((l)=>l.toFixed(1));if(o?.rate_gib)return Object.keys(o.rate_gib).sort((l,m)=>parseFloat(l)-parseFloat(m));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var O=!1,X=!1,it="",tt=!1,nt="";function C(o,l,m){return Math.max(l,Math.min(m,o))}function yt(o,l){if(l?.is_drafter)return"drafter";if(l&&((l.moe_gb??0)>0||(l.moe_frac??0)>0))return"moe";if(!o)return"dense";if(o.kind==="water_drafter")return"drafter";let m=`${o.model_type||""} ${o.arch||""} ${o.name||""}`.toLowerCase();if(m.includes("draft")||m.includes("mtp")||m.includes("dflash")||m.includes("eagle")||m.includes("medusa"))return"drafter";if(m.includes("moe"))return"moe";return"dense"}function J(o){if(o>=1048576)return"1M";if(o>=1024)return`${Math.round(o/1024)}K`;return String(o)}function pt(o,l,m){if(!o)return"Water-Quant";let p=(o.name.includes("/")?o.name.split("/").pop()||o.name:o.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),f=l?.avg_bpw??l?.avg_dense_bpw??e.qDense,_=m==="two_sided"?"-2s":"";return`${p}-Water-${f.toFixed(1)}bpw${_}`}function kt(o){let l=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${o}|${l}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function mt(o,l,m){let g=m-l;if(g<=0.000001)return N;return Math.round(C((o-l)/g,0,1)*N)}function wt(o,l,m){if(o<=0)return l;if(o>=N)return m;return l+o/N*(m-l)}function ot(o,l){let m=o?.gpu_weights_gb??null,g=o?.runtime_overhead_gb??0,p=o?.headroom_gb??0,f=o?.desired_kv_gb??0,_=o?.runtime_vram_gb??(m!==null?m+g+f:null),B=_!==null?_+p:null,T=B!==null&&l>0&&B>l,y=_!==null?o?.is_drafter?`+${_.toFixed(2)} GiB`:`${_.toFixed(2)} GiB`:"...",d=o?.is_drafter?`add-on (${(o.avg_bpw??0).toFixed(2)} bpw eff)`:`${l>0?`of ${l.toFixed(0)}G`:""} | ${(o?.avg_bpw??0).toFixed(2)} bpw eff`,c="...",x="calibrating GPU...",v="accent";if(o?.hw_calibrated){if(o.is_drafter&&o.draft_step_ms&&o.draft_step_ms>0)c=`~${Math.round(1000/o.draft_step_ms).toLocaleString()}/s`,x=`draft steps | ${(o.speedup_vs_bf16??1).toFixed(2)}x vs BF16`;else if(o.est_tok_s!==void 0)c=`~${o.est_tok_s.toFixed(1)} tok/s`,x=`${(o.speedup_vs_bf16??1).toFixed(2)}x vs BF16 | ${(o.hbm_bw_gbs??0).toFixed(0)} GB/s`}else if(o)c="Uncalibrated",x="click Calibrate GPU",v="";let q=o?.weight_snr_db,M=q!==void 0?q>=59?"Lossless":`${q.toFixed(1)} dB`:"...",F=o?.uniform_mse_gain_pct??0,w=o?.fisher_calibrated&&o.kl_pred!==void 0?`Pred KL ${o.kl_pred.toFixed(4)}`:F>0.1?`-${F.toFixed(1)}% MSE vs uniform`:`Shannon +${(o?.shannon_gap_db??0).toFixed(2)} dB`,b=o?.est_output_gb,S=o?.source_size_gb||0,D=b!==void 0&&S>0?Math.max(0,Math.round((1-b/S)*100)):0,G=b!==void 0?`${b.toFixed(2)} GiB`:"...",P=S>0?`${D}% smaller than ${S.toFixed(1)}G`:"packed output";return`
    <div class="q-hud-stats">
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${o?.is_drafter?"ADD-ON VRAM":"RUNTIME VRAM"}</span>
        <span class="q-hud-stat-v ${T?"err":""}">${y}</span>
        <span class="q-hud-stat-sub">${d}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${o?.is_drafter?"DRAFT SPEED":"DECODE SPEED"}</span>
        <span class="q-hud-stat-v ${v}">${c}</span>
        <span class="q-hud-stat-sub">${x}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">WEIGHT SNR</span>
        <span class="q-hud-stat-v pos">${M}</span>
        <span class="q-hud-stat-sub">${w}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">DISK PACKED</span>
        <span class="q-hud-stat-v">${G}</span>
        <span class="q-hud-stat-sub">${P}</span>
      </div>
    </div>`}function bt(o,l){let m=o?.gpu_weights_gb??null,g=o?.runtime_overhead_gb??0,p=o?.headroom_gb??0,f=o?.desired_kv_gb??0,_=o?.desired_context??0,B=o?.runtime_vram_gb??(m!==null?m+g+f:null),T=o?.dense_gb!==void 0?o.dense_gb:o?.rate_gib?Object.values(o.rate_gib).reduce((b,S)=>b+(S||0),0):0,y=o?.moe_gb||0,d=o?.moe_rate_used??gt,c=o?.embed_gb||0,x=o?.other_gpu_gb||0,v=B!==null?B+p:null,q=Math.max(l,v??1,1),M=v!==null&&l>0&&v>l,F=v!==null&&l>0?Math.max(0,l-v):0,w=[{key:"dense",label:"Dense",val:T,cls:"seg-dense"},{key:"moe",label:`MoE ${d.toFixed(1)}b`,val:y,cls:"seg-moe"},{key:"embed",label:"Embed",val:c,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:x,cls:"seg-other"},{key:"cuda",label:"CUDA",val:g,cls:"seg-cuda"},{key:"kv",label:_>0?`KV (${J(_)})`:"KV",val:f,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:p,cls:"seg-headroom"}].filter((b)=>b.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-stack-bar ${M?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${w.map((b)=>`<div class="q-stack-seg ${b.cls}" style="width:${(b.val/q*100).toFixed(2)}%;" title="${b.label}: ${b.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${w.map((b)=>`<span class="q-dist-item"><span class="q-dist-swatch ${b.cls}"></span>${b.label}: <strong>${b.val.toFixed(2)}G</strong></span>`).join("")}
        ${l>0&&v!==null?`<span class="q-dist-item ${M?"err":""}"><span class="q-dist-swatch seg-free"></span>${M?`Over VRAM: <strong>+${(v-l).toFixed(2)}G</strong>`:`Free: <strong>${F.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function ht(o,l){if(!o||o.is_drafter)return"";let m=o.native_max_context||0;if(m<=0)return"";let g=o.max_context||0,p=o.bf16_max_context||0,f=o.bf16_kv_gb||0,_=o.k4v2_max_context||0,B=o.k4v2_kv_gb||0,T=Boolean(o.supports_quant_kv),y=C(p/m*100,0,100),d=T&&_>p?C((_-p)/m*100,0,100-y):0,c=C(e.qDesiredCtx,0,m),x=c/m*100,v=C(g/m*100,0,100),q=c>g&&g>0,M=o.desired_kv_gb??0,F=Math.round(v),w=c>0?`${c.toLocaleString()} tok (+${M.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${i("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${q?"warn":""}" id="q-desired-ctx-val">${t(w)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${y>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${y.toFixed(2)}%;"></div>`:""}
          ${d>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${y.toFixed(2)}%;width:${d.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${q?"warn":""}" id="q-desired-ctx-fill" style="width:${x.toFixed(2)}%;"></div>
          ${g>0?`<span class="q-rail-stop" style="left:${v.toFixed(2)}%;" title="Max fittable on ${l.toFixed(0)} GiB GPU: ${g.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${m}" step="1" value="${c}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${J(p)}</strong> <span class="muted">(${f.toFixed(2)}G)</span></span>
        ${T?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${J(_)}</strong> <span class="muted">(${B.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${g>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${J(g)} on ${l.toFixed(0)}G (${F}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${J(m)}</strong></span>
      </div>
    </div>`}function _t(o){if(!o||!o.rate_counts||!o.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let l=qt(o),m=l.reduce((p,f)=>p+(o.rate_counts?.[f]||0),0);if(m<=0)return"";let g=l.map((p)=>{let f=o.rate_counts?.[p]||0,_=o.rate_gib?.[p]||0,B=f/m*100;return{r:p,cnt:f,gib:_,pct:B}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${u(`
          <span class="tip-title">Single-Multiplier Bit Allocation</span>
          <span>Every fusion group independently picks its optimal operating point at one shared slope &mu;:</span>
          <span class="tip-math">r<sub>g</sub>*(&mu;) = argmin<sub>r</sub> [ E<sub>g</sub> D(r) + &mu; B<sub>g</sub>(r) ]</span>
          <span>Higher energy-density blocks (small N<sub>g</sub>, dense trunk, down projections) automatically receive more bits than large MoE expert banks.</span>
          <span class="tip-links">${U("Allocation/Lagrangian.lean","Lagrangian.lean")} ${U("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
        `)}</span>
        <span>avg <strong>${(o.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${g.filter((p)=>p.cnt>0).map((p)=>`<div class="q-dist-seg r-${p.r.replace(".","")}" style="width:${p.pct.toFixed(2)}%;" title="${p.r} bpw: ${p.cnt} tensors (${p.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${g.filter((p)=>p.cnt>0).map((p)=>`<span class="q-dist-item"><span class="q-dist-swatch r-${p.r.replace(".","")}"></span>${p.r==="16.0"?"16b":`${p.r}b`}: <strong>${p.cnt}</strong> <span class="muted">(${p.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function vt(o){if(!o)return"";let l=o.est_output_gb||0,m=o.gpu_weights_gb??l,g=o.vision_gb||0,p=o.cpu_table_gb||0,f=o.source_size_gb||0,_=f>0?Math.max(0,Math.round((1-l/f)*100)):0,B=Math.max(l,0.01),T=[{label:"GPU Weights",val:m,cls:"seg-dense"},{label:"Vision (on-demand)",val:g,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:p,cls:"seg-cpu"}].filter((y)=>y.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${l.toFixed(2)} GiB</strong>${f>0?` <span class="muted">(${_}% smaller than ${f.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${T.map((y)=>`<div class="q-stack-seg ${y.cls}" style="width:${(y.val/B*100).toFixed(2)}%;" title="${y.label}: ${y.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${T.map((y)=>`<span class="q-dist-item"><span class="q-dist-swatch ${y.cls}"></span>${y.label}: <strong>${y.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function I(o,l,m){if(!o||o.length===0)return;if(l<=(o[0].gpu_gb??0))return o[0][m];let g=o[o.length-1];if(l>=(g.gpu_gb??0))return g[m];for(let p=0;p<o.length-1;p++){let f=o[p],_=o[p+1],B=f.gpu_gb??0,T=_.gpu_gb??0;if(l>=B&&l<=T){let y=T>B?(l-B)/(T-B):0,d=f[m],c=_[m];if(d===void 0||c===void 0)return d??c;return d+y*(c-d)}}return g[m]}function Z(o,l,m,g,p,f,_,B,T,y,d){if(o.length<2)return"";let c=280,x=50,v=4,q=4,M=7,F=7,w=(L)=>B!==void 0?Math.min(B,L):L,b=Math.min(...o.map((L)=>L.gpu_gb??0)),S=Math.max(...o.map((L)=>L.gpu_gb??0)),D=Math.max(0.0001,S-b),G=o.map((L)=>w(L[l]??0));if(_)o.forEach((L)=>{if(L[_]!==void 0)G.push(w(L[_]))});if(f!==void 0&&f>0)G.push(w(f));G.push(w(g));let P=Math.max(0,Math.min(...G)*0.9),A=Math.max(P+0.5,Math.max(...G)*1.08)-P,R=(L)=>v+(L-b)/D*(c-v-q),W=(L)=>M+(1-(w(L)-P)/A)*(x-M-F),V=o.map((L)=>`${R(L.gpu_gb??b).toFixed(1)},${W(L[l]??P).toFixed(1)}`).join(" "),j=_&&o.every((L)=>L[_]!==void 0)?o.map((L)=>`${R(L.gpu_gb??b).toFixed(1)},${W(L[_]??P).toFixed(1)}`).join(" "):"",Q=`${R(o[0].gpu_gb??b).toFixed(1)},${x-F} ${V} ${R(o[o.length-1].gpu_gb??S).toFixed(1)},${x-F}`,K=R(m),st=C((m-b)/D,0,1)*100,at=C(1-(w(g)-P)/A,0,1)*100,z=f!==void 0&&f>0?W(f):-1;return`
    <div style="margin-top:4px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${c} ${x}" preserveAspectRatio="none" style="width:100%;height:46px;display:block;background:transparent;">
          ${z>=M&&z<=x-F?`<line x1="${v}" y1="${z.toFixed(1)}" x2="${c-q}" y2="${z.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />`:""}
          ${j?`<polyline points="${j}" fill="none" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1.2" vector-effect="non-scaling-stroke" />`:""}
          <polygon points="${Q}" fill="${p}" fill-opacity="0.10" />
          <polyline points="${V}" fill="none" stroke="${p}" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${K.toFixed(1)}" y1="${M}" x2="${K.toFixed(1)}" y2="${x-F}" stroke="${p}" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.4+st*0.972).toFixed(2)}%;top:${(14+at*0.72).toFixed(2)}%;background:${p};"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:2px;font-size:10px;" aria-hidden="true">
        <span>${T||""}</span>
        ${y?`<span class="muted">${y}</span>`:""}
        <span>${d||""}</span>
      </div>
    </div>`}function et(o,l,m){if(!o)return"";let g=o.speed_curve||[],p=m??o.gpu_weights_gb??0,f="";if(tt)f='<div class="q-hud-sec"><div class="q-hud-sec-head"><span>SPEED</span><span class="muted">Measuring...</span></div></div>';else if(!o.hw_calibrated)f=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>${o.is_drafter?"DRAFT SPEED":"DECODE SPEED"}</span>
          <button type="button" class="text-action" id="btn-calibrate-gpu">Calibrate GPU (~2s)</button>
        </div>
        <div class="mono muted" style="font-size:11px;">Not calibrated on ${t(l||"GPU")}</div>
        ${nt?`<div class="inline-msg err">${t(nt)}</div>`:""}
      </div>`;else if(o.is_drafter){let b=m!==void 0?I(g,p,"step_ms")??o.draft_step_ms??1:o.draft_step_ms??1,S=b>0?1000/b:0,D=g.map((h)=>({...h,sps:h.step_ms&&h.step_ms>0?1000/h.step_ms:0})),G=D.length?Math.max(...D.map((h)=>h.sps)):S,P=D.length?Math.min(...D.map((h)=>h.sps)):S;f=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DRAFT SPEED ${u(`<span class="tip-title">Draft Steps / Sec</span><span>Parallel speculative draft steps per second (1000 / step_ms) measured on this GPU.</span><span class="tip-links">${U("Speculative/ThroughputWall.lean","ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${Math.round(S).toLocaleString()}/s</strong> <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${Z(D,"sps",p,S,"var(--or-accent)",o.bf16_tok_s,void 0,void 0,`${Math.round(G).toLocaleString()}/s`,o.bf16_tok_s?`BF16 ${Math.round(o.bf16_tok_s)}`:"",`${Math.round(P).toLocaleString()}/s`)}
      </div>`}else{let b=m!==void 0?I(g,p,"tok_s")??o.est_tok_s??0:o.est_tok_s??0,S=g.length?Math.max(...g.map((G)=>G.tok_s??0)):b,D=g.length?Math.min(...g.map((G)=>G.tok_s??0)):b;f=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DECODE SPEED ${u(`<span class="tip-title">Hardware-Calibrated Decode</span><span>Greedy decode ceiling from measured HBM &amp; synthesized Water CUDA kernels (${(o.hbm_bw_gbs??0).toFixed(0)} GB/s HBM).</span><span class="tip-links">${U("Speculative/ThroughputWall.lean","ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${b.toFixed(1)} tok/s</strong> <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${Z(g,"tok_s",p,b,"var(--or-accent)",o.bf16_tok_s,void 0,void 0,`${S.toFixed(0)} tok/s`,o.bf16_tok_s?`BF16 ${o.bf16_tok_s.toFixed(0)}`:"",`${D.toFixed(0)} tok/s`)}
      </div>`}let _=m!==void 0?I(g,p,"snr_db")??o.weight_snr_db??0:o.weight_snr_db??0,B=g.length?Math.min(...g.map((b)=>b.snr_db??0)):_,T=g.length?Math.max(...g.map((b)=>b.snr_db??0)):_,y=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>WEIGHT SNR ${u(`<span class="tip-title">Weight Signal-to-Noise Ratio</span><span class="tip-math">SNR = &minus;10 log<sub>10</sub>(D<sub>Everett</sub>)</span><span>Solid green = Everett allocation; dashed = uniform rate at the same bytes.</span><span class="tip-links">${U("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:var(--or-positive);">${_>=59?"Lossless":`${_.toFixed(1)} dB`}</strong>
      </div>
      ${Z(g,"snr_db",p,_,"var(--or-positive)",void 0,"uniform_snr_db",50,`${B.toFixed(1)} dB`,"vs Uniform",T>=59?"Lossless":`${T.toFixed(1)} dB`)}
    </div>`,d=m!==void 0?I(g,p,"shannon_gap_db")??o.shannon_gap_db??0:o.shannon_gap_db??0,c=g.length?Math.min(...g.map((b)=>b.shannon_gap_db??0)):d,x=g.length?Math.max(...g.map((b)=>b.shannon_gap_db??0)):d,v=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>SHANNON GAP ${u(`<span class="tip-title">Gap to Gaussian Limit</span><span class="tip-math">&Delta; = 10 log<sub>10</sub>(D / 4<sup>&minus;R</sup>)</span><span>Codec overhead of quantized (&lt;16b) weights above the theoretical Gaussian lower bound.</span><span class="tip-links">${U("Codec/OperatingPoints.lean","OperatingPoints.lean")}</span>`)}</span>
        <strong>+${d.toFixed(2)} dB</strong>
      </div>
      ${Z(g,"shannon_gap_db",p,d,"#c48a3a",void 0,void 0,void 0,`+${c.toFixed(1)} dB`,"4^-R bound",`+${x.toFixed(1)} dB`)}
    </div>`,q=m!==void 0?I(g,p,"gain_pct")??o.uniform_mse_gain_pct??0:o.uniform_mse_gain_pct??0,M=g.length?Math.max(...g.map((b)=>b.gain_pct??0)):q,F=o.kkt_moe_gap_bpw&&o.kkt_moe_gap_bpw>0.05?`KKT +${o.kkt_moe_gap_bpw.toFixed(1)}b`:"vs Uniform",w=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>EVERETT GAIN ${u(`<span class="tip-title">Heterogeneous Gain vs Uniform</span><span>Percentage of weight MSE saved by Everett's single-multiplier allocation vs uniform rate at the exact same byte budget.</span><span class="tip-links">${U("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:#4f94b8;">-${q.toFixed(1)}% MSE</strong>
      </div>
      ${Z(g,"gain_pct",p,q,"#4f94b8",void 0,void 0,void 0,"0%",F,`-${M.toFixed(0)}%`)}
    </div>`;return`<div class="q-hud-graphs">${f}${y}${v}${w}</div>`}function $t(){let o=e.preflight;if(!o)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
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
    ${o.warnings.length>0?`<div class="inline-msg ${o.severity==="critical"?"err":"warn"}">${o.warnings.map((l)=>`<div>${t(l)}</div>`).join("")}</div>`:""}`}function ut(o,l,m,g,p,f,_,B,T,y=!1){let d=Math.max(1,p-g),c=C(m,g,p),x=(c-g)/d*100,v=_!==void 0&&_>=g&&_<=p,q=v?(_-g)/d*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${o}">${l}</label>
        <span class="mono q-rail-readout ${y?"warn":""}" id="${o}-val">${t(f)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${v?`<div class="q-rail-safe" style="width:${q.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${y?"warn":""}" id="${o}-fill" style="width:${x.toFixed(2)}%;"></div>
          ${v?`<span class="q-rail-stop" style="left:${q.toFixed(2)}%;" title="${t(B||"")}"></span>`:""}
        </div>
        <input id="${o}" class="q-range" type="range" min="${g}" max="${p}" step="1" value="${Math.round(c)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${g}</span>
        ${v&&T?`<span class="q-safe-tag">${t(T)}</span>`:""}
        <span>${p}</span>
      </div>
    </div>`}function k(){let o=e.snap;if(!o)return'<div class="muted mono">Loading...</div>';let l=o.models.filter((h)=>h.kind==="base_bf16"),m=l.find((h)=>h.path===e.qSource)||l[0],g=e.preflight,p=yt(m,g),f=m?.size_gb||0,_=pt(m,g,e.qMode),B=O&&e.qOut?e.qOut:_,T=o.models.some((h)=>h.name.toLowerCase()===B.toLowerCase()),y=Math.max(1,o.hardware.cpu_cores||1),d=Math.max(1,Math.ceil(o.hardware.ram_total_gb||1)),c=Math.max(0,Math.floor((o.hardware.ram_total_gb||0)-(o.hardware.ram_used_gb||0))),x=o.hardware.vram_total_gb||0,v=Math.max(0,x-(o.hardware.vram_used_gb||0)),q=o.hardware.disk_free_gb||0,M=g?.gpu_weights_gb??null,F=g?.est_output_gb??null,w=g?.min_gpu_gb??8,b=g?.max_gpu_gb??16,S=e.qTargetGib!==null?C(e.qTargetGib,w,b):M??w+0.75*Math.max(0.01,b-w),D=mt(S,w,b),G=D/N*100,P=F!==null&&q>0&&F>q?F-q:0;return`
    <div class="q-hud-root">
      <div class="q-hud-top">
        <div class="q-hud-source">
          <span class="q-arch-badge mono ${p}">${p.toUpperCase()}</span>
          ${l.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source" aria-label="Source model">
                  ${l.map((h)=>`<option value="${t(h.path)}" ${h.path===m?.path?"selected":""}>${t(h.name)} (${h.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
        </div>
        <div class="q-hud-out mono">
          <span class="muted">OUT</span>
          ${O?`<input id="q-out" type="text" class="q-out-input mono" value="${t(B)}" placeholder="${t(_)}" />`:`<span id="q-out-auto" class="q-out-val" title="${t(B)}">${t(B)}</span>`}
          ${T?'<span class="q-exists-tag">EXISTS</span>':""}
          <button type="button" class="text-action" id="q-toggle-out">${O?"Auto":"Edit"}</button>
        </div>
      </div>

      <div id="q-hud-stats-slot">${ot(g,x)}</div>
      <div id="q-vram-bar-slot">${bt(g,x)}</div>

      <div class="q-hud-grid">
        <div class="q-hud-col">
          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${u(`
                <span class="tip-title">Continuous GPU Weight Budget</span>
                <span>Drag smoothly across the model's full packable range (1.0 to 16.0 bpw). Water solves Everett's single-multiplier Lagrangian jointly over dense fusion groups and routed MoE experts.</span>
                <span class="tip-links">${U("Allocation/Lagrangian.lean","Lagrangian.lean")} ${U("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
              `)}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${S.toFixed(2)} GiB${g?` (${(g.avg_bpw??0).toFixed(2)} bpw | ${(g.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
            </div>
            <div class="q-rail-wrap">
              <div class="q-rail-track" aria-hidden="true">
                <div class="q-rail-fill" id="q-target-gib-fill" style="width:${G.toFixed(2)}%;"></div>
              </div>
              <input
                id="q-target-gib"
                class="q-range"
                type="range"
                min="0"
                max="${N}"
                step="1"
                value="${D}"
                ${!g||b<=w?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${w.toFixed(2)} GiB${g?.min_avg_bpw?` (${g.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${b.toFixed(2)} GiB${g?.max_avg_bpw?` (${g.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${ht(g,x)}</div>
          <div id="q-dist-slot">${_t(g)}</div>

          <div class="q-hud-controls-row">
            <div class="q-hud-ctrl-group">
              <span class="q-alloc-k mono">TRANSFORM ${i("Fast Decode: 1-sided RHT with fused Tensor Core decode. Max Quality: 2-sided RHT for lower distortion.")}</span>
              <div class="seg-group" role="group" aria-label="Transform mode">
                <button type="button" class="seg-btn ${e.qMode==="one_sided"?"active":""}" data-qmode="one_sided">Fast Decode</button>
                <button type="button" class="seg-btn ${e.qMode==="two_sided"?"active":""}" data-qmode="two_sided">Max Quality</button>
              </div>
            </div>
            <div class="q-hud-ctrl-group">
              <span class="q-alloc-k mono">RIG</span>
              <div class="seg-group" role="group" aria-label="Packing resource allocation">
                <button type="button" class="seg-btn ${!X?"active":""}" data-qalloc="auto">Auto</button>
                <button type="button" class="seg-btn ${X?"active":""}" data-qalloc="manual">Manual</button>
              </div>
            </div>
          </div>

          ${X?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${ut("q-threads","CPU Threads",C(e.qThreads,1,y),1,y,`${Math.round(C(e.qThreads,1,y))}`)}
                    ${ut("q-ram","RAM Cap",C(e.qMaxRam,1,d),1,d,`${Math.round(C(e.qMaxRam,1,d))} GiB`,c,`Free RAM: ${c} GiB`,`free ${c} GiB`,e.qMaxRam>c)}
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
            <button class="or-button" id="btn-start-quant" ${l.length===0||P>0?"disabled":""}>Start Pack</button>
            <span class="mono muted" style="font-size:11.5px;" id="q-prev-disk">${F!==null?`${Math.max(0,q-F).toFixed(1)} GiB disk free after`:`${q.toFixed(1)} GiB disk free`}</span>
            ${P>0?`<span class="inline-msg err">Short ${P.toFixed(2)} GiB disk</span>`:""}
            ${e.quantErr?`<span class="inline-msg err">${t(e.quantErr)}</span>`:""}
            ${e.quantMsg?`<span class="inline-msg ok">${t(e.quantMsg)}</span>`:""}
          </div>
        </div>

        <div class="q-hud-col q-hud-col-right">
          <div id="q-graphs-slot">${et(g,o.hardware.gpu_name)}</div>
          <div id="q-ctx-disk-slot">${vt(g)}</div>

          <div class="q-hud-sec">
            <div class="q-hud-sec-head">
              <span>PACK QUEUE</span>
              <span class="muted">${o.jobs.length===0?"Idle":`${o.jobs.length} total`}</span>
            </div>
            ${o.jobs.length===0?`<div class="mono muted" style="font-size:11.5px;">Ready to pack. Base: ${f.toFixed(1)} GiB BF16.</div>`:o.jobs.map((h)=>{let A=Math.round((h.progress||0)*100),R=h.status==="running"?"busy":h.status==="completed"?"ok":h.status==="paused"?"warn":h.status==="failed"?"err":"";return`
                <div class="job-row">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                    <span style="font-weight:600;font-size:13px;">${t(h.title)}</span>
                    <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${R}"></span>${t(h.status)} ${A}%</span>
                  </div>
                  <div class="prog-track"><div class="prog-fill" style="width:${A}%;"></div></div>
                  <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <span>${t(h.message)}</span>
                    <span class="nowrap">shards: ${h.completed_shards??0}${h.total_shards?`/${h.total_shards}`:""} | ETA: ${H(h.eta_s)}</span>
                  </div>
                  <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    ${h.status==="running"&&h.checkpointable?`<button class="or-button secondary sm" data-jact="pause" data-jid="${t(h.id)}">Pause</button>`:""}
                    ${h.status==="paused"?`<button class="or-button sm" data-jact="resume" data-jid="${t(h.id)}">Resume</button>`:""}
                    ${h.status==="running"||h.status==="paused"?`<button class="or-button danger sm" data-jid="${t(h.id)}" data-jact="cancel">Cancel</button>`:""}
                    ${h.status==="completed"&&h.output_path?`<button class="text-action" data-janalyze="${t(h.output_path)}">Analyze</button>`:""}
                  </div>
                </div>`}).join("")}
          </div>
        </div>
      </div>
    </div>
  `}function E(o){let l=e.snap,m=l?.models.filter((d)=>d.kind==="base_bf16")||[];if(!e.qSource&&m[0])e.qSource=m[0].path;if(e.qMoe=gt,!X&&l)e.qThreads=Math.max(1,l.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0))),e.qGpu=(l.hardware.vram_total_gb||0)-(l.hardware.vram_used_gb||0)>0;let g=()=>m.find((d)=>d.path===e.qSource)||m[0],p=()=>{let d=g();if(O){let c=document.getElementById("q-out");if(c)e.qOut=c.value.trim();if(e.qOut)return e.qOut}return pt(d,e.preflight,e.qMode)},f=()=>{let d=document.getElementById("q-desired-ctx");if(!d)return;d.addEventListener("input",(c)=>{let x=e.preflight,v=x?.native_max_context||0;if(!x||v<=0)return;let q=C(parseInt(c.target.value,10)||0,0,v);e.qDesiredCtx=q;let M=q/v*100,F=x.max_context||0,w=q>F&&F>0,b=document.getElementById("q-desired-ctx-fill");if(b)b.style.width=`${M.toFixed(2)}%`,b.classList.toggle("warn",w);let S=document.getElementById("q-desired-ctx-val");if(S)S.textContent=q>0?`${q.toLocaleString()} tok (...)`:"0 tok (+0.00 GiB KV)",S.classList.toggle("warn",w);r()},{signal:o})},_=()=>{let d=document.getElementById("btn-calibrate-gpu");if(!d)return;d.addEventListener("click",async()=>{if(tt)return;tt=!0,nt="";let c=document.getElementById("q-graphs-slot");if(c)c.innerHTML=et(e.preflight,l?.hardware.gpu_name||"");try{await a("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),tt=!1,r()}catch(x){if(tt=!1,nt=x.message||"GPU calibration failed.",c)c.innerHTML=et(e.preflight,l?.hardware.gpu_name||""),_()}},{signal:o})};_(),f();let B=()=>{let d=e.preflight,c=l?.hardware.vram_total_gb||0,x=document.getElementById("q-preflight-slot");if(x)x.innerHTML=$t();let v=document.getElementById("q-hud-stats-slot");if(v)v.innerHTML=ot(d,c);let q=document.getElementById("q-vram-bar-slot");if(q)q.innerHTML=bt(d,c);let M=document.getElementById("q-graphs-slot");if(M)M.innerHTML=et(d,l?.hardware.gpu_name||""),_();let F=document.getElementById("q-desired-ctx-slot"),w=document.getElementById("q-desired-ctx");if(F&&document.activeElement!==w)F.innerHTML=ht(d,c),f();else if(d&&w){let Y=document.getElementById("q-desired-ctx-val"),ct=d.desired_context??e.qDesiredCtx,xt=d.desired_kv_gb??0;if(Y)Y.textContent=ct>0?`${ct.toLocaleString()} tok (+${xt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let b=document.getElementById("q-dist-slot");if(b)b.innerHTML=_t(d);let S=document.getElementById("q-ctx-disk-slot");if(S)S.innerHTML=vt(d);if(!d||!l)return;let D=d.min_gpu_gb??8,G=d.max_gpu_gb??16,P=d.gpu_weights_gb??d.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<D-0.0001||e.qTargetGib>G+0.0001)e.qTargetGib=C(P,D,G);let h=document.getElementById("q-target-gib"),A=mt(e.qTargetGib,D,G);if(h){if(h.disabled=G<=D,document.activeElement!==h)h.value=String(A)}let R=A/N*100,W=document.getElementById("q-target-gib-fill");if(W)W.style.width=`${R.toFixed(2)}%`;let V=document.getElementById("q-target-gib-val");if(V)V.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(d.avg_bpw??0).toFixed(2)} bpw | ${(d.avg_dense_bpw??0).toFixed(1)}b dense)`;let j=document.getElementById("q-min-lbl");if(j)j.textContent=`${D.toFixed(2)} GiB${d.min_avg_bpw?` (${d.min_avg_bpw.toFixed(2)} bpw)`:""}`;let Q=document.getElementById("q-max-lbl");if(Q)Q.textContent=`${G.toFixed(2)} GiB${d.max_avg_bpw?` (${d.max_avg_bpw.toFixed(2)} bpw)`:""}`;let K=l.hardware.disk_free_gb||0,st=document.getElementById("q-rate-summary");if(st)st.textContent=`${(d.avg_bpw??0).toFixed(2)} bpw eff`;let at=document.getElementById("q-ctx-chip");if(at)at.textContent=d.is_drafter?"speculative drafter (shares target KV)":d.max_context?`fits ${J(d.max_context)} / ${J(d.native_max_context||d.max_context)} native`:"";let z=p();if(!O){e.qOut=z;let Y=document.getElementById("q-out-auto");if(Y)Y.textContent=z,Y.title=z}let L=document.getElementById("q-prev-gpu");if(L)L.textContent=`${P.toFixed(2)} GiB`;let dt=document.getElementById("q-prev-out");if(dt)dt.textContent=`${d.est_output_gb.toFixed(2)} GiB`;let rt=document.getElementById("q-prev-disk");if(rt)rt.textContent=`${Math.max(0,K-d.est_output_gb).toFixed(1)} GiB free`;let lt=document.getElementById("btn-start-quant");if(lt)lt.disabled=m.length===0||K>0&&d.est_output_gb>K},T=(d,c,x,v,q,M=!1)=>{let F=document.getElementById(`${d}-fill`),w=document.getElementById(`${d}-val`),b=C((c-x)/Math.max(0.05,v-x)*100,0,100);if(F)F.style.width=`${b.toFixed(2)}%`,F.classList.toggle("warn",M);if(w)w.textContent=q,w.classList.toggle("warn",M)};if(document.getElementById("q-source")?.addEventListener("change",(d)=>{e.qSource=d.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,it="",r(),s()},{signal:o}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(O=!O,O&&!e.qOut)e.qOut=p();s()},{signal:o}),document.getElementById("q-target-gib")?.addEventListener("input",(d)=>{let c=e.preflight;if(!c)return;let x=c.min_gpu_gb??8,v=c.max_gpu_gb??16,q=C(parseInt(d.target.value,10)||0,0,N);e.qTargetGib=wt(q,x,v);let M=q/N,F=M*100,w=document.getElementById("q-target-gib-fill");if(w)w.style.width=`${F.toFixed(2)}%`;let b=document.getElementById("q-target-gib-val");if(b){let G=c.min_avg_bpw!==void 0&&c.max_avg_bpw!==void 0?c.min_avg_bpw+M*(c.max_avg_bpw-c.min_avg_bpw):c.avg_bpw;b.textContent=G!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${G.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}let S=document.getElementById("q-graphs-slot");if(S&&c.speed_curve&&c.speed_curve.length>=2)S.innerHTML=et(c,l?.hardware.gpu_name||"",e.qTargetGib);let D=document.getElementById("q-hud-stats-slot");if(D&&c.speed_curve&&c.speed_curve.length>=2){let G=c.speed_curve,P=e.qTargetGib,h=I(G,P,"bpw")??c.avg_bpw,A=I(G,P,"snr_db")??c.weight_snr_db,R=I(G,P,"gain_pct")??c.uniform_mse_gain_pct,W=I(G,P,"shannon_gap_db")??c.shannon_gap_db,V=I(G,P,"tok_s")??c.est_tok_s,j=I(G,P,"step_ms")??c.draft_step_ms,Q=P-(c.gpu_weights_gb??P),K={...c,gpu_weights_gb:P,runtime_vram_gb:(c.runtime_vram_gb??P)+Q,est_output_gb:Math.max(0,(c.est_output_gb??P)+Q),avg_bpw:h,weight_snr_db:A,uniform_mse_gain_pct:R,shannon_gap_db:W,est_tok_s:V,draft_step_ms:j};D.innerHTML=ot(K,l?.hardware.vram_total_gb||0)}r()},{signal:o}),document.querySelectorAll("[data-qmode]").forEach((d)=>{d.addEventListener("click",()=>{e.qMode=d.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((c)=>c.classList.toggle("active",c===d)),r()},{signal:o})}),document.querySelectorAll("[data-qalloc]").forEach((d)=>{d.addEventListener("click",()=>{let c=d.dataset.qalloc==="manual";if(c===X)return;if(X=c,!X&&l)e.qThreads=Math.max(1,l.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0))),e.qGpu=(l.hardware.vram_total_gb||0)-(l.hardware.vram_used_gb||0)>0,r();s()},{signal:o})}),document.getElementById("q-threads")?.addEventListener("input",(d)=>{if(!l)return;let c=Math.max(1,l.hardware.cpu_cores||1);e.qThreads=C(parseInt(d.target.value,10)||1,1,c),T("q-threads",e.qThreads,1,c,`${e.qThreads}`),r()},{signal:o}),document.getElementById("q-ram")?.addEventListener("input",(d)=>{if(!l)return;let c=Math.max(1,Math.ceil(l.hardware.ram_total_gb||1)),x=Math.max(0,Math.floor((l.hardware.ram_total_gb||0)-(l.hardware.ram_used_gb||0)));e.qMaxRam=C(parseFloat(d.target.value)||1,1,c),T("q-ram",e.qMaxRam,1,c,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>x),r()},{signal:o}),document.getElementById("q-gpu")?.addEventListener("change",(d)=>{e.qGpu=d.target.checked,r()},{signal:o}),document.getElementById("q-out")?.addEventListener("input",()=>{r()},{signal:o}),window.addEventListener("water:preflight",B,{signal:o}),e.qSource){let d=p();if(!O)e.qOut=d;let c=kt(d);if(c!==it&&!e.preflight)it=c,r()}let y=async(d=!1)=>{let c=p();e.qOut=c;let x=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await a("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:c,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:x,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:d})}),e.quantErr="",e.quantMsg="Pack started.",await n()}catch(v){if(v.busy&&v.lease?.state==="serving"&&!d)e.confirmModal={title:"Unload serving model",body:`Unload ${v.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await y(!0)}},s();else e.quantErr=v.message,s()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>y(!1),{signal:o}),document.querySelectorAll("[data-jact]").forEach((d)=>{d.addEventListener("click",async()=>{let c=d.dataset.jact,x=d.dataset.jid,v=async(q=!1)=>{try{await a(`/api/v1/jobs/${x}/${c}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:q})}),e.quantErr="",await n()}catch(M){if(c==="resume"&&M.busy&&M.lease?.state==="serving"&&!q)e.confirmModal={title:"Unload serving model",body:`Unload ${M.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await v(!0)}},s();else e.quantErr=M.message,s()}};await v(!1)},{signal:o})}),document.querySelectorAll("[data-janalyze]").forEach((d)=>{d.addEventListener("click",()=>{let c=d.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(c)}`},{signal:o})})}
export{k,E};

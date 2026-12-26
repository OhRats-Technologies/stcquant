import{B as s,D as A,F as et,G as at,M as S,v as E,w as dt,x as H,z as lt}from"/assets/chunk-j0wyrsmd.js";var $t="https://github.com/OhRats-Technologies/water/blob/main/lean/Water",C=(t,e)=>`<a href="${$t}/${t}" target="_blank" rel="noopener noreferrer">${e}</a>`,ct=3,R=1000;function xt(t){if(t?.supported_dense_rates&&t.supported_dense_rates.length>0)return[...t.supported_dense_rates].sort((e,r)=>e-r).map((e)=>e.toFixed(1));if(t?.rate_gib)return Object.keys(t.rate_gib).sort((e,r)=>parseFloat(e)-parseFloat(r));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var D=!1,W=!1,nt="",X=!1,st="";function G(t,e,r){return Math.max(e,Math.min(r,t))}function ft(t,e){if(e?.is_drafter)return"drafter";if(e&&((e.moe_gb??0)>0||(e.moe_frac??0)>0))return"moe";if(!t)return"dense";if(t.kind==="water_drafter")return"drafter";let r=`${t.model_type||""} ${t.arch||""} ${t.name||""}`.toLowerCase();if(r.includes("draft")||r.includes("mtp")||r.includes("dflash")||r.includes("eagle")||r.includes("medusa"))return"drafter";if(r.includes("moe"))return"moe";return"dense"}function N(t){if(t>=1048576)return"1M";if(t>=1024)return`${Math.round(t/1024)}K`;return String(t)}function ut(t,e){if(!t)return"Water-Quant";let i=(t.name.includes("/")?t.name.split("/").pop()||t.name:t.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,"");if((e?.moe_gib??0)>0){let c=e?.avg_moe_bpw??s.qMoe,f=e?.avg_dense_bpw??s.qDense;return`${i}-Water-m${c.toFixed(1)}d${f.toFixed(1)}`}let b=e?.avg_dense_bpw??e?.avg_bpw??s.qDense;return`${i}-Water-${b.toFixed(1)}b`}function qt(t){let e=s.qTargetGib===null?"auto":s.qTargetGib.toFixed(4);return`${s.qSource}|${t}|${e}|${s.qDesiredCtx}|${s.qMoe}|${s.qThreads}|${s.qMaxRam}|${s.qGpu}`}function gt(t,e,r){let i=r-e;if(i<=0.000001)return R;return Math.round(G((t-e)/i,0,1)*R)}function yt(t,e,r){if(t<=0)return e;if(t>=R)return r;return e+t/R*(r-e)}function it(t,e){let r=t?.gpu_weights_gb??null,i=t?.runtime_overhead_gb??0,o=t?.headroom_gb??0,b=t?.desired_kv_gb??0,c=t?.runtime_vram_gb??(r!==null?r+i+b:null),f=c!==null?c+o:null,w=f!==null&&e>0&&f>e,_=c!==null?t?.is_drafter?`+${c.toFixed(2)} GiB`:`${c.toFixed(2)} GiB`:"...",n=t?.is_drafter?`add-on (${(t.avg_bpw??0).toFixed(2)} bpw eff)`:`${e>0?`of ${e.toFixed(0)}G`:""} | ${(t?.avg_bpw??0).toFixed(2)} bpw eff`,a="...",g="calibrating GPU...",u="accent";if(t?.hw_calibrated){if(t.is_drafter&&t.draft_step_ms&&t.draft_step_ms>0)a=`~${Math.round(1000/t.draft_step_ms).toLocaleString()}/s`,g=`draft steps | ${(t.speedup_vs_bf16??1).toFixed(2)}x vs BF16`;else if(t.est_tok_s!==void 0){a=`~${t.est_tok_s.toFixed(1)} tok/s`;let d=t.est_prefill_tok_s!==void 0?`prefill ~${Math.round(t.est_prefill_tok_s).toLocaleString()} tok/s`:`${(t.hbm_bw_gbs??0).toFixed(0)} GB/s`;g=`${(t.speedup_vs_bf16??1).toFixed(2)}x vs BF16 | ${d}`}}else if(t)a="Uncalibrated",g="click Calibrate GPU",u="";let m=t?.weight_snr_db,x=m!==void 0?m>=59?"Lossless":`${m.toFixed(1)} dB`:"...",q=t?.uniform_mse_gain_pct??0,h=t?.fisher_calibrated&&t.kl_pred!==void 0?`Pred KL ${t.kl_pred.toFixed(4)}`:q>0.1?`-${q.toFixed(1)}% MSE vs uniform`:`Shannon +${(t?.shannon_gap_db??0).toFixed(2)} dB`,p=t?.est_output_gb,l=t?.source_size_gb||0,M=p!==void 0&&l>0?Math.max(0,Math.round((1-p/l)*100)):0,v=p!==void 0?`${p.toFixed(2)} GiB`:"...",k=l>0?`${M}% smaller than ${l.toFixed(1)}G`:"packed output";return`
    <div class="q-hud-stats">
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${t?.is_drafter?"ADD-ON VRAM":"RUNTIME VRAM"}</span>
        <span class="q-hud-stat-v ${w?"err":""}">${_}</span>
        <span class="q-hud-stat-sub">${n}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${t?.is_drafter?"DRAFT SPEED":"DECODE SPEED"}</span>
        <span class="q-hud-stat-v ${u}">${a}</span>
        <span class="q-hud-stat-sub">${g}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">WEIGHT SNR</span>
        <span class="q-hud-stat-v pos">${x}</span>
        <span class="q-hud-stat-sub">${h}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">DISK PACKED</span>
        <span class="q-hud-stat-v">${v}</span>
        <span class="q-hud-stat-sub">${k}</span>
      </div>
    </div>`}function pt(t,e){let r=t?.gpu_weights_gb??null,i=t?.runtime_overhead_gb??0,o=t?.headroom_gb??0,b=t?.desired_kv_gb??0,c=t?.desired_context??0,f=t?.runtime_vram_gb??(r!==null?r+i+b:null),w=t?.dense_gb!==void 0?t.dense_gb:t?.rate_gib?Object.values(t.rate_gib).reduce((p,l)=>p+(l||0),0):0,_=t?.moe_gb||0,n=t?.moe_rate_used??ct,a=t?.embed_gb||0,g=t?.other_gpu_gb||0,u=f!==null?f+o:null,m=Math.max(e,u??1,1),x=u!==null&&e>0&&u>e,q=u!==null&&e>0?Math.max(0,e-u):0,h=[{key:"dense",label:"Dense",val:w,cls:"seg-dense"},{key:"moe",label:`MoE ${n.toFixed(1)}b`,val:_,cls:"seg-moe"},{key:"embed",label:"Embed",val:a,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:g,cls:"seg-other"},{key:"cuda",label:"CUDA",val:i,cls:"seg-cuda"},{key:"kv",label:c>0?`KV (${N(c)})`:"KV",val:b,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:o,cls:"seg-headroom"}].filter((p)=>p.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-stack-bar ${x?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${h.map((p)=>`<div class="q-stack-seg ${p.cls}" style="width:${(p.val/m*100).toFixed(2)}%;" title="${p.label}: ${p.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${h.map((p)=>`<span class="q-dist-item"><span class="q-dist-swatch ${p.cls}"></span>${p.label}: <strong>${p.val.toFixed(2)}G</strong></span>`).join("")}
        ${e>0&&u!==null?`<span class="q-dist-item ${x?"err":""}"><span class="q-dist-swatch seg-free"></span>${x?`Over VRAM: <strong>+${(u-e).toFixed(2)}G</strong>`:`Free: <strong>${q.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function mt(t,e){if(!t||t.is_drafter)return"";let r=t.native_max_context||0;if(r<=0)return"";let i=t.max_context||0,o=t.bf16_max_context||0,b=t.bf16_kv_gb||0,c=t.k4v2_max_context||0,f=t.k4v2_kv_gb||0,w=Boolean(t.supports_quant_kv),_=G(o/r*100,0,100),n=w&&c>o?G((c-o)/r*100,0,100-_):0,a=G(s.qDesiredCtx,0,r),g=a/r*100,u=G(i/r*100,0,100),m=a>i&&i>0,x=t.desired_kv_gb??0,q=Math.round(u),h=a>0?`${a.toLocaleString()} tok (+${x.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${dt("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${m?"warn":""}" id="q-desired-ctx-val">${E(h)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${_>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${_.toFixed(2)}%;"></div>`:""}
          ${n>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${_.toFixed(2)}%;width:${n.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${m?"warn":""}" id="q-desired-ctx-fill" style="width:${g.toFixed(2)}%;"></div>
          ${i>0?`<span class="q-rail-stop" style="left:${u.toFixed(2)}%;" title="Max fittable on ${e.toFixed(0)} GiB GPU: ${i.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${r}" step="1" value="${a}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${N(o)}</strong> <span class="muted">(${b.toFixed(2)}G)</span></span>
        ${w?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${N(c)}</strong> <span class="muted">(${f.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${i>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${N(i)} on ${e.toFixed(0)}G (${q}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${N(r)}</strong></span>
      </div>
    </div>`}function bt(t){if(!t||!t.rate_counts||!t.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let e=xt(t),r=e.reduce((o,b)=>o+(t.rate_counts?.[b]||0),0);if(r<=0)return"";let i=e.map((o)=>{let b=t.rate_counts?.[o]||0,c=t.rate_gib?.[o]||0,f=b/r*100;return{r:o,cnt:b,gib:c,pct:f}});return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${H(`
          <span class="tip-title">Single-Multiplier Bit Allocation</span>
          <span>Every fusion group independently picks its optimal operating point at one shared slope &mu;:</span>
          <span class="tip-math">r<sub>g</sub>*(&mu;) = argmin<sub>r</sub> [ E<sub>g</sub> D(r) + &mu; B<sub>g</sub>(r) ]</span>
          <span>Higher energy-density blocks (small N<sub>g</sub>, dense trunk, down projections) automatically receive more bits than large MoE expert banks.</span>
          <span class="tip-links">${C("Allocation/Lagrangian.lean","Lagrangian.lean")} ${C("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
        `)}</span>
        <span>avg <strong>${(t.avg_dense_bpw??0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${i.filter((o)=>o.cnt>0).map((o)=>`<div class="q-dist-seg r-${o.r.replace(".","")}" style="width:${o.pct.toFixed(2)}%;" title="${o.r} bpw: ${o.cnt} tensors (${o.gib.toFixed(2)} GiB)"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${i.filter((o)=>o.cnt>0).map((o)=>`<span class="q-dist-item"><span class="q-dist-swatch r-${o.r.replace(".","")}"></span>${o.r==="16.0"?"16b":`${o.r}b`}: <strong>${o.cnt}</strong> <span class="muted">(${o.gib.toFixed(2)}G)</span></span>`).join("")}
      </div>
    </div>`}function _t(t){if(!t)return"";let e=t.est_output_gb||0,r=t.gpu_weights_gb??e,i=t.vision_gb||0,o=t.cpu_table_gb||0,b=t.source_size_gb||0,c=b>0?Math.max(0,Math.round((1-e/b)*100)):0,f=Math.max(e,0.01),w=[{label:"GPU Weights",val:r,cls:"seg-dense"},{label:"Vision (on-demand)",val:i,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:o,cls:"seg-cpu"}].filter((_)=>_.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${e.toFixed(2)} GiB</strong>${b>0?` <span class="muted">(${c}% smaller than ${b.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${w.map((_)=>`<div class="q-stack-seg ${_.cls}" style="width:${(_.val/f*100).toFixed(2)}%;" title="${_.label}: ${_.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${w.map((_)=>`<span class="q-dist-item"><span class="q-dist-swatch ${_.cls}"></span>${_.label}: <strong>${_.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function P(t,e,r){if(!t||t.length===0)return;if(e<=(t[0].gpu_gb??0))return t[0][r];let i=t[t.length-1];if(e>=(i.gpu_gb??0))return i[r];for(let o=0;o<t.length-1;o++){let b=t[o],c=t[o+1],f=b.gpu_gb??0,w=c.gpu_gb??0;if(e>=f&&e<=w){let _=w>f?(e-f)/(w-f):0,n=b[r],a=c[r];if(n===void 0||a===void 0)return n??a;return n+_*(a-n)}}return i[r]}function Q(t,e,r,i,o,b,c,f,w,_,n){if(t.length<2||!t.some((y)=>y[e]!==void 0))return"";let a=280,g=50,u=4,m=4,x=7,q=7,h=(y)=>f!==void 0?Math.min(f,y):y,p=Math.min(...t.map((y)=>y.gpu_gb??0)),l=Math.max(...t.map((y)=>y.gpu_gb??0)),M=Math.max(0.0001,l-p),v=t.map((y)=>h(y[e]??0));if(c)t.forEach((y)=>{if(y[c]!==void 0)v.push(h(y[c]))});if(b!==void 0&&b>0)v.push(h(b));v.push(h(i));let k=Math.min(...v),d=Math.max(...v),F=Math.max(0.25,(d-k)*0.12),B=Math.max(0,k-F),U=Math.max(B+0.5,d+F)-B,T=(y)=>u+(y-p)/M*(a-u-m),L=(y)=>x+(1-(h(y)-B)/U)*(g-x-q),I=t.map((y)=>`${T(y.gpu_gb??p).toFixed(1)},${L(y[e]??B).toFixed(1)}`).join(" "),j=c&&t.every((y)=>y[c]!==void 0)?t.map((y)=>`${T(y.gpu_gb??p).toFixed(1)},${L(y[c]??B).toFixed(1)}`).join(" "):"",Y=`${T(t[0].gpu_gb??p).toFixed(1)},${g-q} ${I} ${T(t[t.length-1].gpu_gb??l).toFixed(1)},${g-q}`,z=T(r),Z=G((r-p)/M,0,1)*100,tt=G(1-(h(i)-B)/U,0,1)*100,O=b!==void 0&&b>0?L(b):-1;return`
    <div style="margin-top:4px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${a} ${g}" preserveAspectRatio="none" style="width:100%;height:46px;display:block;background:transparent;">
          ${O>=x&&O<=g-q?`<line x1="${u}" y1="${O.toFixed(1)}" x2="${a-m}" y2="${O.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />`:""}
          ${j?`<polyline points="${j}" fill="none" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1.2" vector-effect="non-scaling-stroke" />`:""}
          <polygon points="${Y}" fill="${o}" fill-opacity="0.10" />
          <polyline points="${I}" fill="none" stroke="${o}" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${z.toFixed(1)}" y1="${x}" x2="${z.toFixed(1)}" y2="${g-q}" stroke="${o}" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.4+Z*0.972).toFixed(2)}%;top:${(14+tt*0.72).toFixed(2)}%;background:${o};"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:2px;font-size:10px;" aria-hidden="true">
        <span>${w||""}</span>
        ${_?`<span class="muted">${_}</span>`:""}
        <span>${n||""}</span>
      </div>
    </div>`}function J(t,e,r){if(!t)return"";let i=t.speed_curve||[],o=r??t.gpu_weights_gb??0,b="";if(X)b='<div class="q-hud-sec"><div class="q-hud-sec-head"><span>SPEED</span><span class="muted">Measuring...</span></div></div>';else if(!t.hw_calibrated)b=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>${t.is_drafter?"DRAFT SPEED":"DECODE SPEED"}</span>
          <button type="button" class="text-action" id="btn-calibrate-gpu">Calibrate GPU (~2s)</button>
        </div>
        <div class="mono muted" style="font-size:11px;">Not calibrated on ${E(e||"GPU")}</div>
        ${st?`<div class="inline-msg err">${E(st)}</div>`:""}
      </div>`;else if(t.is_drafter){let l=r!==void 0?P(i,o,"step_ms")??t.draft_step_ms??1:t.draft_step_ms??1,M=l>0?1000/l:0,v=i.map((F)=>({...F,sps:F.step_ms&&F.step_ms>0?1000/F.step_ms:0})),k=v.length?Math.max(...v.map((F)=>F.sps)):M,d=v.length?Math.min(...v.map((F)=>F.sps)):M;b=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DRAFT SPEED ${H(`<span class="tip-title">Draft Steps / Sec</span><span>Parallel speculative draft steps per second (1000 / step_ms) measured on this GPU.</span><span class="tip-links">${C("Speculative/ThroughputWall.lean","ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${Math.round(M).toLocaleString()}/s</strong> <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${Q(v,"sps",o,M,"var(--or-accent)",t.bf16_tok_s,void 0,void 0,`${Math.round(k).toLocaleString()}/s`,t.bf16_tok_s?`BF16 ${Math.round(t.bf16_tok_s)}`:"",`${Math.round(d).toLocaleString()}/s`)}
      </div>`}else{let l=r!==void 0?P(i,o,"tok_s")??t.est_tok_s??0:t.est_tok_s??0,M=i.length?Math.max(...i.map((d)=>d.tok_s??0)):l,v=i.length?Math.min(...i.map((d)=>d.tok_s??0)):l,k=t.est_prefill_tok_s!==void 0?` <span class="muted" style="font-size:10px;margin-left:4px;">PF ~${Math.round(t.est_prefill_tok_s).toLocaleString()}</span>`:"";b=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DECODE SPEED ${H(`<span class="tip-title">Hardware-Calibrated Decode</span><span>Greedy decode ceiling from measured HBM &amp; synthesized Water CUDA kernels (${(t.hbm_bw_gbs??0).toFixed(0)} GB/s HBM).</span><span class="tip-links">${C("Speculative/ThroughputWall.lean","ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${l.toFixed(1)} tok/s</strong>${k} <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${Q(i,"tok_s",o,l,"var(--or-accent)",t.bf16_tok_s,void 0,void 0,`${M.toFixed(0)} tok/s`,t.bf16_tok_s?`BF16 ${t.bf16_tok_s.toFixed(0)}`:"",`${v.toFixed(0)} tok/s`)}
      </div>`}let c=r!==void 0?P(i,o,"snr_db")??t.weight_snr_db??0:t.weight_snr_db??0,f=i.length?Math.min(...i.map((l)=>l.snr_db??0)):c,w=i.length?Math.max(...i.map((l)=>l.snr_db??0)):c,_=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>WEIGHT SNR ${H(`<span class="tip-title">Weight Signal-to-Noise Ratio</span><span class="tip-math">SNR = &minus;10 log<sub>10</sub>(D<sub>Everett</sub>)</span><span>Solid green = Everett allocation; dashed = uniform rate at the same bytes.</span><span class="tip-links">${C("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:var(--or-positive);">${c>=59?"Lossless":`${c.toFixed(1)} dB`}</strong>
      </div>
      ${Q(i,"snr_db",o,c,"var(--or-positive)",void 0,"uniform_snr_db",50,`${f.toFixed(1)} dB`,"vs Uniform",w>=59?"Lossless":`${w.toFixed(1)} dB`)}
    </div>`,n=r!==void 0?P(i,o,"shannon_gap_db")??t.shannon_gap_db??0:t.shannon_gap_db??0,a=i.length?Math.min(...i.map((l)=>l.shannon_gap_db??0)):n,g=i.length?Math.max(...i.map((l)=>l.shannon_gap_db??0)):n,u=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>SHANNON GAP ${H(`<span class="tip-title">Gap to Gaussian Limit</span><span class="tip-math">&Delta; = 10 log<sub>10</sub>(D / 4<sup>&minus;R</sup>)</span><span>Codec overhead of quantized (&lt;16b) weights above the theoretical Gaussian lower bound.</span><span class="tip-links">${C("Codec/OperatingPoints.lean","OperatingPoints.lean")}</span>`)}</span>
        <strong>+${n.toFixed(2)} dB</strong>
      </div>
      ${Q(i,"shannon_gap_db",o,n,"#c48a3a",void 0,void 0,void 0,`+${a.toFixed(1)} dB`,"4^-R bound",`+${g.toFixed(1)} dB`)}
    </div>`,m=i.map((l)=>{if(l.gain_pct!==void 0)return l;if(l.snr_db!==void 0&&l.uniform_snr_db!==void 0){let M=l.snr_db-l.uniform_snr_db,v=Math.max(0,(1-Math.pow(10,-M/10))*100);return{...l,gain_pct:v}}return l}),x=r!==void 0?P(m,o,"gain_pct")??t.uniform_mse_gain_pct??0:t.uniform_mse_gain_pct??0,q=m.some((l)=>l.gain_pct!==void 0)?Math.max(...m.map((l)=>l.gain_pct??0)):x,h=t.kkt_moe_gap_bpw&&t.kkt_moe_gap_bpw>0.05?`KKT +${t.kkt_moe_gap_bpw.toFixed(1)}b`:"vs Uniform",p=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>EVERETT GAIN ${H(`<span class="tip-title">Heterogeneous Gain vs Uniform</span><span>Percentage of weight MSE saved by Everett's single-multiplier allocation vs uniform rate at the exact same byte budget.</span><span class="tip-links">${C("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:#4f94b8;">-${x.toFixed(1)}% MSE</strong>
      </div>
      ${Q(m,"gain_pct",o,x,"#4f94b8",void 0,void 0,void 0,"0%",h,`-${q.toFixed(0)}%`)}
    </div>`;return`<div class="q-hud-graphs">${b}${_}${u}${p}</div>`}function ht(){let t=s.preflight;if(!t)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
    <div class="q-budget-line mono">
      <span class="q-budget-k">PACKING RIG EST.</span>
      <span class="q-budget-v">
        <strong>${t.est_peak_ram_gb.toFixed(1)} GiB RAM</strong>
        <span class="muted">+</span>
        <strong>${t.est_peak_vram_gb.toFixed(1)} GiB VRAM</strong>
        <span class="muted">|</span>
        <strong>~${t.est_duration_min.toFixed(0)} min</strong>
      </span>
    </div>
    ${t.warnings.length>0?`<div class="inline-msg ${t.severity==="critical"?"err":"warn"}">${t.warnings.map((e)=>`<div>${E(e)}</div>`).join("")}</div>`:""}`}function rt(t,e,r,i,o,b,c,f,w,_=!1){let n=Math.max(1,o-i),a=G(r,i,o),g=(a-i)/n*100,u=c!==void 0&&c>=i&&c<=o,m=u?(c-i)/n*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${t}">${e}</label>
        <span class="mono q-rail-readout ${_?"warn":""}" id="${t}-val">${E(b)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${u?`<div class="q-rail-safe" style="width:${m.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${_?"warn":""}" id="${t}-fill" style="width:${g.toFixed(2)}%;"></div>
          ${u?`<span class="q-rail-stop" style="left:${m.toFixed(2)}%;" title="${E(f||"")}"></span>`:""}
        </div>
        <input id="${t}" class="q-range" type="range" min="${i}" max="${o}" step="1" value="${Math.round(a)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${i}</span>
        ${u&&w?`<span class="q-safe-tag">${E(w)}</span>`:""}
        <span>${o}</span>
      </div>
    </div>`}function Mt(){let t=s.snap;if(!t)return'<div class="muted mono">Loading...</div>';let e=t.models.filter((d)=>d.kind==="base_bf16"),r=e.find((d)=>d.path===s.qSource)||e[0],i=s.preflight,o=ft(r,i),b=r?.size_gb||0,c=ut(r,i),f=D&&s.qOut?s.qOut:c,w=t.models.some((d)=>d.name.toLowerCase()===f.toLowerCase()),_=Math.max(1,t.hardware.cpu_cores||1),n=Math.max(1,Math.ceil(t.hardware.ram_total_gb||1)),a=Math.max(0,Math.floor((t.hardware.ram_total_gb||0)-(t.hardware.ram_used_gb||0))),g=t.hardware.vram_total_gb||0,u=Math.max(0,g-(t.hardware.vram_used_gb||0)),m=t.hardware.disk_free_gb||0,x=i?.gpu_weights_gb??null,q=i?.est_output_gb??null,h=i?.min_gpu_gb??8,p=i?.max_gpu_gb??16,l=s.qTargetGib!==null?G(s.qTargetGib,h,p):x??h+0.75*Math.max(0.01,p-h),M=gt(l,h,p),v=M/R*100,k=q!==null&&m>0&&q>m?q-m:0;return`
    <div class="q-hud-root">
      <div class="q-hud-top">
        <div class="q-hud-source">
          <span class="q-arch-badge mono ${o}">${o.toUpperCase()}</span>
          ${e.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source" aria-label="Source model">
                  ${e.map((d)=>`<option value="${E(d.path)}" ${d.path===r?.path?"selected":""}>${E(d.name)} (${d.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
        </div>
        <div class="q-hud-out mono">
          <span class="muted">OUT</span>
          ${D?`<input id="q-out" type="text" class="q-out-input mono" value="${E(f)}" placeholder="${E(c)}" />`:`<span id="q-out-auto" class="q-out-val" title="${E(f)}">${E(f)}</span>`}
          ${w?'<span class="q-exists-tag">EXISTS</span>':""}
          <button type="button" class="text-action" id="q-toggle-out">${D?"Auto":"Edit"}</button>
        </div>
      </div>

      <div id="q-hud-stats-slot">${it(i,g)}</div>
      <div id="q-vram-bar-slot">${pt(i,g)}</div>

      <div class="q-hud-grid">
        <div class="q-hud-col">
          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${H(`
                <span class="tip-title">Continuous GPU Weight Budget</span>
                <span>Drag smoothly across the model's full packable range (1.0 to 16.0 bpw). Water solves Everett's single-multiplier Lagrangian jointly over dense fusion groups and routed MoE experts.</span>
                <span class="tip-links">${C("Allocation/Lagrangian.lean","Lagrangian.lean")} ${C("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>
              `)}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${l.toFixed(2)} GiB${i?` (${(i.avg_bpw??0).toFixed(2)} bpw | ${(i.avg_dense_bpw??0).toFixed(1)}b dense)`:""}</span>
            </div>
            <div class="q-rail-wrap">
              <div class="q-rail-track" aria-hidden="true">
                <div class="q-rail-fill" id="q-target-gib-fill" style="width:${v.toFixed(2)}%;"></div>
              </div>
              <input
                id="q-target-gib"
                class="q-range"
                type="range"
                min="0"
                max="${R}"
                step="1"
                value="${M}"
                ${!i||p<=h?"disabled":""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${h.toFixed(2)} GiB${i?.min_avg_bpw?` (${i.min_avg_bpw.toFixed(2)} bpw)`:""}</span>
              <span id="q-max-lbl">${p.toFixed(2)} GiB${i?.max_avg_bpw?` (${i.max_avg_bpw.toFixed(2)} bpw)`:""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${mt(i,g)}</div>
          <div id="q-dist-slot">${bt(i)}</div>

          <div class="q-hud-controls-row">
            <div class="q-hud-ctrl-group">
              <span class="q-alloc-k mono">RIG</span>
              <div class="seg-group" role="group" aria-label="Packing resource allocation">
                <button type="button" class="seg-btn ${!W?"active":""}" data-qalloc="auto">Auto</button>
                <button type="button" class="seg-btn ${W?"active":""}" data-qalloc="manual">Manual</button>
              </div>
            </div>
          </div>

          ${W?`<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${rt("q-threads","CPU Threads",G(s.qThreads,1,_),1,_,`${Math.round(G(s.qThreads,1,_))}`)}
                    ${rt("q-ram","RAM Cap",G(s.qMaxRam,1,n),1,n,`${Math.round(G(s.qMaxRam,1,n))} GiB`,a,`Free RAM: ${a} GiB`,`free ${a} GiB`,s.qMaxRam>a)}
                  </div>
                  <div class="q-accel-row">
                    <label class="q-accel-toggle">
                      <input id="q-gpu" type="checkbox" ${s.qGpu?"checked":""} />
                      <span>GPU acceleration</span>
                    </label>
                    <span class="mono muted q-accel-chip">${E(t.hardware.gpu_name)} | ${u.toFixed(1)} GiB free</span>
                  </div>
                </div>`:""}

          <div id="q-preflight-slot" class="q-preflight-slot">${ht()}</div>

          <div class="q-hud-cta">
            <button class="or-button" id="btn-start-quant" ${e.length===0||k>0?"disabled":""}>Start Pack</button>
            <span class="mono muted" style="font-size:11.5px;" id="q-prev-disk">${q!==null?`${Math.max(0,m-q).toFixed(1)} GiB disk free after`:`${m.toFixed(1)} GiB disk free`}</span>
            ${k>0?`<span class="inline-msg err">Short ${k.toFixed(2)} GiB disk</span>`:""}
            ${s.quantErr?`<span class="inline-msg err">${E(s.quantErr)}</span>`:""}
            ${s.quantMsg?`<span class="inline-msg ok">${E(s.quantMsg)}</span>`:""}
          </div>
        </div>

        <div class="q-hud-col q-hud-col-right">
          <div id="q-graphs-slot">${J(i,t.hardware.gpu_name)}</div>
          <div id="q-ctx-disk-slot">${_t(i)}</div>

          <div class="q-hud-sec">
            <div class="q-hud-sec-head">
              <span>PACK QUEUE</span>
              <span class="muted">${t.jobs.length===0?"Idle":`${t.jobs.length} total`}</span>
            </div>
            ${t.jobs.length===0?`<div class="mono muted" style="font-size:11.5px;">Ready to pack. Base: ${b.toFixed(1)} GiB BF16.</div>`:t.jobs.map((d)=>{let F=Math.round((d.progress||0)*100),B=d.status==="running"?"busy":d.status==="completed"?"ok":d.status==="paused"?"warn":d.status==="failed"?"err":"";return`
                <div class="job-row">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                    <span style="font-weight:600;font-size:13px;">${E(d.title)}</span>
                    <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${B}"></span>${E(d.status)} ${F}%</span>
                  </div>
                  <div class="prog-track"><div class="prog-fill" style="width:${F}%;"></div></div>
                  <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <span>${E(d.message)}</span>
                    <span class="nowrap">shards: ${d.completed_shards??0}${d.total_shards?`/${d.total_shards}`:""} | ETA: ${lt(d.eta_s)}</span>
                  </div>
                  <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    ${d.status==="running"&&d.checkpointable?`<button class="or-button secondary sm" data-jact="pause" data-jid="${E(d.id)}">Pause</button>`:""}
                    ${d.status==="paused"?`<button class="or-button sm" data-jact="resume" data-jid="${E(d.id)}">Resume</button>`:""}
                    ${d.status==="running"||d.status==="paused"?`<button class="or-button danger sm" data-jid="${E(d.id)}" data-jact="cancel">Cancel</button>`:""}
                    ${d.status==="completed"&&d.output_path?`<button class="text-action" data-janalyze="${E(d.output_path)}">Analyze</button>`:""}
                  </div>
                </div>`}).join("")}
          </div>
        </div>
      </div>
    </div>
  `}function Et(t){let e=s.snap,r=e?.models.filter((n)=>n.kind==="base_bf16")||[];if(!s.qSource&&r[0])s.qSource=r[0].path;if(s.qMoe=ct,!W&&e)s.qThreads=Math.max(1,e.hardware.cpu_cores||1),s.qMaxRam=Math.max(1,Math.floor((e.hardware.ram_total_gb||0)-(e.hardware.ram_used_gb||0))),s.qGpu=(e.hardware.vram_total_gb||0)-(e.hardware.vram_used_gb||0)>0;let i=()=>r.find((n)=>n.path===s.qSource)||r[0],o=()=>{let n=i();if(D){let a=document.getElementById("q-out");if(a)s.qOut=a.value.trim();if(s.qOut)return s.qOut}return ut(n,s.preflight)},b=()=>{let n=document.getElementById("q-desired-ctx");if(!n)return;n.addEventListener("input",(a)=>{let g=s.preflight,u=g?.native_max_context||0;if(!g||u<=0)return;let m=G(parseInt(a.target.value,10)||0,0,u);s.qDesiredCtx=m;let x=m/u*100,q=g.max_context||0,h=m>q&&q>0,p=document.getElementById("q-desired-ctx-fill");if(p)p.style.width=`${x.toFixed(2)}%`,p.classList.toggle("warn",h);let l=document.getElementById("q-desired-ctx-val");if(l)l.textContent=m>0?`${m.toLocaleString()} tok (...)`:"0 tok (+0.00 GiB KV)",l.classList.toggle("warn",h);S()},{signal:t})},c=()=>{let n=document.getElementById("btn-calibrate-gpu");if(!n)return;n.addEventListener("click",async()=>{if(X)return;X=!0,st="";let a=document.getElementById("q-graphs-slot");if(a)a.innerHTML=J(s.preflight,e?.hardware.gpu_name||"");try{await et("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),X=!1,S()}catch(g){if(X=!1,st=g.message||"GPU calibration failed.",a)a.innerHTML=J(s.preflight,e?.hardware.gpu_name||""),c()}},{signal:t})};c(),b();let f=()=>{let n=s.preflight,a=e?.hardware.vram_total_gb||0,g=document.getElementById("q-preflight-slot");if(g)g.innerHTML=ht();let u=document.getElementById("q-hud-stats-slot");if(u)u.innerHTML=it(n,a);let m=document.getElementById("q-vram-bar-slot");if(m)m.innerHTML=pt(n,a);let x=document.getElementById("q-graphs-slot");if(x)x.innerHTML=J(n,e?.hardware.gpu_name||""),c();let q=document.getElementById("q-desired-ctx-slot"),h=document.getElementById("q-desired-ctx");if(q&&document.activeElement!==h)q.innerHTML=mt(n,a),b();else if(n&&h){let K=document.getElementById("q-desired-ctx-val"),ot=n.desired_context??s.qDesiredCtx,vt=n.desired_kv_gb??0;if(K)K.textContent=ot>0?`${ot.toLocaleString()} tok (+${vt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let p=document.getElementById("q-dist-slot");if(p)p.innerHTML=bt(n);let l=document.getElementById("q-ctx-disk-slot");if(l)l.innerHTML=_t(n);if(!n||!e)return;let M=n.min_gpu_gb??8,v=n.max_gpu_gb??16,k=n.gpu_weights_gb??n.est_output_gb;if(s.qTargetGib===null||s.qTargetGib<M-0.0001||s.qTargetGib>v+0.0001)s.qTargetGib=G(k,M,v);let d=document.getElementById("q-target-gib"),F=gt(s.qTargetGib,M,v);if(d){if(d.disabled=v<=M,document.activeElement!==d)d.value=String(F)}let B=F/R*100,V=document.getElementById("q-target-gib-fill");if(V)V.style.width=`${B.toFixed(2)}%`;let U=document.getElementById("q-target-gib-val");if(U)U.textContent=`${s.qTargetGib.toFixed(2)} GiB (${(n.avg_bpw??0).toFixed(2)} bpw | ${(n.avg_dense_bpw??0).toFixed(1)}b dense)`;let T=document.getElementById("q-min-lbl");if(T)T.textContent=`${M.toFixed(2)} GiB${n.min_avg_bpw?` (${n.min_avg_bpw.toFixed(2)} bpw)`:""}`;let L=document.getElementById("q-max-lbl");if(L)L.textContent=`${v.toFixed(2)} GiB${n.max_avg_bpw?` (${n.max_avg_bpw.toFixed(2)} bpw)`:""}`;let I=e.hardware.disk_free_gb||0,j=document.getElementById("q-rate-summary");if(j)j.textContent=`${(n.avg_bpw??0).toFixed(2)} bpw eff`;let Y=document.getElementById("q-ctx-chip");if(Y)Y.textContent=n.is_drafter?"speculative drafter (shares target KV)":n.max_context?`fits ${N(n.max_context)} / ${N(n.native_max_context||n.max_context)} native`:"";let z=o();if(!D){s.qOut=z;let K=document.getElementById("q-out-auto");if(K)K.textContent=z,K.title=z}let Z=document.getElementById("q-prev-gpu");if(Z)Z.textContent=`${k.toFixed(2)} GiB`;let tt=document.getElementById("q-prev-out");if(tt)tt.textContent=`${n.est_output_gb.toFixed(2)} GiB`;let O=document.getElementById("q-prev-disk");if(O)O.textContent=`${Math.max(0,I-n.est_output_gb).toFixed(1)} GiB free`;let y=document.getElementById("btn-start-quant");if(y)y.disabled=r.length===0||I>0&&n.est_output_gb>I},w=(n,a,g,u,m,x=!1)=>{let q=document.getElementById(`${n}-fill`),h=document.getElementById(`${n}-val`),p=G((a-g)/Math.max(0.05,u-g)*100,0,100);if(q)q.style.width=`${p.toFixed(2)}%`,q.classList.toggle("warn",x);if(h)h.textContent=m,h.classList.toggle("warn",x)};if(document.getElementById("q-source")?.addEventListener("change",(n)=>{s.qSource=n.target.value,s.qTargetGib=null,s.qDesiredCtx=0,s.preflight=null,nt="",S(),A()},{signal:t}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(D=!D,D&&!s.qOut)s.qOut=o();A()},{signal:t}),document.getElementById("q-target-gib")?.addEventListener("input",(n)=>{let a=s.preflight;if(!a)return;let g=a.min_gpu_gb??8,u=a.max_gpu_gb??16,m=G(parseInt(n.target.value,10)||0,0,R);s.qTargetGib=yt(m,g,u);let x=m/R,q=x*100,h=document.getElementById("q-target-gib-fill");if(h)h.style.width=`${q.toFixed(2)}%`;let p=document.getElementById("q-target-gib-val");if(p){let v=a.min_avg_bpw!==void 0&&a.max_avg_bpw!==void 0?a.min_avg_bpw+x*(a.max_avg_bpw-a.min_avg_bpw):a.avg_bpw;p.textContent=v!==void 0?`${s.qTargetGib.toFixed(2)} GiB (~${v.toFixed(2)} bpw)`:`${s.qTargetGib.toFixed(2)} GiB`}let l=document.getElementById("q-graphs-slot");if(l&&a.speed_curve&&a.speed_curve.length>=2)l.innerHTML=J(a,e?.hardware.gpu_name||"",s.qTargetGib);let M=document.getElementById("q-hud-stats-slot");if(M&&a.speed_curve&&a.speed_curve.length>=2){let v=a.speed_curve,k=s.qTargetGib,d=P(v,k,"bpw")??a.avg_bpw,F=P(v,k,"snr_db")??a.weight_snr_db,B=P(v,k,"gain_pct")??a.uniform_mse_gain_pct,V=P(v,k,"shannon_gap_db")??a.shannon_gap_db,U=P(v,k,"tok_s")??a.est_tok_s,T=P(v,k,"step_ms")??a.draft_step_ms,L=k-(a.gpu_weights_gb??k),I={...a,gpu_weights_gb:k,runtime_vram_gb:(a.runtime_vram_gb??k)+L,est_output_gb:Math.max(0,(a.est_output_gb??k)+L),avg_bpw:d,weight_snr_db:F,uniform_mse_gain_pct:B,shannon_gap_db:V,est_tok_s:U,draft_step_ms:T};M.innerHTML=it(I,e?.hardware.vram_total_gb||0)}S()},{signal:t}),document.querySelectorAll("[data-qalloc]").forEach((n)=>{n.addEventListener("click",()=>{let a=n.dataset.qalloc==="manual";if(a===W)return;if(W=a,!W&&e)s.qThreads=Math.max(1,e.hardware.cpu_cores||1),s.qMaxRam=Math.max(1,Math.floor((e.hardware.ram_total_gb||0)-(e.hardware.ram_used_gb||0))),s.qGpu=(e.hardware.vram_total_gb||0)-(e.hardware.vram_used_gb||0)>0,S();A()},{signal:t})}),document.getElementById("q-threads")?.addEventListener("input",(n)=>{if(!e)return;let a=Math.max(1,e.hardware.cpu_cores||1);s.qThreads=G(parseInt(n.target.value,10)||1,1,a),w("q-threads",s.qThreads,1,a,`${s.qThreads}`),S()},{signal:t}),document.getElementById("q-ram")?.addEventListener("input",(n)=>{if(!e)return;let a=Math.max(1,Math.ceil(e.hardware.ram_total_gb||1)),g=Math.max(0,Math.floor((e.hardware.ram_total_gb||0)-(e.hardware.ram_used_gb||0)));s.qMaxRam=G(parseFloat(n.target.value)||1,1,a),w("q-ram",s.qMaxRam,1,a,`${Math.round(s.qMaxRam)} GiB`,s.qMaxRam>g),S()},{signal:t}),document.getElementById("q-gpu")?.addEventListener("change",(n)=>{s.qGpu=n.target.checked,S()},{signal:t}),document.getElementById("q-out")?.addEventListener("input",()=>{S()},{signal:t}),window.addEventListener("water:preflight",f,{signal:t}),s.qSource){let n=o();if(!D)s.qOut=n;let a=qt(n);if(a!==nt&&!s.preflight)nt=a,S()}let _=async(n=!1)=>{let a=o();s.qOut=a;let g=s.qTargetGib??s.preflight?.gpu_weights_gb??null;try{await et("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:s.qSource,output_name:a,dense_rate:s.qDense,moe_rate:s.qMoe,target_gib:g,max_threads:s.qThreads,max_ram_gb:s.qMaxRam,gpu_offload:s.qGpu,force_unload:n})}),s.quantErr="",s.quantMsg="Pack started.",await at()}catch(u){if(u.busy&&u.lease?.state==="serving"&&!n)s.confirmModal={title:"Unload serving model",body:`Unload ${u.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await _(!0)}},A();else s.quantErr=u.message,A()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>_(!1),{signal:t}),document.querySelectorAll("[data-jact]").forEach((n)=>{n.addEventListener("click",async()=>{let a=n.dataset.jact,g=n.dataset.jid,u=async(m=!1)=>{try{await et(`/api/v1/jobs/${g}/${a}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:m})}),s.quantErr="",await at()}catch(x){if(a==="resume"&&x.busy&&x.lease?.state==="serving"&&!m)s.confirmModal={title:"Unload serving model",body:`Unload ${x.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await u(!0)}},A();else s.quantErr=x.message,A()}};await u(!1)},{signal:t})}),document.querySelectorAll("[data-janalyze]").forEach((n)=>{n.addEventListener("click",()=>{let a=n.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(a)}`},{signal:t})})}
export{Mt as g,Et as h};

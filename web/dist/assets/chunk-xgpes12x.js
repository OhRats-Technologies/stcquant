import{B as e,D as A,F as et,G as at,M as S,v as E,w as ot,x as H,z as lt}from"/assets/chunk-38jxq06q.js";var $t="https://github.com/OhRats-Technologies/water/blob/main/lean/Water",C=(t,s)=>`<a href="${$t}/${t}" target="_blank" rel="noopener noreferrer">${s}</a>`,ct=3,R=1000;function xt(t){if(t?.supported_dense_rates&&t.supported_dense_rates.length>0)return[...t.supported_dense_rates].sort((s,d)=>s-d).map((s)=>s.toFixed(1));if(t?.rate_gib)return Object.keys(t.rate_gib).sort((s,d)=>parseFloat(s)-parseFloat(d));return["2.0","2.5","3.0","3.5","4.0","16.0"]}var D=!1,N=!1,nt="",X=!1,st="";function G(t,s,d){return Math.max(s,Math.min(d,t))}function ft(t,s){if(s?.is_drafter)return"drafter";if(s&&((s.moe_gb??0)>0||(s.moe_frac??0)>0))return"moe";if(!t)return"dense";if(t.kind==="water_drafter")return"drafter";let d=`${t.model_type||""} ${t.arch||""} ${t.name||""}`.toLowerCase();if(d.includes("draft")||d.includes("mtp")||d.includes("dflash")||d.includes("eagle")||d.includes("medusa"))return"drafter";if(d.includes("moe"))return"moe";return"dense"}function W(t){if(t>=1048576)return"1M";if(t>=1024)return`${Math.round(t/1024)}K`;return String(t)}function ut(t,s,d){if(!t)return"Water-Quant";let o=(t.name.includes("/")?t.name.split("/").pop()||t.name:t.name).replace(/[^A-Za-z0-9._-]+/g,"-").replace(/^-+|-+$/g,""),m=d==="two_sided"?"-2s":"";if((s?.moe_gib??0)>0){let y=s?.avg_moe_bpw??e.qMoe,_=s?.avg_dense_bpw??e.qDense;return`${o}-Water-m${y.toFixed(1)}d${_.toFixed(1)}${m}`}let f=s?.avg_dense_bpw??s?.avg_bpw??e.qDense;return`${o}-Water-${f.toFixed(1)}b${m}`}function qt(t){let s=e.qTargetGib===null?"auto":e.qTargetGib.toFixed(4);return`${e.qSource}|${t}|${s}|${e.qDesiredCtx}|${e.qMoe}|${e.qMode}|${e.qThreads}|${e.qMaxRam}|${e.qGpu}`}function gt(t,s,d){let i=d-s;if(i<=0.000001)return R;return Math.round(G((t-s)/i,0,1)*R)}function yt(t,s,d){if(t<=0)return s;if(t>=R)return d;return s+t/R*(d-s)}function it(t,s){let d=t?.gpu_weights_gb??null,i=t?.runtime_overhead_gb??0,o=t?.headroom_gb??0,m=t?.desired_kv_gb??0,c=t?.runtime_vram_gb??(d!==null?d+i+m:null),f=c!==null?c+o:null,y=f!==null&&s>0&&f>s,_=c!==null?t?.is_drafter?`+${c.toFixed(2)} GiB`:`${c.toFixed(2)} GiB`:"...",n=t?.is_drafter?`add-on (${(t.avg_bpw??0).toFixed(2)} bpw eff)`:`${s>0?`of ${s.toFixed(0)}G`:""} | ${(t?.avg_bpw??0).toFixed(2)} bpw eff`,a="...",g="calibrating GPU...",u="accent";if(t?.hw_calibrated){if(t.is_drafter&&t.draft_step_ms&&t.draft_step_ms>0)a=`~${Math.round(1000/t.draft_step_ms).toLocaleString()}/s`,g=`draft steps | ${(t.speedup_vs_bf16??1).toFixed(2)}x vs BF16`;else if(t.est_tok_s!==void 0){a=`~${t.est_tok_s.toFixed(1)} tok/s`;let r=t.est_prefill_tok_s!==void 0?`prefill ~${Math.round(t.est_prefill_tok_s).toLocaleString()} tok/s`:`${(t.hbm_bw_gbs??0).toFixed(0)} GB/s`;g=`${(t.speedup_vs_bf16??1).toFixed(2)}x vs BF16 | ${r}`}}else if(t)a="Uncalibrated",g="click Calibrate GPU",u="";let b=t?.weight_snr_db,x=b!==void 0?b>=59?"Lossless":`${b.toFixed(1)} dB`:"...",q=t?.uniform_mse_gain_pct??0,h=t?.fisher_calibrated&&t.kl_pred!==void 0?`Pred KL ${t.kl_pred.toFixed(4)}`:q>0.1?`-${q.toFixed(1)}% MSE vs uniform`:`Shannon +${(t?.shannon_gap_db??0).toFixed(2)} dB`,p=t?.est_output_gb,l=t?.source_size_gb||0,M=p!==void 0&&l>0?Math.max(0,Math.round((1-p/l)*100)):0,v=p!==void 0?`${p.toFixed(2)} GiB`:"...",w=l>0?`${M}% smaller than ${l.toFixed(1)}G`:"packed output";return`
    <div class="q-hud-stats">
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${t?.is_drafter?"ADD-ON VRAM":"RUNTIME VRAM"}</span>
        <span class="q-hud-stat-v ${y?"err":""}">${_}</span>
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
        <span class="q-hud-stat-sub">${w}</span>
      </div>
    </div>`}function pt(t,s){let d=t?.gpu_weights_gb??null,i=t?.runtime_overhead_gb??0,o=t?.headroom_gb??0,m=t?.desired_kv_gb??0,c=t?.desired_context??0,f=t?.runtime_vram_gb??(d!==null?d+i+m:null),y=t?.dense_gb!==void 0?t.dense_gb:t?.rate_gib?Object.values(t.rate_gib).reduce((p,l)=>p+(l||0),0):0,_=t?.moe_gb||0,n=t?.moe_rate_used??ct,a=t?.embed_gb||0,g=t?.other_gpu_gb||0,u=f!==null?f+o:null,b=Math.max(s,u??1,1),x=u!==null&&s>0&&u>s,q=u!==null&&s>0?Math.max(0,s-u):0,h=[{key:"dense",label:"Dense",val:y,cls:"seg-dense"},{key:"moe",label:`MoE ${n.toFixed(1)}b`,val:_,cls:"seg-moe"},{key:"embed",label:"Embed",val:a,cls:"seg-embed"},{key:"other",label:"Norm/Router",val:g,cls:"seg-other"},{key:"cuda",label:"CUDA",val:i,cls:"seg-cuda"},{key:"kv",label:c>0?`KV (${W(c)})`:"KV",val:m,cls:"seg-kv"},{key:"headroom",label:"Headroom",val:o,cls:"seg-headroom"}].filter((p)=>p.val>0.005);return`
    <div class="q-big-gauge">
      <div class="q-stack-bar ${x?"exceeds":""}" aria-label="GPU VRAM breakdown">
        ${h.map((p)=>`<div class="q-stack-seg ${p.cls}" style="width:${(p.val/b*100).toFixed(2)}%;" title="${p.label}: ${p.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${h.map((p)=>`<span class="q-dist-item"><span class="q-dist-swatch ${p.cls}"></span>${p.label}: <strong>${p.val.toFixed(2)}G</strong></span>`).join("")}
        ${s>0&&u!==null?`<span class="q-dist-item ${x?"err":""}"><span class="q-dist-swatch seg-free"></span>${x?`Over VRAM: <strong>+${(u-s).toFixed(2)}G</strong>`:`Free: <strong>${q.toFixed(2)}G</strong>`}</span>`:""}
      </div>
    </div>`}function mt(t,s){if(!t||t.is_drafter)return"";let d=t.native_max_context||0;if(d<=0)return"";let i=t.max_context||0,o=t.bf16_max_context||0,m=t.bf16_kv_gb||0,c=t.k4v2_max_context||0,f=t.k4v2_kv_gb||0,y=Boolean(t.supports_quant_kv),_=G(o/d*100,0,100),n=y&&c>o?G((c-o)/d*100,0,100-_):0,a=G(e.qDesiredCtx,0,d),g=a/d*100,u=G(i/d*100,0,100),b=a>i&&i>0,x=t.desired_kv_gb??0,q=Math.round(u),h=a>0?`${a.toLocaleString()} tok (+${x.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)";return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${ot("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${b?"warn":""}" id="q-desired-ctx-val">${E(h)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${_>0?`<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${_.toFixed(2)}%;"></div>`:""}
          ${n>0?`<div class="q-ctx-seg seg-ctx-k4v2" style="left:${_.toFixed(2)}%;width:${n.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill q-ctx-fill ${b?"warn":""}" id="q-desired-ctx-fill" style="width:${g.toFixed(2)}%;"></div>
          ${i>0?`<span class="q-rail-stop" style="left:${u.toFixed(2)}%;" title="Max fittable on ${s.toFixed(0)} GiB GPU: ${i.toLocaleString()} tok"></span>`:""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${d}" step="1" value="${a}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${W(o)}</strong> <span class="muted">(${m.toFixed(2)}G)</span></span>
        ${y?`<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${W(c)}</strong> <span class="muted">(${f.toFixed(2)}G)</span></span>`:'<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>'}
        ${i>0?`<span class="q-safe-tag q-ctx-fit-tag">fits ${W(i)} on ${s.toFixed(0)}G (${q}%)</span>`:""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${W(d)}</strong></span>
      </div>
    </div>`}function bt(t){if(!t||!t.rate_counts||!t.rate_gib)return'<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>';let s=xt(t),d=s.reduce((o,m)=>o+(t.rate_counts?.[m]||0),0);if(d<=0)return"";let i=s.map((o)=>{let m=t.rate_counts?.[o]||0,c=t.rate_gib?.[o]||0,f=m/d*100;return{r:o,cnt:m,gib:c,pct:f}});return`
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
    </div>`}function _t(t){if(!t)return"";let s=t.est_output_gb||0,d=t.gpu_weights_gb??s,i=t.vision_gb||0,o=t.cpu_table_gb||0,m=t.source_size_gb||0,c=m>0?Math.max(0,Math.round((1-s/m)*100)):0,f=Math.max(s,0.01),y=[{label:"GPU Weights",val:d,cls:"seg-dense"},{label:"Vision (on-demand)",val:i,cls:"seg-vision"},{label:"PLE Table (CPU RAM)",val:o,cls:"seg-cpu"}].filter((_)=>_.val>0.005);return`
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${s.toFixed(2)} GiB</strong>${m>0?` <span class="muted">(${c}% smaller than ${m.toFixed(1)}G BF16)</span>`:""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${y.map((_)=>`<div class="q-stack-seg ${_.cls}" style="width:${(_.val/f*100).toFixed(2)}%;" title="${_.label}: ${_.val.toFixed(2)} GiB"></div>`).join("")}
      </div>
      <div class="q-dist-legend mono">
        ${y.map((_)=>`<span class="q-dist-item"><span class="q-dist-swatch ${_.cls}"></span>${_.label}: <strong>${_.val.toFixed(2)}G</strong></span>`).join("")}
      </div>
    </div>`}function P(t,s,d){if(!t||t.length===0)return;if(s<=(t[0].gpu_gb??0))return t[0][d];let i=t[t.length-1];if(s>=(i.gpu_gb??0))return i[d];for(let o=0;o<t.length-1;o++){let m=t[o],c=t[o+1],f=m.gpu_gb??0,y=c.gpu_gb??0;if(s>=f&&s<=y){let _=y>f?(s-f)/(y-f):0,n=m[d],a=c[d];if(n===void 0||a===void 0)return n??a;return n+_*(a-n)}}return i[d]}function Q(t,s,d,i,o,m,c,f,y,_,n){if(t.length<2||!t.some((k)=>k[s]!==void 0))return"";let a=280,g=50,u=4,b=4,x=7,q=7,h=(k)=>f!==void 0?Math.min(f,k):k,p=Math.min(...t.map((k)=>k.gpu_gb??0)),l=Math.max(...t.map((k)=>k.gpu_gb??0)),M=Math.max(0.0001,l-p),v=t.map((k)=>h(k[s]??0));if(c)t.forEach((k)=>{if(k[c]!==void 0)v.push(h(k[c]))});if(m!==void 0&&m>0)v.push(h(m));v.push(h(i));let w=Math.min(...v),r=Math.max(...v),F=Math.max(0.25,(r-w)*0.12),B=Math.max(0,w-F),O=Math.max(B+0.5,r+F)-B,T=(k)=>u+(k-p)/M*(a-u-b),L=(k)=>x+(1-(h(k)-B)/O)*(g-x-q),I=t.map((k)=>`${T(k.gpu_gb??p).toFixed(1)},${L(k[s]??B).toFixed(1)}`).join(" "),j=c&&t.every((k)=>k[c]!==void 0)?t.map((k)=>`${T(k.gpu_gb??p).toFixed(1)},${L(k[c]??B).toFixed(1)}`).join(" "):"",Y=`${T(t[0].gpu_gb??p).toFixed(1)},${g-q} ${I} ${T(t[t.length-1].gpu_gb??l).toFixed(1)},${g-q}`,z=T(d),Z=G((d-p)/M,0,1)*100,tt=G(1-(h(i)-B)/O,0,1)*100,U=m!==void 0&&m>0?L(m):-1;return`
    <div style="margin-top:4px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${a} ${g}" preserveAspectRatio="none" style="width:100%;height:46px;display:block;background:transparent;">
          ${U>=x&&U<=g-q?`<line x1="${u}" y1="${U.toFixed(1)}" x2="${a-b}" y2="${U.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />`:""}
          ${j?`<polyline points="${j}" fill="none" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1.2" vector-effect="non-scaling-stroke" />`:""}
          <polygon points="${Y}" fill="${o}" fill-opacity="0.10" />
          <polyline points="${I}" fill="none" stroke="${o}" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${z.toFixed(1)}" y1="${x}" x2="${z.toFixed(1)}" y2="${g-q}" stroke="${o}" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.4+Z*0.972).toFixed(2)}%;top:${(14+tt*0.72).toFixed(2)}%;background:${o};"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:2px;font-size:10px;" aria-hidden="true">
        <span>${y||""}</span>
        ${_?`<span class="muted">${_}</span>`:""}
        <span>${n||""}</span>
      </div>
    </div>`}function J(t,s,d){if(!t)return"";let i=t.speed_curve||[],o=d??t.gpu_weights_gb??0,m="";if(X)m='<div class="q-hud-sec"><div class="q-hud-sec-head"><span>SPEED</span><span class="muted">Measuring...</span></div></div>';else if(!t.hw_calibrated)m=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>${t.is_drafter?"DRAFT SPEED":"DECODE SPEED"}</span>
          <button type="button" class="text-action" id="btn-calibrate-gpu">Calibrate GPU (~2s)</button>
        </div>
        <div class="mono muted" style="font-size:11px;">Not calibrated on ${E(s||"GPU")}</div>
        ${st?`<div class="inline-msg err">${E(st)}</div>`:""}
      </div>`;else if(t.is_drafter){let l=d!==void 0?P(i,o,"step_ms")??t.draft_step_ms??1:t.draft_step_ms??1,M=l>0?1000/l:0,v=i.map((F)=>({...F,sps:F.step_ms&&F.step_ms>0?1000/F.step_ms:0})),w=v.length?Math.max(...v.map((F)=>F.sps)):M,r=v.length?Math.min(...v.map((F)=>F.sps)):M;m=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DRAFT SPEED ${H(`<span class="tip-title">Draft Steps / Sec</span><span>Parallel speculative draft steps per second (1000 / step_ms) measured on this GPU.</span><span class="tip-links">${C("Speculative/ThroughputWall.lean","ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${Math.round(M).toLocaleString()}/s</strong> <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${Q(v,"sps",o,M,"var(--or-accent)",t.bf16_tok_s,void 0,void 0,`${Math.round(w).toLocaleString()}/s`,t.bf16_tok_s?`BF16 ${Math.round(t.bf16_tok_s)}`:"",`${Math.round(r).toLocaleString()}/s`)}
      </div>`}else{let l=d!==void 0?P(i,o,"tok_s")??t.est_tok_s??0:t.est_tok_s??0,M=i.length?Math.max(...i.map((r)=>r.tok_s??0)):l,v=i.length?Math.min(...i.map((r)=>r.tok_s??0)):l,w=t.est_prefill_tok_s!==void 0?` <span class="muted" style="font-size:10px;margin-left:4px;">PF ~${Math.round(t.est_prefill_tok_s).toLocaleString()}</span>`:"";m=`
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DECODE SPEED ${H(`<span class="tip-title">Hardware-Calibrated Decode</span><span>Greedy decode ceiling from measured HBM &amp; synthesized Water CUDA kernels (${(t.hbm_bw_gbs??0).toFixed(0)} GB/s HBM).</span><span class="tip-links">${C("Speculative/ThroughputWall.lean","ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${l.toFixed(1)} tok/s</strong>${w} <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${Q(i,"tok_s",o,l,"var(--or-accent)",t.bf16_tok_s,void 0,void 0,`${M.toFixed(0)} tok/s`,t.bf16_tok_s?`BF16 ${t.bf16_tok_s.toFixed(0)}`:"",`${v.toFixed(0)} tok/s`)}
      </div>`}let c=d!==void 0?P(i,o,"snr_db")??t.weight_snr_db??0:t.weight_snr_db??0,f=i.length?Math.min(...i.map((l)=>l.snr_db??0)):c,y=i.length?Math.max(...i.map((l)=>l.snr_db??0)):c,_=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>WEIGHT SNR ${H(`<span class="tip-title">Weight Signal-to-Noise Ratio</span><span class="tip-math">SNR = &minus;10 log<sub>10</sub>(D<sub>Everett</sub>)</span><span>Solid green = Everett allocation; dashed = uniform rate at the same bytes.</span><span class="tip-links">${C("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:var(--or-positive);">${c>=59?"Lossless":`${c.toFixed(1)} dB`}</strong>
      </div>
      ${Q(i,"snr_db",o,c,"var(--or-positive)",void 0,"uniform_snr_db",50,`${f.toFixed(1)} dB`,"vs Uniform",y>=59?"Lossless":`${y.toFixed(1)} dB`)}
    </div>`,n=d!==void 0?P(i,o,"shannon_gap_db")??t.shannon_gap_db??0:t.shannon_gap_db??0,a=i.length?Math.min(...i.map((l)=>l.shannon_gap_db??0)):n,g=i.length?Math.max(...i.map((l)=>l.shannon_gap_db??0)):n,u=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>SHANNON GAP ${H(`<span class="tip-title">Gap to Gaussian Limit</span><span class="tip-math">&Delta; = 10 log<sub>10</sub>(D / 4<sup>&minus;R</sup>)</span><span>Codec overhead of quantized (&lt;16b) weights above the theoretical Gaussian lower bound.</span><span class="tip-links">${C("Codec/OperatingPoints.lean","OperatingPoints.lean")}</span>`)}</span>
        <strong>+${n.toFixed(2)} dB</strong>
      </div>
      ${Q(i,"shannon_gap_db",o,n,"#c48a3a",void 0,void 0,void 0,`+${a.toFixed(1)} dB`,"4^-R bound",`+${g.toFixed(1)} dB`)}
    </div>`,b=i.map((l)=>{if(l.gain_pct!==void 0)return l;if(l.snr_db!==void 0&&l.uniform_snr_db!==void 0){let M=l.snr_db-l.uniform_snr_db,v=Math.max(0,(1-Math.pow(10,-M/10))*100);return{...l,gain_pct:v}}return l}),x=d!==void 0?P(b,o,"gain_pct")??t.uniform_mse_gain_pct??0:t.uniform_mse_gain_pct??0,q=b.some((l)=>l.gain_pct!==void 0)?Math.max(...b.map((l)=>l.gain_pct??0)):x,h=t.kkt_moe_gap_bpw&&t.kkt_moe_gap_bpw>0.05?`KKT +${t.kkt_moe_gap_bpw.toFixed(1)}b`:"vs Uniform",p=`
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>EVERETT GAIN ${H(`<span class="tip-title">Heterogeneous Gain vs Uniform</span><span>Percentage of weight MSE saved by Everett's single-multiplier allocation vs uniform rate at the exact same byte budget.</span><span class="tip-links">${C("Allocation/EnergyDensity.lean","EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:#4f94b8;">-${x.toFixed(1)}% MSE</strong>
      </div>
      ${Q(b,"gain_pct",o,x,"#4f94b8",void 0,void 0,void 0,"0%",h,`-${q.toFixed(0)}%`)}
    </div>`;return`<div class="q-hud-graphs">${m}${_}${u}${p}</div>`}function ht(){let t=e.preflight;if(!t)return'<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>';return`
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
    ${t.warnings.length>0?`<div class="inline-msg ${t.severity==="critical"?"err":"warn"}">${t.warnings.map((s)=>`<div>${E(s)}</div>`).join("")}</div>`:""}`}function rt(t,s,d,i,o,m,c,f,y,_=!1){let n=Math.max(1,o-i),a=G(d,i,o),g=(a-i)/n*100,u=c!==void 0&&c>=i&&c<=o,b=u?(c-i)/n*100:0;return`
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${t}">${s}</label>
        <span class="mono q-rail-readout ${_?"warn":""}" id="${t}-val">${E(m)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${u?`<div class="q-rail-safe" style="width:${b.toFixed(2)}%;"></div>`:""}
          <div class="q-rail-fill ${_?"warn":""}" id="${t}-fill" style="width:${g.toFixed(2)}%;"></div>
          ${u?`<span class="q-rail-stop" style="left:${b.toFixed(2)}%;" title="${E(f||"")}"></span>`:""}
        </div>
        <input id="${t}" class="q-range" type="range" min="${i}" max="${o}" step="1" value="${Math.round(a)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${i}</span>
        ${u&&y?`<span class="q-safe-tag">${E(y)}</span>`:""}
        <span>${o}</span>
      </div>
    </div>`}function Mt(){let t=e.snap;if(!t)return'<div class="muted mono">Loading...</div>';let s=t.models.filter((r)=>r.kind==="base_bf16"),d=s.find((r)=>r.path===e.qSource)||s[0],i=e.preflight,o=ft(d,i),m=d?.size_gb||0,c=ut(d,i,e.qMode),f=D&&e.qOut?e.qOut:c,y=t.models.some((r)=>r.name.toLowerCase()===f.toLowerCase()),_=Math.max(1,t.hardware.cpu_cores||1),n=Math.max(1,Math.ceil(t.hardware.ram_total_gb||1)),a=Math.max(0,Math.floor((t.hardware.ram_total_gb||0)-(t.hardware.ram_used_gb||0))),g=t.hardware.vram_total_gb||0,u=Math.max(0,g-(t.hardware.vram_used_gb||0)),b=t.hardware.disk_free_gb||0,x=i?.gpu_weights_gb??null,q=i?.est_output_gb??null,h=i?.min_gpu_gb??8,p=i?.max_gpu_gb??16,l=e.qTargetGib!==null?G(e.qTargetGib,h,p):x??h+0.75*Math.max(0.01,p-h),M=gt(l,h,p),v=M/R*100,w=q!==null&&b>0&&q>b?q-b:0;return`
    <div class="q-hud-root">
      <div class="q-hud-top">
        <div class="q-hud-source">
          <span class="q-arch-badge mono ${o}">${o.toUpperCase()}</span>
          ${s.length===0?'<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>':`<select id="q-source" aria-label="Source model">
                  ${s.map((r)=>`<option value="${E(r.path)}" ${r.path===d?.path?"selected":""}>${E(r.name)} (${r.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`}
        </div>
        <div class="q-hud-out mono">
          <span class="muted">OUT</span>
          ${D?`<input id="q-out" type="text" class="q-out-input mono" value="${E(f)}" placeholder="${E(c)}" />`:`<span id="q-out-auto" class="q-out-val" title="${E(f)}">${E(f)}</span>`}
          ${y?'<span class="q-exists-tag">EXISTS</span>':""}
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
              <span class="q-alloc-k mono">TRANSFORM ${ot("Fast Decode: 1-sided RHT with fused Tensor Core decode. Max Quality: 2-sided RHT for lower distortion.")}</span>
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
                    ${rt("q-threads","CPU Threads",G(e.qThreads,1,_),1,_,`${Math.round(G(e.qThreads,1,_))}`)}
                    ${rt("q-ram","RAM Cap",G(e.qMaxRam,1,n),1,n,`${Math.round(G(e.qMaxRam,1,n))} GiB`,a,`Free RAM: ${a} GiB`,`free ${a} GiB`,e.qMaxRam>a)}
                  </div>
                  <div class="q-accel-row">
                    <label class="q-accel-toggle">
                      <input id="q-gpu" type="checkbox" ${e.qGpu?"checked":""} />
                      <span>GPU acceleration</span>
                    </label>
                    <span class="mono muted q-accel-chip">${E(t.hardware.gpu_name)} | ${u.toFixed(1)} GiB free</span>
                  </div>
                </div>`:""}

          <div id="q-preflight-slot" class="q-preflight-slot">${ht()}</div>

          <div class="q-hud-cta">
            <button class="or-button" id="btn-start-quant" ${s.length===0||w>0?"disabled":""}>Start Pack</button>
            <span class="mono muted" style="font-size:11.5px;" id="q-prev-disk">${q!==null?`${Math.max(0,b-q).toFixed(1)} GiB disk free after`:`${b.toFixed(1)} GiB disk free`}</span>
            ${w>0?`<span class="inline-msg err">Short ${w.toFixed(2)} GiB disk</span>`:""}
            ${e.quantErr?`<span class="inline-msg err">${E(e.quantErr)}</span>`:""}
            ${e.quantMsg?`<span class="inline-msg ok">${E(e.quantMsg)}</span>`:""}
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
            ${t.jobs.length===0?`<div class="mono muted" style="font-size:11.5px;">Ready to pack. Base: ${m.toFixed(1)} GiB BF16.</div>`:t.jobs.map((r)=>{let F=Math.round((r.progress||0)*100),B=r.status==="running"?"busy":r.status==="completed"?"ok":r.status==="paused"?"warn":r.status==="failed"?"err":"";return`
                <div class="job-row">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                    <span style="font-weight:600;font-size:13px;">${E(r.title)}</span>
                    <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${B}"></span>${E(r.status)} ${F}%</span>
                  </div>
                  <div class="prog-track"><div class="prog-fill" style="width:${F}%;"></div></div>
                  <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <span>${E(r.message)}</span>
                    <span class="nowrap">shards: ${r.completed_shards??0}${r.total_shards?`/${r.total_shards}`:""} | ETA: ${lt(r.eta_s)}</span>
                  </div>
                  <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    ${r.status==="running"&&r.checkpointable?`<button class="or-button secondary sm" data-jact="pause" data-jid="${E(r.id)}">Pause</button>`:""}
                    ${r.status==="paused"?`<button class="or-button sm" data-jact="resume" data-jid="${E(r.id)}">Resume</button>`:""}
                    ${r.status==="running"||r.status==="paused"?`<button class="or-button danger sm" data-jid="${E(r.id)}" data-jact="cancel">Cancel</button>`:""}
                    ${r.status==="completed"&&r.output_path?`<button class="text-action" data-janalyze="${E(r.output_path)}">Analyze</button>`:""}
                  </div>
                </div>`}).join("")}
          </div>
        </div>
      </div>
    </div>
  `}function Et(t){let s=e.snap,d=s?.models.filter((n)=>n.kind==="base_bf16")||[];if(!e.qSource&&d[0])e.qSource=d[0].path;if(e.qMoe=ct,!N&&s)e.qThreads=Math.max(1,s.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((s.hardware.ram_total_gb||0)-(s.hardware.ram_used_gb||0))),e.qGpu=(s.hardware.vram_total_gb||0)-(s.hardware.vram_used_gb||0)>0;let i=()=>d.find((n)=>n.path===e.qSource)||d[0],o=()=>{let n=i();if(D){let a=document.getElementById("q-out");if(a)e.qOut=a.value.trim();if(e.qOut)return e.qOut}return ut(n,e.preflight,e.qMode)},m=()=>{let n=document.getElementById("q-desired-ctx");if(!n)return;n.addEventListener("input",(a)=>{let g=e.preflight,u=g?.native_max_context||0;if(!g||u<=0)return;let b=G(parseInt(a.target.value,10)||0,0,u);e.qDesiredCtx=b;let x=b/u*100,q=g.max_context||0,h=b>q&&q>0,p=document.getElementById("q-desired-ctx-fill");if(p)p.style.width=`${x.toFixed(2)}%`,p.classList.toggle("warn",h);let l=document.getElementById("q-desired-ctx-val");if(l)l.textContent=b>0?`${b.toLocaleString()} tok (...)`:"0 tok (+0.00 GiB KV)",l.classList.toggle("warn",h);S()},{signal:t})},c=()=>{let n=document.getElementById("btn-calibrate-gpu");if(!n)return;n.addEventListener("click",async()=>{if(X)return;X=!0,st="";let a=document.getElementById("q-graphs-slot");if(a)a.innerHTML=J(e.preflight,s?.hardware.gpu_name||"");try{await et("/api/v1/hardware/calibrate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})}),X=!1,S()}catch(g){if(X=!1,st=g.message||"GPU calibration failed.",a)a.innerHTML=J(e.preflight,s?.hardware.gpu_name||""),c()}},{signal:t})};c(),m();let f=()=>{let n=e.preflight,a=s?.hardware.vram_total_gb||0,g=document.getElementById("q-preflight-slot");if(g)g.innerHTML=ht();let u=document.getElementById("q-hud-stats-slot");if(u)u.innerHTML=it(n,a);let b=document.getElementById("q-vram-bar-slot");if(b)b.innerHTML=pt(n,a);let x=document.getElementById("q-graphs-slot");if(x)x.innerHTML=J(n,s?.hardware.gpu_name||""),c();let q=document.getElementById("q-desired-ctx-slot"),h=document.getElementById("q-desired-ctx");if(q&&document.activeElement!==h)q.innerHTML=mt(n,a),m();else if(n&&h){let K=document.getElementById("q-desired-ctx-val"),dt=n.desired_context??e.qDesiredCtx,vt=n.desired_kv_gb??0;if(K)K.textContent=dt>0?`${dt.toLocaleString()} tok (+${vt.toFixed(2)} GiB KV)`:"0 tok (+0.00 GiB KV)"}let p=document.getElementById("q-dist-slot");if(p)p.innerHTML=bt(n);let l=document.getElementById("q-ctx-disk-slot");if(l)l.innerHTML=_t(n);if(!n||!s)return;let M=n.min_gpu_gb??8,v=n.max_gpu_gb??16,w=n.gpu_weights_gb??n.est_output_gb;if(e.qTargetGib===null||e.qTargetGib<M-0.0001||e.qTargetGib>v+0.0001)e.qTargetGib=G(w,M,v);let r=document.getElementById("q-target-gib"),F=gt(e.qTargetGib,M,v);if(r){if(r.disabled=v<=M,document.activeElement!==r)r.value=String(F)}let B=F/R*100,V=document.getElementById("q-target-gib-fill");if(V)V.style.width=`${B.toFixed(2)}%`;let O=document.getElementById("q-target-gib-val");if(O)O.textContent=`${e.qTargetGib.toFixed(2)} GiB (${(n.avg_bpw??0).toFixed(2)} bpw | ${(n.avg_dense_bpw??0).toFixed(1)}b dense)`;let T=document.getElementById("q-min-lbl");if(T)T.textContent=`${M.toFixed(2)} GiB${n.min_avg_bpw?` (${n.min_avg_bpw.toFixed(2)} bpw)`:""}`;let L=document.getElementById("q-max-lbl");if(L)L.textContent=`${v.toFixed(2)} GiB${n.max_avg_bpw?` (${n.max_avg_bpw.toFixed(2)} bpw)`:""}`;let I=s.hardware.disk_free_gb||0,j=document.getElementById("q-rate-summary");if(j)j.textContent=`${(n.avg_bpw??0).toFixed(2)} bpw eff`;let Y=document.getElementById("q-ctx-chip");if(Y)Y.textContent=n.is_drafter?"speculative drafter (shares target KV)":n.max_context?`fits ${W(n.max_context)} / ${W(n.native_max_context||n.max_context)} native`:"";let z=o();if(!D){e.qOut=z;let K=document.getElementById("q-out-auto");if(K)K.textContent=z,K.title=z}let Z=document.getElementById("q-prev-gpu");if(Z)Z.textContent=`${w.toFixed(2)} GiB`;let tt=document.getElementById("q-prev-out");if(tt)tt.textContent=`${n.est_output_gb.toFixed(2)} GiB`;let U=document.getElementById("q-prev-disk");if(U)U.textContent=`${Math.max(0,I-n.est_output_gb).toFixed(1)} GiB free`;let k=document.getElementById("btn-start-quant");if(k)k.disabled=d.length===0||I>0&&n.est_output_gb>I},y=(n,a,g,u,b,x=!1)=>{let q=document.getElementById(`${n}-fill`),h=document.getElementById(`${n}-val`),p=G((a-g)/Math.max(0.05,u-g)*100,0,100);if(q)q.style.width=`${p.toFixed(2)}%`,q.classList.toggle("warn",x);if(h)h.textContent=b,h.classList.toggle("warn",x)};if(document.getElementById("q-source")?.addEventListener("change",(n)=>{e.qSource=n.target.value,e.qTargetGib=null,e.qDesiredCtx=0,e.preflight=null,nt="",S(),A()},{signal:t}),document.getElementById("q-toggle-out")?.addEventListener("click",()=>{if(D=!D,D&&!e.qOut)e.qOut=o();A()},{signal:t}),document.getElementById("q-target-gib")?.addEventListener("input",(n)=>{let a=e.preflight;if(!a)return;let g=a.min_gpu_gb??8,u=a.max_gpu_gb??16,b=G(parseInt(n.target.value,10)||0,0,R);e.qTargetGib=yt(b,g,u);let x=b/R,q=x*100,h=document.getElementById("q-target-gib-fill");if(h)h.style.width=`${q.toFixed(2)}%`;let p=document.getElementById("q-target-gib-val");if(p){let v=a.min_avg_bpw!==void 0&&a.max_avg_bpw!==void 0?a.min_avg_bpw+x*(a.max_avg_bpw-a.min_avg_bpw):a.avg_bpw;p.textContent=v!==void 0?`${e.qTargetGib.toFixed(2)} GiB (~${v.toFixed(2)} bpw)`:`${e.qTargetGib.toFixed(2)} GiB`}let l=document.getElementById("q-graphs-slot");if(l&&a.speed_curve&&a.speed_curve.length>=2)l.innerHTML=J(a,s?.hardware.gpu_name||"",e.qTargetGib);let M=document.getElementById("q-hud-stats-slot");if(M&&a.speed_curve&&a.speed_curve.length>=2){let v=a.speed_curve,w=e.qTargetGib,r=P(v,w,"bpw")??a.avg_bpw,F=P(v,w,"snr_db")??a.weight_snr_db,B=P(v,w,"gain_pct")??a.uniform_mse_gain_pct,V=P(v,w,"shannon_gap_db")??a.shannon_gap_db,O=P(v,w,"tok_s")??a.est_tok_s,T=P(v,w,"step_ms")??a.draft_step_ms,L=w-(a.gpu_weights_gb??w),I={...a,gpu_weights_gb:w,runtime_vram_gb:(a.runtime_vram_gb??w)+L,est_output_gb:Math.max(0,(a.est_output_gb??w)+L),avg_bpw:r,weight_snr_db:F,uniform_mse_gain_pct:B,shannon_gap_db:V,est_tok_s:O,draft_step_ms:T};M.innerHTML=it(I,s?.hardware.vram_total_gb||0)}S()},{signal:t}),document.querySelectorAll("[data-qmode]").forEach((n)=>{n.addEventListener("click",()=>{e.qMode=n.dataset.qmode==="two_sided"?"two_sided":"one_sided",document.querySelectorAll("[data-qmode]").forEach((a)=>a.classList.toggle("active",a===n)),S()},{signal:t})}),document.querySelectorAll("[data-qalloc]").forEach((n)=>{n.addEventListener("click",()=>{let a=n.dataset.qalloc==="manual";if(a===N)return;if(N=a,!N&&s)e.qThreads=Math.max(1,s.hardware.cpu_cores||1),e.qMaxRam=Math.max(1,Math.floor((s.hardware.ram_total_gb||0)-(s.hardware.ram_used_gb||0))),e.qGpu=(s.hardware.vram_total_gb||0)-(s.hardware.vram_used_gb||0)>0,S();A()},{signal:t})}),document.getElementById("q-threads")?.addEventListener("input",(n)=>{if(!s)return;let a=Math.max(1,s.hardware.cpu_cores||1);e.qThreads=G(parseInt(n.target.value,10)||1,1,a),y("q-threads",e.qThreads,1,a,`${e.qThreads}`),S()},{signal:t}),document.getElementById("q-ram")?.addEventListener("input",(n)=>{if(!s)return;let a=Math.max(1,Math.ceil(s.hardware.ram_total_gb||1)),g=Math.max(0,Math.floor((s.hardware.ram_total_gb||0)-(s.hardware.ram_used_gb||0)));e.qMaxRam=G(parseFloat(n.target.value)||1,1,a),y("q-ram",e.qMaxRam,1,a,`${Math.round(e.qMaxRam)} GiB`,e.qMaxRam>g),S()},{signal:t}),document.getElementById("q-gpu")?.addEventListener("change",(n)=>{e.qGpu=n.target.checked,S()},{signal:t}),document.getElementById("q-out")?.addEventListener("input",()=>{S()},{signal:t}),window.addEventListener("water:preflight",f,{signal:t}),e.qSource){let n=o();if(!D)e.qOut=n;let a=qt(n);if(a!==nt&&!e.preflight)nt=a,S()}let _=async(n=!1)=>{let a=o();e.qOut=a;let g=e.qTargetGib??e.preflight?.gpu_weights_gb??null;try{await et("/api/v1/quantize/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source_path:e.qSource,output_name:a,dense_rate:e.qDense,moe_rate:e.qMoe,target_gib:g,mode:e.qMode,max_threads:e.qThreads,max_ram_gb:e.qMaxRam,gpu_offload:e.qGpu,force_unload:n})}),e.quantErr="",e.quantMsg="Pack started.",await at()}catch(u){if(u.busy&&u.lease?.state==="serving"&&!n)e.confirmModal={title:"Unload serving model",body:`Unload ${u.lease.label} from GPU to start packing?`,confirmLabel:"Unload & Pack",onConfirm:async()=>{await _(!0)}},A();else e.quantErr=u.message,A()}};document.getElementById("btn-start-quant")?.addEventListener("click",()=>_(!1),{signal:t}),document.querySelectorAll("[data-jact]").forEach((n)=>{n.addEventListener("click",async()=>{let a=n.dataset.jact,g=n.dataset.jid,u=async(b=!1)=>{try{await et(`/api/v1/jobs/${g}/${a}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({force_unload:b})}),e.quantErr="",await at()}catch(x){if(a==="resume"&&x.busy&&x.lease?.state==="serving"&&!b)e.confirmModal={title:"Unload serving model",body:`Unload ${x.lease.label} from GPU to resume packing?`,confirmLabel:"Unload & Resume",onConfirm:async()=>{await u(!0)}},A();else e.quantErr=x.message,A()}};await u(!1)},{signal:t})}),document.querySelectorAll("[data-janalyze]").forEach((n)=>{n.addEventListener("click",()=>{let a=n.dataset.janalyze||"";window.location.href=`/analyze?path=${encodeURIComponent(a)}`},{signal:t})})}
export{Mt as g,Et as h};

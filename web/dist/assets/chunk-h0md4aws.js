import{B as a,D as b,J as P,v as d,w}from"/assets/chunk-j0wyrsmd.js";function Y(l){let t=l?.pareto||[];if(t.length===0)return'<div class="muted mono">No Pareto points available.</div>';let s=680,o=280,i=62,n=28,c=20,y=42,u=s-i-n,v=o-c-y,M=Math.max(40,...t.map((e)=>e.size_gb))*1.05,T=(e)=>a.paretoLogY?Math.log10(Math.max(e,0.005)):e,L=a.paretoLogY?Math.log10(0.005):0,f=a.paretoLogY?Math.log10(0.5):Math.max(0.42,...t.map((e)=>(Number(e.kl)||0)*1.1)),r=(e)=>i+e/M*u,p=(e)=>c+v-(T(e)-L)/Math.max(f-L,0.000001)*v,k=a.paretoLogY?[0.01,0.03,0.1,0.3]:[0,0.1,0.2,0.3,0.4],B=[0,10,20,30,40],j=t.slice().sort((e,m)=>e.size_gb-m.size_gb).map((e)=>`${r(e.size_gb).toFixed(1)},${p(e.kl*0.72).toFixed(1)}`).join(" "),x=t.slice().sort((e,m)=>e.size_gb-m.size_gb),h=a.paretoHoverIdx>=0?x[a.paretoHoverIdx]:x[1]||x[0],I=[],G=x.map((e,m)=>{let R=r(e.size_gb),E=p(e.kl),_=R+8,z=E-8;if(I.some((F)=>Math.abs(F.x-_)<88&&Math.abs(F.y-z)<15))z=E+16;if(I.some((F)=>Math.abs(F.x-_)<88&&Math.abs(F.y-z)<15))_=R-92,z=E-10;I.push({x:_,y:z});let C=m===a.paretoHoverIdx;return`
        <g data-pidx="${m}" style="cursor:pointer;">
          <circle cx="${R.toFixed(1)}" cy="${E.toFixed(1)}" r="${C?6:4.5}" fill="${e.source==="live_eval"?"var(--or-positive)":"var(--or-accent)"}" />
          <text x="${_.toFixed(1)}" y="${z.toFixed(1)}" font-size="10.5" fill="var(--or-text)" font-family="var(--or-font-mono)">${d(e.name)}</text>
        </g>`}).join("");return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:10px;">
      <div style="display:flex;align-items:center;gap:8px;">
        <strong>Size vs. Matched KL Divergence</strong>
        ${w("Measures output distribution shift vs BF16 in nats (lower is better). Below 0.05 is near-lossless; above 0.25 degrades coding and math reliability.")}
      </div>
      <div style="display:flex;align-items:center;gap:14px;font-family:var(--or-font-mono);font-size:11px;">
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="p-logy" type="checkbox" ${a.paretoLogY?"checked":""} /> Log Y</label>
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="p-ideal" type="checkbox" ${a.paretoIdeal?"checked":""} /> Ideal Codec Ceiling</label>
      </div>
    </div>

    <div class="mono" style="font-size:11.5px;padding:7px 0;border-top:1px solid var(--or-border-soft);border-bottom:1px solid var(--or-border-soft);margin-bottom:12px;display:flex;gap:18px;flex-wrap:wrap;">
      <span><strong>${d(h.name)}</strong></span>
      <span>Size: ${h.size_gb.toFixed(2)} GiB</span>
      <span>KL: ${h.kl.toFixed(4)} nats</span>
      <span>Top-1: ${h.top1.toFixed(1)}%</span>
      <span class="muted">${d(h.recipe)} (${d(h.source)})</span>
    </div>

    <svg viewBox="0 0 ${s} ${o}" style="width:100%;max-width:780px;height:auto;display:block;margin-bottom:20px;">
      ${k.map((e)=>{let m=p(e);return`<line x1="${i}" y1="${m.toFixed(1)}" x2="${s-n}" y2="${m.toFixed(1)}" stroke="var(--or-border-soft)" stroke-dasharray="3 3" />
                  <text x="${i-8}" y="${(m+3).toFixed(1)}" font-size="10" text-anchor="end" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${e}</text>`}).join("")}
      ${B.map((e)=>{let m=r(e);return`<line x1="${m.toFixed(1)}" y1="${c}" x2="${m.toFixed(1)}" y2="${c+v}" stroke="var(--or-border-soft)" stroke-dasharray="3 3" />
                  <text x="${m.toFixed(1)}" y="${o-20}" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${e}G</text>`}).join("")}
      <line x1="${i}" y1="${c}" x2="${i}" y2="${c+v}" stroke="var(--or-border)" />
      <line x1="${i}" y1="${c+v}" x2="${s-n}" y2="${c+v}" stroke="var(--or-border)" />
      ${a.paretoIdeal?`<polyline fill="none" stroke="var(--or-text-muted)" stroke-width="1.2" stroke-dasharray="5 4" points="${j}" />`:""}
      <polyline fill="none" stroke="var(--or-accent)" stroke-width="1.8" points="${x.map((e)=>`${r(e.size_gb).toFixed(1)},${p(e.kl).toFixed(1)}`).join(" ")}" />
      ${G}
      <text x="${i+u/2}" y="${o-4}" font-size="10.5" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">Checkpoint Size (GiB)</text>
    </svg>

    <table class="data-table">
      <thead><tr><th>Run</th><th>Size</th><th>Matched KL</th><th>Top-1</th><th>Recipe</th><th>Source</th></tr></thead>
      <tbody>
        ${x.map((e)=>`<tr><td>${d(e.name)}</td><td>${e.size_gb.toFixed(2)} GiB</td><td>${e.kl.toFixed(4)}</td><td>${e.top1.toFixed(1)}%</td><td>${d(e.recipe)}</td><td class="muted">${d(e.source)}</td></tr>`).join("")}
      </tbody>
    </table>
  `}function q(l){let t=l?.tensors||[];if(t.length===0)return'<div class="muted mono">No tensor statistics available for this checkpoint.</div>';let s=Array.from(new Set(t.map((r)=>r.family))).sort(),o=Array.from(new Set(t.filter((r)=>r.layer>=0).map((r)=>r.layer))).sort((r,p)=>r-p),i=new Map;for(let r of t){if(r.layer<0)continue;let p=`${r.layer}:${r.family}`;if(!i.has(p))i.set(p,r)}let n=a.anatomyMetric,c=(r)=>{if(!r)return"transparent";if(n==="rate_bpw")return`rgba(201, 91, 43, ${(0.18+Math.min(1,Math.max(0,(r.rate_bpw-2)/2.5))*0.72).toFixed(2)})`;if(n==="db_above_ideal")return`rgba(201, 91, 43, ${(0.15+Math.min(1,Math.max(0,r.db_above_ideal/3))*0.8).toFixed(2)})`;return`rgba(201, 91, 43, ${(0.15+Math.min(1,Math.max(0,r.rel_mse/0.04))*0.8).toFixed(2)})`},y=14,u=18,v=96,M=22,T=v+Math.max(o.length,1)*(y+2)+12,L=M+s.length*(u+2)+12,f=a.selectedTensor;return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
      <div style="display:flex;align-items:center;gap:8px;">
        <strong>Layer × Projection Anatomy</strong>
        ${w("Inspect per-layer quantization distortion and rate allocation. Click any cell to view tensor details.")}
        <span class="mono muted" style="font-size:11px;">(${d(l.source)})</span>
      </div>
      <select id="a-metric" style="width:210px;">
        <option value="db_above_ideal" ${n==="db_above_ideal"?"selected":""}>dB above ideal codec</option>
        <option value="rate_bpw" ${n==="rate_bpw"?"selected":""}>Allocated rate (bpw)</option>
        <option value="rel_mse" ${n==="rel_mse"?"selected":""}>Relative MSE</option>
      </select>
    </div>

    <div class="heatmap-wrap">
      <div class="heatmap-grid">
        <svg width="${T}" height="${L}" style="display:block;">
          ${o.map((r,p)=>p%5===0?`<text x="${v+p*(y+2)+y/2}" y="14" font-size="9.5" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">L${r}</text>`:"").join("")}
          ${s.map((r,p)=>{let k=M+p*(u+2);return`
                <text x="${v-8}" y="${k+13}" font-size="10.5" text-anchor="end" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${d(r)}</text>
                ${o.map((B,j)=>{let x=i.get(`${B}:${r}`);if(!x)return"";let h=v+j*(y+2);return`<rect class="hm-cell" data-tkey="${d(x.name)}" x="${h}" y="${k}" width="${y}" height="${u}" fill="${c(x)}" stroke="var(--or-border-soft)" stroke-width="0.5"><title>${d(x.name)}: ${x.rate_bpw} bpw, +${x.db_above_ideal} dB</title></rect>`}).join("")}`}).join("")}
        </svg>
      </div>

      <div style="border-left:1px solid var(--or-border-soft);padding-left:20px;">
        <div class="section-head" style="margin-bottom:8px;">Tensor Inspector</div>
        ${!f?'<div class="muted mono" style="font-size:11.5px;">Click a cell in the matrix to inspect its parameters.</div>':`
          <table class="kv-table">
            <tr><th style="width:110px;">Name</th><td>${d(f.name)}</td></tr>
            <tr><th>Layer</th><td>${f.layer}</td></tr>
            <tr><th>Family</th><td>${d(f.family)}</td></tr>
            <tr><th>Rate</th><td>${f.rate_bpw} bpw</td></tr>
            <tr><th>Rel MSE</th><td>${f.rel_mse}</td></tr>
            <tr><th>Ideal MSE</th><td>${f.ideal_mse}</td></tr>
            <tr><th>Gap</th><td>+${f.db_above_ideal} dB</td></tr>
          </table>`}
      </div>
    </div>
  `}function N(l){let t=l?.bytes_by_component||{},s=Object.entries(t).filter(([,i])=>i>0).sort((i,n)=>n[1]-i[1]),o=s.reduce((i,[,n])=>i+n,0)||1;return`
    <div style="max-width:720px;">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
        <strong>Byte Budget Breakdown</strong>
        ${w("Total checkpoint storage split across routed experts, dense trunk, embeddings/PLE, and metadata.")}
      </div>
      <div style="display:flex;height:14px;width:100%;border:1px solid var(--or-border);margin-bottom:18px;">
        ${s.map(([i,n],c)=>`<div title="${d(i)}" style="width:${(n/o*100).toFixed(2)}%;background:var(--or-accent);opacity:${(1-c*0.22).toFixed(2)};"></div>`).join("")}
      </div>
      <table class="data-table">
        <thead><tr><th>Component</th><th>Size</th><th>Share</th></tr></thead>
        <tbody>
          ${s.map(([i,n])=>`<tr><td>${d(i)}</td><td>${(n/1073741824).toFixed(2)} GiB</td><td>${(n/o*100).toFixed(1)}%</td></tr>`).join("")}
        </tbody>
      </table>
    </div>
  `}function W(l){let t=l?.runtime;if(!t)return'<div class="muted mono">No runtime profile available.</div>';let s=t.breakdown||[],o=s.reduce((n,c)=>n+c.ms,0)||1,i=t.survival||[];return`
    <div class="quant-split">
      <div>
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
          <strong>Decode Kernel Latency (${o.toFixed(2)} ms CUDA)</strong>
          ${w("Per-step GPU time measured for B=8 speculative verification on this host.")}
        </div>
        <div class="mono muted" style="font-size:11px;margin-bottom:14px;">Source: ${d(t.source)} · Live: ${t.tok_s} tok/s · Step: ${t.step_ms} ms</div>
        ${s.map((n)=>`
          <div style="margin-bottom:10px;">
            <div class="mono" style="font-size:11.5px;display:flex;justify-content:space-between;"><span>${d(n.label)}</span><span>${n.ms.toFixed(2)} ms (${(n.ms/o*100).toFixed(1)}%)</span></div>
            <div class="prog-track" style="margin-top:4px;"><div class="prog-fill" style="width:${(n.ms/o*100).toFixed(1)}%;"></div></div>
          </div>`).join("")}
      </div>

      <div class="quant-right">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
          <strong>DFlash-2 Survival Curve p[1..${i.length}]</strong>
          ${w("Probability that speculative position k is accepted by the target model. Expected accepted tokens tau = 1 + sum(p_k).")}
        </div>
        <div class="mono muted" style="font-size:11px;margin-bottom:12px;">Mean tau = ${(1+i.reduce((n,c)=>n+c,0)).toFixed(3)} tok/step</div>
        <svg viewBox="0 0 380 210" style="width:100%;max-width:440px;height:auto;display:block;">
          <line x1="24" y1="175" x2="365" y2="175" stroke="var(--or-border)" />
          ${i.map((n,c)=>{let y=32+c*48,u=n*145;return`<rect x="${y}" y="${(175-u).toFixed(1)}" width="30" height="${u.toFixed(1)}" fill="var(--or-accent)" />
                      <text x="${y+15}" y="${(169-u).toFixed(1)}" font-size="10" text-anchor="middle" fill="var(--or-text)" font-family="var(--or-font-mono)">${(n*100).toFixed(0)}%</text>
                      <text x="${y+15}" y="192" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">t+${c+1}</text>`}).join("")}
        </svg>
      </div>
    </div>
  `}var A=!1,S=null,g="";function H(){let l=a.analyzeModelPath||"";if(A)return;if(a.analyzeReport&&S===l)return;A=!0,g="",S=l,P().catch((t)=>{g=t instanceof Error?t.message:"Failed to load analysis report.",b()}).finally(()=>{A=!1})}function V(){let t=(a.snap?.models||[]).filter((o)=>o.kind!=="base_bf16"&&o.has_manifest),s=a.analyzeReport;return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;margin-bottom:18px;">
      <div class="tabs" style="border-bottom:0;">
        ${["pareto","anatomy","budget","runtime"].map((o)=>`<button class="tab ${a.analyzeTab===o?"active":""}" data-atab="${o}">${o==="pareto"?"Pareto Wall":o==="anatomy"?"Layer Anatomy":o==="budget"?"Bit Allocation":"Runtime & Speculative"}</button>`).join("")}
      </div>
      <select id="a-model" style="width:280px;">
        ${t.map((o)=>`<option value="${d(o.path)}" ${o.path===a.analyzeModelPath?"selected":""}>${d(o.name)}</option>`).join("")}
      </select>
    </div>
    <div style="border-top:1px solid var(--or-border-soft);padding-top:20px;">
      ${g?`<div class="inline-msg err" style="display:flex;align-items:center;gap:12px;"><span>${d(g)}</span><button class="or-button secondary" id="a-retry">Retry</button></div>`:!s?'<div class="muted mono">Loading analysis report...</div>':a.analyzeTab==="pareto"?Y(s):a.analyzeTab==="anatomy"?q(s):a.analyzeTab==="budget"?N(s):W(s)}
    </div>
  `}function O(l){if(!a.analyzeReport&&!g)H();document.getElementById("a-retry")?.addEventListener("click",()=>{g="",S=null,H(),b()},{signal:l}),document.querySelectorAll("[data-atab]").forEach((t)=>{t.addEventListener("click",()=>{a.analyzeTab=t.dataset.atab,b()},{signal:l})}),document.getElementById("a-model")?.addEventListener("change",(t)=>{a.analyzeModelPath=t.currentTarget.value,S=null,g="",H(),b()},{signal:l}),document.getElementById("p-logy")?.addEventListener("change",(t)=>{a.paretoLogY=t.currentTarget.checked,b()},{signal:l}),document.getElementById("p-ideal")?.addEventListener("change",(t)=>{a.paretoIdeal=t.currentTarget.checked,b()},{signal:l}),document.querySelectorAll("[data-pidx]").forEach((t)=>{t.addEventListener("mouseenter",()=>{let s=parseInt(t.dataset.pidx||"-1",10);if(s===a.paretoHoverIdx)return;a.paretoHoverIdx=s,b()},{signal:l})}),document.getElementById("a-metric")?.addEventListener("change",(t)=>{a.anatomyMetric=t.currentTarget.value,b()},{signal:l}),document.querySelectorAll("[data-tkey]").forEach((t)=>{t.addEventListener("click",()=>{let s=t.dataset.tkey;a.selectedTensor=(a.analyzeReport?.tensors||[]).find((o)=>o.name===s)||null,b()},{signal:l})})}
export{V as a,O as b};

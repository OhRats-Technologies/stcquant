import{t,o,e,s,v}from"/assets/chunk-5jsb6waa.js";function N(p){let a=p?.pareto||[];if(a.length===0)return'<div class="muted mono">No Pareto points available.</div>';let c=680,r=280,d=62,i=28,m=20,b=42,g=c-d-i,h=r-m-b,S=Math.max(40,...a.map((n)=>n.size_gb))*1.05,I=(n)=>e.paretoLogY?Math.log10(Math.max(n,0.005)):n,T=e.paretoLogY?Math.log10(0.005):0,k=e.paretoLogY?Math.log10(0.5):Math.max(0.42,...a.map((n)=>(Number(n.kl)||0)*1.1)),l=(n)=>d+n/S*g,x=(n)=>m+h-(I(n)-T)/Math.max(k-T,0.000001)*h,_=e.paretoLogY?[0.01,0.03,0.1,0.3]:[0,0.1,0.2,0.3,0.4],R=[0,10,20,30,40],A=a.slice().sort((n,y)=>n.size_gb-y.size_gb).map((n)=>`${l(n.size_gb).toFixed(1)},${x(n.kl*0.72).toFixed(1)}`).join(" "),u=a.slice().sort((n,y)=>n.size_gb-y.size_gb),z=e.paretoHoverIdx>=0?u[e.paretoHoverIdx]:u[1]||u[0],H=[],Y=u.map((n,y)=>{let P=l(n.size_gb),B=x(n.kl),M=P+8,F=B-8;if(H.some((E)=>Math.abs(E.x-M)<88&&Math.abs(E.y-F)<15))F=B+16;if(H.some((E)=>Math.abs(E.x-M)<88&&Math.abs(E.y-F)<15))M=P-92,F=B-10;H.push({x:M,y:F});let q=y===e.paretoHoverIdx;return`
        <g data-pidx="${y}" style="cursor:pointer;">
          <circle cx="${P.toFixed(1)}" cy="${B.toFixed(1)}" r="${q?6:4.5}" fill="${n.source==="live_eval"?"var(--or-positive)":"var(--or-accent)"}" />
          <text x="${M.toFixed(1)}" y="${F.toFixed(1)}" font-size="10.5" fill="var(--or-text)" font-family="var(--or-font-mono)">${t(n.name)}</text>
        </g>`}).join("");return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:10px;">
      <div style="display:flex;align-items:center;gap:8px;">
        <strong>Size vs. Matched KL Divergence</strong>
        ${o("Measures output distribution shift vs BF16 in nats (lower is better). Below 0.05 is near-lossless; above 0.25 degrades coding and math reliability.")}
      </div>
      <div style="display:flex;align-items:center;gap:14px;font-family:var(--or-font-mono);font-size:11px;">
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="p-logy" type="checkbox" ${e.paretoLogY?"checked":""} /> Log Y</label>
        <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;"><input id="p-ideal" type="checkbox" ${e.paretoIdeal?"checked":""} /> Ideal Codec Ceiling</label>
      </div>
    </div>

    <div class="mono" style="font-size:11.5px;padding:7px 0;border-top:1px solid var(--or-border-soft);border-bottom:1px solid var(--or-border-soft);margin-bottom:12px;display:flex;gap:18px;flex-wrap:wrap;">
      <span><strong>${t(z.name)}</strong></span>
      <span>Size: ${z.size_gb.toFixed(2)} GiB</span>
      <span>KL: ${z.kl.toFixed(4)} nats</span>
      <span>Top-1: ${z.top1.toFixed(1)}%</span>
      <span class="muted">${t(z.recipe)} (${t(z.source)})</span>
    </div>

    <svg viewBox="0 0 ${c} ${r}" style="width:100%;max-width:780px;height:auto;display:block;margin-bottom:20px;">
      ${_.map((n)=>{let y=x(n);return`<line x1="${d}" y1="${y.toFixed(1)}" x2="${c-i}" y2="${y.toFixed(1)}" stroke="var(--or-border-soft)" stroke-dasharray="3 3" />
                  <text x="${d-8}" y="${(y+3).toFixed(1)}" font-size="10" text-anchor="end" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${n}</text>`}).join("")}
      ${R.map((n)=>{let y=l(n);return`<line x1="${y.toFixed(1)}" y1="${m}" x2="${y.toFixed(1)}" y2="${m+h}" stroke="var(--or-border-soft)" stroke-dasharray="3 3" />
                  <text x="${y.toFixed(1)}" y="${r-20}" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${n}G</text>`}).join("")}
      <line x1="${d}" y1="${m}" x2="${d}" y2="${m+h}" stroke="var(--or-border)" />
      <line x1="${d}" y1="${m+h}" x2="${c-i}" y2="${m+h}" stroke="var(--or-border)" />
      ${e.paretoIdeal?`<polyline fill="none" stroke="var(--or-text-muted)" stroke-width="1.2" stroke-dasharray="5 4" points="${A}" />`:""}
      <polyline fill="none" stroke="var(--or-accent)" stroke-width="1.8" points="${u.map((n)=>`${l(n.size_gb).toFixed(1)},${x(n.kl).toFixed(1)}`).join(" ")}" />
      ${Y}
      <text x="${d+g/2}" y="${r-4}" font-size="10.5" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">Checkpoint Size (GiB)</text>
    </svg>

    <table class="data-table">
      <thead><tr><th>Run</th><th>Size</th><th>Matched KL</th><th>Top-1</th><th>Recipe</th><th>Source</th></tr></thead>
      <tbody>
        ${u.map((n)=>`<tr><td>${t(n.name)}</td><td>${n.size_gb.toFixed(2)} GiB</td><td>${n.kl.toFixed(4)}</td><td>${n.top1.toFixed(1)}%</td><td>${t(n.recipe)}</td><td class="muted">${t(n.source)}</td></tr>`).join("")}
      </tbody>
    </table>
  `}function W(p){let a=p?.tensors||[];if(a.length===0)return'<div class="muted mono">No tensor statistics available for this checkpoint.</div>';let c=Array.from(new Set(a.map((l)=>l.family))).sort(),r=Array.from(new Set(a.filter((l)=>l.layer>=0).map((l)=>l.layer))).sort((l,x)=>l-x),d=new Map;for(let l of a){if(l.layer<0)continue;let x=`${l.layer}:${l.family}`;if(!d.has(x))d.set(x,l)}let i=e.anatomyMetric,m=(l)=>{if(!l)return"transparent";if(i==="rate_bpw")return`rgba(201, 91, 43, ${(0.18+Math.min(1,Math.max(0,(l.rate_bpw-2)/2.5))*0.72).toFixed(2)})`;if(i==="db_above_ideal")return`rgba(201, 91, 43, ${(0.15+Math.min(1,Math.max(0,l.db_above_ideal/3))*0.8).toFixed(2)})`;return`rgba(201, 91, 43, ${(0.15+Math.min(1,Math.max(0,l.rel_mse/0.04))*0.8).toFixed(2)})`},b=14,g=18,h=96,S=22,I=h+Math.max(r.length,1)*(b+2)+12,T=S+c.length*(g+2)+12,k=e.selectedTensor;return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
      <div style="display:flex;align-items:center;gap:8px;">
        <strong>Layer × Projection Anatomy</strong>
        ${o("Inspect per-layer quantization distortion and rate allocation. Click any cell to view tensor details.")}
        <span class="mono muted" style="font-size:11px;">(${t(p.source)})</span>
      </div>
      <select id="a-metric" style="width:210px;">
        <option value="db_above_ideal" ${i==="db_above_ideal"?"selected":""}>dB above ideal codec</option>
        <option value="rate_bpw" ${i==="rate_bpw"?"selected":""}>Allocated rate (bpw)</option>
        <option value="rel_mse" ${i==="rel_mse"?"selected":""}>Relative MSE</option>
      </select>
    </div>

    <div class="heatmap-wrap">
      <div class="heatmap-grid">
        <svg width="${I}" height="${T}" style="display:block;">
          ${r.map((l,x)=>x%5===0?`<text x="${h+x*(b+2)+b/2}" y="14" font-size="9.5" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">L${l}</text>`:"").join("")}
          ${c.map((l,x)=>{let _=S+x*(g+2);return`
                <text x="${h-8}" y="${_+13}" font-size="10.5" text-anchor="end" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">${t(l)}</text>
                ${r.map((R,A)=>{let u=d.get(`${R}:${l}`);if(!u)return"";let z=h+A*(b+2);return`<rect class="hm-cell" data-tkey="${t(u.name)}" x="${z}" y="${_}" width="${b}" height="${g}" fill="${m(u)}" stroke="var(--or-border-soft)" stroke-width="0.5"><title>${t(u.name)}: ${u.rate_bpw} bpw, +${u.db_above_ideal} dB</title></rect>`}).join("")}`}).join("")}
        </svg>
      </div>

      <div style="border-left:1px solid var(--or-border-soft);padding-left:20px;">
        <div class="section-head" style="margin-bottom:8px;">Tensor Inspector</div>
        ${!k?'<div class="muted mono" style="font-size:11.5px;">Click a cell in the matrix to inspect its parameters.</div>':`
          <table class="kv-table">
            <tr><th style="width:110px;">Name</th><td>${t(k.name)}</td></tr>
            <tr><th>Layer</th><td>${k.layer}</td></tr>
            <tr><th>Family</th><td>${t(k.family)}</td></tr>
            <tr><th>Rate</th><td>${k.rate_bpw} bpw</td></tr>
            <tr><th>Rel MSE</th><td>${k.rel_mse}</td></tr>
            <tr><th>Ideal MSE</th><td>${k.ideal_mse}</td></tr>
            <tr><th>Gap</th><td>+${k.db_above_ideal} dB</td></tr>
          </table>`}
      </div>
    </div>
  `}function D(p){let a=p?.bytes_by_component||{},c=Object.entries(a).filter(([,d])=>d>0).sort((d,i)=>i[1]-d[1]),r=c.reduce((d,[,i])=>d+i,0)||1;return`
    <div style="max-width:720px;">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
        <strong>Byte Budget Breakdown</strong>
        ${o("Total checkpoint storage split across routed experts, dense trunk, embeddings/PLE, and metadata.")}
      </div>
      <div style="display:flex;height:14px;width:100%;border:1px solid var(--or-border);margin-bottom:18px;">
        ${c.map(([d,i],m)=>`<div title="${t(d)}" style="width:${(i/r*100).toFixed(2)}%;background:var(--or-accent);opacity:${(1-m*0.22).toFixed(2)};"></div>`).join("")}
      </div>
      <table class="data-table">
        <thead><tr><th>Component</th><th>Size</th><th>Share</th></tr></thead>
        <tbody>
          ${c.map(([d,i])=>`<tr><td>${t(d)}</td><td>${(i/1073741824).toFixed(2)} GiB</td><td>${(i/r*100).toFixed(1)}%</td></tr>`).join("")}
        </tbody>
      </table>
    </div>
  `}function K(p){let a=p?.runtime;if(!a)return'<div class="muted mono">No runtime profile available.</div>';let c=a.breakdown||[],r=c.reduce((i,m)=>i+m.ms,0)||1,d=a.survival||[];return`
    <div class="quant-split">
      <div>
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
          <strong>Decode Kernel Latency (${r.toFixed(2)} ms CUDA)</strong>
          ${o("Per-step GPU time measured for B=8 speculative verification on this host.")}
        </div>
        <div class="mono muted" style="font-size:11px;margin-bottom:14px;">Source: ${t(a.source)} · Live: ${a.tok_s} tok/s · Step: ${a.step_ms} ms</div>
        ${c.map((i)=>`
          <div style="margin-bottom:10px;">
            <div class="mono" style="font-size:11.5px;display:flex;justify-content:space-between;"><span>${t(i.label)}</span><span>${i.ms.toFixed(2)} ms (${(i.ms/r*100).toFixed(1)}%)</span></div>
            <div class="prog-track" style="margin-top:4px;"><div class="prog-fill" style="width:${(i.ms/r*100).toFixed(1)}%;"></div></div>
          </div>`).join("")}
      </div>

      <div class="quant-right">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">
          <strong>DFlash-2 Survival Curve p[1..${d.length}]</strong>
          ${o("Probability that speculative position k is accepted by the target model. Expected accepted tokens tau = 1 + sum(p_k).")}
        </div>
        <div class="mono muted" style="font-size:11px;margin-bottom:12px;">Mean tau = ${(1+d.reduce((i,m)=>i+m,0)).toFixed(3)} tok/step</div>
        <svg viewBox="0 0 380 210" style="width:100%;max-width:440px;height:auto;display:block;">
          <line x1="24" y1="175" x2="365" y2="175" stroke="var(--or-border)" />
          ${d.map((i,m)=>{let b=32+m*48,g=i*145;return`<rect x="${b}" y="${(175-g).toFixed(1)}" width="30" height="${g.toFixed(1)}" fill="var(--or-accent)" />
                      <text x="${b+15}" y="${(169-g).toFixed(1)}" font-size="10" text-anchor="middle" fill="var(--or-text)" font-family="var(--or-font-mono)">${(i*100).toFixed(0)}%</text>
                      <text x="${b+15}" y="192" font-size="10" text-anchor="middle" fill="var(--or-text-muted)" font-family="var(--or-font-mono)">t+${m+1}</text>`}).join("")}
        </svg>
      </div>
    </div>
  `}var G=!1,j=null,w="";function C(){let p=e.analyzeModelPath||"";if(G)return;if(e.analyzeReport&&j===p)return;G=!0,w="",j=p,v().catch((a)=>{w=a instanceof Error?a.message:"Failed to load analysis report.",s()}).finally(()=>{G=!1})}function f(){let a=(e.snap?.models||[]).filter((r)=>r.kind!=="base_bf16"&&r.has_manifest),c=e.analyzeReport;return`
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;margin-bottom:18px;">
      <div class="tabs" style="border-bottom:0;">
        ${["pareto","anatomy","budget","runtime"].map((r)=>`<button class="tab ${e.analyzeTab===r?"active":""}" data-atab="${r}">${r==="pareto"?"Pareto Wall":r==="anatomy"?"Layer Anatomy":r==="budget"?"Bit Allocation":"Runtime & Speculative"}</button>`).join("")}
      </div>
      <select id="a-model" style="width:280px;">
        ${a.map((r)=>`<option value="${t(r.path)}" ${r.path===e.analyzeModelPath?"selected":""}>${t(r.name)}</option>`).join("")}
      </select>
    </div>
    <div style="border-top:1px solid var(--or-border-soft);padding-top:20px;">
      ${w?`<div class="inline-msg err" style="display:flex;align-items:center;gap:12px;"><span>${t(w)}</span><button class="or-button secondary" id="a-retry">Retry</button></div>`:!c?'<div class="muted mono">Loading analysis report...</div>':e.analyzeTab==="pareto"?N(c):e.analyzeTab==="anatomy"?W(c):e.analyzeTab==="budget"?D(c):K(c)}
    </div>
  `}function L(p){if(!e.analyzeReport&&!w)C();document.getElementById("a-retry")?.addEventListener("click",()=>{w="",j=null,C(),s()},{signal:p}),document.querySelectorAll("[data-atab]").forEach((a)=>{a.addEventListener("click",()=>{e.analyzeTab=a.dataset.atab,s()},{signal:p})}),document.getElementById("a-model")?.addEventListener("change",(a)=>{e.analyzeModelPath=a.currentTarget.value,j=null,w="",C(),s()},{signal:p}),document.getElementById("p-logy")?.addEventListener("change",(a)=>{e.paretoLogY=a.currentTarget.checked,s()},{signal:p}),document.getElementById("p-ideal")?.addEventListener("change",(a)=>{e.paretoIdeal=a.currentTarget.checked,s()},{signal:p}),document.querySelectorAll("[data-pidx]").forEach((a)=>{a.addEventListener("mouseenter",()=>{let c=parseInt(a.dataset.pidx||"-1",10);if(c===e.paretoHoverIdx)return;e.paretoHoverIdx=c,s()},{signal:p})}),document.getElementById("a-metric")?.addEventListener("change",(a)=>{e.anatomyMetric=a.currentTarget.value,s()},{signal:p}),document.querySelectorAll("[data-tkey]").forEach((a)=>{a.addEventListener("click",()=>{let c=a.dataset.tkey;e.selectedTensor=(e.analyzeReport?.tensors||[]).find((r)=>r.name===c)||null,s()},{signal:p})})}
export{f,L};

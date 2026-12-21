import{t,e,s,a,n,g,q,c,u,T}from"/assets/chunk-5k99xwht.js";function _(p,m,o){let i=p.trim();if(!i)return"";if(/^https?:\/\//i.test(i))return i;if(i.startsWith("#"))return i;if(!m)return i;let d=i.replace(/^\.\//,"").replace(/^\//,"");return`https://huggingface.co/${m}/${o?"resolve":"blob"}/main/${d}`}function w(p,m){let o=[],i=(r)=>{let v=o.length;return o.push(r),`\x00${v}\x00`},d=p;return d=d.replace(/`([^`]+)`/g,(r,v)=>i(`<code>${t(v)}</code>`)),d=d.replace(/\[!\[([^\]]*)\]\(([^)]+)\)\]\(([^)]+)\)/g,(r,v,b,f)=>{let l=_(b,m,!0),h=_(f,m,!1);return i(`<a class="md-badge-link" href="${t(h)}" target="_blank" rel="noopener noreferrer"><img class="md-badge-img" src="${t(l)}" alt="${t(v)}" loading="lazy" /></a>`)}),d=d.replace(/!\[([^\]]*)\]\(([^)]+)\)/g,(r,v,b)=>{let f=_(b,m,!0);return i(`<img class="md-img" src="${t(f)}" alt="${t(v)}" loading="lazy" />`)}),d=d.replace(/\[([^\]]+)\]\(([^)]+)\)/g,(r,v,b)=>{let f=_(b,m,!1);return i(`<a href="${t(f)}" target="_blank" rel="noopener noreferrer">${t(v)}</a>`)}),d=t(d),d=d.replace(/\*\*\*([^*]+)\*\*\*/g,"<strong><em>$1</em></strong>"),d=d.replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>"),d=d.replace(/\*([^*]+)\*/g,"<em>$1</em>"),d.replace(/\u0000(\d+)\u0000/g,(r,v)=>o[Number(v)]||"")}function L(p){return/^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(p)}function S(p){let m=p.trim();if(m.startsWith("|"))m=m.slice(1);if(m.endsWith("|"))m=m.slice(0,-1);return m.split("|").map((o)=>o.trim())}function B(p,m=""){let i=p.replace(/<div[^>]*>/gi,`
`).replace(/<\/div>/gi,`
`).replace(/<p[^>]*>/gi,`
`).replace(/<\/p>/gi,`
`).replace(/<br\s*\/?>/gi,`
`).split(/\r?\n/),d=[],r=0;while(r<i.length){let b=i[r].trim();if(!b){r++;continue}if(b.startsWith("```")){let h=b.slice(3).trim(),y=[];r++;while(r<i.length&&!i[r].trim().startsWith("```"))y.push(i[r]),r++;if(r<i.length)r++;d.push(`<pre class="md-pre"${h?` data-lang="${t(h)}"`:""}><code>${t(y.join(`
`))}</code></pre>`);continue}if(/^([-*_])\1{2,}$/.test(b)){d.push('<hr class="md-hr" />'),r++;continue}let f=b.match(/^(#{1,4})\s+(.+)$/);if(f){let h=f[1].length;d.push(`<h${h} class="md-h${h}">${w(f[2],m)}</h${h}>`),r++;continue}if(b.includes("|")&&r+1<i.length&&L(i[r+1])){let h=S(i[r]);r+=2;let y=[];while(r<i.length&&i[r].trim().includes("|")&&i[r].trim()!=="")y.push(S(i[r])),r++;let x=`<thead><tr>${h.map((k)=>`<th>${w(k,m)}</th>`).join("")}</tr></thead>`,M=`<tbody>${y.map((k)=>`<tr>${k.map((D)=>`<td>${w(D,m)}</td>`).join("")}</tr>`).join("")}</tbody>`;d.push(`<div class="md-table-wrap"><table class="md-table">${x}${M}</table></div>`);continue}if(b.startsWith(">")){let h=[];while(r<i.length&&i[r].trim().startsWith(">"))h.push(i[r].trim().replace(/^>\s?/,"")),r++;d.push(`<blockquote class="md-quote">${w(h.join(" "),m)}</blockquote>`);continue}if(/^[-*+]\s+/.test(b)){let h=[];while(r<i.length&&/^[-*+]\s+/.test(i[r].trim()))h.push(`<li>${w(i[r].trim().replace(/^[-*+]\s+/,""),m)}</li>`),r++;d.push(`<ul class="md-list">${h.join("")}</ul>`);continue}if(/^\d+\.\s+/.test(b)){let h=[];while(r<i.length&&/^\d+\.\s+/.test(i[r].trim()))h.push(`<li>${w(i[r].trim().replace(/^\d+\.\s+/,""),m)}</li>`),r++;d.push(`<ol class="md-list">${h.join("")}</ol>`);continue}if(/^\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)$/.test(b)){let h=[];while(r<i.length&&/^\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)$/.test(i[r].trim()))h.push(w(i[r].trim(),m)),r++;d.push(`<div class="md-badges">${h.join("")}</div>`);continue}let l=[];while(r<i.length&&i[r].trim()!==""&&!i[r].trim().startsWith("#")&&!i[r].trim().startsWith("```")&&!i[r].trim().startsWith(">")&&!/^[-*+]\s+/.test(i[r].trim())&&!/^\d+\.\s+/.test(i[r].trim())&&!/^([-*_])\1{2,}$/.test(i[r].trim())){if(i[r].trim().includes("|")&&r+1<i.length&&L(i[r+1]))break;l.push(i[r].trim()),r++}if(l.length>0)d.push(`<p class="md-p">${w(l.join(" "),m)}</p>`)}return`<div class="md-body">${d.join("")}</div>`}function R(){return(e.snap?.jobs||[]).filter((m)=>m.kind==="download"&&(m.status==="running"||m.status==="queued"))}function A(p,m){let o=`Download ${p}${m?"/"+m:""}`;return R().find((i)=>i.title===o)}function H(p,m){let o=e.snap?.models||[],i=p.toLowerCase(),d=m.toLowerCase();return o.some((r)=>{let v=r.name.toLowerCase();return v===i||d&&v===d})}function z(){let p=R();if(p.length===0)return"";return`
    <div class="dl-active-bar">
      ${p.map((m)=>`
        <div class="dl-active-item">
          <div class="dl-active-head">
            <span class="mono" style="font-size:11.5px;font-weight:600;">${t(m.title)}</span>
            <span class="mono muted" style="font-size:11px;">${Math.round((m.progress||0)*100)}% | ${t(m.message||"Downloading...")}</span>
          </div>
          <div class="prog-track"><div class="prog-fill" style="width:${Math.round((m.progress||0)*100)}%"></div></div>
        </div>`).join("")}
    </div>
  `}function j(){let p=e.snap,m=e.modelSearch.trim().toLowerCase(),o=p.models.filter((l)=>{if(e.modelFilter!=="all"&&l.kind!==e.modelFilter)return!1;if(m&&!`${l.name} ${l.arch||""} ${l.model_type} ${l.path}`.toLowerCase().includes(m))return!1;return!0}),i=o.find((l)=>l.id===e.selectedModelId)||o[0]||null;if(i)e.selectedModelId=i.id;let d=p.models.filter((l)=>l.kind==="water_drafter"),r=i&&p.lease.state==="serving"&&p.lease.model_id===i.id,v=(l)=>l.is_partial?"warn":l.fits_vram==="fits"?"ok":l.fits_vram==="tight"?"warn":l.fits_vram==="exceeds"?"err":"",b=(l)=>{if(l.kind==="base_bf16")return"BF16 source (packable)";if(l.is_partial)return"Partial checkpoint (resumable)";if(l.fits_vram==="fits")return`Fits VRAM (${l.size_gb.toFixed(1)} / ${p.hardware.vram_total_gb.toFixed(0)} GiB)`;if(l.fits_vram==="tight")return`Tight fit (${l.size_gb.toFixed(1)} / ${p.hardware.vram_total_gb.toFixed(0)} GiB)`;return`Exceeds VRAM (${l.size_gb.toFixed(1)} / ${p.hardware.vram_total_gb.toFixed(0)} GiB)`},f=(l)=>{let h=p.hardware.vram_total_gb||0;if(h<=0)return"";let y=Math.min(100,l.size_gb/h*100);return`<span class="m-fit-bar" aria-hidden="true"><span class="m-fit-fill ${l.size_gb>h?"err":l.fits_vram==="tight"?"warn":"ok"}" style="width:${y.toFixed(1)}%;"></span></span>`};return`
    <div class="subtoolbar">
      <div class="seg-group" role="group" aria-label="Model category">
        ${["all","water_quant","water_drafter","base_bf16"].map((l)=>`<button class="seg-btn ${e.modelFilter===l?"active":""}" data-mfilter="${l}">${l==="all"?"All":l==="water_quant"?"Water Quants":l==="water_drafter"?"Drafters":"Base BF16"}</button>`).join("")}
      </div>
      <div class="toolbar-actions">
        <input id="m-search" type="search" value="${t(e.modelSearch)}" placeholder="Filter local models..." class="toolbar-search" />
        <button class="text-action" id="btn-open-dl">Custom URL</button>
        <button class="text-action" id="btn-rescan">Rescan</button>
      </div>
    </div>

    ${z()}

    <div class="models-split">
      <div class="models-list">
        ${o.length===0?'<div style="padding:24px 16px;" class="muted mono">No matching models on device. Switch to OhRats Hub to download Water quants.</div>':o.map((l)=>`
          <button class="model-row ${i?.id===l.id?"active":""}" data-mid="${t(l.id)}">
            ${u(l,"md")}
            <span class="model-row-text">
              <span class="model-row-name">${t(l.name)}</span>
              <span class="model-row-sub">${t(l.arch||l.model_type)} | ${t(l.rate_summary||"")}</span>
              ${f(l)}
            </span>
            <span class="model-row-size">
              <span class="nowrap">${l.size_gb.toFixed(1)} GiB</span>
              <span class="dot ${v(l)}"></span>
            </span>
          </button>`).join("")}
      </div>

      <div class="model-detail">
        <div class="detail-inner detail-wide">
          ${!i?'<div class="muted mono">Select a model to inspect details.</div>':`
            <div class="detail-header detail-chassis">
              <div style="display:flex;align-items:center;gap:16px;min-width:0;">
                ${u(i,"lg")}
                <div style="min-width:0;">
                  <h2 class="detail-title">${t(i.name)}</h2>
                  <div class="mono muted" style="font-size:12px;margin-top:3px;">${t(b(i))} | ${i.params_b??"?"}B | ${i.n_shards??0} shards</div>
                </div>
              </div>
              <div class="detail-action-dock">
                ${i.kind==="base_bf16"?`<button class="or-button" id="btn-send-quant" data-path="${t(i.path)}" data-name="${t(i.name)}">Quantize</button>`:i.is_partial?`<button class="or-button" id="btn-resume-partial" data-name="${t(i.name)}">Resume Pack</button>`:i.kind==="water_quant"?r?'<button class="or-button danger" id="btn-stop-serve">Stop Serving</button>':`<button class="or-button" id="btn-start-serve" data-mid="${t(i.id)}">Serve</button>`:""}
                ${i.has_manifest?`<button class="or-button secondary" id="btn-open-analyze" data-path="${t(i.path)}">Analyze</button>`:""}
              </div>
            </div>

            ${e.modelErr?`<div class="inline-msg err" style="margin-top:10px;">${t(e.modelErr)}</div>`:""}
            ${e.modelMsg?`<div class="inline-msg ok" style="margin-top:10px;">${t(e.modelMsg)}</div>`:""}

            ${i.kind==="water_quant"&&!i.is_partial?`
              <div class="section m-drafter-bay">
                <div class="field" style="max-width:480px;">
                  <label for="m-drafter">Speculative Drafter (DFlash-2)</label>
                  <select id="m-drafter">
                    <option value="">None (target only)</option>
                    ${d.map((l)=>{let h=!e.selectedDrafterId&&i.compatible_drafter===l.name,y=e.selectedDrafterId===l.id||h;return`<option value="${t(l.id)}" ${y?"selected":""}>${t(l.name)} (${l.size_gb.toFixed(2)} GiB)</option>`}).join("")}
                  </select>
                </div>
                ${r?`<div class="mono" style="font-size:11.5px;">OpenAI endpoint active at <code>http://${t(p.settings.host)}:${p.settings.port}/v1/chat/completions</code></div>`:""}
              </div>`:""}

            <div class="section">
              <div class="section-head">
                <span class="mono" style="letter-spacing:0.08em;text-transform:uppercase;font-size:11px;color:var(--or-text-muted);">Specifications</span>
              </div>
              <div class="spec-grid">
                <div class="spec-cell">
                  <span class="spec-k mono">ARCHITECTURE</span>
                  <strong class="spec-v">${t(i.arch||i.model_type)}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">FORMAT</span>
                  <strong class="spec-v">${t(i.rate_summary||i.kind)}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">DISK FOOTPRINT</span>
                  <strong class="spec-v mono">${i.size_gb.toFixed(2)} GiB <span class="muted">(${i.n_shards??0} shards)</span></strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">MANIFEST</span>
                  <strong class="spec-v mono">${i.has_manifest?"trellis2d_manifest.json":i.is_partial?"trellis2d_manifest.partial.json":"BF16 source"}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">PACK REPORT</span>
                  <strong class="spec-v mono">${i.has_pack_report?"pack_report.json":"Derived"}</strong>
                </div>
                <div class="spec-cell spec-cell-wide">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
                    <span class="spec-k mono">LOCATION</span>
                    <button class="text-action" id="btn-copy-path" data-copy="${t(i.path)}">Copy</button>
                  </div>
                  <strong class="spec-v mono" style="word-break:break-all;font-size:11.5px;">${t(i.path)}</strong>
                </div>
              </div>
            </div>
          `}
        </div>
      </div>
    </div>
  `}function O(){let p=e.snap,m=p.hardware.vram_total_gb||0,o=e.hubDetail,i=(d,r)=>{if(r==="base_bf16"||m<=0)return"";if(d+1.5<=m)return"ok";if(d<=m)return"warn";return"err"};return`
    <div class="subtoolbar">
      <div class="seg-group" role="group" aria-label="Hub scope">
        <button class="seg-btn ${e.hubAuthor==="OhRats"?"active":""}" data-hub-author="OhRats">OhRats Water Quants</button>
        <button class="seg-btn ${e.hubAuthor==="all"?"active":""}" data-hub-author="all">All Hugging Face</button>
      </div>
      <div class="toolbar-actions">
        <input id="hub-search" type="search" value="${t(e.hubQuery)}" placeholder="Search OhRats or org/repo..." class="toolbar-search wide" />
        <button class="text-action" id="btn-hub-refresh">Refresh</button>
      </div>
    </div>

    ${z()}

    <div class="models-split hub-mode">
      <div class="models-list">
        ${e.hubError?`<div style="padding:20px 16px;" class="inline-msg err">${t(e.hubError)}</div>`:e.hubLoading&&e.hubModels.length===0?'<div style="padding:24px 16px;" class="muted mono">Fetching OhRats Hub...</div>':e.hubModels.length===0?'<div style="padding:24px 16px;" class="muted mono">No matching repositories found.</div>':e.hubModels.map((d)=>`
          <button class="model-row ${e.hubSelectedId===d.id?"active":""}" data-hub-repo="${t(d.id)}">
            ${T(`${d.name} ${d.author}`,d.is_ohrats?"water_quant":void 0,"md",d.author)}
            <span class="model-row-text">
              <span class="model-row-name">${t(d.name)}</span>
              <span class="model-row-sub">${t(d.author)}${d.likes?` | ${d.likes} likes`:""}${d.downloads?` | ${d.downloads.toLocaleString()} dl`:""}</span>
            </span>
            <span class="model-row-size">
              ${d.is_ohrats?'<span class="hub-badge">WATER</span>':""}
            </span>
          </button>`).join("")}
      </div>

      ${e.hubDetailError?`<div class="model-detail"><div class="inline-msg err">${t(e.hubDetailError)}</div></div>`:e.hubDetailLoading&&(!o||o.repo.id!==e.hubSelectedId)?'<div class="model-detail"><div class="muted mono">Inspecting repository...</div></div>':!o?'<div class="model-detail"><div class="muted mono">Select a repository from the list to inspect README and downloadable checkpoints.</div></div>':`
        <div class="hub-detail-grid">
          <div class="hub-readme-pane">
            <div class="detail-header">
              <div style="display:flex;align-items:center;gap:14px;min-width:0;">
                ${T(`${o.repo.name} ${o.repo.author}`,o.repo.is_ohrats?"water_quant":void 0,"lg",o.repo.author)}
                <div style="min-width:0;">
                  <h2 style="font-size:18px;font-weight:700;letter-spacing:-0.015em;word-break:break-word;">${t(o.repo.name)}</h2>
                  <div class="mono muted" style="font-size:11.5px;margin-top:2px;">
                    ${t(o.repo.author)} | ${o.variants.length} ${o.variants.length===1?"checkpoint":"checkpoints"}
                    ${o.repo.likes?` | ${o.repo.likes} likes`:""}
                  </div>
                </div>
              </div>
              <div style="display:flex;gap:8px;flex-shrink:0;">
                <a class="or-button secondary sm" href="${t(o.url)}" target="_blank" rel="noopener noreferrer">Hugging Face</a>
              </div>
            </div>

            ${e.modelErr?`<div class="inline-msg err" style="margin-top:12px;">${t(e.modelErr)}</div>`:""}
            ${e.modelMsg?`<div class="inline-msg ok" style="margin-top:12px;">${t(e.modelMsg)}</div>`:""}

            ${o.readme_excerpt?`<div class="hub-readme-content">${B(o.readme_excerpt,o.repo.id)}</div>`:'<div class="muted mono" style="padding-top:18px;">No README.md found in this repository.</div>'}
          </div>

          <aside class="hub-checkpoints-pane">
            <div class="hub-checkpoints-head">
              <span>Checkpoints</span>
              <span class="mono muted" style="font-size:10.5px;">${t(p.settings.output_dir)}</span>
            </div>
            ${o.variants.length===0?'<div style="padding:16px;" class="inline-msg warn">No safetensors checkpoints found.</div>':`
              <div class="hub-variant-list">
                ${o.variants.map((d)=>{let r=A(o.repo.id,d.subdir),v=H(d.local_name,d.subdir),b=i(d.size_gb,d.kind);return`
                  <div class="hub-variant-row">
                    <div class="hub-variant-info">
                      <div class="hub-variant-title">
                        <span class="mono" style="font-weight:600;">${t(d.label)}</span>
                        ${d.has_manifest?'<span class="hub-badge ready">SERVABLE</span>':`<span class="hub-badge">${t(d.format)}</span>`}
                      </div>
                      <div class="mono muted" style="font-size:11px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                        ${b?`<span class="dot ${b}"></span>`:""}
                        <span>${d.size_gb.toFixed(2)} GiB</span>
                        <span>|</span>
                        <span>${d.n_shards} ${d.n_shards===1?"shard":"shards"}</span>
                      </div>
                      ${r?`<div class="prog-track" style="margin-top:6px;"><div class="prog-fill" style="width:${Math.round((r.progress||0)*100)}%"></div></div>
                             <div class="mono muted" style="font-size:10.5px;margin-top:3px;">${Math.round((r.progress||0)*100)}% | ${t(r.message||"")}</div>`:""}
                    </div>
                    <div class="hub-variant-action">
                      ${r?'<span class="mono muted" style="font-size:10.5px;">Downloading</span>':v?'<span class="srv-badge loaded">INSTALLED</span>':`<button class="or-button sm" data-hub-dl-repo="${t(o.repo.id)}" data-hub-dl-sub="${t(d.subdir)}">Download</button>`}
                    </div>
                  </div>`}).join("")}
              </div>`}
          </aside>
        </div>`}
    </div>
  `}function F(){let p=e.snap;if(!p)return'<div style="padding:24px;" class="muted mono">Loading models...</div>';return`
    <div class="toolbar">
      <div class="tabs" style="border-bottom:0;">
        <button class="tab ${e.modelsTab==="local"?"active":""}" data-mtab="local">On Device (${p.models.length})</button>
        <button class="tab ${e.modelsTab==="hub"?"active":""}" data-mtab="hub">OhRats Hub</button>
      </div>
    </div>
    ${e.modelsTab==="hub"?O():j()}
  `}var E=null;function I(p){document.querySelectorAll("[data-mtab]").forEach((o)=>{o.addEventListener("click",()=>{let i=o.dataset.mtab;if(e.modelsTab=i,e.modelErr="",e.modelMsg="",i==="hub"&&!e.hubLoaded&&!e.hubLoading)g(!1).catch(()=>{});s()},{signal:p})}),document.querySelectorAll("[data-mfilter]").forEach((o)=>{o.addEventListener("click",()=>{e.modelFilter=o.dataset.mfilter,s()},{signal:p})}),document.getElementById("m-search")?.addEventListener("input",(o)=>{e.modelSearch=o.currentTarget.value,s()},{signal:p}),document.querySelectorAll("[data-mid]").forEach((o)=>{o.addEventListener("click",()=>{e.selectedModelId=o.dataset.mid||null,e.selectedDrafterId="",e.modelErr="",e.modelMsg="",s()},{signal:p})}),document.getElementById("m-drafter")?.addEventListener("change",(o)=>{e.selectedDrafterId=o.currentTarget.value},{signal:p}),document.getElementById("btn-rescan")?.addEventListener("click",()=>{n(!0).catch(()=>{})},{signal:p}),document.getElementById("btn-open-dl")?.addEventListener("click",()=>{e.showDownloadModal=!0,s()},{signal:p}),document.getElementById("btn-copy-path")?.addEventListener("click",(o)=>{let i=o.currentTarget.dataset.copy||"";navigator.clipboard?.writeText(i).catch(()=>{}),e.modelMsg="Copied path.",s()},{signal:p}),document.getElementById("btn-send-quant")?.addEventListener("click",(o)=>{let i=o.currentTarget,d=new URLSearchParams({source:i.dataset.path||"",name:i.dataset.name||""});c(),window.location.href=`/quantize?${d.toString()}`},{signal:p}),document.getElementById("btn-resume-partial")?.addEventListener("click",()=>{c(),window.location.href="/quantize"},{signal:p}),document.getElementById("btn-open-analyze")?.addEventListener("click",(o)=>{let i=o.currentTarget.dataset.path||"";c(),window.location.href=`/analyze?path=${encodeURIComponent(i)}`},{signal:p});let m=async(o,i=!1)=>{let d=document.getElementById("m-drafter"),r=d?d.value:e.selectedDrafterId;try{await a("/api/v1/serve/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:o,drafter_id:r||void 0,force_unload:i})}),e.modelErr="",e.modelMsg="Starting serving daemon...",await n()}catch(v){if(v.busy&&v.lease?.state==="serving"&&!i)e.confirmModal={title:"Switch active model",body:`Unload ${v.lease.label} from GPU and load the selected model?`,confirmLabel:"Unload & Serve",onConfirm:async()=>{await m(o,!0)}},s();else e.modelErr=v.message,s()}};document.getElementById("btn-start-serve")?.addEventListener("click",(o)=>{let i=o.currentTarget.dataset.mid||"";m(i,!1)},{signal:p}),document.getElementById("btn-stop-serve")?.addEventListener("click",async()=>{try{await a("/api/v1/serve/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),e.modelMsg="Stopped serving.",await n()}catch(o){e.modelErr=o.message,s()}},{signal:p}),document.querySelectorAll("[data-hub-author]").forEach((o)=>{o.addEventListener("click",()=>{e.hubAuthor=o.dataset.hubAuthor,g(!1).catch(()=>{})},{signal:p})}),document.getElementById("hub-search")?.addEventListener("input",(o)=>{if(e.hubQuery=o.currentTarget.value,E!==null)window.clearTimeout(E);E=window.setTimeout(()=>{g(!1).catch(()=>{})},280)},{signal:p}),document.getElementById("hub-search")?.addEventListener("keydown",(o)=>{if(o.key==="Enter"){if(E!==null)window.clearTimeout(E);g(!0).catch(()=>{})}},{signal:p}),document.getElementById("btn-hub-refresh")?.addEventListener("click",()=>{g(!0).catch(()=>{})},{signal:p}),document.querySelectorAll("[data-hub-repo]").forEach((o)=>{o.addEventListener("click",()=>{let i=o.dataset.hubRepo||"";if(i)q(i,!1).catch(()=>{})},{signal:p})}),document.querySelectorAll("[data-hub-dl-repo]").forEach((o)=>{o.addEventListener("click",async()=>{let i=o.dataset.hubDlRepo||"",d=o.dataset.hubDlSub||"",r=e.snap?.settings.output_dir||"";try{await a("/api/v1/models/download",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({repo_id:i,subdir:d,target_dir:r})}),e.modelErr="",e.modelMsg=`Downloading ${i}${d?"/"+d:""}...`,await n()}catch(v){e.modelErr=v.message,s()}},{signal:p})})}
export{F,I};

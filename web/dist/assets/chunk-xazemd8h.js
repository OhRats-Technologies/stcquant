import{q as k,r as x}from"/assets/chunk-7m97rrwb.js";import{B as n,D as m,F as w,G as f,H as v,I as R,N as E,v as r}from"/assets/chunk-j0wyrsmd.js";function y(o,d,e){let t=o.trim();if(!t)return"";if(/^https?:\/\//i.test(t))return t;if(t.startsWith("#"))return t;if(!d)return t;let a=t.replace(/^\.\//,"").replace(/^\//,"");return`https://huggingface.co/${d}/${e?"resolve":"blob"}/main/${a}`}function g(o,d){let e=[],t=(s)=>{let c=e.length;return e.push(s),`\x00${c}\x00`},a=o;return a=a.replace(/`([^`]+)`/g,(s,c)=>t(`<code>${r(c)}</code>`)),a=a.replace(/\[!\[([^\]]*)\]\(([^)]+)\)\]\(([^)]+)\)/g,(s,c,u,p)=>{let i=y(u,d,!0),l=y(p,d,!1);return t(`<a class="md-badge-link" href="${r(l)}" target="_blank" rel="noopener noreferrer"><img class="md-badge-img" src="${r(i)}" alt="${r(c)}" loading="lazy" /></a>`)}),a=a.replace(/!\[([^\]]*)\]\(([^)]+)\)/g,(s,c,u)=>{let p=y(u,d,!0);return t(`<img class="md-img" src="${r(p)}" alt="${r(c)}" loading="lazy" />`)}),a=a.replace(/\[([^\]]+)\]\(([^)]+)\)/g,(s,c,u)=>{let p=y(u,d,!1);return t(`<a href="${r(p)}" target="_blank" rel="noopener noreferrer">${r(c)}</a>`)}),a=r(a),a=a.replace(/\*\*\*([^*]+)\*\*\*/g,"<strong><em>$1</em></strong>"),a=a.replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>"),a=a.replace(/\*([^*]+)\*/g,"<em>$1</em>"),a.replace(/\u0000(\d+)\u0000/g,(s,c)=>e[Number(c)]||"")}function T(o){return/^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(o)}function S(o){let d=o.trim();if(d.startsWith("|"))d=d.slice(1);if(d.endsWith("|"))d=d.slice(0,-1);return d.split("|").map((e)=>e.trim())}function B(o,d=""){let t=o.replace(/<div[^>]*>/gi,`
`).replace(/<\/div>/gi,`
`).replace(/<p[^>]*>/gi,`
`).replace(/<\/p>/gi,`
`).replace(/<br\s*\/?>/gi,`
`).split(/\r?\n/),a=[],s=0;while(s<t.length){let u=t[s].trim();if(!u){s++;continue}if(u.startsWith("```")){let l=u.slice(3).trim(),h=[];s++;while(s<t.length&&!t[s].trim().startsWith("```"))h.push(t[s]),s++;if(s<t.length)s++;a.push(`<pre class="md-pre"${l?` data-lang="${r(l)}"`:""}><code>${r(h.join(`
`))}</code></pre>`);continue}if(/^([-*_])\1{2,}$/.test(u)){a.push('<hr class="md-hr" />'),s++;continue}let p=u.match(/^(#{1,4})\s+(.+)$/);if(p){let l=p[1].length;a.push(`<h${l} class="md-h${l}">${g(p[2],d)}</h${l}>`),s++;continue}if(u.includes("|")&&s+1<t.length&&T(t[s+1])){let l=S(t[s]);s+=2;let h=[];while(s<t.length&&t[s].trim().includes("|")&&t[s].trim()!=="")h.push(S(t[s])),s++;let M=`<thead><tr>${l.map((_)=>`<th>${g(_,d)}</th>`).join("")}</tr></thead>`,L=`<tbody>${h.map((_)=>`<tr>${_.map((F)=>`<td>${g(F,d)}</td>`).join("")}</tr>`).join("")}</tbody>`;a.push(`<div class="md-table-wrap"><table class="md-table">${M}${L}</table></div>`);continue}if(u.startsWith(">")){let l=[];while(s<t.length&&t[s].trim().startsWith(">"))l.push(t[s].trim().replace(/^>\s?/,"")),s++;a.push(`<blockquote class="md-quote">${g(l.join(" "),d)}</blockquote>`);continue}if(/^[-*+]\s+/.test(u)){let l=[];while(s<t.length&&/^[-*+]\s+/.test(t[s].trim()))l.push(`<li>${g(t[s].trim().replace(/^[-*+]\s+/,""),d)}</li>`),s++;a.push(`<ul class="md-list">${l.join("")}</ul>`);continue}if(/^\d+\.\s+/.test(u)){let l=[];while(s<t.length&&/^\d+\.\s+/.test(t[s].trim()))l.push(`<li>${g(t[s].trim().replace(/^\d+\.\s+/,""),d)}</li>`),s++;a.push(`<ol class="md-list">${l.join("")}</ol>`);continue}if(/^\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)$/.test(u)){let l=[];while(s<t.length&&/^\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)$/.test(t[s].trim()))l.push(g(t[s].trim(),d)),s++;a.push(`<div class="md-badges">${l.join("")}</div>`);continue}let i=[];while(s<t.length&&t[s].trim()!==""&&!t[s].trim().startsWith("#")&&!t[s].trim().startsWith("```")&&!t[s].trim().startsWith(">")&&!/^[-*+]\s+/.test(t[s].trim())&&!/^\d+\.\s+/.test(t[s].trim())&&!/^([-*_])\1{2,}$/.test(t[s].trim())){if(t[s].trim().includes("|")&&s+1<t.length&&T(t[s+1]))break;i.push(t[s].trim()),s++}if(i.length>0)a.push(`<p class="md-p">${g(i.join(" "),d)}</p>`)}return`<div class="md-body">${a.join("")}</div>`}function z(){return(n.snap?.jobs||[]).filter((d)=>d.kind==="download"&&(d.status==="running"||d.status==="queued"))}function A(o,d){let e=`Download ${o}${d?"/"+d:""}`;return z().find((t)=>t.title===e)}function I(o,d){let e=n.snap?.models||[],t=o.toLowerCase(),a=d.toLowerCase();return e.some((s)=>{let c=s.name.toLowerCase();return c===t||a&&c===a})}function D(){let o=z();if(o.length===0)return"";return`
    <div class="dl-active-bar">
      ${o.map((d)=>`
        <div class="dl-active-item">
          <div class="dl-active-head">
            <span class="mono" style="font-size:11.5px;font-weight:600;">${r(d.title)}</span>
            <span class="mono muted" style="font-size:11px;">${Math.round((d.progress||0)*100)}% | ${r(d.message||"Downloading...")}</span>
          </div>
          <div class="prog-track"><div class="prog-fill" style="width:${Math.round((d.progress||0)*100)}%"></div></div>
        </div>`).join("")}
    </div>
  `}function H(){let o=n.snap,d=n.modelSearch.trim().toLowerCase(),e=o.models.filter((i)=>{if(n.modelFilter!=="all"&&i.kind!==n.modelFilter)return!1;if(d&&!`${i.name} ${i.arch||""} ${i.model_type} ${i.path}`.toLowerCase().includes(d))return!1;return!0}),t=e.find((i)=>i.id===n.selectedModelId)||e[0]||null;if(t)n.selectedModelId=t.id;let a=o.models.filter((i)=>i.kind==="water_drafter"),s=t&&o.lease.state==="serving"&&o.lease.model_id===t.id,c=(i)=>i.is_partial?"warn":i.fits_vram==="fits"?"ok":i.fits_vram==="tight"?"warn":i.fits_vram==="exceeds"?"err":"",u=(i)=>{if(i.kind==="base_bf16")return"BF16 source (packable)";if(i.is_partial)return"Partial checkpoint (resumable)";if(i.fits_vram==="fits")return`Fits VRAM (${i.size_gb.toFixed(1)} / ${o.hardware.vram_total_gb.toFixed(0)} GiB)`;if(i.fits_vram==="tight")return`Tight fit (${i.size_gb.toFixed(1)} / ${o.hardware.vram_total_gb.toFixed(0)} GiB)`;return`Exceeds VRAM (${i.size_gb.toFixed(1)} / ${o.hardware.vram_total_gb.toFixed(0)} GiB)`},p=(i)=>{let l=o.hardware.vram_total_gb||0;if(l<=0)return"";let h=Math.min(100,i.size_gb/l*100);return`<span class="m-fit-bar" aria-hidden="true"><span class="m-fit-fill ${i.size_gb>l?"err":i.fits_vram==="tight"?"warn":"ok"}" style="width:${h.toFixed(1)}%;"></span></span>`};return`
    <div class="subtoolbar">
      <div class="seg-group" role="group" aria-label="Model category">
        ${["all","water_quant","water_drafter","base_bf16"].map((i)=>`<button class="seg-btn ${n.modelFilter===i?"active":""}" data-mfilter="${i}">${i==="all"?"All":i==="water_quant"?"Water Quants":i==="water_drafter"?"Drafters":"Base BF16"}</button>`).join("")}
      </div>
      <div class="toolbar-actions">
        <input id="m-search" type="search" value="${r(n.modelSearch)}" placeholder="Filter local models..." class="toolbar-search" />
        <button class="text-action" id="btn-open-dl">Custom URL</button>
        <button class="text-action" id="btn-rescan">Rescan</button>
      </div>
    </div>

    ${D()}

    <div class="models-split">
      <div class="models-list">
        ${e.length===0?'<div style="padding:24px 16px;" class="muted mono">No matching models on device. Switch to OhRats Hub to download Water quants.</div>':e.map((i)=>`
          <button class="model-row ${t?.id===i.id?"active":""}" data-mid="${r(i.id)}">
            ${k(i,"md")}
            <span class="model-row-text">
              <span class="model-row-name">${r(i.name)}</span>
              <span class="model-row-sub">${r(i.arch||i.model_type)} | ${r(i.rate_summary||"")}</span>
              ${p(i)}
            </span>
            <span class="model-row-size">
              <span class="nowrap">${i.size_gb.toFixed(1)} GiB</span>
              <span class="dot ${c(i)}"></span>
            </span>
          </button>`).join("")}
      </div>

      <div class="model-detail">
        <div class="detail-inner detail-wide">
          ${!t?'<div class="muted mono">Select a model to inspect details.</div>':`
            <div class="detail-header detail-chassis">
              <div style="display:flex;align-items:center;gap:16px;min-width:0;">
                ${k(t,"lg")}
                <div style="min-width:0;">
                  <h2 class="detail-title">${r(t.name)}</h2>
                  <div class="mono muted" style="font-size:12px;margin-top:3px;">${r(u(t))} | ${t.params_b??"?"}B | ${t.n_shards??0} shards</div>
                </div>
              </div>
              <div class="detail-action-dock">
                ${t.kind==="base_bf16"?`<button class="or-button" id="btn-send-quant" data-path="${r(t.path)}" data-name="${r(t.name)}">Quantize</button>`:t.is_partial?`<button class="or-button" id="btn-resume-partial" data-name="${r(t.name)}">Resume Pack</button>`:t.kind==="water_quant"?s?'<button class="or-button danger" id="btn-stop-serve">Stop Serving</button>':`<button class="or-button" id="btn-start-serve" data-mid="${r(t.id)}">Serve</button>`:""}
                ${t.has_manifest?`<button class="or-button secondary" id="btn-open-analyze" data-path="${r(t.path)}">Analyze</button>`:""}
              </div>
            </div>

            ${n.modelErr?`<div class="inline-msg err" style="margin-top:10px;">${r(n.modelErr)}</div>`:""}
            ${n.modelMsg?`<div class="inline-msg ok" style="margin-top:10px;">${r(n.modelMsg)}</div>`:""}

            ${t.kind==="water_quant"&&!t.is_partial?`
              <div class="section m-drafter-bay">
                <div class="field" style="max-width:480px;">
                  <label for="m-drafter">Speculative Drafter (DFlash-2)</label>
                  <select id="m-drafter">
                    <option value="">None (target only)</option>
                    ${a.map((i)=>{let l=!n.selectedDrafterId&&t.compatible_drafter===i.name,h=n.selectedDrafterId===i.id||l;return`<option value="${r(i.id)}" ${h?"selected":""}>${r(i.name)} (${i.size_gb.toFixed(2)} GiB)</option>`}).join("")}
                  </select>
                </div>
                ${s?`<div class="mono" style="font-size:11.5px;">OpenAI endpoint active at <code>http://${r(o.settings.host)}:${o.settings.port}/v1/chat/completions</code></div>`:""}
              </div>`:""}

            <div class="section">
              <div class="section-head">
                <span class="mono" style="letter-spacing:0.08em;text-transform:uppercase;font-size:11px;color:var(--or-text-muted);">Specifications</span>
              </div>
              <div class="spec-grid">
                <div class="spec-cell">
                  <span class="spec-k mono">ARCHITECTURE</span>
                  <strong class="spec-v">${r(t.arch||t.model_type)}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">FORMAT</span>
                  <strong class="spec-v">${r(t.rate_summary||t.kind)}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">DISK FOOTPRINT</span>
                  <strong class="spec-v mono">${t.size_gb.toFixed(2)} GiB <span class="muted">(${t.n_shards??0} shards)</span></strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">MANIFEST</span>
                  <strong class="spec-v mono">${t.has_manifest?"trellis2d_manifest.json":t.is_partial?"trellis2d_manifest.partial.json":"BF16 source"}</strong>
                </div>
                <div class="spec-cell">
                  <span class="spec-k mono">PACK REPORT</span>
                  <strong class="spec-v mono">${t.has_pack_report?"pack_report.json":"Derived"}</strong>
                </div>
                <div class="spec-cell spec-cell-wide">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
                    <span class="spec-k mono">LOCATION</span>
                    <button class="text-action" id="btn-copy-path" data-copy="${r(t.path)}">Copy</button>
                  </div>
                  <strong class="spec-v mono" style="word-break:break-all;font-size:11.5px;">${r(t.path)}</strong>
                </div>
              </div>
            </div>
          `}
        </div>
      </div>
    </div>
  `}function q(){let o=n.snap,d=o.hardware.vram_total_gb||0,e=n.hubDetail,t=(a,s)=>{if(s==="base_bf16"||d<=0)return"";if(a+1.5<=d)return"ok";if(a<=d)return"warn";return"err"};return`
    <div class="subtoolbar">
      <div class="seg-group" role="group" aria-label="Hub scope">
        <button class="seg-btn ${n.hubAuthor==="OhRats"?"active":""}" data-hub-author="OhRats">OhRats Water Quants</button>
        <button class="seg-btn ${n.hubAuthor==="all"?"active":""}" data-hub-author="all">All Hugging Face</button>
      </div>
      <div class="toolbar-actions">
        <input id="hub-search" type="search" value="${r(n.hubQuery)}" placeholder="Search OhRats or org/repo..." class="toolbar-search wide" />
        <button class="text-action" id="btn-hub-refresh">Refresh</button>
      </div>
    </div>

    ${D()}

    <div class="models-split hub-mode">
      <div class="models-list">
        ${n.hubError?`<div style="padding:20px 16px;" class="inline-msg err">${r(n.hubError)}</div>`:n.hubLoading&&n.hubModels.length===0?'<div style="padding:24px 16px;" class="muted mono">Fetching OhRats Hub...</div>':n.hubModels.length===0?'<div style="padding:24px 16px;" class="muted mono">No matching repositories found.</div>':n.hubModels.map((a)=>`
          <button class="model-row ${n.hubSelectedId===a.id?"active":""}" data-hub-repo="${r(a.id)}">
            ${x(`${a.name} ${a.author}`,a.is_ohrats?"water_quant":void 0,"md",a.author)}
            <span class="model-row-text">
              <span class="model-row-name">${r(a.name)}</span>
              <span class="model-row-sub">${r(a.author)}${a.likes?` | ${a.likes} likes`:""}${a.downloads?` | ${a.downloads.toLocaleString()} dl`:""}</span>
            </span>
            <span class="model-row-size">
              ${a.is_ohrats?'<span class="hub-badge">WATER</span>':""}
            </span>
          </button>`).join("")}
      </div>

      ${n.hubDetailError?`<div class="model-detail"><div class="inline-msg err">${r(n.hubDetailError)}</div></div>`:n.hubDetailLoading&&(!e||e.repo.id!==n.hubSelectedId)?'<div class="model-detail"><div class="muted mono">Inspecting repository...</div></div>':!e?'<div class="model-detail"><div class="muted mono">Select a repository from the list to inspect README and downloadable checkpoints.</div></div>':`
        <div class="hub-detail-grid">
          <div class="hub-readme-pane">
            <div class="detail-header">
              <div style="display:flex;align-items:center;gap:14px;min-width:0;">
                ${x(`${e.repo.name} ${e.repo.author}`,e.repo.is_ohrats?"water_quant":void 0,"lg",e.repo.author)}
                <div style="min-width:0;">
                  <h2 style="font-size:18px;font-weight:700;letter-spacing:-0.015em;word-break:break-word;">${r(e.repo.name)}</h2>
                  <div class="mono muted" style="font-size:11.5px;margin-top:2px;">
                    ${r(e.repo.author)} | ${e.variants.length} ${e.variants.length===1?"checkpoint":"checkpoints"}
                    ${e.repo.likes?` | ${e.repo.likes} likes`:""}
                  </div>
                </div>
              </div>
              <div style="display:flex;gap:8px;flex-shrink:0;">
                <a class="or-button secondary sm" href="${r(e.url)}" target="_blank" rel="noopener noreferrer">Hugging Face</a>
              </div>
            </div>

            ${n.modelErr?`<div class="inline-msg err" style="margin-top:12px;">${r(n.modelErr)}</div>`:""}
            ${n.modelMsg?`<div class="inline-msg ok" style="margin-top:12px;">${r(n.modelMsg)}</div>`:""}

            ${e.readme_excerpt?`<div class="hub-readme-content">${B(e.readme_excerpt,e.repo.id)}</div>`:'<div class="muted mono" style="padding-top:18px;">No README.md found in this repository.</div>'}
          </div>

          <aside class="hub-checkpoints-pane">
            <div class="hub-checkpoints-head">
              <span>Checkpoints</span>
              <span class="mono muted" style="font-size:10.5px;">${r(o.settings.output_dir)}</span>
            </div>
            ${e.variants.length===0?'<div style="padding:16px;" class="inline-msg warn">No safetensors checkpoints found.</div>':`
              <div class="hub-variant-list">
                ${e.variants.map((a)=>{let s=A(e.repo.id,a.subdir),c=I(a.local_name,a.subdir),u=t(a.size_gb,a.kind);return`
                  <div class="hub-variant-row">
                    <div class="hub-variant-info">
                      <div class="hub-variant-title">
                        <span class="mono" style="font-weight:600;">${r(a.label)}</span>
                        ${a.has_manifest?'<span class="hub-badge ready">SERVABLE</span>':`<span class="hub-badge">${r(a.format)}</span>`}
                      </div>
                      <div class="mono muted" style="font-size:11px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                        ${u?`<span class="dot ${u}"></span>`:""}
                        <span>${a.size_gb.toFixed(2)} GiB</span>
                        <span>|</span>
                        <span>${a.n_shards} ${a.n_shards===1?"shard":"shards"}</span>
                      </div>
                      ${s?`<div class="prog-track" style="margin-top:6px;"><div class="prog-fill" style="width:${Math.round((s.progress||0)*100)}%"></div></div>
                             <div class="mono muted" style="font-size:10.5px;margin-top:3px;">${Math.round((s.progress||0)*100)}% | ${r(s.message||"")}</div>`:""}
                    </div>
                    <div class="hub-variant-action">
                      ${s?'<span class="mono muted" style="font-size:10.5px;">Downloading</span>':c?'<span class="srv-badge loaded">INSTALLED</span>':`<button class="or-button sm" data-hub-dl-repo="${r(e.repo.id)}" data-hub-dl-sub="${r(a.subdir)}">Download</button>`}
                    </div>
                  </div>`}).join("")}
              </div>`}
          </aside>
        </div>`}
    </div>
  `}function J(){let o=n.snap;if(!o)return'<div style="padding:24px;" class="muted mono">Loading models...</div>';return`
    <div class="toolbar">
      <div class="tabs" style="border-bottom:0;">
        <button class="tab ${n.modelsTab==="local"?"active":""}" data-mtab="local">On Device (${o.models.length})</button>
        <button class="tab ${n.modelsTab==="hub"?"active":""}" data-mtab="hub">OhRats Hub</button>
      </div>
    </div>
    ${n.modelsTab==="hub"?q():H()}
  `}var b=null;function G(o){document.querySelectorAll("[data-mtab]").forEach((e)=>{e.addEventListener("click",()=>{let t=e.dataset.mtab;if(n.modelsTab=t,n.modelErr="",n.modelMsg="",t==="hub"&&!n.hubLoaded&&!n.hubLoading)v(!1).catch(()=>{});m()},{signal:o})}),document.querySelectorAll("[data-mfilter]").forEach((e)=>{e.addEventListener("click",()=>{n.modelFilter=e.dataset.mfilter,m()},{signal:o})}),document.getElementById("m-search")?.addEventListener("input",(e)=>{n.modelSearch=e.currentTarget.value,m()},{signal:o}),document.querySelectorAll("[data-mid]").forEach((e)=>{e.addEventListener("click",()=>{n.selectedModelId=e.dataset.mid||null,n.selectedDrafterId="",n.modelErr="",n.modelMsg="",m()},{signal:o})}),document.getElementById("m-drafter")?.addEventListener("change",(e)=>{n.selectedDrafterId=e.currentTarget.value},{signal:o}),document.getElementById("btn-rescan")?.addEventListener("click",()=>{f(!0).catch(()=>{})},{signal:o}),document.getElementById("btn-open-dl")?.addEventListener("click",()=>{n.showDownloadModal=!0,m()},{signal:o}),document.getElementById("btn-copy-path")?.addEventListener("click",(e)=>{let t=e.currentTarget.dataset.copy||"";navigator.clipboard?.writeText(t).catch(()=>{}),n.modelMsg="Copied path.",m()},{signal:o}),document.getElementById("btn-send-quant")?.addEventListener("click",(e)=>{let t=e.currentTarget,a=new URLSearchParams({source:t.dataset.path||"",name:t.dataset.name||""});E(),window.location.href=`/quantize?${a.toString()}`},{signal:o}),document.getElementById("btn-resume-partial")?.addEventListener("click",()=>{E(),window.location.href="/quantize"},{signal:o}),document.getElementById("btn-open-analyze")?.addEventListener("click",(e)=>{let t=e.currentTarget.dataset.path||"";E(),window.location.href=`/analyze?path=${encodeURIComponent(t)}`},{signal:o});let d=async(e,t=!1)=>{let a=document.getElementById("m-drafter"),s=a?a.value:n.selectedDrafterId;try{await w("/api/v1/serve/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:e,drafter_id:s||void 0,force_unload:t})}),n.modelErr="",n.modelMsg="Starting serving daemon...",await f()}catch(c){if(c.busy&&c.lease?.state==="serving"&&!t)n.confirmModal={title:"Switch active model",body:`Unload ${c.lease.label} from GPU and load the selected model?`,confirmLabel:"Unload & Serve",onConfirm:async()=>{await d(e,!0)}},m();else n.modelErr=c.message,m()}};document.getElementById("btn-start-serve")?.addEventListener("click",(e)=>{let t=e.currentTarget.dataset.mid||"";d(t,!1)},{signal:o}),document.getElementById("btn-stop-serve")?.addEventListener("click",async()=>{try{await w("/api/v1/serve/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),n.modelMsg="Stopped serving.",await f()}catch(e){n.modelErr=e.message,m()}},{signal:o}),document.querySelectorAll("[data-hub-author]").forEach((e)=>{e.addEventListener("click",()=>{n.hubAuthor=e.dataset.hubAuthor,v(!1).catch(()=>{})},{signal:o})}),document.getElementById("hub-search")?.addEventListener("input",(e)=>{if(n.hubQuery=e.currentTarget.value,b!==null)window.clearTimeout(b);b=window.setTimeout(()=>{v(!1).catch(()=>{})},280)},{signal:o}),document.getElementById("hub-search")?.addEventListener("keydown",(e)=>{if(e.key==="Enter"){if(b!==null)window.clearTimeout(b);v(!0).catch(()=>{})}},{signal:o}),document.getElementById("btn-hub-refresh")?.addEventListener("click",()=>{v(!0).catch(()=>{})},{signal:o}),document.querySelectorAll("[data-hub-repo]").forEach((e)=>{e.addEventListener("click",()=>{let t=e.dataset.hubRepo||"";if(t)R(t,!1).catch(()=>{})},{signal:o})}),document.querySelectorAll("[data-hub-dl-repo]").forEach((e)=>{e.addEventListener("click",async()=>{let t=e.dataset.hubDlRepo||"",a=e.dataset.hubDlSub||"",s=n.snap?.settings.output_dir||"";try{await w("/api/v1/models/download",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({repo_id:t,subdir:a,target_dir:s})}),n.modelErr="",n.modelMsg=`Downloading ${t}${a?"/"+a:""}...`,await f()}catch(c){n.modelErr=c.message,m()}},{signal:o})})}
export{J as o,G as p};

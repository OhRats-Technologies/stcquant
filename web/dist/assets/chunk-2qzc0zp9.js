import{B as t,D as r,F as v,G as m,v as l,w as p,y as c}from"/assets/chunk-38jxq06q.js";var n={math:"Solve step by step: Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15.",dijkstra:"Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints.",lru:"Write a Python LRUCache class with O(1) get and put using a doubly linked list, plus unit tests."};function b(){let d=t.snap;if(!d)return'<div class="muted mono">Loading...</div>';let s=d.models.filter((e)=>e.kind==="water_quant"&&e.has_manifest),a=d.models.filter((e)=>e.kind==="water_drafter"&&e.has_manifest),i=d.eval_runs||[],o=i.find((e)=>e.id===t.evalActiveId)||i[0]||null;return`
    <div class="quant-split">
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div class="tabs">
          ${["probe","kl","diff"].map((e)=>`<button class="tab ${t.evalTab===e?"active":""}" data-etab="${e}">${e==="probe"?"Throughput Probe":e==="kl"?"WikiText KL":"Side-by-Side Diff"}</button>`).join("")}
        </div>

        <div class="field">
          <label for="e-model">Target Model</label>
          <select id="e-model">
            ${s.map((e)=>`<option value="${l(e.id)}" ${e.id===t.evalModelId?"selected":""}>${l(e.name)} (${e.size_gb.toFixed(1)} GiB)</option>`).join("")}
          </select>
        </div>

        ${t.evalTab==="probe"?`
          <div class="field">
            <label for="e-drafter">DFlash-2 Drafter</label>
            <select id="e-drafter">
              <option value="">None (target only)</option>
              ${a.map((e)=>`<option value="${l(e.id)}" ${e.id===t.evalDrafterId?"selected":""}>${l(e.name)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="e-preset">Fixed Prompt Preset</label>
            <select id="e-preset">
              <option value="math" ${t.evalPromptPreset==="math"?"selected":""}>Math (1..1000 divisibility)</option>
              <option value="dijkstra" ${t.evalPromptPreset==="dijkstra"?"selected":""}>Dijkstra (Python)</option>
              <option value="lru" ${t.evalPromptPreset==="lru"?"selected":""}>LRUCache (Python)</option>
              <option value="custom" ${t.evalPromptPreset==="custom"?"selected":""}>Custom</option>
            </select>
          </div>
          <div class="field">
            <label for="e-prompt">Prompt (T = 0 deterministic)</label>
            <textarea id="e-prompt" rows="3">${l(t.evalPrompt)}</textarea>
          </div>
          <div class="field" style="max-width:180px;">
            <label for="e-maxtok">Max New Tokens</label>
            <input id="e-maxtok" type="number" min="32" max="1024" value="${t.evalMaxTokens}" />
          </div>`:t.evalTab==="diff"?`
          <div class="field">
            <label for="e-compare">Compare Against</label>
            <select id="e-compare">
              ${s.map((e)=>`<option value="${l(e.id)}" ${e.id===t.evalCompareId?"selected":""}>${l(e.name)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="e-prompt">Prompt (greedy divergence check)</label>
            <textarea id="e-prompt" rows="3">${l(t.evalPrompt)}</textarea>
          </div>`:'<div class="mono muted" style="font-size:12px;">Runs matched 2×2048 WikiText-103 KL divergence and perplexity evaluation, recording results to SQLite for the Pareto Wall.</div>'}

        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button" id="btn-run-eval" ${s.length===0?"disabled":""}>Run Evaluation</button>
          ${t.evalErr?`<span class="inline-msg err">${l(t.evalErr)}</span>`:""}
        </div>
      </div>

      <div class="quant-right">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span>Active / Latest Run</span>
          ${p("Deterministic greedy runs (T=0) with live streaming throughput, mean acceptance tau, and token divergence metrics.")}
        </div>

        ${!o?'<div style="padding:18px 0;" class="muted mono">No evaluation runs recorded yet.</div>':`
          <div style="padding:12px 0;display:flex;flex-direction:column;gap:12px;">
            <div class="mono" style="font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
              <strong>${l(o.model_name)} · ${l(o.mode)}</strong>
              <span class="muted">${l(o.status)} · ${l(o.message)}</span>
            </div>
            <div class="metric-strip">
              <div class="metric-cell"><span>Throughput</span><strong>${o.tok_s!=null?`${o.tok_s.toFixed(1)} t/s`:"—"}</strong></div>
              <div class="metric-cell"><span>Mean tau</span><strong>${o.tau!=null?o.tau.toFixed(2):"—"}</strong></div>
              <div class="metric-cell"><span>Step</span><strong>${o.step_ms!=null?`${o.step_ms.toFixed(1)} ms`:"—"}</strong></div>
              <div class="metric-cell"><span>KL / Agree</span><strong>${o.kl!=null?o.kl.toFixed(4):o.diff_agree_pct!=null?`${o.diff_agree_pct}%`:"—"}</strong></div>
            </div>
            ${o.mode==="diff"?`
              <div class="grid2">
                <div>
                  <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Model A · first div @ ${o.diff_first_idx??"—"}</div>
                  <pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:240px;">${l(o.output_text||"")}</pre>
                </div>
                <div>
                  <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Model B</div>
                  <pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:240px;">${l(o.compare_text||"")}</pre>
                </div>
              </div>`:`<pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:280px;">${l(o.output_text||"")}</pre>`}
          </div>`}

        <div class="section-head" style="margin-top:20px;padding-bottom:8px;border-bottom:1px solid var(--or-border-soft);">
          <span>History</span>
        </div>
        <table class="data-table">
          <thead><tr><th>Time</th><th>Model</th><th>Mode</th><th>Metric</th><th>Status</th></tr></thead>
          <tbody>
            ${i.map((e)=>{let u=e.tok_s!=null?`${e.tok_s.toFixed(1)} tok/s`:e.kl!=null?`KL ${e.kl.toFixed(4)}`:e.diff_agree_pct!=null?`${e.diff_agree_pct}%`:"—";return`<tr data-erid="${l(e.id)}" style="cursor:pointer;"><td>${c(e.updated_at)}</td><td>${l(e.model_name)}</td><td>${l(e.mode)}</td><td>${u}</td><td>${l(e.status)}</td></tr>`}).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `}function x(d){document.querySelectorAll("[data-etab]").forEach((a)=>{a.addEventListener("click",()=>{t.evalTab=a.dataset.etab,r()},{signal:d})}),document.getElementById("e-model")?.addEventListener("change",(a)=>{t.evalModelId=a.currentTarget.value},{signal:d}),document.getElementById("e-drafter")?.addEventListener("change",(a)=>{t.evalDrafterId=a.currentTarget.value},{signal:d}),document.getElementById("e-compare")?.addEventListener("change",(a)=>{t.evalCompareId=a.currentTarget.value},{signal:d}),document.getElementById("e-preset")?.addEventListener("change",(a)=>{let i=a.currentTarget.value;if(t.evalPromptPreset=i,n[i])t.evalPrompt=n[i];r()},{signal:d}),document.getElementById("e-prompt")?.addEventListener("input",(a)=>{t.evalPrompt=a.currentTarget.value},{signal:d}),document.getElementById("e-maxtok")?.addEventListener("input",(a)=>{t.evalMaxTokens=parseInt(a.currentTarget.value,10)||256},{signal:d}),document.querySelectorAll("[data-erid]").forEach((a)=>{a.addEventListener("click",()=>{t.evalActiveId=a.dataset.erid||null,r()},{signal:d})});let s=async(a=!1)=>{try{let i=await v("/api/v1/eval/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode:t.evalTab,model_id:t.evalModelId,drafter_id:t.evalDrafterId||void 0,compare_model_id:t.evalCompareId||void 0,prompt:t.evalPrompt,max_new_tokens:t.evalMaxTokens,force_unload:a})});t.evalActiveId=i.id,t.evalErr="",await m()}catch(i){if(i.busy&&i.lease?.state==="serving"&&!a)t.confirmModal={title:"Unload serving model",body:`Unload ${i.lease.label} from GPU to run evaluation?`,confirmLabel:"Unload & Evaluate",onConfirm:async()=>{await s(!0)}},r();else t.evalErr=i.message,r()}};document.getElementById("btn-run-eval")?.addEventListener("click",()=>s(!1),{signal:d})}
export{b as c,x as d};

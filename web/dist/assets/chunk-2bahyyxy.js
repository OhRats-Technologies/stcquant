import{t,r,d,e,s,a,n}from"/assets/chunk-afhs21cv.js";var m={math:"Solve step by step: Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15.",dijkstra:"Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints.",lru:"Write a Python LRUCache class with O(1) get and put using a doubly linked list, plus unit tests."};function x(){let p=e.snap;if(!p)return'<div class="muted mono">Loading...</div>';let v=p.models.filter((l)=>l.kind==="water_quant"&&l.has_manifest),o=p.models.filter((l)=>l.kind==="water_drafter"&&l.has_manifest),c=p.eval_runs||[],i=c.find((l)=>l.id===e.evalActiveId)||c[0]||null;return`
    <div class="quant-split">
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div class="tabs">
          ${["probe","kl","diff"].map((l)=>`<button class="tab ${e.evalTab===l?"active":""}" data-etab="${l}">${l==="probe"?"Throughput Probe":l==="kl"?"WikiText KL":"Side-by-Side Diff"}</button>`).join("")}
        </div>

        <div class="field">
          <label for="e-model">Target Model</label>
          <select id="e-model">
            ${v.map((l)=>`<option value="${t(l.id)}" ${l.id===e.evalModelId?"selected":""}>${t(l.name)} (${l.size_gb.toFixed(1)} GiB)</option>`).join("")}
          </select>
        </div>

        ${e.evalTab==="probe"?`
          <div class="field">
            <label for="e-drafter">DFlash-2 Drafter</label>
            <select id="e-drafter">
              <option value="">None (target only)</option>
              ${o.map((l)=>`<option value="${t(l.id)}" ${l.id===e.evalDrafterId?"selected":""}>${t(l.name)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="e-preset">Fixed Prompt Preset</label>
            <select id="e-preset">
              <option value="math" ${e.evalPromptPreset==="math"?"selected":""}>Math (1..1000 divisibility)</option>
              <option value="dijkstra" ${e.evalPromptPreset==="dijkstra"?"selected":""}>Dijkstra (Python)</option>
              <option value="lru" ${e.evalPromptPreset==="lru"?"selected":""}>LRUCache (Python)</option>
              <option value="custom" ${e.evalPromptPreset==="custom"?"selected":""}>Custom</option>
            </select>
          </div>
          <div class="field">
            <label for="e-prompt">Prompt (T = 0 deterministic)</label>
            <textarea id="e-prompt" rows="3">${t(e.evalPrompt)}</textarea>
          </div>
          <div class="field" style="max-width:180px;">
            <label for="e-maxtok">Max New Tokens</label>
            <input id="e-maxtok" type="number" min="32" max="1024" value="${e.evalMaxTokens}" />
          </div>`:e.evalTab==="diff"?`
          <div class="field">
            <label for="e-compare">Compare Against</label>
            <select id="e-compare">
              ${v.map((l)=>`<option value="${t(l.id)}" ${l.id===e.evalCompareId?"selected":""}>${t(l.name)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="e-prompt">Prompt (greedy divergence check)</label>
            <textarea id="e-prompt" rows="3">${t(e.evalPrompt)}</textarea>
          </div>`:'<div class="mono muted" style="font-size:12px;">Runs matched 2×2048 WikiText-103 KL divergence and perplexity evaluation, recording results to SQLite for the Pareto Wall.</div>'}

        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button" id="btn-run-eval" ${v.length===0?"disabled":""}>Run Evaluation</button>
          ${e.evalErr?`<span class="inline-msg err">${t(e.evalErr)}</span>`:""}
        </div>
      </div>

      <div class="quant-right">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span>Active / Latest Run</span>
          ${r("Deterministic greedy runs (T=0) with live streaming throughput, mean acceptance tau, and token divergence metrics.")}
        </div>

        ${!i?'<div style="padding:18px 0;" class="muted mono">No evaluation runs recorded yet.</div>':`
          <div style="padding:12px 0;display:flex;flex-direction:column;gap:12px;">
            <div class="mono" style="font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
              <strong>${t(i.model_name)} · ${t(i.mode)}</strong>
              <span class="muted">${t(i.status)} · ${t(i.message)}</span>
            </div>
            <div class="metric-strip">
              <div class="metric-cell"><span>Throughput</span><strong>${i.tok_s!=null?`${i.tok_s.toFixed(1)} t/s`:"—"}</strong></div>
              <div class="metric-cell"><span>Mean tau</span><strong>${i.tau!=null?i.tau.toFixed(2):"—"}</strong></div>
              <div class="metric-cell"><span>Step</span><strong>${i.step_ms!=null?`${i.step_ms.toFixed(1)} ms`:"—"}</strong></div>
              <div class="metric-cell"><span>KL / Agree</span><strong>${i.kl!=null?i.kl.toFixed(4):i.diff_agree_pct!=null?`${i.diff_agree_pct}%`:"—"}</strong></div>
            </div>
            ${i.mode==="diff"?`
              <div class="grid2">
                <div>
                  <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Model A · first div @ ${i.diff_first_idx??"—"}</div>
                  <pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:240px;">${t(i.output_text||"")}</pre>
                </div>
                <div>
                  <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Model B</div>
                  <pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:240px;">${t(i.compare_text||"")}</pre>
                </div>
              </div>`:`<pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:280px;">${t(i.output_text||"")}</pre>`}
          </div>`}

        <div class="section-head" style="margin-top:20px;padding-bottom:8px;border-bottom:1px solid var(--or-border-soft);">
          <span>History</span>
        </div>
        <table class="data-table">
          <thead><tr><th>Time</th><th>Model</th><th>Mode</th><th>Metric</th><th>Status</th></tr></thead>
          <tbody>
            ${c.map((l)=>{let u=l.tok_s!=null?`${l.tok_s.toFixed(1)} tok/s`:l.kl!=null?`KL ${l.kl.toFixed(4)}`:l.diff_agree_pct!=null?`${l.diff_agree_pct}%`:"—";return`<tr data-erid="${t(l.id)}" style="cursor:pointer;"><td>${d(l.updated_at)}</td><td>${t(l.model_name)}</td><td>${t(l.mode)}</td><td>${u}</td><td>${t(l.status)}</td></tr>`}).join("")}
          </tbody>
        </table>
      </div>
    </div>
  `}function M(p){document.querySelectorAll("[data-etab]").forEach((o)=>{o.addEventListener("click",()=>{e.evalTab=o.dataset.etab,s()},{signal:p})}),document.getElementById("e-model")?.addEventListener("change",(o)=>{e.evalModelId=o.currentTarget.value},{signal:p}),document.getElementById("e-drafter")?.addEventListener("change",(o)=>{e.evalDrafterId=o.currentTarget.value},{signal:p}),document.getElementById("e-compare")?.addEventListener("change",(o)=>{e.evalCompareId=o.currentTarget.value},{signal:p}),document.getElementById("e-preset")?.addEventListener("change",(o)=>{let c=o.currentTarget.value;if(e.evalPromptPreset=c,m[c])e.evalPrompt=m[c];s()},{signal:p}),document.getElementById("e-prompt")?.addEventListener("input",(o)=>{e.evalPrompt=o.currentTarget.value},{signal:p}),document.getElementById("e-maxtok")?.addEventListener("input",(o)=>{e.evalMaxTokens=parseInt(o.currentTarget.value,10)||256},{signal:p}),document.querySelectorAll("[data-erid]").forEach((o)=>{o.addEventListener("click",()=>{e.evalActiveId=o.dataset.erid||null,s()},{signal:p})});let v=async(o=!1)=>{try{let c=await a("/api/v1/eval/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode:e.evalTab,model_id:e.evalModelId,drafter_id:e.evalDrafterId||void 0,compare_model_id:e.evalCompareId||void 0,prompt:e.evalPrompt,max_new_tokens:e.evalMaxTokens,force_unload:o})});e.evalActiveId=c.id,e.evalErr="",await n()}catch(c){if(c.busy&&c.lease?.state==="serving"&&!o)e.confirmModal={title:"Unload serving model",body:`Unload ${c.lease.label} from GPU to run evaluation?`,confirmLabel:"Unload & Evaluate",onConfirm:async()=>{await v(!0)}},s();else e.evalErr=c.message,s()}};document.getElementById("btn-run-eval")?.addEventListener("click",()=>v(!1),{signal:p})}
export{x,M};

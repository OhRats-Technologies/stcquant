import type { EvalRun } from "../generated/types";
import { esc, fmtTime, info } from "../components/ui";
import { api, loadState, store, triggerRender } from "../state/store";

const PRESETS: Record<string, string> = {
  math: "Solve step by step: Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15.",
  dijkstra: "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints.",
  lru: "Write a Python LRUCache class with O(1) get and put using a doubly linked list, plus unit tests.",
};

export function renderEvaluate(): string {
  const s = store.snap;
  if (!s) return `<div class="muted mono">Loading...</div>`;

  const quants = s.models.filter((m) => m.kind === "water_quant" && m.has_manifest);
  const drafters = s.models.filter((m) => m.kind === "water_drafter" && m.has_manifest);
  const runs = s.eval_runs || [];
  const active: EvalRun | null = runs.find((r) => r.id === store.evalActiveId) || runs[0] || null;

  return `
    <div class="quant-split">
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div class="tabs">
          ${(["probe", "kl", "diff"] as const)
            .map(
              (t) =>
                `<button class="tab ${store.evalTab === t ? "active" : ""}" data-etab="${t}">${
                  t === "probe" ? "Throughput Probe" : t === "kl" ? "WikiText KL" : "Side-by-Side Diff"
                }</button>`
            )
            .join("")}
        </div>

        <div class="field">
          <label for="e-model">Target Model</label>
          <select id="e-model">
            ${quants.map((m) => `<option value="${esc(m.id)}" ${m.id === store.evalModelId ? "selected" : ""}>${esc(m.name)} (${m.size_gb.toFixed(1)} GiB)</option>`).join("")}
          </select>
        </div>

        ${
          store.evalTab === "probe"
            ? `
          <div class="field">
            <label for="e-drafter">DFlash-2 Drafter</label>
            <select id="e-drafter">
              <option value="">None (target only)</option>
              ${drafters.map((d) => `<option value="${esc(d.id)}" ${d.id === store.evalDrafterId ? "selected" : ""}>${esc(d.name)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="e-preset">Fixed Prompt Preset</label>
            <select id="e-preset">
              <option value="math" ${store.evalPromptPreset === "math" ? "selected" : ""}>Math (1..1000 divisibility)</option>
              <option value="dijkstra" ${store.evalPromptPreset === "dijkstra" ? "selected" : ""}>Dijkstra (Python)</option>
              <option value="lru" ${store.evalPromptPreset === "lru" ? "selected" : ""}>LRUCache (Python)</option>
              <option value="custom" ${store.evalPromptPreset === "custom" ? "selected" : ""}>Custom</option>
            </select>
          </div>
          <div class="field">
            <label for="e-prompt">Prompt (T = 0 deterministic)</label>
            <textarea id="e-prompt" rows="3">${esc(store.evalPrompt)}</textarea>
          </div>
          <div class="field" style="max-width:180px;">
            <label for="e-maxtok">Max New Tokens</label>
            <input id="e-maxtok" type="number" min="32" max="1024" value="${store.evalMaxTokens}" />
          </div>`
            : store.evalTab === "diff"
              ? `
          <div class="field">
            <label for="e-compare">Compare Against</label>
            <select id="e-compare">
              ${quants.map((m) => `<option value="${esc(m.id)}" ${m.id === store.evalCompareId ? "selected" : ""}>${esc(m.name)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="e-prompt">Prompt (greedy divergence check)</label>
            <textarea id="e-prompt" rows="3">${esc(store.evalPrompt)}</textarea>
          </div>`
              : `<div class="mono muted" style="font-size:12px;">Runs matched 2×2048 WikiText-103 KL divergence and perplexity evaluation, recording results to SQLite for the Pareto Wall.</div>`
        }

        <div style="display:flex;align-items:center;gap:12px;">
          <button class="or-button" id="btn-run-eval" ${quants.length === 0 ? "disabled" : ""}>Run Evaluation</button>
          ${store.evalErr ? `<span class="inline-msg err">${esc(store.evalErr)}</span>` : ""}
        </div>
      </div>

      <div class="quant-right">
        <div class="section-head" style="padding-bottom:10px;border-bottom:1px solid var(--or-border-soft);">
          <span>Active / Latest Run</span>
          ${info("Deterministic greedy runs (T=0) with live streaming throughput, mean acceptance tau, and token divergence metrics.")}
        </div>

        ${
          !active
            ? `<div style="padding:18px 0;" class="muted mono">No evaluation runs recorded yet.</div>`
            : `
          <div style="padding:12px 0;display:flex;flex-direction:column;gap:12px;">
            <div class="mono" style="font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
              <strong>${esc(active.model_name)} · ${esc(active.mode)}</strong>
              <span class="muted">${esc(active.status)} · ${esc(active.message)}</span>
            </div>
            <div class="metric-strip">
              <div class="metric-cell"><span>Throughput</span><strong>${active.tok_s != null ? `${active.tok_s.toFixed(1)} t/s` : "—"}</strong></div>
              <div class="metric-cell"><span>Mean tau</span><strong>${active.tau != null ? active.tau.toFixed(2) : "—"}</strong></div>
              <div class="metric-cell"><span>Step</span><strong>${active.step_ms != null ? `${active.step_ms.toFixed(1)} ms` : "—"}</strong></div>
              <div class="metric-cell"><span>KL / Agree</span><strong>${active.kl != null ? active.kl.toFixed(4) : active.diff_agree_pct != null ? `${active.diff_agree_pct}%` : "—"}</strong></div>
            </div>
            ${
              active.mode === "diff"
                ? `
              <div class="grid2">
                <div>
                  <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Model A · first div @ ${active.diff_first_idx ?? "—"}</div>
                  <pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:240px;">${esc(active.output_text || "")}</pre>
                </div>
                <div>
                  <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Model B</div>
                  <pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:240px;">${esc(active.compare_text || "")}</pre>
                </div>
              </div>`
                : `<pre class="log-stream" style="padding:10px;border:1px solid var(--or-border-soft);max-height:280px;">${esc(active.output_text || "")}</pre>`
            }
          </div>`
        }

        <div class="section-head" style="margin-top:20px;padding-bottom:8px;border-bottom:1px solid var(--or-border-soft);">
          <span>History</span>
        </div>
        <table class="data-table">
          <thead><tr><th>Time</th><th>Model</th><th>Mode</th><th>Metric</th><th>Status</th></tr></thead>
          <tbody>
            ${runs
              .map((r) => {
                const metric =
                  r.tok_s != null ? `${r.tok_s.toFixed(1)} tok/s` : r.kl != null ? `KL ${r.kl.toFixed(4)}` : r.diff_agree_pct != null ? `${r.diff_agree_pct}%` : "—";
                return `<tr data-erid="${esc(r.id)}" style="cursor:pointer;"><td>${fmtTime(r.updated_at)}</td><td>${esc(r.model_name)}</td><td>${esc(r.mode)}</td><td>${metric}</td><td>${esc(r.status)}</td></tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;
}

export function bindEvaluateEvents(signal: AbortSignal): void {
  document.querySelectorAll<HTMLButtonElement>("[data-etab]").forEach((el) => {
    el.addEventListener("click", () => {
      store.evalTab = el.dataset.etab as typeof store.evalTab;
      triggerRender();
    }, { signal });
  });
  document.getElementById("e-model")?.addEventListener("change", (e) => {
    store.evalModelId = (e.currentTarget as HTMLSelectElement).value;
  }, { signal });
  document.getElementById("e-drafter")?.addEventListener("change", (e) => {
    store.evalDrafterId = (e.currentTarget as HTMLSelectElement).value;
  }, { signal });
  document.getElementById("e-compare")?.addEventListener("change", (e) => {
    store.evalCompareId = (e.currentTarget as HTMLSelectElement).value;
  }, { signal });
  document.getElementById("e-preset")?.addEventListener("change", (e) => {
    const val = (e.currentTarget as HTMLSelectElement).value;
    store.evalPromptPreset = val;
    if (PRESETS[val]) store.evalPrompt = PRESETS[val];
    triggerRender();
  }, { signal });
  document.getElementById("e-prompt")?.addEventListener("input", (e) => {
    store.evalPrompt = (e.currentTarget as HTMLTextAreaElement).value;
  }, { signal });
  document.getElementById("e-maxtok")?.addEventListener("input", (e) => {
    store.evalMaxTokens = parseInt((e.currentTarget as HTMLInputElement).value, 10) || 256;
  }, { signal });
  document.querySelectorAll<HTMLTableRowElement>("[data-erid]").forEach((tr) => {
    tr.addEventListener("click", () => {
      store.evalActiveId = tr.dataset.erid || null;
      triggerRender();
    }, { signal });
  });

  const runEval = async (forceUnload = false) => {
    try {
      const res = await api<EvalRun>("/api/v1/eval/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: store.evalTab,
          model_id: store.evalModelId,
          drafter_id: store.evalDrafterId || undefined,
          compare_model_id: store.evalCompareId || undefined,
          prompt: store.evalPrompt,
          max_new_tokens: store.evalMaxTokens,
          force_unload: forceUnload,
        }),
      });
      store.evalActiveId = res.id;
      store.evalErr = "";
      await loadState();
    } catch (err: any) {
      if (err.busy && err.lease?.state === "serving" && !forceUnload) {
        store.confirmModal = {
          title: "Unload serving model",
          body: `Unload ${err.lease.label} from GPU to run evaluation?`,
          confirmLabel: "Unload & Evaluate",
          onConfirm: async () => {
            await runEval(true);
          },
        };
        triggerRender();
      } else {
        store.evalErr = err.message;
        triggerRender();
      }
    }
  };

  document.getElementById("btn-run-eval")?.addEventListener("click", () => runEval(false), { signal });
}

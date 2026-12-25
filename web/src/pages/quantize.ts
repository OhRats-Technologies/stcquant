import { esc, fmtDuration, info, infoRich } from "../components/ui";

const LEAN_BASE = "https://github.com/OhRats-Technologies/water/blob/main/lean/Water";
const leanLink = (path: string, label: string) =>
  `<a href="${LEAN_BASE}/${path}" target="_blank" rel="noopener noreferrer">${label}</a>`;
import type { ModelEntry, QuantPreflight } from "../generated/types";
import { api, loadState, schedulePreflight, store, triggerRender } from "../state/store";

const SUPPORTED_MOE_RATE = 3.0;
const SLIDER_STEPS = 1000;

function getRateKeys(pf: QuantPreflight | null): string[] {
  if (pf?.supported_dense_rates && pf.supported_dense_rates.length > 0) {
    return [...pf.supported_dense_rates]
      .sort((a, b) => a - b)
      .map((r) => r.toFixed(1));
  }
  if (pf?.rate_gib) {
    return Object.keys(pf.rate_gib).sort((a, b) => parseFloat(a) - parseFloat(b));
  }
  return ["2.0", "2.5", "3.0", "3.5", "4.0", "16.0"];
}

let _customOutEnabled = false;
let _manualPackAlloc = false;
let _lastPreflightKey = "";
let _calibratingGpu = false;
let _calibrateErr = "";

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function detectArchKind(m: ModelEntry | undefined, pf: QuantPreflight | null): "moe" | "drafter" | "dense" {
  if (pf?.is_drafter) return "drafter";
  if (pf && ((pf.moe_gb ?? 0) > 0 || (pf.moe_frac ?? 0) > 0)) return "moe";
  if (!m) return "dense";
  if (m.kind === "water_drafter") return "drafter";
  const hay = `${m.model_type || ""} ${m.arch || ""} ${m.name || ""}`.toLowerCase();
  if (hay.includes("draft") || hay.includes("mtp") || hay.includes("dflash") || hay.includes("eagle") || hay.includes("medusa")) {
    return "drafter";
  }
  if (hay.includes("moe")) {
    return "moe";
  }
  return "dense";
}

function fmtCtx(n: number): string {
  if (n >= 1048576) return "1M";
  if (n >= 1024) return `${Math.round(n / 1024)}K`;
  return String(n);
}

function computeAutoOutName(
  model: ModelEntry | undefined,
  pf: QuantPreflight | null,
  mode: "one_sided" | "two_sided"
): string {
  if (!model) return "Water-Quant";
  const leaf = model.name.includes("/") ? model.name.split("/").pop() || model.name : model.name;
  const clean = leaf.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "");
  const suffix = mode === "two_sided" ? "-2s" : "";
  const isMoe = (pf?.moe_gib ?? 0) > 0;
  if (isMoe) {
    const moeBpw = pf?.avg_moe_bpw ?? store.qMoe;
    const denseBpw = pf?.avg_dense_bpw ?? store.qDense;
    return `${clean}-Water-m${moeBpw.toFixed(1)}d${denseBpw.toFixed(1)}${suffix}`;
  }
  const denseBpw = pf?.avg_dense_bpw ?? pf?.avg_bpw ?? store.qDense;
  return `${clean}-Water-${denseBpw.toFixed(1)}b${suffix}`;
}

function preflightKey(outName: string): string {
  const tg = store.qTargetGib === null ? "auto" : store.qTargetGib.toFixed(4);
  return `${store.qSource}|${outName}|${tg}|${store.qDesiredCtx}|${store.qMoe}|${store.qMode}|${store.qThreads}|${store.qMaxRam}|${store.qGpu}`;
}

function targetToSliderPos(target: number, minGpu: number, maxGpu: number): number {
  const span = maxGpu - minGpu;
  if (span <= 1e-6) return SLIDER_STEPS;
  return Math.round(clamp((target - minGpu) / span, 0, 1) * SLIDER_STEPS);
}

function sliderPosToTarget(pos: number, minGpu: number, maxGpu: number): number {
  if (pos <= 0) return minGpu;
  if (pos >= SLIDER_STEPS) return maxGpu;
  return minGpu + (pos / SLIDER_STEPS) * (maxGpu - minGpu);
}

function renderHudStatsHtml(pf: QuantPreflight | null, vramTotal: number): string {
  const gpuW = pf?.gpu_weights_gb ?? null;
  const cudaGib = pf?.runtime_overhead_gb ?? 0;
  const headroomGib = pf?.headroom_gb ?? 0;
  const desiredKvGib = pf?.desired_kv_gb ?? 0;
  const runtimeVram = pf?.runtime_vram_gb ?? (gpuW !== null ? gpuW + cudaGib + desiredKvGib : null);
  const totalWithHeadroom = runtimeVram !== null ? runtimeVram + headroomGib : null;
  const exceeds = totalWithHeadroom !== null && vramTotal > 0 && totalWithHeadroom > vramTotal;

  const vramVal = runtimeVram !== null ? (pf?.is_drafter ? `+${runtimeVram.toFixed(2)} GiB` : `${runtimeVram.toFixed(2)} GiB`) : "...";
  const vramSub = pf?.is_drafter
    ? `add-on (${(pf.avg_bpw ?? 0).toFixed(2)} bpw eff)`
    : `${vramTotal > 0 ? `of ${vramTotal.toFixed(0)}G` : ""} | ${(pf?.avg_bpw ?? 0).toFixed(2)} bpw eff`;

  let speedVal = "...";
  let speedSub = "calibrating GPU...";
  let speedCls = "accent";
  if (pf?.hw_calibrated) {
    if (pf.is_drafter && pf.draft_step_ms && pf.draft_step_ms > 0) {
      speedVal = `~${Math.round(1000.0 / pf.draft_step_ms).toLocaleString()}/s`;
      speedSub = `draft steps | ${(pf.speedup_vs_bf16 ?? 1).toFixed(2)}x vs BF16`;
    } else if (pf.est_tok_s !== undefined) {
      speedVal = `~${pf.est_tok_s.toFixed(1)} tok/s`;
      const pfTxt = pf.est_prefill_tok_s !== undefined
        ? `prefill ~${Math.round(pf.est_prefill_tok_s).toLocaleString()} tok/s`
        : `${(pf.hbm_bw_gbs ?? 0).toFixed(0)} GB/s`;
      speedSub = `${(pf.speedup_vs_bf16 ?? 1).toFixed(2)}x vs BF16 | ${pfTxt}`;
    }
  } else if (pf) {
    speedVal = "Uncalibrated";
    speedSub = "click Calibrate GPU";
    speedCls = "";
  }

  const snr = pf?.weight_snr_db;
  const snrVal = snr !== undefined ? (snr >= 59 ? "Lossless" : `${snr.toFixed(1)} dB`) : "...";
  const gain = pf?.uniform_mse_gain_pct ?? 0;
  const snrSub = pf?.fisher_calibrated && pf.kl_pred !== undefined
    ? `Pred KL ${pf.kl_pred.toFixed(4)}`
    : gain > 0.1
      ? `-${gain.toFixed(1)}% MSE vs uniform`
      : `Shannon +${(pf?.shannon_gap_db ?? 0).toFixed(2)} dB`;

  const diskTotal = pf?.est_output_gb;
  const srcGb = pf?.source_size_gb || 0;
  const savedPct = diskTotal !== undefined && srcGb > 0 ? Math.max(0, Math.round((1 - diskTotal / srcGb) * 100)) : 0;
  const diskVal = diskTotal !== undefined ? `${diskTotal.toFixed(2)} GiB` : "...";
  const diskSub = srcGb > 0 ? `${savedPct}% smaller than ${srcGb.toFixed(1)}G` : "packed output";

  return `
    <div class="q-hud-stats">
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${pf?.is_drafter ? "ADD-ON VRAM" : "RUNTIME VRAM"}</span>
        <span class="q-hud-stat-v ${exceeds ? "err" : ""}">${vramVal}</span>
        <span class="q-hud-stat-sub">${vramSub}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">${pf?.is_drafter ? "DRAFT SPEED" : "DECODE SPEED"}</span>
        <span class="q-hud-stat-v ${speedCls}">${speedVal}</span>
        <span class="q-hud-stat-sub">${speedSub}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">WEIGHT SNR</span>
        <span class="q-hud-stat-v pos">${snrVal}</span>
        <span class="q-hud-stat-sub">${snrSub}</span>
      </div>
      <div class="q-hud-stat">
        <span class="q-hud-stat-k">DISK PACKED</span>
        <span class="q-hud-stat-v">${diskVal}</span>
        <span class="q-hud-stat-sub">${diskSub}</span>
      </div>
    </div>`;
}

function renderVramBarHtml(pf: QuantPreflight | null, vramTotal: number): string {
  const gpuW = pf?.gpu_weights_gb ?? null;
  const cudaGib = pf?.runtime_overhead_gb ?? 0;
  const headroomGib = pf?.headroom_gb ?? 0;
  const desiredKvGib = pf?.desired_kv_gb ?? 0;
  const desiredCtx = pf?.desired_context ?? 0;
  const runtimeVram = pf?.runtime_vram_gb ?? (gpuW !== null ? gpuW + cudaGib + desiredKvGib : null);
  const denseGib =
    pf?.dense_gb !== undefined
      ? pf.dense_gb
      : pf?.rate_gib
        ? Object.values(pf.rate_gib).reduce((acc, v) => acc + (v || 0), 0)
        : 0;
  const moeGib = pf?.moe_gb || 0;
  const moeRate = pf?.moe_rate_used ?? SUPPORTED_MOE_RATE;
  const embedGib = pf?.embed_gb || 0;
  const otherGpuGib = pf?.other_gpu_gb || 0;
  const totalWithHeadroom = runtimeVram !== null ? runtimeVram + headroomGib : null;
  const denom = Math.max(vramTotal, totalWithHeadroom ?? 1, 1);
  const exceeds = totalWithHeadroom !== null && vramTotal > 0 && totalWithHeadroom > vramTotal;
  const freeVram = totalWithHeadroom !== null && vramTotal > 0 ? Math.max(0, vramTotal - totalWithHeadroom) : 0;

  const segs = [
    { key: "dense", label: "Dense", val: denseGib, cls: "seg-dense" },
    { key: "moe", label: `MoE ${moeRate.toFixed(1)}b`, val: moeGib, cls: "seg-moe" },
    { key: "embed", label: "Embed", val: embedGib, cls: "seg-embed" },
    { key: "other", label: "Norm/Router", val: otherGpuGib, cls: "seg-other" },
    { key: "cuda", label: "CUDA", val: cudaGib, cls: "seg-cuda" },
    { key: "kv", label: desiredCtx > 0 ? `KV (${fmtCtx(desiredCtx)})` : "KV", val: desiredKvGib, cls: "seg-kv" },
    { key: "headroom", label: "Headroom", val: headroomGib, cls: "seg-headroom" },
  ].filter((x) => x.val > 0.005);

  return `
    <div class="q-big-gauge">
      <div class="q-stack-bar ${exceeds ? "exceeds" : ""}" aria-label="GPU VRAM breakdown">
        ${segs
          .map(
            (x) =>
              `<div class="q-stack-seg ${x.cls}" style="width:${((x.val / denom) * 100).toFixed(2)}%;" title="${x.label}: ${x.val.toFixed(2)} GiB"></div>`
          )
          .join("")}
      </div>
      <div class="q-dist-legend mono">
        ${segs
          .map(
            (x) =>
              `<span class="q-dist-item"><span class="q-dist-swatch ${x.cls}"></span>${x.label}: <strong>${x.val.toFixed(2)}G</strong></span>`
          )
          .join("")}
        ${
          vramTotal > 0 && totalWithHeadroom !== null
            ? `<span class="q-dist-item ${exceeds ? "err" : ""}"><span class="q-dist-swatch seg-free"></span>${
                exceeds
                  ? `Over VRAM: <strong>+${(totalWithHeadroom - vramTotal).toFixed(2)}G</strong>`
                  : `Free: <strong>${freeVram.toFixed(2)}G</strong>`
              }</span>`
            : ""
        }
      </div>
    </div>`;
}

function renderDesiredCtxRailHtml(pf: QuantPreflight | null, vramTotal: number): string {
  if (!pf || pf.is_drafter) return "";
  const nativeMax = pf.native_max_context || 0;
  if (nativeMax <= 0) return "";
  const maxFit = pf.max_context || 0;
  const bf16Ctx = pf.bf16_max_context || 0;
  const bf16Kv = pf.bf16_kv_gb || 0;
  const k4v2Ctx = pf.k4v2_max_context || 0;
  const k4v2Kv = pf.k4v2_kv_gb || 0;
  const hasK4v2 = Boolean(pf.supports_quant_kv);
  const bf16Pct = clamp((bf16Ctx / nativeMax) * 100, 0, 100);
  const k4v2ExtraPct =
    hasK4v2 && k4v2Ctx > bf16Ctx
      ? clamp(((k4v2Ctx - bf16Ctx) / nativeMax) * 100, 0, 100 - bf16Pct)
      : 0;

  const curCtx = clamp(store.qDesiredCtx, 0, nativeMax);
  const pct = (curCtx / nativeMax) * 100;
  const fitPct = clamp((maxFit / nativeMax) * 100, 0, 100);
  const exceedsFit = curCtx > maxFit && maxFit > 0;
  const kvGb = pf.desired_kv_gb ?? 0;
  const fitPctRound = Math.round(fitPct);
  const readout =
    curCtx > 0
      ? `${curCtx.toLocaleString()} tok (+${kvGb.toFixed(2)} GiB KV)`
      : "0 tok (+0.00 GiB KV)";

  return `
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="q-desired-ctx">Context Window ${info("Preview how your target context length adds static KV cache VRAM on top of model weights and CUDA overhead. Shaded segments show the maximum context that fits in remaining GPU VRAM with BF16 KV and Water K4V2, scaled to the model's native context ceiling.")}</label>
        <span class="mono q-rail-readout ${exceedsFit ? "warn" : ""}" id="q-desired-ctx-val">${esc(readout)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track q-ctx-track" aria-hidden="true">
          ${bf16Pct > 0 ? `<div class="q-ctx-seg seg-ctx-bf16" style="left:0;width:${bf16Pct.toFixed(2)}%;"></div>` : ""}
          ${k4v2ExtraPct > 0 ? `<div class="q-ctx-seg seg-ctx-k4v2" style="left:${bf16Pct.toFixed(2)}%;width:${k4v2ExtraPct.toFixed(2)}%;"></div>` : ""}
          <div class="q-rail-fill q-ctx-fill ${exceedsFit ? "warn" : ""}" id="q-desired-ctx-fill" style="width:${pct.toFixed(2)}%;"></div>
          ${maxFit > 0 ? `<span class="q-rail-stop" style="left:${fitPct.toFixed(2)}%;" title="Max fittable on ${vramTotal.toFixed(0)} GiB GPU: ${maxFit.toLocaleString()} tok"></span>` : ""}
        </div>
        <input id="q-desired-ctx" class="q-range" type="range" min="0" max="${nativeMax}" step="1" value="${curCtx}" />
      </div>
      <div class="q-dist-legend q-ctx-legend mono">
        <span class="q-dist-item"><span class="q-dist-swatch seg-ctx-bf16"></span>BF16 KV: <strong>${fmtCtx(bf16Ctx)}</strong> <span class="muted">(${bf16Kv.toFixed(2)}G)</span></span>
        ${
          hasK4v2
            ? `<span class="q-dist-item"><span class="q-dist-swatch seg-ctx-k4v2"></span>Water K4V2: <strong>${fmtCtx(k4v2Ctx)}</strong> <span class="muted">(${k4v2Kv.toFixed(2)}G)</span></span>`
            : `<span class="q-dist-item muted">Hybrid GDN (BF16 KV)</span>`
        }
        ${maxFit > 0 ? `<span class="q-safe-tag q-ctx-fit-tag">fits ${fmtCtx(maxFit)} on ${vramTotal.toFixed(0)}G (${fitPctRound}%)</span>` : ""}
        <span class="q-dist-item muted q-ctx-native-tag">Native: <strong>${fmtCtx(nativeMax)}</strong></span>
      </div>
    </div>`;
}

function renderRateDistHtml(pf: QuantPreflight | null): string {
  if (!pf || !pf.rate_counts || !pf.rate_gib) {
    return `<div class="muted mono q-pf-loading">Solving Everett Lagrangian allocation...</div>`;
  }
  const rateKeys = getRateKeys(pf);
  const totalTensors = rateKeys.reduce((acc, r) => acc + (pf.rate_counts?.[r] || 0), 0);
  if (totalTensors <= 0) return "";
  const segs = rateKeys.map((r) => {
    const cnt = pf.rate_counts?.[r] || 0;
    const gib = pf.rate_gib?.[r] || 0;
    const pct = (cnt / totalTensors) * 100;
    return { r, cnt, gib, pct };
  });

  return `
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>EVERETT LAGRANGIAN ALLOCATION ${infoRich(`
          <span class="tip-title">Single-Multiplier Bit Allocation</span>
          <span>Every fusion group independently picks its optimal operating point at one shared slope &mu;:</span>
          <span class="tip-math">r<sub>g</sub>*(&mu;) = argmin<sub>r</sub> [ E<sub>g</sub> D(r) + &mu; B<sub>g</sub>(r) ]</span>
          <span>Higher energy-density blocks (small N<sub>g</sub>, dense trunk, down projections) automatically receive more bits than large MoE expert banks.</span>
          <span class="tip-links">${leanLink("Allocation/Lagrangian.lean", "Lagrangian.lean")} ${leanLink("Allocation/EnergyDensity.lean", "EnergyDensity.lean")}</span>
        `)}</span>
        <span>avg <strong>${(pf.avg_dense_bpw ?? 0).toFixed(2)} bpw</strong> dense</span>
      </div>
      <div class="q-dist-bar" aria-label="Rate allocation distribution">
        ${segs
          .filter((x) => x.cnt > 0)
          .map(
            (x) =>
              `<div class="q-dist-seg r-${x.r.replace(".", "")}" style="width:${x.pct.toFixed(2)}%;" title="${x.r} bpw: ${x.cnt} tensors (${x.gib.toFixed(2)} GiB)"></div>`
          )
          .join("")}
      </div>
      <div class="q-dist-legend mono">
        ${segs
          .filter((x) => x.cnt > 0)
          .map(
            (x) =>
              `<span class="q-dist-item"><span class="q-dist-swatch r-${x.r.replace(".", "")}"></span>${x.r === "16.0" ? "16b" : `${x.r}b`}: <strong>${x.cnt}</strong> <span class="muted">(${x.gib.toFixed(2)}G)</span></span>`
          )
          .join("")}
      </div>
    </div>`;
}

function renderDiskFootprintHtml(pf: QuantPreflight | null): string {
  if (!pf) return "";

  const diskTotal = pf.est_output_gb || 0;
  const gpuW = pf.gpu_weights_gb ?? diskTotal;
  const visGb = pf.vision_gb || 0;
  const cpuGb = pf.cpu_table_gb || 0;
  const srcGb = pf.source_size_gb || 0;
  const savedPct = srcGb > 0 ? Math.max(0, Math.round((1 - diskTotal / srcGb) * 100)) : 0;
  const dDenom = Math.max(diskTotal, 0.01);

  const dSegs = [
    { label: "GPU Weights", val: gpuW, cls: "seg-dense" },
    { label: "Vision (on-demand)", val: visGb, cls: "seg-vision" },
    { label: "PLE Table (CPU RAM)", val: cpuGb, cls: "seg-cpu" },
  ].filter((x) => x.val > 0.005);

  return `
    <div class="q-dist-block">
      <div class="q-dist-head mono">
        <span>DISK FOOTPRINT</span>
        <span><strong>${diskTotal.toFixed(2)} GiB</strong>${srcGb > 0 ? ` <span class="muted">(${savedPct}% smaller than ${srcGb.toFixed(1)}G BF16)</span>` : ""}</span>
      </div>
      <div class="q-stack-bar" aria-label="Disk footprint breakdown">
        ${dSegs
          .map(
            (x) =>
              `<div class="q-stack-seg ${x.cls}" style="width:${((x.val / dDenom) * 100).toFixed(2)}%;" title="${x.label}: ${x.val.toFixed(2)} GiB"></div>`
          )
          .join("")}
      </div>
      <div class="q-dist-legend mono">
        ${dSegs
          .map(
            (x) =>
              `<span class="q-dist-item"><span class="q-dist-swatch ${x.cls}"></span>${x.label}: <strong>${x.val.toFixed(2)}G</strong></span>`
          )
          .join("")}
      </div>
    </div>`;
}

function renderSpeedCurveSvg(pf: QuantPreflight): string {
  const pts = pf.speed_curve;
  if (!pts || pts.length < 2) return "";
  const W = 480;
  const H = 64;
  const padL = 6;
  const padR = 6;
  const padT = 8;
  const padB = 8;
  const xMin = Math.min(...pts.map((p) => p.gpu_gb ?? 0));
  const xMax = Math.max(...pts.map((p) => p.gpu_gb ?? 0));
  const xSpan = Math.max(1e-4, xMax - xMin);
  const bf16Tps = pf.bf16_tok_s ?? 0;
  const yVals = pts.map((p) => p.tok_s ?? 0);
  if (bf16Tps > 0) yVals.push(bf16Tps);
  if (pf.est_tok_s !== undefined) yVals.push(pf.est_tok_s);
  const yMin = Math.max(0, Math.min(...yVals) * 0.85);
  const yMax = Math.max(yMin + 1, Math.max(...yVals) * 1.08);
  const ySpan = yMax - yMin;

  const sx = (gb: number) => padL + ((gb - xMin) / xSpan) * (W - padL - padR);
  const sy = (tps: number) => padT + (1 - (tps - yMin) / ySpan) * (H - padT - padB);

  const linePts = pts
    .map((p) => `${sx(p.gpu_gb ?? xMin).toFixed(1)},${sy(p.tok_s ?? yMin).toFixed(1)}`)
    .join(" ");
  const areaPts = `${sx(pts[0].gpu_gb ?? xMin).toFixed(1)},${H - padB} ${linePts} ${sx(pts[pts.length - 1].gpu_gb ?? xMax).toFixed(1)},${H - padB}`;
  const curX = sx(pf.gpu_weights_gb ?? xMin);
  const curY = sy(pf.est_tok_s ?? yMin);
  const curPctX = clamp(((pf.gpu_weights_gb ?? xMin) - xMin) / xSpan, 0, 1) * 100;
  const curPctY = clamp(1 - ((pf.est_tok_s ?? yMin) - yMin) / ySpan, 0, 1) * 100;
  const bf16Y = bf16Tps > 0 ? sy(bf16Tps) : -1;
  const hiTps = Math.max(...pts.map((p) => p.tok_s ?? 0));
  const loTps = Math.min(...pts.map((p) => p.tok_s ?? 0));

  return `
    <div style="margin-top:6px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;background:transparent;" aria-label="Decode speed versus GPU weights">
          ${bf16Y >= padT && bf16Y <= H - padB ? `<line x1="${padL}" y1="${bf16Y.toFixed(1)}" x2="${W - padR}" y2="${bf16Y.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />` : ""}
          <polygon points="${areaPts}" fill="var(--or-accent)" fill-opacity="0.10" />
          <polyline points="${linePts}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${H - padB}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.25 + curPctX * 0.975).toFixed(2)}%;top:${(12.5 + curPctY * 0.75).toFixed(2)}%;background:var(--or-accent);"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${hiTps.toFixed(1)} tok/s (${xMin.toFixed(1)}G)</span>
        ${bf16Tps > 0 ? `<span class="muted">BF16 ref: ${bf16Tps.toFixed(1)} tok/s</span>` : ""}
        <span>${loTps.toFixed(1)} tok/s (${xMax.toFixed(1)}G)</span>
      </div>
    </div>`;
}

function renderDraftLatencyCurveSvg(pf: QuantPreflight): string {
  const pts = pf.speed_curve;
  if (!pts || pts.length < 2) return "";
  const W = 480;
  const H = 64;
  const padL = 6;
  const padR = 6;
  const padT = 8;
  const padB = 8;
  const xMin = Math.min(...pts.map((p) => p.gpu_gb ?? 0));
  const xMax = Math.max(...pts.map((p) => p.gpu_gb ?? 0));
  const xSpan = Math.max(1e-4, xMax - xMin);
  const toStepsPerSec = (ms: number | undefined) => (ms && ms > 0 ? 1000.0 / ms : 0);
  const bf16Sps = pf.bf16_tok_s && pf.bf16_tok_s > 0 ? pf.bf16_tok_s : 0;
  const curSps = toStepsPerSec(pf.draft_step_ms);
  const yVals = pts.map((p) => toStepsPerSec(p.step_ms));
  if (bf16Sps > 0) yVals.push(bf16Sps);
  if (curSps > 0) yVals.push(curSps);
  const yMin = Math.max(0, Math.min(...yVals) * 0.85);
  const yMax = Math.max(yMin + 1, Math.max(...yVals) * 1.08);
  const ySpan = yMax - yMin;

  const sx = (gb: number) => padL + ((gb - xMin) / xSpan) * (W - padL - padR);
  const sy = (sps: number) => padT + (1 - (sps - yMin) / ySpan) * (H - padT - padB);

  const linePts = pts
    .map((p) => `${sx(p.gpu_gb ?? xMin).toFixed(1)},${sy(toStepsPerSec(p.step_ms)).toFixed(1)}`)
    .join(" ");
  const areaPts = `${sx(pts[0].gpu_gb ?? xMin).toFixed(1)},${H - padB} ${linePts} ${sx(pts[pts.length - 1].gpu_gb ?? xMax).toFixed(1)},${H - padB}`;
  const curX = sx(pf.gpu_weights_gb ?? xMin);
  const curPctX = clamp(((pf.gpu_weights_gb ?? xMin) - xMin) / xSpan, 0, 1) * 100;
  const curPctY = clamp(1 - (curSps - yMin) / ySpan, 0, 1) * 100;
  const bf16Y = bf16Sps > 0 ? sy(bf16Sps) : -1;
  const hiSps = Math.max(...pts.map((p) => toStepsPerSec(p.step_ms)));
  const loSps = Math.min(...pts.map((p) => toStepsPerSec(p.step_ms)));

  return `
    <div style="margin-top:6px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="width:100%;height:56px;display:block;background:transparent;" aria-label="Draft steps per second versus GPU weights">
          ${bf16Y >= padT && bf16Y <= H - padB ? `<line x1="${padL}" y1="${bf16Y.toFixed(1)}" x2="${W - padR}" y2="${bf16Y.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />` : ""}
          <polygon points="${areaPts}" fill="var(--or-accent)" fill-opacity="0.10" />
          <polyline points="${linePts}" fill="none" stroke="var(--or-accent)" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${H - padB}" stroke="var(--or-accent)" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.25 + curPctX * 0.975).toFixed(2)}%;top:${(12.5 + curPctY * 0.75).toFixed(2)}%;background:var(--or-accent);"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:3px;" aria-hidden="true">
        <span>${Math.round(hiSps).toLocaleString()} steps/s (${xMin.toFixed(2)}G)</span>
        ${bf16Sps > 0 ? `<span class="muted">BF16 ref: ${Math.round(bf16Sps).toLocaleString()} steps/s</span>` : ""}
        <span>${Math.round(loSps).toLocaleString()} steps/s (${xMax.toFixed(2)}G)</span>
      </div>
    </div>`;
}

function renderSpeedEstimateHtml(pf: QuantPreflight | null, gpuName: string): string {
  if (!pf) return "";
  if (_calibratingGpu) {
    return `
      <div class="q-budget-line mono">
        <span class="q-budget-k">EST. DECODE SPEED</span>
        <span class="q-budget-v muted">Measuring HBM &amp; Water kernels on ${esc(gpuName || "GPU")}...</span>
      </div>`;
  }
  if (pf.hw_calibrated && pf.is_drafter && pf.draft_step_ms !== undefined && pf.draft_step_ms > 0) {
    const sps = 1000.0 / pf.draft_step_ms;
    const sp = pf.speedup_vs_bf16 !== undefined ? `${pf.speedup_vs_bf16.toFixed(2)}x vs BF16` : "";
    const bw = pf.hbm_bw_gbs !== undefined ? `${pf.hbm_bw_gbs.toFixed(0)} GB/s HBM` : "";
    return `
      <div class="q-dist-block">
        <div class="q-budget-line mono">
          <span class="q-budget-k">EST. DRAFT SPEED ${info("Estimated parallel speculative draft steps per second on this GPU (1000 / step_ms). Each draft step proposes a parallel token block alongside the target model.")}</span>
          <span class="q-budget-v">
            <strong class="q-accent-txt">~${Math.round(sps).toLocaleString()} draft steps/s</strong>
            ${sp ? `<span class="muted">|</span> <strong>${esc(sp)}</strong>` : ""}
            ${bw ? `<span class="muted">| ${esc(bw)}</span>` : ""}
            <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
          </span>
        </div>
        ${renderDraftLatencyCurveSvg(pf)}
        ${_calibrateErr ? `<div class="inline-msg err">${esc(_calibrateErr)}</div>` : ""}
      </div>`;
  }
  if (pf.hw_calibrated && pf.est_tok_s !== undefined) {
    const sp = pf.speedup_vs_bf16 !== undefined ? `${pf.speedup_vs_bf16.toFixed(2)}x vs BF16` : "";
    const pfTxt = pf.est_prefill_tok_s !== undefined ? `Prefill ~${Math.round(pf.est_prefill_tok_s).toLocaleString()} tok/s` : "";
    const bw = pf.hbm_bw_gbs !== undefined ? `${pf.hbm_bw_gbs.toFixed(0)} GB/s HBM` : "";
    return `
      <div class="q-dist-block">
        <div class="q-budget-line mono">
          <span class="q-budget-k">EST. DECODE SPEED ${info("Single-user greedy decode estimate from measured HBM bandwidth and synthesized Water CUDA kernels on this GPU (auto-calibrated on startup, cached in ~/.cache/ohrats-water/hw_bench.json). Updates live with weight budget and desired context.")}</span>
          <span class="q-budget-v">
            <strong class="q-accent-txt">~${pf.est_tok_s.toFixed(1)} tok/s</strong>
            ${pfTxt ? `<span class="muted">|</span> <strong>${esc(pfTxt)}</strong>` : ""}
            ${sp ? `<span class="muted">|</span> <strong>${esc(sp)}</strong>` : ""}
            ${bw ? `<span class="muted">| ${esc(bw)}</span>` : ""}
            <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Recalibrate</button>
          </span>
        </div>
        ${renderSpeedCurveSvg(pf)}
        ${_calibrateErr ? `<div class="inline-msg err">${esc(_calibrateErr)}</div>` : ""}
      </div>`;
  }
  return `
    <div class="q-budget-line mono">
      <span class="q-budget-k">EST. DECODE SPEED ${info("Automatically calibrates on server startup when the GPU is idle (~2s, zero model weights loaded), or click to measure now.")}</span>
      <span class="q-budget-v">
        <span class="muted">Not calibrated on ${esc(gpuName || "GPU")}</span>
        <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:8px;">Calibrate GPU (~2s)</button>
      </span>
    </div>
    ${_calibrateErr ? `<div class="inline-msg err">${esc(_calibrateErr)}</div>` : ""}`;
}

function interpCurveAt(
  pts: Array<Record<string, number>> | undefined,
  gpuGb: number,
  key: string
): number | undefined {
  if (!pts || pts.length === 0) return undefined;
  if (gpuGb <= (pts[0].gpu_gb ?? 0)) return pts[0][key];
  const last = pts[pts.length - 1];
  if (gpuGb >= (last.gpu_gb ?? 0)) return last[key];
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    const xa = a.gpu_gb ?? 0;
    const xb = b.gpu_gb ?? 0;
    if (gpuGb >= xa && gpuGb <= xb) {
      const t = xb > xa ? (gpuGb - xa) / (xb - xa) : 0;
      const va = a[key];
      const vb = b[key];
      if (va === undefined || vb === undefined) return va ?? vb;
      return va + t * (vb - va);
    }
  }
  return last[key];
}

function renderMiniCurveSvg(
  pts: Array<Record<string, number>>,
  yKey: string,
  curXVal: number,
  curYVal: number,
  color: string,
  refYVal?: number,
  refLineKey?: string,
  yCap?: number,
  loLabel?: string,
  midLabel?: string,
  hiLabel?: string
): string {
  if (pts.length < 2 || !pts.some((p) => p[yKey] !== undefined)) return "";
  const W = 280;
  const H = 50;
  const padL = 4;
  const padR = 4;
  const padT = 7;
  const padB = 7;
  const clampY = (v: number) => (yCap !== undefined ? Math.min(yCap, v) : v);
  const xMin = Math.min(...pts.map((p) => p.gpu_gb ?? 0));
  const xMax = Math.max(...pts.map((p) => p.gpu_gb ?? 0));
  const xSpan = Math.max(1e-4, xMax - xMin);
  const yVals = pts.map((p) => clampY(p[yKey] ?? 0));
  if (refLineKey) pts.forEach((p) => { if (p[refLineKey] !== undefined) yVals.push(clampY(p[refLineKey])); });
  if (refYVal !== undefined && refYVal > 0) yVals.push(clampY(refYVal));
  yVals.push(clampY(curYVal));
  const rawMin = Math.min(...yVals);
  const rawMax = Math.max(...yVals);
  const padSpan = Math.max(0.25, (rawMax - rawMin) * 0.12);
  const yMin = Math.max(0, rawMin - padSpan);
  const yMax = Math.max(yMin + 0.5, rawMax + padSpan);
  const ySpan = yMax - yMin;

  const sx = (gb: number) => padL + ((gb - xMin) / xSpan) * (W - padL - padR);
  const sy = (v: number) => padT + (1 - (clampY(v) - yMin) / ySpan) * (H - padT - padB);

  const linePts = pts.map((p) => `${sx(p.gpu_gb ?? xMin).toFixed(1)},${sy(p[yKey] ?? yMin).toFixed(1)}`).join(" ");
  const refPts =
    refLineKey && pts.every((p) => p[refLineKey] !== undefined)
      ? pts.map((p) => `${sx(p.gpu_gb ?? xMin).toFixed(1)},${sy(p[refLineKey] ?? yMin).toFixed(1)}`).join(" ")
      : "";
  const areaPts = `${sx(pts[0].gpu_gb ?? xMin).toFixed(1)},${H - padB} ${linePts} ${sx(pts[pts.length - 1].gpu_gb ?? xMax).toFixed(1)},${H - padB}`;
  const curX = sx(curXVal);
  const curPctX = clamp((curXVal - xMin) / xSpan, 0, 1) * 100;
  const curPctY = clamp(1 - (clampY(curYVal) - yMin) / ySpan, 0, 1) * 100;
  const refY = refYVal !== undefined && refYVal > 0 ? sy(refYVal) : -1;

  return `
    <div style="margin-top:4px;">
      <div class="q-curve-wrap">
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="width:100%;height:46px;display:block;background:transparent;">
          ${refY >= padT && refY <= H - padB ? `<line x1="${padL}" y1="${refY.toFixed(1)}" x2="${W - padR}" y2="${refY.toFixed(1)}" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke" />` : ""}
          ${refPts ? `<polyline points="${refPts}" fill="none" stroke="var(--or-border)" stroke-dasharray="3 3" stroke-width="1.2" vector-effect="non-scaling-stroke" />` : ""}
          <polygon points="${areaPts}" fill="${color}" fill-opacity="0.10" />
          <polyline points="${linePts}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke" />
          <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${H - padB}" stroke="${color}" stroke-opacity="0.35" stroke-width="1" vector-effect="non-scaling-stroke" />
        </svg>
        <span class="q-curve-dot" style="left:${(1.4 + curPctX * 0.972).toFixed(2)}%;top:${(14 + curPctY * 0.72).toFixed(2)}%;background:${color};"></span>
      </div>
      <div class="q-rail-labels mono" style="margin-top:2px;font-size:10px;" aria-hidden="true">
        <span>${loLabel || ""}</span>
        ${midLabel ? `<span class="muted">${midLabel}</span>` : ""}
        <span>${hiLabel || ""}</span>
      </div>
    </div>`;
}

function renderGraphsGridHtml(pf: QuantPreflight | null, gpuName: string, previewGpuGb?: number): string {
  if (!pf) return "";
  const pts = pf.speed_curve || [];
  const xGb = previewGpuGb ?? pf.gpu_weights_gb ?? 0;

  // 1. Speed graph
  let speedCard = "";
  if (_calibratingGpu) {
    speedCard = `<div class="q-hud-sec"><div class="q-hud-sec-head"><span>SPEED</span><span class="muted">Measuring...</span></div></div>`;
  } else if (!pf.hw_calibrated) {
    speedCard = `
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>${pf.is_drafter ? "DRAFT SPEED" : "DECODE SPEED"}</span>
          <button type="button" class="text-action" id="btn-calibrate-gpu">Calibrate GPU (~2s)</button>
        </div>
        <div class="mono muted" style="font-size:11px;">Not calibrated on ${esc(gpuName || "GPU")}</div>
        ${_calibrateErr ? `<div class="inline-msg err">${esc(_calibrateErr)}</div>` : ""}
      </div>`;
  } else if (pf.is_drafter) {
    const curMs = previewGpuGb !== undefined ? (interpCurveAt(pts, xGb, "step_ms") ?? pf.draft_step_ms ?? 1) : (pf.draft_step_ms ?? 1);
    const curSps = curMs > 0 ? 1000.0 / curMs : 0;
    const spsPts = pts.map((p) => ({ ...p, sps: p.step_ms && p.step_ms > 0 ? 1000.0 / p.step_ms : 0 }));
    const hi = spsPts.length ? Math.max(...spsPts.map((p) => p.sps)) : curSps;
    const lo = spsPts.length ? Math.min(...spsPts.map((p) => p.sps)) : curSps;
    speedCard = `
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DRAFT SPEED ${infoRich(`<span class="tip-title">Draft Steps / Sec</span><span>Parallel speculative draft steps per second (1000 / step_ms) measured on this GPU.</span><span class="tip-links">${leanLink("Speculative/ThroughputWall.lean", "ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${Math.round(curSps).toLocaleString()}/s</strong> <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${renderMiniCurveSvg(spsPts, "sps", xGb, curSps, "var(--or-accent)", pf.bf16_tok_s, undefined, undefined, `${Math.round(hi).toLocaleString()}/s`, pf.bf16_tok_s ? `BF16 ${Math.round(pf.bf16_tok_s)}` : "", `${Math.round(lo).toLocaleString()}/s`)}
      </div>`;
  } else {
    const curTps = previewGpuGb !== undefined ? (interpCurveAt(pts, xGb, "tok_s") ?? pf.est_tok_s ?? 0) : (pf.est_tok_s ?? 0);
    const hi = pts.length ? Math.max(...pts.map((p) => p.tok_s ?? 0)) : curTps;
    const lo = pts.length ? Math.min(...pts.map((p) => p.tok_s ?? 0)) : curTps;
    const pfBadge = pf.est_prefill_tok_s !== undefined
      ? ` <span class="muted" style="font-size:10px;margin-left:4px;">PF ~${Math.round(pf.est_prefill_tok_s).toLocaleString()}</span>`
      : "";
    speedCard = `
      <div class="q-hud-sec">
        <div class="q-hud-sec-head">
          <span>DECODE SPEED ${infoRich(`<span class="tip-title">Hardware-Calibrated Decode</span><span>Greedy decode ceiling from measured HBM &amp; synthesized Water CUDA kernels (${(pf.hbm_bw_gbs ?? 0).toFixed(0)} GB/s HBM).</span><span class="tip-links">${leanLink("Speculative/ThroughputWall.lean", "ThroughputWall.lean")}</span>`)}</span>
          <span><strong class="q-accent-txt">~${curTps.toFixed(1)} tok/s</strong>${pfBadge} <button type="button" class="text-action" id="btn-calibrate-gpu" style="margin-left:4px;font-size:10px;">Recal</button></span>
        </div>
        ${renderMiniCurveSvg(pts, "tok_s", xGb, curTps, "var(--or-accent)", pf.bf16_tok_s, undefined, undefined, `${hi.toFixed(0)} tok/s`, pf.bf16_tok_s ? `BF16 ${pf.bf16_tok_s.toFixed(0)}` : "", `${lo.toFixed(0)} tok/s`)}
      </div>`;
  }

  // 2. Weight SNR (Everett vs Uniform)
  const curSnr = previewGpuGb !== undefined ? (interpCurveAt(pts, xGb, "snr_db") ?? pf.weight_snr_db ?? 0) : (pf.weight_snr_db ?? 0);
  const loSnr = pts.length ? Math.min(...pts.map((p) => p.snr_db ?? 0)) : curSnr;
  const hiSnr = pts.length ? Math.max(...pts.map((p) => p.snr_db ?? 0)) : curSnr;
  const snrCard = `
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>WEIGHT SNR ${infoRich(`<span class="tip-title">Weight Signal-to-Noise Ratio</span><span class="tip-math">SNR = &minus;10 log<sub>10</sub>(D<sub>Everett</sub>)</span><span>Solid green = Everett allocation; dashed = uniform rate at the same bytes.</span><span class="tip-links">${leanLink("Allocation/EnergyDensity.lean", "EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:var(--or-positive);">${curSnr >= 59 ? "Lossless" : `${curSnr.toFixed(1)} dB`}</strong>
      </div>
      ${renderMiniCurveSvg(pts, "snr_db", xGb, curSnr, "var(--or-positive)", undefined, "uniform_snr_db", 50, `${loSnr.toFixed(1)} dB`, "vs Uniform", hiSnr >= 59 ? "Lossless" : `${hiSnr.toFixed(1)} dB`)}
    </div>`;

  // 3. Shannon Gap (+dB above 4^-R)
  const curGap = previewGpuGb !== undefined ? (interpCurveAt(pts, xGb, "shannon_gap_db") ?? pf.shannon_gap_db ?? 0) : (pf.shannon_gap_db ?? 0);
  const loGap = pts.length ? Math.min(...pts.map((p) => p.shannon_gap_db ?? 0)) : curGap;
  const hiGap = pts.length ? Math.max(...pts.map((p) => p.shannon_gap_db ?? 0)) : curGap;
  const gapCard = `
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>SHANNON GAP ${infoRich(`<span class="tip-title">Gap to Gaussian Limit</span><span class="tip-math">&Delta; = 10 log<sub>10</sub>(D / 4<sup>&minus;R</sup>)</span><span>Codec overhead of quantized (&lt;16b) weights above the theoretical Gaussian lower bound.</span><span class="tip-links">${leanLink("Codec/OperatingPoints.lean", "OperatingPoints.lean")}</span>`)}</span>
        <strong>+${curGap.toFixed(2)} dB</strong>
      </div>
      ${renderMiniCurveSvg(pts, "shannon_gap_db", xGb, curGap, "#c48a3a", undefined, undefined, undefined, `+${loGap.toFixed(1)} dB`, "4^-R bound", `+${hiGap.toFixed(1)} dB`)}
    </div>`;

  // 4. Everett Gain vs Uniform (-% MSE), derived mathematically from snr_db & uniform_snr_db if server curve omits gain_pct
  const gainPts = pts.map((p) => {
    if (p.gain_pct !== undefined) return p;
    if (p.snr_db !== undefined && p.uniform_snr_db !== undefined) {
      const diff = p.snr_db - p.uniform_snr_db;
      const g = Math.max(0, (1 - Math.pow(10, -diff / 10)) * 100);
      return { ...p, gain_pct: g };
    }
    return p;
  });
  const curGain = previewGpuGb !== undefined ? (interpCurveAt(gainPts, xGb, "gain_pct") ?? pf.uniform_mse_gain_pct ?? 0) : (pf.uniform_mse_gain_pct ?? 0);
  const hiGain = gainPts.some((p) => p.gain_pct !== undefined) ? Math.max(...gainPts.map((p) => p.gain_pct ?? 0)) : curGain;
  const kktSub = pf.kkt_moe_gap_bpw && pf.kkt_moe_gap_bpw > 0.05 ? `KKT +${pf.kkt_moe_gap_bpw.toFixed(1)}b` : "vs Uniform";
  const gainCard = `
    <div class="q-hud-sec">
      <div class="q-hud-sec-head">
        <span>EVERETT GAIN ${infoRich(`<span class="tip-title">Heterogeneous Gain vs Uniform</span><span>Percentage of weight MSE saved by Everett's single-multiplier allocation vs uniform rate at the exact same byte budget.</span><span class="tip-links">${leanLink("Allocation/EnergyDensity.lean", "EnergyDensity.lean")}</span>`)}</span>
        <strong style="color:#4f94b8;">-${curGain.toFixed(1)}% MSE</strong>
      </div>
      ${renderMiniCurveSvg(gainPts, "gain_pct", xGb, curGain, "#4f94b8", undefined, undefined, undefined, "0%", kktSub, `-${hiGain.toFixed(0)}%`)}
    </div>`;

  return `<div class="q-hud-graphs">${speedCard}${snrCard}${gapCard}${gainCard}</div>`;
}

function renderPreflightHtml(): string {
  const pf = store.preflight;
  if (!pf) {
    return `<div class="muted mono q-pf-loading">Scanning safetensors headers...</div>`;
  }
  return `
    <div class="q-budget-line mono">
      <span class="q-budget-k">PACKING RIG EST.</span>
      <span class="q-budget-v">
        <strong>${pf.est_peak_ram_gb.toFixed(1)} GiB RAM</strong>
        <span class="muted">+</span>
        <strong>${pf.est_peak_vram_gb.toFixed(1)} GiB VRAM</strong>
        <span class="muted">|</span>
        <strong>~${pf.est_duration_min.toFixed(0)} min</strong>
      </span>
    </div>
    ${
      pf.warnings.length > 0
        ? `<div class="inline-msg ${pf.severity === "critical" ? "err" : "warn"}">${pf.warnings.map((w) => `<div>${esc(w)}</div>`).join("")}</div>`
        : ""
    }`;
}

function renderHardwareRail(
  id: string,
  label: string,
  value: number,
  min: number,
  max: number,
  readoutText: string,
  markerValue?: number,
  markerTitle?: string,
  markerLabel?: string,
  warn = false
): string {
  const span = Math.max(1, max - min);
  const clampedVal = clamp(value, min, max);
  const pct = ((clampedVal - min) / span) * 100;
  const hasMarker = markerValue !== undefined && markerValue >= min && markerValue <= max;
  const markerPct = hasMarker ? ((markerValue - min) / span) * 100 : 0;

  return `
    <div class="q-rail-block">
      <div class="q-rail-head">
        <label for="${id}">${label}</label>
        <span class="mono q-rail-readout ${warn ? "warn" : ""}" id="${id}-val">${esc(readoutText)}</span>
      </div>
      <div class="q-rail-wrap">
        <div class="q-rail-track" aria-hidden="true">
          ${hasMarker ? `<div class="q-rail-safe" style="width:${markerPct.toFixed(2)}%;"></div>` : ""}
          <div class="q-rail-fill ${warn ? "warn" : ""}" id="${id}-fill" style="width:${pct.toFixed(2)}%;"></div>
          ${hasMarker ? `<span class="q-rail-stop" style="left:${markerPct.toFixed(2)}%;" title="${esc(markerTitle || "")}"></span>` : ""}
        </div>
        <input id="${id}" class="q-range" type="range" min="${min}" max="${max}" step="1" value="${Math.round(clampedVal)}" />
      </div>
      <div class="q-rail-labels mono" aria-hidden="true">
        <span>${min}</span>
        ${hasMarker && markerLabel ? `<span class="q-safe-tag">${esc(markerLabel)}</span>` : ""}
        <span>${max}</span>
      </div>
    </div>`;
}

export function renderQuantize(): string {
  const s = store.snap;
  if (!s) return `<div class="muted mono">Loading...</div>`;
  const bases = s.models.filter((m) => m.kind === "base_bf16");
  const selModel = bases.find((b) => b.path === store.qSource) || bases[0];
  const pf = store.preflight;
  const arch = detectArchKind(selModel, pf);
  const sourceGb = selModel?.size_gb || 0;

  const autoName = computeAutoOutName(selModel, pf, store.qMode);
  const effectiveOut = _customOutEnabled && store.qOut ? store.qOut : autoName;
  const outExists = s.models.some((m) => m.name.toLowerCase() === effectiveOut.toLowerCase());

  const cores = Math.max(1, s.hardware.cpu_cores || 1);
  const ramTotal = Math.max(1, Math.ceil(s.hardware.ram_total_gb || 1));
  const ramFree = Math.max(0, Math.floor((s.hardware.ram_total_gb || 0) - (s.hardware.ram_used_gb || 0)));
  const vramTotal = s.hardware.vram_total_gb || 0;
  const vramFree = Math.max(0, vramTotal - (s.hardware.vram_used_gb || 0));
  const diskFree = s.hardware.disk_free_gb || 0;

  const gpuWeightsGb = pf?.gpu_weights_gb ?? null;
  const diskOutGb = pf?.est_output_gb ?? null;
  const minGpu = pf?.min_gpu_gb ?? 8.0;
  const maxGpu = pf?.max_gpu_gb ?? 16.0;
  const curTarget =
    store.qTargetGib !== null
      ? clamp(store.qTargetGib, minGpu, maxGpu)
      : (gpuWeightsGb ?? minGpu + 0.75 * Math.max(0.01, maxGpu - minGpu));
  const sliderPos = targetToSliderPos(curTarget, minGpu, maxGpu);
  const sliderPct = (sliderPos / SLIDER_STEPS) * 100;

  const diskDeficit = diskOutGb !== null && diskFree > 0 && diskOutGb > diskFree ? diskOutGb - diskFree : 0;

  return `
    <div class="q-hud-root">
      <div class="q-hud-top">
        <div class="q-hud-source">
          <span class="q-arch-badge mono ${arch}">${arch.toUpperCase()}</span>
          ${
            bases.length === 0
              ? `<div class="inline-msg warn">No raw BF16 base models found. Add a directory in Settings or download one from OhRats Hub.</div>`
              : `<select id="q-source" aria-label="Source model">
                  ${bases.map((b) => `<option value="${esc(b.path)}" ${b.path === selModel?.path ? "selected" : ""}>${esc(b.name)} (${b.size_gb.toFixed(1)} GiB)</option>`).join("")}
                </select>`
          }
        </div>
        <div class="q-hud-out mono">
          <span class="muted">OUT</span>
          ${
            _customOutEnabled
              ? `<input id="q-out" type="text" class="q-out-input mono" value="${esc(effectiveOut)}" placeholder="${esc(autoName)}" />`
              : `<span id="q-out-auto" class="q-out-val" title="${esc(effectiveOut)}">${esc(effectiveOut)}</span>`
          }
          ${outExists ? `<span class="q-exists-tag">EXISTS</span>` : ""}
          <button type="button" class="text-action" id="q-toggle-out">${_customOutEnabled ? "Auto" : "Edit"}</button>
        </div>
      </div>

      <div id="q-hud-stats-slot">${renderHudStatsHtml(pf, vramTotal)}</div>
      <div id="q-vram-bar-slot">${renderVramBarHtml(pf, vramTotal)}</div>

      <div class="q-hud-grid">
        <div class="q-hud-col">
          <div class="q-rail-block">
            <div class="q-rail-head">
              <label for="q-target-gib">Target GPU Weights ${infoRich(`
                <span class="tip-title">Continuous GPU Weight Budget</span>
                <span>Drag smoothly across the model's full packable range (1.0 to 16.0 bpw). Water solves Everett's single-multiplier Lagrangian jointly over dense fusion groups and routed MoE experts.</span>
                <span class="tip-links">${leanLink("Allocation/Lagrangian.lean", "Lagrangian.lean")} ${leanLink("Allocation/EnergyDensity.lean", "EnergyDensity.lean")}</span>
              `)}</label>
              <span class="mono q-rail-readout" id="q-target-gib-val">${curTarget.toFixed(2)} GiB${pf ? ` (${(pf.avg_bpw ?? 0).toFixed(2)} bpw | ${(pf.avg_dense_bpw ?? 0).toFixed(1)}b dense)` : ""}</span>
            </div>
            <div class="q-rail-wrap">
              <div class="q-rail-track" aria-hidden="true">
                <div class="q-rail-fill" id="q-target-gib-fill" style="width:${sliderPct.toFixed(2)}%;"></div>
              </div>
              <input
                id="q-target-gib"
                class="q-range"
                type="range"
                min="0"
                max="${SLIDER_STEPS}"
                step="1"
                value="${sliderPos}"
                ${!pf || maxGpu <= minGpu ? "disabled" : ""}
              />
            </div>
            <div class="q-rail-labels mono" aria-hidden="true">
              <span id="q-min-lbl">${minGpu.toFixed(2)} GiB${pf?.min_avg_bpw ? ` (${pf.min_avg_bpw.toFixed(2)} bpw)` : ""}</span>
              <span id="q-max-lbl">${maxGpu.toFixed(2)} GiB${pf?.max_avg_bpw ? ` (${pf.max_avg_bpw.toFixed(2)} bpw)` : ""}</span>
            </div>
          </div>

          <div id="q-desired-ctx-slot">${renderDesiredCtxRailHtml(pf, vramTotal)}</div>
          <div id="q-dist-slot">${renderRateDistHtml(pf)}</div>

          <div class="q-hud-controls-row">
            <div class="q-hud-ctrl-group">
              <span class="q-alloc-k mono">TRANSFORM ${info("Fast Decode: 1-sided RHT with fused Tensor Core decode. Max Quality: 2-sided RHT for lower distortion.")}</span>
              <div class="seg-group" role="group" aria-label="Transform mode">
                <button type="button" class="seg-btn ${store.qMode === "one_sided" ? "active" : ""}" data-qmode="one_sided">Fast Decode</button>
                <button type="button" class="seg-btn ${store.qMode === "two_sided" ? "active" : ""}" data-qmode="two_sided">Max Quality</button>
              </div>
            </div>
            <div class="q-hud-ctrl-group">
              <span class="q-alloc-k mono">RIG</span>
              <div class="seg-group" role="group" aria-label="Packing resource allocation">
                <button type="button" class="seg-btn ${!_manualPackAlloc ? "active" : ""}" data-qalloc="auto">Auto</button>
                <button type="button" class="seg-btn ${_manualPackAlloc ? "active" : ""}" data-qalloc="manual">Manual</button>
              </div>
            </div>
          </div>

          ${
            _manualPackAlloc
              ? `<div class="q-manual-alloc">
                  <div class="q-hw-rails">
                    ${renderHardwareRail("q-threads", "CPU Threads", clamp(store.qThreads, 1, cores), 1, cores, `${Math.round(clamp(store.qThreads, 1, cores))}`)}
                    ${renderHardwareRail("q-ram", "RAM Cap", clamp(store.qMaxRam, 1, ramTotal), 1, ramTotal, `${Math.round(clamp(store.qMaxRam, 1, ramTotal))} GiB`, ramFree, `Free RAM: ${ramFree} GiB`, `free ${ramFree} GiB`, store.qMaxRam > ramFree)}
                  </div>
                  <div class="q-accel-row">
                    <label class="q-accel-toggle">
                      <input id="q-gpu" type="checkbox" ${store.qGpu ? "checked" : ""} />
                      <span>GPU acceleration</span>
                    </label>
                    <span class="mono muted q-accel-chip">${esc(s.hardware.gpu_name)} | ${vramFree.toFixed(1)} GiB free</span>
                  </div>
                </div>`
              : ""
          }

          <div id="q-preflight-slot" class="q-preflight-slot">${renderPreflightHtml()}</div>

          <div class="q-hud-cta">
            <button class="or-button" id="btn-start-quant" ${bases.length === 0 || diskDeficit > 0 ? "disabled" : ""}>Start Pack</button>
            <span class="mono muted" style="font-size:11.5px;" id="q-prev-disk">${diskOutGb !== null ? `${Math.max(0, diskFree - diskOutGb).toFixed(1)} GiB disk free after` : `${diskFree.toFixed(1)} GiB disk free`}</span>
            ${diskDeficit > 0 ? `<span class="inline-msg err">Short ${diskDeficit.toFixed(2)} GiB disk</span>` : ""}
            ${store.quantErr ? `<span class="inline-msg err">${esc(store.quantErr)}</span>` : ""}
            ${store.quantMsg ? `<span class="inline-msg ok">${esc(store.quantMsg)}</span>` : ""}
          </div>
        </div>

        <div class="q-hud-col q-hud-col-right">
          <div id="q-graphs-slot">${renderGraphsGridHtml(pf, s.hardware.gpu_name)}</div>
          <div id="q-ctx-disk-slot">${renderDiskFootprintHtml(pf)}</div>

          <div class="q-hud-sec">
            <div class="q-hud-sec-head">
              <span>PACK QUEUE</span>
              <span class="muted">${s.jobs.length === 0 ? "Idle" : `${s.jobs.length} total`}</span>
            </div>
            ${
              s.jobs.length === 0
                ? `<div class="mono muted" style="font-size:11.5px;">Ready to pack. Base: ${sourceGb.toFixed(1)} GiB BF16.</div>`
                : s.jobs
                    .map((j) => {
                      const pct = Math.round((j.progress || 0) * 100);
                      const dot = j.status === "running" ? "busy" : j.status === "completed" ? "ok" : j.status === "paused" ? "warn" : j.status === "failed" ? "err" : "";
                      return `
                <div class="job-row">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                    <span style="font-weight:600;font-size:13px;">${esc(j.title)}</span>
                    <span class="mono" style="font-size:11px;display:inline-flex;align-items:center;gap:6px;"><span class="dot ${dot}"></span>${esc(j.status)} ${pct}%</span>
                  </div>
                  <div class="prog-track"><div class="prog-fill" style="width:${pct}%;"></div></div>
                  <div class="mono muted" style="font-size:11px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <span>${esc(j.message)}</span>
                    <span class="nowrap">shards: ${j.completed_shards ?? 0}${j.total_shards ? `/${j.total_shards}` : ""} | ETA: ${fmtDuration(j.eta_s)}</span>
                  </div>
                  <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    ${j.status === "running" && j.checkpointable ? `<button class="or-button secondary sm" data-jact="pause" data-jid="${esc(j.id)}">Pause</button>` : ""}
                    ${j.status === "paused" ? `<button class="or-button sm" data-jact="resume" data-jid="${esc(j.id)}">Resume</button>` : ""}
                    ${j.status === "running" || j.status === "paused" ? `<button class="or-button danger sm" data-jid="${esc(j.id)}" data-jact="cancel">Cancel</button>` : ""}
                    ${j.status === "completed" && j.output_path ? `<button class="text-action" data-janalyze="${esc(j.output_path)}">Analyze</button>` : ""}
                  </div>
                </div>`;
                    })
                    .join("")
            }
          </div>
        </div>
      </div>
    </div>
  `;
}

export function bindQuantizeEvents(signal: AbortSignal): void {
  const s = store.snap;
  const bases = s?.models.filter((m) => m.kind === "base_bf16") || [];
  if (!store.qSource && bases[0]) store.qSource = bases[0].path;
  store.qMoe = SUPPORTED_MOE_RATE;

  if (!_manualPackAlloc && s) {
    store.qThreads = Math.max(1, s.hardware.cpu_cores || 1);
    store.qMaxRam = Math.max(1, Math.floor((s.hardware.ram_total_gb || 0) - (s.hardware.ram_used_gb || 0)));
    store.qGpu = (s.hardware.vram_total_gb || 0) - (s.hardware.vram_used_gb || 0) > 0;
  }

  const getSelectedModel = () => bases.find((b) => b.path === store.qSource) || bases[0];

  const getEffectiveOut = (): string => {
    const sel = getSelectedModel();
    if (_customOutEnabled) {
      const inp = document.getElementById("q-out") as HTMLInputElement | null;
      if (inp) store.qOut = inp.value.trim();
      if (store.qOut) return store.qOut;
    }
    return computeAutoOutName(sel, store.preflight, store.qMode);
  };

  const bindDesiredCtxInput = () => {
    const inp = document.getElementById("q-desired-ctx") as HTMLInputElement | null;
    if (!inp) return;
    inp.addEventListener("input", (ev) => {
      const pf = store.preflight;
      const nativeMax = pf?.native_max_context || 0;
      if (!pf || nativeMax <= 0) return;
      const val = clamp(parseInt((ev.target as HTMLInputElement).value, 10) || 0, 0, nativeMax);
      store.qDesiredCtx = val;
      const pct = (val / nativeMax) * 100;
      const maxFit = pf.max_context || 0;
      const exceedsFit = val > maxFit && maxFit > 0;
      const fill = document.getElementById("q-desired-ctx-fill");
      if (fill) {
        fill.style.width = `${pct.toFixed(2)}%`;
        fill.classList.toggle("warn", exceedsFit);
      }
      const readout = document.getElementById("q-desired-ctx-val");
      if (readout) {
        readout.textContent = val > 0 ? `${val.toLocaleString()} tok (...)` : "0 tok (+0.00 GiB KV)";
        readout.classList.toggle("warn", exceedsFit);
      }
      schedulePreflight();
    }, { signal });
  };

  const bindCalibrateBtn = () => {
    const btn = document.getElementById("btn-calibrate-gpu");
    if (!btn) return;
    btn.addEventListener("click", async () => {
      if (_calibratingGpu) return;
      _calibratingGpu = true;
      _calibrateErr = "";
      const graphsSlot = document.getElementById("q-graphs-slot");
      if (graphsSlot) graphsSlot.innerHTML = renderGraphsGridHtml(store.preflight, s?.hardware.gpu_name || "");
      try {
        await api("/api/v1/hardware/calibrate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        });
        _calibratingGpu = false;
        schedulePreflight();
      } catch (err: any) {
        _calibratingGpu = false;
        _calibrateErr = err.message || "GPU calibration failed.";
        if (graphsSlot) {
          graphsSlot.innerHTML = renderGraphsGridHtml(store.preflight, s?.hardware.gpu_name || "");
          bindCalibrateBtn();
        }
      }
    }, { signal });
  };

  bindCalibrateBtn();
  bindDesiredCtxInput();

  const refreshPreflightTargets = () => {
    const pf = store.preflight;
    const vramTotal = s?.hardware.vram_total_gb || 0;
    const slot = document.getElementById("q-preflight-slot");
    if (slot) slot.innerHTML = renderPreflightHtml();
    const hudStatsSlot = document.getElementById("q-hud-stats-slot");
    if (hudStatsSlot) hudStatsSlot.innerHTML = renderHudStatsHtml(pf, vramTotal);
    const vramBarSlot = document.getElementById("q-vram-bar-slot");
    if (vramBarSlot) vramBarSlot.innerHTML = renderVramBarHtml(pf, vramTotal);
    const graphsSlot = document.getElementById("q-graphs-slot");
    if (graphsSlot) {
      graphsSlot.innerHTML = renderGraphsGridHtml(pf, s?.hardware.gpu_name || "");
      bindCalibrateBtn();
    }
    const desiredCtxSlot = document.getElementById("q-desired-ctx-slot");
    const activeCtxEl = document.getElementById("q-desired-ctx");
    if (desiredCtxSlot && document.activeElement !== activeCtxEl) {
      desiredCtxSlot.innerHTML = renderDesiredCtxRailHtml(pf, vramTotal);
      bindDesiredCtxInput();
    } else if (pf && activeCtxEl) {
      const valEl = document.getElementById("q-desired-ctx-val");
      const curCtx = pf.desired_context ?? store.qDesiredCtx;
      const kvGb = pf.desired_kv_gb ?? 0;
      if (valEl) {
        valEl.textContent = curCtx > 0 ? `${curCtx.toLocaleString()} tok (+${kvGb.toFixed(2)} GiB KV)` : "0 tok (+0.00 GiB KV)";
      }
    }
    const distSlot = document.getElementById("q-dist-slot");
    if (distSlot) distSlot.innerHTML = renderRateDistHtml(pf);
    const ctxDiskSlot = document.getElementById("q-ctx-disk-slot");
    if (ctxDiskSlot) ctxDiskSlot.innerHTML = renderDiskFootprintHtml(pf);
    if (!pf || !s) return;

    const minGpu = pf.min_gpu_gb ?? 8.0;
    const maxGpu = pf.max_gpu_gb ?? 16.0;
    const gpuW = pf.gpu_weights_gb ?? pf.est_output_gb;

    if (store.qTargetGib === null || store.qTargetGib < minGpu - 1e-4 || store.qTargetGib > maxGpu + 1e-4) {
      store.qTargetGib = clamp(gpuW, minGpu, maxGpu);
    }

    const slider = document.getElementById("q-target-gib") as HTMLInputElement | null;
    const pos = targetToSliderPos(store.qTargetGib, minGpu, maxGpu);
    if (slider) {
      slider.disabled = maxGpu <= minGpu;
      if (document.activeElement !== slider) {
        slider.value = String(pos);
      }
    }
    const pct = (pos / SLIDER_STEPS) * 100;
    const fill = document.getElementById("q-target-gib-fill");
    if (fill) fill.style.width = `${pct.toFixed(2)}%`;
    const valEl = document.getElementById("q-target-gib-val");
    if (valEl) {
      valEl.textContent = `${store.qTargetGib.toFixed(2)} GiB (${(pf.avg_bpw ?? 0).toFixed(2)} bpw | ${(pf.avg_dense_bpw ?? 0).toFixed(1)}b dense)`;
    }
    const minLbl = document.getElementById("q-min-lbl");
    if (minLbl) minLbl.textContent = `${minGpu.toFixed(2)} GiB${pf.min_avg_bpw ? ` (${pf.min_avg_bpw.toFixed(2)} bpw)` : ""}`;
    const maxLbl = document.getElementById("q-max-lbl");
    if (maxLbl) maxLbl.textContent = `${maxGpu.toFixed(2)} GiB${pf.max_avg_bpw ? ` (${pf.max_avg_bpw.toFixed(2)} bpw)` : ""}`;

    const diskFree = s.hardware.disk_free_gb || 0;
    const rs = document.getElementById("q-rate-summary");
    if (rs) rs.textContent = `${(pf.avg_bpw ?? 0).toFixed(2)} bpw eff`;
    const ctxChip = document.getElementById("q-ctx-chip");
    if (ctxChip) {
      ctxChip.textContent = pf.is_drafter
        ? "speculative drafter (shares target KV)"
        : pf.max_context
          ? `fits ${fmtCtx(pf.max_context)} / ${fmtCtx(pf.native_max_context || pf.max_context)} native`
          : "";
    }

    const outName = getEffectiveOut();
    if (!_customOutEnabled) {
      store.qOut = outName;
      const outEl = document.getElementById("q-out-auto");
      if (outEl) {
        outEl.textContent = outName;
        outEl.title = outName;
      }
    }

    const prevGpu = document.getElementById("q-prev-gpu");
    if (prevGpu) prevGpu.textContent = `${gpuW.toFixed(2)} GiB`;
    const prevOut = document.getElementById("q-prev-out");
    if (prevOut) prevOut.textContent = `${pf.est_output_gb.toFixed(2)} GiB`;
    const prevDisk = document.getElementById("q-prev-disk");
    if (prevDisk) prevDisk.textContent = `${Math.max(0, diskFree - pf.est_output_gb).toFixed(1)} GiB free`;
    const startBtn = document.getElementById("btn-start-quant") as HTMLButtonElement | null;
    if (startBtn) startBtn.disabled = bases.length === 0 || (diskFree > 0 && pf.est_output_gb > diskFree);
  };

  const updateRailDom = (id: string, val: number, min: number, max: number, text: string, warn = false) => {
    const fill = document.getElementById(`${id}-fill`);
    const readout = document.getElementById(`${id}-val`);
    const pct = clamp(((val - min) / Math.max(0.05, max - min)) * 100, 0, 100);
    if (fill) {
      fill.style.width = `${pct.toFixed(2)}%`;
      fill.classList.toggle("warn", warn);
    }
    if (readout) {
      readout.textContent = text;
      readout.classList.toggle("warn", warn);
    }
  };

  document.getElementById("q-source")?.addEventListener("change", (ev) => {
    store.qSource = (ev.target as HTMLSelectElement).value;
    store.qTargetGib = null;
    store.qDesiredCtx = 0;
    store.preflight = null;
    _lastPreflightKey = "";
    schedulePreflight();
    triggerRender();
  }, { signal });

  document.getElementById("q-toggle-out")?.addEventListener("click", () => {
    _customOutEnabled = !_customOutEnabled;
    if (_customOutEnabled && !store.qOut) store.qOut = getEffectiveOut();
    triggerRender();
  }, { signal });

  document.getElementById("q-target-gib")?.addEventListener("input", (ev) => {
    const pf = store.preflight;
    if (!pf) return;
    const minGpu = pf.min_gpu_gb ?? 8.0;
    const maxGpu = pf.max_gpu_gb ?? 16.0;
    const pos = clamp(parseInt((ev.target as HTMLInputElement).value, 10) || 0, 0, SLIDER_STEPS);
    store.qTargetGib = sliderPosToTarget(pos, minGpu, maxGpu);
    const frac = pos / SLIDER_STEPS;
    const pct = frac * 100;
    const fill = document.getElementById("q-target-gib-fill");
    if (fill) fill.style.width = `${pct.toFixed(2)}%`;
    const readout = document.getElementById("q-target-gib-val");
    if (readout) {
      const estBpw =
        pf.min_avg_bpw !== undefined && pf.max_avg_bpw !== undefined
          ? pf.min_avg_bpw + frac * (pf.max_avg_bpw - pf.min_avg_bpw)
          : pf.avg_bpw;
      readout.textContent = estBpw !== undefined
        ? `${store.qTargetGib.toFixed(2)} GiB (~${estBpw.toFixed(2)} bpw)`
        : `${store.qTargetGib.toFixed(2)} GiB`;
    }
    // Seamless 60 FPS live preview across all 4 graphs + hero HUD stats while dragging
    const graphsSlot = document.getElementById("q-graphs-slot");
    if (graphsSlot && pf.speed_curve && pf.speed_curve.length >= 2) {
      graphsSlot.innerHTML = renderGraphsGridHtml(pf, s?.hardware.gpu_name || "", store.qTargetGib);
    }
    const hudStatsSlot = document.getElementById("q-hud-stats-slot");
    if (hudStatsSlot && pf.speed_curve && pf.speed_curve.length >= 2) {
      const pts = pf.speed_curve;
      const g = store.qTargetGib;
      const estBpw = interpCurveAt(pts, g, "bpw") ?? pf.avg_bpw;
      const estSnr = interpCurveAt(pts, g, "snr_db") ?? pf.weight_snr_db;
      const estGain = interpCurveAt(pts, g, "gain_pct") ?? pf.uniform_mse_gain_pct;
      const estGap = interpCurveAt(pts, g, "shannon_gap_db") ?? pf.shannon_gap_db;
      const estTps = interpCurveAt(pts, g, "tok_s") ?? pf.est_tok_s;
      const estMs = interpCurveAt(pts, g, "step_ms") ?? pf.draft_step_ms;
      const deltaG = g - (pf.gpu_weights_gb ?? g);
      const previewPf: QuantPreflight = {
        ...pf,
        gpu_weights_gb: g,
        runtime_vram_gb: (pf.runtime_vram_gb ?? g) + deltaG,
        est_output_gb: Math.max(0, (pf.est_output_gb ?? g) + deltaG),
        avg_bpw: estBpw,
        weight_snr_db: estSnr,
        uniform_mse_gain_pct: estGain,
        shannon_gap_db: estGap,
        est_tok_s: estTps,
        draft_step_ms: estMs,
      };
      hudStatsSlot.innerHTML = renderHudStatsHtml(previewPf, s?.hardware.vram_total_gb || 0);
    }
    schedulePreflight();
  }, { signal });

  document.querySelectorAll<HTMLButtonElement>("[data-qmode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      store.qMode = btn.dataset.qmode === "two_sided" ? "two_sided" : "one_sided";
      document.querySelectorAll("[data-qmode]").forEach((b) => b.classList.toggle("active", b === btn));
      schedulePreflight();
    }, { signal });
  });

  document.querySelectorAll<HTMLButtonElement>("[data-qalloc]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const wantManual = btn.dataset.qalloc === "manual";
      if (wantManual === _manualPackAlloc) return;
      _manualPackAlloc = wantManual;
      if (!_manualPackAlloc && s) {
        store.qThreads = Math.max(1, s.hardware.cpu_cores || 1);
        store.qMaxRam = Math.max(1, Math.floor((s.hardware.ram_total_gb || 0) - (s.hardware.ram_used_gb || 0)));
        store.qGpu = (s.hardware.vram_total_gb || 0) - (s.hardware.vram_used_gb || 0) > 0;
        schedulePreflight();
      }
      triggerRender();
    }, { signal });
  });

  document.getElementById("q-threads")?.addEventListener("input", (ev) => {
    if (!s) return;
    const cores = Math.max(1, s.hardware.cpu_cores || 1);
    store.qThreads = clamp(parseInt((ev.target as HTMLInputElement).value, 10) || 1, 1, cores);
    updateRailDom("q-threads", store.qThreads, 1, cores, `${store.qThreads}`);
    schedulePreflight();
  }, { signal });

  document.getElementById("q-ram")?.addEventListener("input", (ev) => {
    if (!s) return;
    const ramTotal = Math.max(1, Math.ceil(s.hardware.ram_total_gb || 1));
    const ramFree = Math.max(0, Math.floor((s.hardware.ram_total_gb || 0) - (s.hardware.ram_used_gb || 0)));
    store.qMaxRam = clamp(parseFloat((ev.target as HTMLInputElement).value) || 1, 1, ramTotal);
    updateRailDom("q-ram", store.qMaxRam, 1, ramTotal, `${Math.round(store.qMaxRam)} GiB`, store.qMaxRam > ramFree);
    schedulePreflight();
  }, { signal });

  document.getElementById("q-gpu")?.addEventListener("change", (ev) => {
    store.qGpu = (ev.target as HTMLInputElement).checked;
    schedulePreflight();
  }, { signal });

  document.getElementById("q-out")?.addEventListener("input", () => {
    schedulePreflight();
  }, { signal });

  window.addEventListener("water:preflight", refreshPreflightTargets, { signal });

  if (store.qSource) {
    const outName = getEffectiveOut();
    if (!_customOutEnabled) store.qOut = outName;
    const key = preflightKey(outName);
    if (key !== _lastPreflightKey && !store.preflight) {
      _lastPreflightKey = key;
      schedulePreflight();
    }
  }

  const startPack = async (forceUnload = false) => {
    const outName = getEffectiveOut();
    store.qOut = outName;
    const targetGib = store.qTargetGib ?? store.preflight?.gpu_weights_gb ?? null;
    try {
      await api("/api/v1/quantize/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_path: store.qSource,
          output_name: outName,
          dense_rate: store.qDense,
          moe_rate: store.qMoe,
          target_gib: targetGib,
          mode: store.qMode,
          max_threads: store.qThreads,
          max_ram_gb: store.qMaxRam,
          gpu_offload: store.qGpu,
          force_unload: forceUnload,
        }),
      });
      store.quantErr = "";
      store.quantMsg = "Pack started.";
      await loadState();
    } catch (err: any) {
      if (err.busy && err.lease?.state === "serving" && !forceUnload) {
        store.confirmModal = {
          title: "Unload serving model",
          body: `Unload ${err.lease.label} from GPU to start packing?`,
          confirmLabel: "Unload & Pack",
          onConfirm: async () => {
            await startPack(true);
          },
        };
        triggerRender();
      } else {
        store.quantErr = err.message;
        triggerRender();
      }
    }
  };

  document.getElementById("btn-start-quant")?.addEventListener("click", () => startPack(false), { signal });

  document.querySelectorAll<HTMLButtonElement>("[data-jact]").forEach((el) => {
    el.addEventListener("click", async () => {
      const act = el.dataset.jact!;
      const jid = el.dataset.jid!;
      const runAct = async (forceUnload = false) => {
        try {
          await api(`/api/v1/jobs/${jid}/${act}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ force_unload: forceUnload }),
          });
          store.quantErr = "";
          await loadState();
        } catch (err: any) {
          if (act === "resume" && err.busy && err.lease?.state === "serving" && !forceUnload) {
            store.confirmModal = {
              title: "Unload serving model",
              body: `Unload ${err.lease.label} from GPU to resume packing?`,
              confirmLabel: "Unload & Resume",
              onConfirm: async () => {
                await runAct(true);
              },
            };
            triggerRender();
          } else {
            store.quantErr = err.message;
            triggerRender();
          }
        }
      };
      await runAct(false);
    }, { signal });
  });

  document.querySelectorAll<HTMLButtonElement>("[data-janalyze]").forEach((el) => {
    el.addEventListener("click", () => {
      const path = el.dataset.janalyze || "";
      window.location.href = `/analyze?path=${encodeURIComponent(path)}`;
    }, { signal });
  });
}

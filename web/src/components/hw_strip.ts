import type { StateSnapshot } from "../generated/types";
import { esc } from "./ui";

const MAX_SAMPLES = 48;

interface HwSample {
  vramPct: number;
  ramPct: number;
  swapPct: number;
  cpuPct: number;
  tempC: number;
}

const _history: HwSample[] = [];
let _lastPushAt = 0;

export function recordHwSample(snap: StateSnapshot | null | undefined, force = false): void {
  if (!snap) return;
  const now = Date.now();
  if (!force && _history.length > 0 && now - _lastPushAt < 750) return;
  _lastPushAt = now;
  const h = snap.hardware;
  const pct = (u: number, t: number) => (t > 0 ? Math.max(0, Math.min(100, (u / t) * 100)) : 0);
  _history.push({
    vramPct: pct(h.vram_used_gb, h.vram_total_gb),
    ramPct: pct(h.ram_used_gb, h.ram_total_gb),
    swapPct: pct(h.swap_used_gb, h.swap_total_gb),
    cpuPct: Math.max(0, Math.min(100, h.cpu_used_pct)),
    tempC: h.gpu_temp_c,
  });
  if (_history.length > MAX_SAMPLES) {
    _history.splice(0, _history.length - MAX_SAMPLES);
  }
}

function isoCellBar(pct: number, cells = 14): string {
  const filled = (Math.max(0, Math.min(100, pct)) / 100) * cells;
  const cellW = 5.4;
  const gap = 0.9;
  const h = 7.5;
  const dx = 2.0;
  const dy = 2.5;
  const W = cells * (cellW + gap) + dx + 1;
  const H = h + dy + 1;
  const parts: string[] = [];

  for (let i = 0; i < cells; i++) {
    const x = 0.5 + i * (cellW + gap);
    const y = dy + 0.5;
    const isFull = i < Math.floor(filled);
    const isPartial = !isFull && i < filled;
    const fillOp = isFull ? 0.88 : isPartial ? 0.45 : 0.0;
    const topOp = isFull ? 0.46 : isPartial ? 0.25 : 0.05;
    const sideOp = isFull ? 0.34 : isPartial ? 0.18 : 0.04;

    // Front face
    parts.push(
      `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${cellW.toFixed(1)}" height="${h.toFixed(1)}" ` +
        `fill="currentColor" fill-opacity="${fillOp.toFixed(2)}" stroke="currentColor" stroke-opacity="0.48" stroke-width="0.6"/>`
    );
    // Top extruded bevel
    parts.push(
      `<polygon points="${x.toFixed(1)},${y.toFixed(1)} ${(x + dx).toFixed(1)},${(y - dy).toFixed(1)} ${(x + cellW + dx).toFixed(1)},${(y - dy).toFixed(1)} ${(x + cellW).toFixed(1)},${y.toFixed(1)}" ` +
        `fill="currentColor" fill-opacity="${topOp.toFixed(2)}" stroke="currentColor" stroke-opacity="0.32" stroke-width="0.5"/>`
    );
    // Right extruded bevel on last cell only for crisp silhouette
    if (i === cells - 1) {
      parts.push(
        `<polygon points="${(x + cellW).toFixed(1)},${y.toFixed(1)} ${(x + cellW + dx).toFixed(1)},${(y - dy).toFixed(1)} ${(x + cellW + dx).toFixed(1)},${(y + h - dy).toFixed(1)} ${(x + cellW).toFixed(1)},${(y + h).toFixed(1)}" ` +
          `fill="currentColor" fill-opacity="${sideOp.toFixed(2)}" stroke="currentColor" stroke-opacity="0.36" stroke-width="0.5"/>`
      );
    }
  }
  return `<svg class="hw-bar-svg" viewBox="0 0 ${W.toFixed(1)} ${H.toFixed(1)}" width="${Math.round(W)}" height="${Math.round(H)}" aria-hidden="true">${parts.join("")}</svg>`;
}

function sparkline(
  values: number[],
  minVal: number,
  maxVal: number,
  w: number,
  h: number,
  opts?: { grid?: boolean; dottedFlat?: boolean }
): string {
  const n = values.length;
  const span = Math.max(maxVal - minVal, 1e-6);
  const bg: string[] = [];

  if (opts?.grid) {
    for (let gi = 1; gi < 4; gi++) {
      const y = (h * gi) / 4;
      bg.push(`<line x1="0" y1="${y.toFixed(1)}" x2="${w}" y2="${y.toFixed(1)}" stroke="currentColor" stroke-opacity="0.14" stroke-width="0.5"/>`);
    }
    for (let gx = 10; gx < w; gx += 10) {
      bg.push(`<line x1="${gx}" y1="0" x2="${gx}" y2="${h}" stroke="currentColor" stroke-opacity="0.12" stroke-width="0.5"/>`);
    }
    bg.push(`<rect x="0.25" y="0.25" width="${(w - 0.5).toFixed(1)}" height="${(h - 0.5).toFixed(1)}" fill="none" stroke="currentColor" stroke-opacity="0.22" stroke-width="0.5"/>`);
  }

  if (n === 0) {
    return `<svg class="hw-spark-svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" aria-hidden="true">${bg.join("")}</svg>`;
  }

  // Flat near-zero dotted style matching the reference SWAP display
  const allSame = n > 1 && values.every((v) => Math.abs(v - values[0]) < 0.3);
  if (opts?.dottedFlat && allSame && values[0] < 15) {
    return `<svg class="hw-spark-svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" aria-hidden="true">${bg.join("")}<line x1="0" y1="${(h - 1.5).toFixed(1)}" x2="${w}" y2="${(h - 1.5).toFixed(1)}" stroke="currentColor" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="1.5 2"/></svg>`;
  }

  const pts = n === 1
    ? [[0, h - 1 - ((values[0] - minVal) / span) * (h - 2)], [w, h - 1 - ((values[0] - minVal) / span) * (h - 2)]]
    : values.map((v, i) => [
        (i / (n - 1)) * w,
        h - 1 - Math.max(0, Math.min(1, (v - minVal) / span)) * (h - 2),
      ]);

  const linePts = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaPts = `0,${h} ${linePts} ${w},${h}`;

  return (
    `<svg class="hw-spark-svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" aria-hidden="true">` +
    `${bg.join("")}` +
    `<polygon points="${areaPts}" fill="currentColor" fill-opacity="0.18"/>` +
    `<polyline points="${linePts}" fill="none" stroke="currentColor" stroke-opacity="0.92" stroke-width="1.15" stroke-linejoin="round"/>` +
    `</svg>`
  );
}

function tempRuler(tempC: number, minC = 20, maxC = 95): string {
  const w = 44;
  const h = 11;
  const frac = Math.max(0, Math.min(1, (tempC - minC) / (maxC - minC)));
  const fillW = frac * w;
  const ticks: string[] = [];
  for (let i = 0; i <= 14; i++) {
    const x = (i / 14) * w;
    const tall = i % 7 === 0 ? 4.2 : 2.5;
    ticks.push(`<line x1="${x.toFixed(1)}" y1="${(5 - tall).toFixed(1)}" x2="${x.toFixed(1)}" y2="5" stroke="currentColor" stroke-opacity="0.55" stroke-width="0.6"/>`);
  }
  const markerX = fillW.toFixed(1);
  return (
    `<svg class="hw-bar-svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" aria-hidden="true">` +
    `${ticks.join("")}` +
    `<rect x="0.3" y="6.2" width="${(w - 0.6).toFixed(1)}" height="3.2" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-opacity="0.40" stroke-width="0.5"/>` +
    `<rect x="0.3" y="6.2" width="${Math.max(0, fillW - 0.3).toFixed(1)}" height="3.2" fill="currentColor" fill-opacity="0.75"/>` +
    `<line x1="${markerX}" y1="5.2" x2="${markerX}" y2="10.8" stroke="currentColor" stroke-width="1"/>` +
    `</svg>`
  );
}

export function renderHwStripHtml(snap: StateSnapshot | null | undefined): string {
  if (!snap) return `<span class="hw-connecting">connecting</span>`;
  recordHwSample(snap);
  const h = snap.hardware;
  const busy = snap.lease.state !== "idle";

  const vramHist = _history.map((s) => s.vramPct);
  const ramHist = _history.map((s) => s.ramPct);
  const swapHist = _history.map((s) => s.swapPct);
  const cpuHist = _history.map((s) => s.cpuPct);
  const tempHist = _history.map((s) => s.tempC);

  const curVram = h.vram_total_gb > 0 ? (h.vram_used_gb / h.vram_total_gb) * 100 : 0;
  const curRam = h.ram_total_gb > 0 ? (h.ram_used_gb / h.ram_total_gb) * 100 : 0;
  const curSwap = h.swap_total_gb > 0 ? (h.swap_used_gb / h.swap_total_gb) * 100 : 0;

  const lease = busy
    ? `<span class="hw-lease"><span class="dot busy"></span>${esc(snap.lease.label)}</span>`
    : "";

  return `${lease}
    <div class="hw-mod" title="GPU VRAM usage and history (${vramHist.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">VRAM</span><span class="hw-mod-v">${h.vram_used_gb.toFixed(1)}/${h.vram_total_gb.toFixed(0)}G</span></div>
      <div class="hw-mod-body">${isoCellBar(curVram, 12)}${sparkline(vramHist, 0, 100, 36, 11)}</div>
    </div>
    <div class="hw-mod hw-hide-sm" title="System RAM usage and history (${ramHist.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">RAM</span><span class="hw-mod-v">${h.ram_used_gb.toFixed(1)}/${h.ram_total_gb.toFixed(0)}G</span></div>
      <div class="hw-mod-body">${isoCellBar(curRam, 12)}${sparkline(ramHist, 0, 100, 36, 11)}</div>
    </div>
    <div class="hw-mod hw-hide-md" title="Swap usage and history (${swapHist.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">SWAP</span><span class="hw-mod-v">${h.swap_used_gb.toFixed(1)}/${h.swap_total_gb.toFixed(0)}G</span></div>
      <div class="hw-mod-body">${isoCellBar(curSwap, 12)}${sparkline(swapHist, 0, 100, 36, 11, { dottedFlat: true })}</div>
    </div>
    <div class="hw-mod hw-hide-sm" title="CPU utilization history (${cpuHist.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">CPU</span><span class="hw-mod-v">${h.cpu_used_pct.toFixed(0)}%</span></div>
      <div class="hw-mod-body">${sparkline(cpuHist, 0, 100, 96, 13, { grid: true })}</div>
    </div>
    <div class="hw-mod" title="GPU temperature history (${tempHist.length} samples)">
      <div class="hw-mod-head"><span class="hw-mod-k">TEMP</span><span class="hw-mod-v">${h.gpu_temp_c.toFixed(0)}C</span></div>
      <div class="hw-mod-body">${tempRuler(h.gpu_temp_c)}${sparkline(tempHist, 20, 95, 56, 12)}</div>
    </div>
    <div class="hw-mod hw-hide-md" title="Free disk space on output drive">
      <div class="hw-mod-head"><span class="hw-mod-k">DISK</span><span class="hw-mod-v">${h.disk_free_gb.toFixed(0)}G FREE</span></div>
    </div>`;
}

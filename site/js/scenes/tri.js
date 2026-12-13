import { Scene, C, clamp, lerp, ease, tri, SERIF } from '../engine.js';

// rectangle k (0..3) of the pinwheel, and which triangle half (0 or 1) a dot belongs to
function pin(x, y, m) {
  for (let k = 0; k < 4; k++) {
    if (x >= 1 && x <= m && y >= 0 && y <= m) return [k, y <= x - 1 ? 0 : 1];
    [x, y] = [y, -x];
  }
  return [-1, 0];
}
const RECT = ['#49d8ff', '#ffb547', '#ff6fa8', '#a98bff'];
const HALF = ['#2a86b8', '#b07a2a', '#a8456f', '#6a55b0'];
const VEC = [2, 0, 3, 1];

// Staged geometric proof of (2m+1)^2 = 1 + 8 tri(m), hence u^2 = 1/4 + 2 tri(m).
export class Tri extends Scene {
  constructor(app) {
    super(app);
    this.title = 'squares of half integers';
    for (const k of ['line', 'grid', 'center', 'rect', 'half', 'pull', 'count', 'vec', 'budget']) this[k] = this.tw(0);
    this.mT = this.tw(5); this.m = 5;
  }
  layout(W, H, A) {
    this.A = A;
    const w = A.x1 - A.x0, h = A.y1 - A.y0;
    this.sq = { cx: A.x0 + w * 0.3, cy: A.y0 + h * 0.52, r: Math.min(w * 0.26, h * 0.4) };
    this.rx = A.x0 + w * 0.6;
  }
  reset() {
    for (const k of ['line', 'grid', 'center', 'rect', 'half', 'pull', 'count', 'vec', 'budget']) this[k].snap(0);
    this.mT.snap(5); this.m = 5;
  }
  update() { if (this.mT.v !== this._lm) { this._lm = this.mT.v; this.m = Math.round(this.mT.v); } }
  draw(g, t) {
    const A = this.A;
    // half-integer number line
    const la = this.line.v * (1 - this.grid.v);
    if (la > 0.01) {
      const x0 = A.x0 + 30, x1 = A.x1 - 30, y = A.y0 + (A.y1 - A.y0) * 0.45, X = u => lerp(x0, x1, (u + 7) / 14);
      g.line(x0, y, x1, y, C.dim, 1, 0.6 * la);
      for (let k = -7; k <= 7; k++) { g.line(X(k), y - 4, X(k), y + 4, C.dim, 1, 0.5 * la); g.text(String(k), X(k), y + 22, { size: 11, color: C.dim, a: la, align: 'center' }); }
      for (let k = -7; k < 7; k++) { const u = k + 0.5, hot = u === 5.5; g.glow(X(u), y, hot ? 30 : 14, hot ? C.amber : C.phos, (hot ? 0.9 : 0.5) * la); g.dot(X(u), y, hot ? 5 : 3, hot ? C.amber : C.phos, la); }
      g.text('u = 5.5 = m + ½,   m = 5', X(5.5), y - 26, { size: 14, color: C.amber, a: la, align: 'center' });
      g.label('half integers sit between the whole numbers', x0, y - 60, { a: la });
    }
    const ga = this.grid.v * (1 - this.vec.v);
    if (ga > 0.01) this.drawSquare(g, ga);
    if (this.vec.v > 0.01) this.drawVector(g, this.vec.v);
  }
  drawSquare(g, a) {
    const m = this.m, n = 2 * m + 1, { cx, cy, r } = this.sq;
    const step = Math.min(32, (2 * r) / Math.max(n, 5));
    const rows = this.grid.v * n, ca = this.center.v, ra = this.rect.v * 4, ha = this.half.v, pl = ease.io(this.pull.v);
    for (let x = -m; x <= m; x++) for (let y = -m; y <= m; y++) {
      if (m - y >= rows) continue;
      const [k, hf] = x === 0 && y === 0 ? [-1, 0] : pin(x, y, m);
      let col = C.dim, al = 0.55, px = cx + x * step, py = cy - y * step;
      if (k < 0) { col = '#ffffff'; al = 0.55 + 0.45 * ca; }
      else if (ra > k) {
        const on = clamp(ra - k);
        col = ha > 0.5 && hf ? HALF[k] : RECT[k]; al = 0.55 + 0.45 * on;
        // move each triangle outward with its rectangle, and the two halves apart across the staircase
        let dx = 0.75 + (hf ? -0.55 : 0.55), dy = 0.4 + (hf ? 0.55 : -0.55);
        for (let i = 0; i < k; i++) [dx, dy] = [-dy, dx];
        px += dx * pl * step * 1.6; py -= dy * pl * step * 1.6;
      }
      if (k < 0 && ca > 0.01) g.glow(px, py, step * 1.4, '#ffffff', 0.6 * ca * a);
      g.dot(px, py, Math.max(1.6, step * 0.17), col, al * a);
    }
    // readouts, one line per proved step
    const x = this.rx, y0 = this.A.y0 + 30, rows2 = [
      [this.grid.v, `2u = 2m + 1 = ${n}`, `so u² = ${n}² ÷ 4: count the ${n * n} dots`, C.paper],
      [ca, '1 center dot', 'every odd square has exactly one', '#ffffff'],
      [this.rect.v, `4 rectangles of ${m} × ${m + 1} = ${m * (m + 1)}`, 'a pinwheel: each is the last one turned a quarter', C.phos],
      [ha, `each rectangle = 2 triangles of ${tri(m)}`, `${tri(m)} = ${Array.from({ length: m }, (_, i) => i + 1).join(' + ') || '0'}, the triangle number tri(${m})`, C.amber],
      [this.count.v, `${n * n} = 1 + 8 × ${tri(m)}`, `÷ 4:   ${(m + 0.5).toFixed(1)}² = ${((m + 0.5) ** 2).toFixed(2)} = ¼ + 2 × ${tri(m)}`, C.amber],
    ];
    rows2.forEach(([v, big, small, col], i) => {
      const b = clamp(v) * a;
      if (b < 0.01) return;
      const y = y0 + i * 66;
      g.text(big, x, y + 26, { font: SERIF, size: 28, color: col, a: b, glow: 6 });
      g.text(small, x, y + 46, { size: 12, color: C.dim, a: b });
    });
  }
  // a vector's energy is a sum of triangles, capped by a budget K
  drawVector(g, a) {
    const A = this.A, w = A.x1 - A.x0, x0 = A.x0 + w * 0.04, cw = w * 0.12, base = A.y0 + (A.y1 - A.y0) * 0.7, u = Math.min(28, (A.y1 - A.y0) * 0.065, cw / 4);
    g.label('a vector with D = 4 coordinates:  u = (2.5, 0.5, 3.5, 1.5)', x0, A.y0 + 30, { a });
    let total = 0;
    VEC.forEach((m, i) => {
      const cx = x0 + (i + 0.5) * cw;
      for (let r = 0; r < m; r++) for (let c = 0; c <= r; c++) { const px = cx + (c - r / 2) * u, py = base - (m - r - 0.5) * u; g.glow(px, py, u * 0.9, RECT[i], 0.35 * a); g.dot(px, py, Math.max(3, u * 0.2), RECT[i], a); }
      g.text(`m = ${m}`, cx, base + 22, { size: 12, color: C.dim, a, align: 'center' });
      g.text(`tri = ${tri(m)}`, cx, base + 40, { size: 12, color: RECT[i], a, align: 'center' });
      total += tri(m);
    });
    const x = A.x0 + w * 0.56, y = A.y0 + 60;
    g.text(`‖u‖² = 4 × ¼ + 2 × (${VEC.map(tri).join(' + ')})`, x, y, { font: SERIF, size: 26, color: C.paper, a, glow: 6 });
    g.text(`= 1 + 2 × ${total} = 21`, x, y + 34, { font: SERIF, size: 26, color: C.amber, a, glow: 6 });
    g.text('check: 6.25 + 0.25 + 12.25 + 2.25 = 21', x, y + 58, { size: 12, color: C.dim, a });
    const b = this.budget.v * a;
    if (b > 0.01) {
      const bx = x, by = y + 120, bw = Math.min(360, A.x1 - x - 20), K = 10;
      g.label(`budget K = ${K}:  sum of triangles ≤ K`, bx, by - 10, { a: b });
      g.path([[bx, by], [bx + bw, by], [bx + bw, by + 16], [bx, by + 16]], C.dim, 1, b, true);
      let acc = 0;
      VEC.forEach((m, i) => { const t0 = tri(m); if (!t0) return; g.fillPoly([[bx + bw * acc / K, by + 2], [bx + bw * (acc + t0) / K, by + 2], [bx + bw * (acc + t0) / K, by + 14], [bx + bw * acc / K, by + 14]], RECT[i], 0.8 * b); acc += t0; });
      g.text('so ‖u‖² ≤ D/4 + 2K = 21', bx, by + 40, { size: 14, color: C.phos, a: b });
      g.text('every codeword sits inside one ball', bx, by + 60, { size: 13, color: C.phos, a: b });
    }
  }
  beats = [
    { run: s => s.line.set(1, 1.2), hold: 1.2 },
    { cut: true, run: s => s.grid.set(1, 2.5, t => t), hold: 1.5 },
    { run: s => s.center.set(1, 0.8), hold: 1 },
    { run: s => s.rect.set(1, 3, t => t), hold: 1.5 },
    { run: s => s.half.set(1, 1), hold: 1.5 },
    { run: s => s.pull.set(1, 1.6), hold: 1.5 },
    { run: s => { s.count.set(1, 1); s.tex('id', '\\big(m + \\tfrac12\\big)^2 \\;=\\; \\tfrac14 + 2\\,\\mathrm{tri}(m)', () => [s.rx, s.A.y0 + 30 + 5 * 66 + 30], { size: 26, cls: 'hot', cap: 'for every whole number m' }); }, hold: 1.5 },
    { run: s => s.mT.set(1, 2.5, t => t), hold: 1 },
    { run: s => { s.mT.set(7, 3, t => t); }, hold: 1.5 },
    { cut: true, run: s => { s.hideTex('id'); s.vec.set(1, 1); }, hold: 1.5 },
    { run: s => { s.budget.set(1, 1); s.tex('ball', '\\lVert u\\rVert^2 = \\tfrac{D}{4} + 2\\textstyle\\sum_t \\mathrm{tri}(m_t) \\;\\le\\; \\tfrac{D}{4} + 2K', () => [s.A.x0 + (s.A.x1 - s.A.x0) * 0.56, s.A.y1 - 60], { size: 24, cls: 'warm', cap: 'a ball, counted in integers' }); }, hold: 2 },
  ];
}

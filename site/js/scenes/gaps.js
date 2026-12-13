import { Scene, Cam, C, clamp, lerp, rng, TAU, SERIF, ease } from '../engine.js';

const dB = x => 10 * Math.log10(x);
const lgamma = z => { // Lanczos
  const g = 7, p = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1; let x = p[0];
  for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(TAU) + (z + 0.5) * Math.log(t) - t + Math.log(x);
};
const shapingdB = m => dB(Math.pow(1 + 2 / m, (m + 2) / 2) / Math.E);

function clipPoly(poly, nx, ny, d) { // keep n.x <= d
  const out = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const da = a[0] * nx + a[1] * ny - d, db = b[0] * nx + b[1] * ny - d;
    if (da <= 0) out.push(a);
    if ((da <= 0) !== (db <= 0)) { const k = da / (da - db); out.push([lerp(a[0], b[0], k), lerp(a[1], b[1], k)]); }
  }
  return out;
}
function voronoi(v1, v2) {
  let poly = [[-9, -9], [9, -9], [9, 9], [-9, 9]];
  for (const [i, j] of [[1, 0], [0, 1], [1, 1], [1, -1], [-1, 0], [0, -1], [-1, -1], [-1, 1], [2, -1], [-2, 1], [1, -2], [-1, 2]]) {
    const w = [i * v1[0] + j * v2[0], i * v1[1] + j * v2[1]];
    poly = clipPoly(poly, w[0], w[1], (w[0] * w[0] + w[1] * w[1]) / 2);
  }
  return poly;
}
function polyG(poly) { // normalized second moment in 2D: (1/2) * I / A^2
  let A = 0, I = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x0, y0] = poly[i], [x1, y1] = poly[(i + 1) % poly.length];
    const cr = x0 * y1 - x1 * y0;
    A += cr / 2;
    I += cr * (x0 * x0 + x0 * x1 + x1 * x1 + y0 * y0 + y0 * y1 + y1 * y1) / 12;
  }
  return 0.5 * Math.abs(I) / (A * A);
}

export class Gaps extends Scene {
  constructor(app) {
    super(app);
    this.title = 'packing and shaping';
    const r = rng(21);
    this.pts2 = Array.from({ length: 520 }, () => [r.gauss() * 1.5, r.gauss() * 1.5]);
    this.pts3 = Array.from({ length: 900 }, () => [r.gauss() * 0.42, r.gauss() * 0.42, r.gauss() * 0.42]);
    this.cam = new Cam({ dist: 6, spin: 0.12, pitch: 0.4 });
    this.A2 = this.tw(0); this.morph = this.tw(0); this.axes = this.tw(0); this.one = this.tw(0); this.cloud = this.tw(0); this.cells = this.tw(0); this.gRead = this.tw(0);
    this.B3 = this.tw(0); this.dens = this.tw(0); this.sm = this.tw(0); this.goal = this.tw(0); this.hl = this.tw(0); this.cubeHi = this.tw(0);
    this.Dt = this.tw(3);
    this.D = 3;
    this.sDim = this.slider({ label: 'dimension  D', min: 1, max: 1024, log: true, value: 3, fmt: v => Math.round(v).toString(), onChange: v => { this.D = Math.round(v); this.Dt.snap(this.D); }, color: C.phos });
  }
  layout(W, H, A) {
    this.A = A;
    this.cA = [(A.x0 + A.x1) / 2, (A.y0 + A.y1) / 2];
    this.unit = Math.min(A.x1 - A.x0, A.y1 - A.y0) * 0.16;
    const split = A.x0 + (A.x1 - A.x0) * 0.42;
    this.cam.cx = (A.x0 + split) / 2; this.cam.cy = (A.y0 + A.y1) / 2;
    this.cam.scale = Math.min(split - A.x0, A.y1 - A.y0) * 0.26;
    this.dp = { x0: split + 50, x1: A.x1 - 10, y0: A.y0 + 30, y1: A.y0 + (A.y1 - A.y0) * 0.4 };
    this.sp = { x0: split + 50, x1: A.x1 - 10, y0: A.y0 + (A.y1 - A.y0) * 0.58, y1: A.y1 - 20 };
    Object.assign(this.sDim, { x: A.x0 + 10, y: A.y1 - 10, len: Math.min(280, split - A.x0 - 40) });
  }
  reset() {
    for (const k of ['A2', 'morph', 'B3', 'dens', 'sm', 'goal', 'hl', 'cubeHi', 'axes', 'one', 'cloud', 'cells', 'gRead']) this[k].snap(0);
    this.Dt.snap(3); this.D = 3; this.sDim.value = 3; this.sDim.vis.snap(0);
  }
  update() { if (this.Dt.v !== this._lastD) { this._lastD = this.Dt.v; this.D = Math.round(this.Dt.v); this.sDim.value = this.D; } }
  basis() {
    const a = 1, b = Math.sqrt(2 / Math.sqrt(3)), m = ease.io(this.morph.v);
    return [[lerp(a, b, m), 0], [lerp(0, b / 2, m), lerp(a, (b * Math.sqrt(3)) / 2, m)]];
  }
  draw(g, t) {
    if (this.axes.v > 0.01) this.drawAxes(g, this.axes.v * (1 - this.B3.v));
    if (this.A2.v > 0.01) this.drawPacking(g, this.A2.v, t);
    if (this.B3.v > 0.01) this.drawShaping(g, this.B3.v, t);
  }
  drawPacking(g, a, t) {
    const [v1, v2] = this.basis(), u = this.unit * 0.8, [cx, cy] = this.cA;
    const S = (x, y) => [cx + x * u, cy - y * u];
    const cell = voronoi(v1, v2);
    const det = v1[0] * v2[1] - v1[1] * v2[0];
    const R = Math.ceil(Math.max(this.A.x1 - this.A.x0, this.A.y1 - this.A.y0) / u / 1.6);
    for (let i = -R; i <= R; i++) for (let j = -R; j <= R; j++) {
      const px = i * v1[0] + j * v2[0], py = i * v1[1] + j * v2[1];
      const [sx, sy] = S(px, py);
      if (sx < this.A.x0 - u || sx > this.A.x1 + u || sy < this.A.y0 - u || sy > this.A.y1 + u) continue;
      const fade = a * clamp(1.5 - Math.hypot(px, py) / 6, 0.1, 1);
      if (this.cells.v > 0.01) g.path(cell.map(([x, y]) => S(px + x, py + y)), C.glow, 1, 0.28 * fade * this.cells.v, true);
      g.glow(sx, sy, 12, C.amber, 0.45 * fade); g.dot(sx, sy, 3.2, C.amber, 0.95 * fade);
    }
    // samples and their rounding errors
    const inv = 1 / det, ca = this.cloud.v;
    g.add();
    if (ca > 0.01) for (const [x, y] of this.pts2) {
      const fi = (x * v2[1] - y * v2[0]) * inv, fj = (y * v1[0] - x * v1[1]) * inv;
      let best = null, bd = 1e9;
      for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
        const i = Math.round(fi) + di, j = Math.round(fj) + dj;
        const qx = i * v1[0] + j * v2[0], qy = i * v1[1] + j * v2[1];
        const d = (qx - x) ** 2 + (qy - y) ** 2;
        if (d < bd) { bd = d; best = [qx, qy]; }
      }
      const [sx, sy] = S(x, y), [qx, qy] = S(best[0], best[1]);
      const far = Math.hypot(qx - sx, qy - sy) / (u * 0.55);
      g.line(sx, sy, qx, qy, C.blood, 1 + this.hl.v * far, (0.45 + 0.5 * this.hl.v * far) * a * ca);
      g.dot(sx, sy, 1.5, C.phos, 0.85 * a * ca);
    }
    g.norm();
    // readout
    a *= this.gRead.v;
    if (a < 0.01) return;
    const G = polyG(cell);
    const x = this.A.x1 - 10, y = this.A.y0 + 40;
    g.label('normalized second moment  G', x, y, { a, align: 'right' });
    g.text(G.toFixed(4), x, y + 50, { font: SERIF, size: 46, color: C.paper, a, align: 'right', glow: 12 });
    g.text(`+${dB(G * TAU * Math.E).toFixed(2)} dB above a perfect sphere, 1/(2πe) = 0.0585`, x, y + 74, { size: 11, color: C.dim, a, align: 'right' });
  }
  // two numbers drawn as one point: x1 on the horizontal axis, x2 on the vertical
  drawAxes(g, a) {
    const u = this.unit * 0.8, [cx, cy] = this.cA, A = this.A, tk = a * (1 - this.morph.v);
    g.line(A.x0 + 20, cy, A.x1 - 20, cy, C.paper, 1, 0.35 * a);
    g.line(cx, A.y0 + 10, cx, A.y1 - 10, C.paper, 1, 0.35 * a);
    g.label('first number  x1', A.x1 - 24, cy - 10, { a, align: 'right' });
    g.label('second number  x2', cx + 10, A.y0 + 20, { a });
    for (let k = -6; k <= 6; k++) {
      if (cx + k * u < A.x0 + 20 || cx + k * u > A.x1 - 20) continue;
      g.line(cx + k * u, cy - 5, cx + k * u, cy + 5, C.amber, 2, 0.8 * tk);
      if (cy - k * u > A.y0 + 10 && cy - k * u < A.y1 - 10) g.line(cx - 5, cy - k * u, cx + 5, cy - k * u, C.amber, 2, 0.8 * tk);
    }
    const o = this.one.v;
    if (o > 0.01) {
      const P = [1.35, -0.8], Q = [1, -1];
      const sx = cx + P[0] * u, sy = cy - P[1] * u, qx = cx + Q[0] * u, qy = cy - Q[1] * u;
      g.line(sx, sy, sx, cy, C.phos, 1, 0.6 * o, [3, 4]);
      g.line(sx, sy, cx, sy, C.phos, 1, 0.6 * o, [3, 4]);
      g.glow(sx, sy, 22, C.phos, 0.8 * o); g.dot(sx, sy, 4, '#ffffff', o);
      g.text('(1.35, -0.80)', sx + 10, sy - 10, { size: 12, color: C.phos, a: o });
      const s = this.A2.v * o;
      if (s > 0.01) {
        g.line(sx, sy, qx, qy, C.blood, 2, 0.9 * s);
        g.glow(qx, qy, 20, C.amber, 0.9 * s); g.dot(qx, qy, 4, C.amber, s);
        g.text('(1, -1)', qx - 10, qy + 18, { size: 12, color: C.amber, a: s, align: 'right' });
      }
    }
  }
  drawShaping(g, a, t) {
    const cam = this.cam;
    // cube edges
    const V = [];
    for (let i = 0; i < 8; i++) V.push([(i & 1 ? 1 : -1), (i & 2 ? 1 : -1), (i & 4 ? 1 : -1)]);
    for (let i = 0; i < 8; i++) for (let b = 0; b < 3; b++) {
      const j = i ^ (1 << b);
      if (j > i) { const p = cam.project(V[i]), q = cam.project(V[j]); g.line(p[0], p[1], q[0], q[1], C.amber, 1 + this.cubeHi.v, (0.5 + 0.4 * this.cubeHi.v) * a); }
    }
    for (const v of V) { const p = cam.project(v); g.glow(p[0], p[1], 14 + 26 * this.cubeHi.v, C.amber, (0.5 + 0.4 * this.cubeHi.v) * a); }
    // sphere: three great circles + latitude rings
    for (const [ax, lat] of [[0, 0], [1, 0], [2, 0], [1, 0.5], [1, -0.5]]) {
      const pts = [];
      for (let k = 0; k <= 64; k++) {
        const th = (k / 64) * TAU, rr = Math.sqrt(1 - lat * lat);
        const p = ax === 0 ? [Math.cos(th) * rr, Math.sin(th) * rr, lat] : ax === 1 ? [Math.cos(th) * rr, lat, Math.sin(th) * rr] : [lat, Math.cos(th) * rr, Math.sin(th) * rr];
        pts.push(cam.project(p));
      }
      g.path(pts, C.phos, 1, 0.35 * a);
    }
    g.add();
    for (const p of this.pts3) {
      const s = cam.project(p);
      g.dot(s[0], s[1], 1.2, C.phos, a * (0.35 + 0.4 * (1 - s[2])));
    }
    g.norm();
    g.label('three numbers drawn as one point in 3D', cam.cx, this.A.y1 - 34, { a, align: 'center' });
    g.label('cube: where a grid puts codewords', cam.cx, this.A.y1 - 18, { a, align: 'center', color: C.amber });
    g.label('ball: where gaussian vectors live', cam.cx, this.A.y1 - 2, { a, align: 'center', color: C.phos });
    if (this.dens.v > 0.01) this.drawDensity(g, a * this.dens.v);
    if (this.sm.v > 0.01) this.drawShapingCurve(g, a * this.sm.v);
  }
  drawDensity(g, a) {
    const p = this.dp, D = this.D;
    const X = r => lerp(p.x0, p.x1, r / 2);
    const lc = (D / 2 - 1) * Math.log(2) + lgamma(D / 2);
    const pdf = rho => { const r = rho * Math.sqrt(D); if (r <= 0) return D === 1 ? Math.sqrt(2 / Math.PI) : 0; return Math.exp((D - 1) * Math.log(r) - (r * r) / 2 - lc) * Math.sqrt(D); };
    let mx = 0; const vals = [];
    for (let i = 0; i <= 200; i++) { const v = pdf((2 * i) / 200); vals.push(v); mx = Math.max(mx, v); }
    const pts = vals.map((v, i) => [X((2 * i) / 200), p.y1 - (v / mx) * (p.y1 - p.y0)]);
    g.line(p.x0, p.y1, p.x1, p.y1, C.dim, 1, 0.5 * a);
    g.fillPoly([[p.x0, p.y1], ...pts, [p.x1, p.y1]], C.glow, 0.12 * a);
    g.beamPath(pts, C.phos, 1.3, a);
    for (const r of [0, 0.5, 1, 1.5, 2]) g.text(r.toFixed(1), X(r), p.y1 + 16, { size: 11, color: C.dim, a, align: 'center' });
    g.label(`length of a gaussian vector / √D,   D = ${D}`, p.x0, p.y0 - 12, { a });
    // ball vs cube volume
    const lfrac = (D / 2) * Math.log(Math.PI) - lgamma(D / 2 + 1) - D * Math.log(2);
    const frac = Math.exp(lfrac);
    const s = frac > 1e-3 ? (frac * 100).toFixed(1) + '%' : `10^${(lfrac / Math.LN10).toFixed(0)}`;
    g.label('share of a cube inside its ball', p.x1, p.y1 + 40, { a, align: 'right' });
    g.text(s, p.x1, p.y1 + 78, { font: SERIF, size: 36, color: C.amber, a, align: 'right', glow: 10 });
  }
  drawShapingCurve(g, a) {
    const p = this.sp;
    const X = m => lerp(p.x0, p.x1, Math.log(m) / Math.log(2048));
    const Y = d => lerp(p.y1, p.y0, d / 3);
    g.line(p.x0, p.y1, p.x1, p.y1, C.dim, 1, 0.5 * a);
    for (const m of [1, 8, 24, 128, 1536]) g.text(String(m), X(m), p.y1 + 16, { size: 11, color: C.dim, a, align: 'center' });
    g.label('shaping loss (dB) vs numbers shaped together', p.x0, p.y0 - 14, { a });
    const pts = [];
    for (let i = 0; i <= 120; i++) { const m = Math.pow(2048, i / 120); pts.push([X(m), Y(shapingdB(m))]); }
    g.beamPath(pts, C.paper, 1, 0.7 * a);
    const marks = [[1, 'scalar', C.blood], [8, 'E8', C.amber], [16, 'Λ16', C.amber], [24, 'leech Λ24', C.amber], [128, 'D = 128', C.phos], [1536, '1536', C.phos]];
    marks.forEach(([m, lab, col], i) => {
      const x = X(m), y = Y(shapingdB(m));
      g.glow(x, y, 16, col, 0.6 * a); g.dot(x, y, 3, col, a);
      const last = m === 1536;
      g.text(`${lab}  ${shapingdB(m).toFixed(m > 100 ? 3 : 2)}`, last ? x - 8 : x + 8, y - (i % 2 ? 26 : 10), { size: 11, color: col, a, weight: 400, align: last ? 'right' : 'left' });
    });
    if (this.goal.v > 0.01) {
      const x = X(128);
      g.line(x, p.y1, x, p.y0, C.phos, 1, 0.4 * this.goal.v * a, [3, 4]);
      g.label('stcquant shapes all D at once', x + 8, (p.y0 + p.y1) / 2, { a: this.goal.v * a, color: C.phos });
    }
  }
  beats = [
    { run: s => { s.axes.set(1, 1.2); s.one.set(1, 1); }, hold: 1.5 },
    { run: s => s.A2.set(1, 1), hold: 1.5 },
    { run: s => { s.cells.set(1, 1); s.cloud.set(1, 1.2); s.one.set(0, 0.8); }, hold: 2 },
    { run: s => s.hl.set(1, 0.6), hold: 1.5 },
    { run: s => { s.hl.set(0, 0.6); s.morph.set(1, 3); }, hold: 1.5 },
    { run: s => { s.gRead.set(1, 1); s.tex('g', 'G \;=\; \\frac{\\text{mean squared error per number}}{\\text{cell area}^{\\,2/n}}', () => [s.A.x1 - 10, s.A.y0 + 150], { size: 20, align: 'right', cap: 'normalized second moment' }); }, hold: 1.5 },
    { run: s => s.tex('g', 'G_{\\square} = \\tfrac{1}{12} \;>\; G_{\\text{hex}} \;>\; G_{\\text{sphere}} = \\tfrac{1}{2\\pi e}', () => [s.A.x1 - 10, s.A.y0 + 150], { size: 22, align: 'right', cls: 'hot', cap: 'square, hexagon, ideal sphere' }) },
    { cut: true, run: s => { s.hideTex('g'); s.A2.set(0, 0.5); s.B3.set(1, 1.2); } },
    { run: s => { s.dens.set(1, 1); s.Dt.set(128, 5, t => t * t); }, hold: 1.5 },
    { run: s => s.cubeHi.set(1, 0.8), hold: 1.2 },
    { cut: true, run: s => s.sm.set(1, 1.2), hold: 1.2 },
    { run: s => s.goal.set(1, 1) },
  ];
}

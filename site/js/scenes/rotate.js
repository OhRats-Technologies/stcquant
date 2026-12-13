import { Scene, C, clamp, lerp, rng, SERIF } from '../engine.js';

const D = 16, STAGES = 4;

export class Rotate extends Scene {
  constructor(app) {
    super(app);
    this.title = 'rotate before you round';
    this.r = rng(8);
    this.x = new Array(D).fill(0);
    this.signs = new Array(D).fill(1);
    this.useSigns = false;
    this.prog = this.tw(0);   // 0..4 stages computed
    this.net = this.tw(0);
    this.read = this.tw(0);
    this.preset('spike');
    this.btns = [
      this.button({ label: 'spike', onClick: () => this.preset('spike') }),
      this.button({ label: 'random', onClick: () => this.preset('random') }),
      this.button({ label: 'two outliers', onClick: () => this.preset('two') }),
      this.button({ label: 'signs Σ', onClick: () => { this.useSigns = !this.useSigns; this.btns[3].active = this.useSigns; this.prog.snap(0); } }),
      this.button({ label: 'run transform', color: C.amber, onClick: () => this.run() }),
    ];
  }
  preset(kind) {
    const r = this.r;
    for (let i = 0; i < D; i++) this.x[i] = r.gauss() * 0.06;
    if (kind === 'spike') this.x[5] = 0.95;
    if (kind === 'two') { this.x[3] = 0.8; this.x[12] = -0.6; }
    if (kind === 'random') for (let i = 0; i < D; i++) this.x[i] = clamp(r.gauss() * 0.35, -1, 1);
    this.prog.snap(0);
  }
  run() { this.prog.snap(0).set(STAGES, 3.2, t => t); }
  stages() {
    const out = [this.x.map((v, i) => v * (this.useSigns ? this.signs[i] : 1))];
    for (let k = 0; k < STAGES; k++) {
      const a = out[k].slice(), h = 1 << k;
      for (let i = 0; i < D; i++) if (!(i & h)) {
        const p = a[i], q = a[i | h];
        a[i] = (p + q) / Math.SQRT2; a[i | h] = (p - q) / Math.SQRT2;
      }
      out.push(a);
    }
    return out;
  }
  layout(W, H, A) {
    this.A = A;
    const top = A.y0 + 40, bot = A.y1 - 60;
    this.rowY = i => lerp(top, bot, i / (D - 1));
    const x0 = A.x0 + 90, x1 = A.x0 + (A.x1 - A.x0) * 0.72;
    this.colX = k => lerp(x0, x1, k / STAGES);
    this.barL = Math.min(70, (x1 - x0) / STAGES * 0.38);
    const bx = A.x0 + 10;
    this.btns.forEach((b, i) => { b.x = bx + i * 150; b.y = A.y1; });
    this.btns[4].x = A.x1 - 10; this.btns[4].align = 'right';
    const s = rng(99);
    for (let i = 0; i < D; i++) this.signs[i] = s() < 0.5 ? -1 : 1;
  }
  reset() { this.preset('spike'); this.net.snap(0); this.read.snap(0); this.useSigns = false; this.btns[3].active = false; for (const b of this.btns) b.vis.snap(0); }
  pointerDown(px, py) {
    if (this.net.v < 0.5) return null;
    const x0 = this.colX(0);
    if (Math.abs(px - x0) > this.barL * 1.4) return null;
    const i = Math.round(clamp((py - this.rowY(0)) / (this.rowY(1) - this.rowY(0)), 0, D - 1));
    const set = (mx) => { this.x[i] = clamp((mx - x0) / this.barL, -1, 1); this.prog.snap(0); };
    set(px);
    return { move: set, cursor: 'ew-resize' };
  }
  hover(px, py) { return this.net.v > 0.5 && Math.abs(px - this.colX(0)) < this.barL * 1.4 && py > this.rowY(0) - 10 && py < this.rowY(D - 1) + 10 ? { cursor: 'ew-resize' } : null; }
  draw(g, t) {
    const na = this.net.v;
    if (na < 0.01) return;
    const st = this.stages(), p = this.prog.v;
    // wires
    for (let k = 0; k < STAGES; k++) {
      const h = 1 << k, xa = this.colX(k), xb = this.colX(k + 1);
      const done = clamp(p - k), live = p > k && p < k + 1;
      for (let i = 0; i < D; i++) {
        const j = i ^ h;
        const ya = this.rowY(i), yb = this.rowY(j);
        g.line(xa, ya, xb, ya, C.deep, 1, 0.9 * na);
        g.line(xa, ya, xb, yb, C.deep, 1, 0.9 * na);
        if (done > 0) {
          const col = i & h ? C.rose : C.glow;
          g.line(xa, ya, lerp(xa, xb, done), lerp(ya, yb, done), col, 1, 0.35 * na);
          g.line(xa, ya, lerp(xa, xb, done), ya, C.glow, 1, 0.35 * na);
          if (live) { g.glow(lerp(xa, xb, done), lerp(ya, yb, done), 10, col, 0.7); }
        }
      }
      g.label(k === 0 ? 'stage 1' : String(k + 1), (xa + xb) / 2, this.rowY(0) - 22, { a: na * 0.8, align: 'center' });
    }
    // value bars at each node
    for (let k = 0; k <= STAGES; k++) {
      const vis = k === 0 ? 1 : clamp(p - (k - 1));
      if (vis <= 0) continue;
      const x = this.colX(k);
      for (let i = 0; i < D; i++) {
        const v = st[k][i], y = this.rowY(i);
        const col = v >= 0 ? C.phos : C.rose;
        g.line(x, y, x + v * this.barL * vis, y, col, k === 0 || k === STAGES ? 4 : 2.5, na * (k === 0 || k === STAGES ? 0.95 : 0.6));
        g.dot(x, y, 2, C.paper, na * 0.6);
      }
    }
    g.label('input  (drag bars)', this.colX(0), this.rowY(D - 1) + 30, { a: na, align: 'center', color: C.amber });
    g.label('output', this.colX(STAGES), this.rowY(D - 1) + 30, { a: na, align: 'center' });
    // readouts
    const ra = this.read.v;
    if (ra > 0.01) {
      const n = v => Math.sqrt(v.reduce((s, a) => s + a * a, 0));
      const peak = v => Math.max(...v.map(Math.abs)) / (n(v) || 1);
      const inp = st[0], out = st[STAGES];
      const x = this.A.x1 - 10;
      let y = this.A.y0 + 40;
      const row = (lab, val, col = C.paper) => {
        g.label(lab, x, y, { a: ra, align: 'right' });
        g.text(val, x, y + 38, { font: SERIF, size: 34, color: col, a: ra, align: 'right', glow: 8 });
        y += 84;
      };
      row('length in', n(inp).toFixed(4));
      row('length out', (p >= STAGES ? n(out) : n(st[Math.floor(p)])).toFixed(4), C.phos);
      row('peak share in', peak(inp).toFixed(3), C.amber);
      row('peak share out', p >= STAGES ? peak(out).toFixed(3) : '...', p >= STAGES ? C.phos : C.dim);
      g.text(`every entry of H is ±1/√${D} = ±${(1 / Math.sqrt(D)).toFixed(3)}: a spike lands evenly everywhere`,x, y - 10, { size: 11, color: C.dim, a: ra, align: 'right' });
    }
  }
  beats = [
    { run: s => s.net.set(1, 1.2) },
    { run: s => s.read.set(1, 1) },
    { run: s => s.run() },
    {},
    { run: s => s.tex('h', 'H_{D}\;=\;\\tfrac{1}{\\sqrt 2}\\begin{pmatrix} H_{D/2} & H_{D/2} \\\\ H_{D/2} & -H_{D/2} \\end{pmatrix}', () => [s.A.x1 - 10, s.A.y1 - 80], { size: 18, align: 'right', cap: 'walsh-hadamard, recursively' }) },
    { cut: true, run: s => { s.hideTex('h'); s.preset('random'); s.useSigns = true; s.btns[3].active = true; s.run(); s.tex('rht', 'y \;=\; H_D\\,\\Sigma_2\\,H_D\\,\\Sigma_1\\,x', () => [s.A.x1 - 10, s.A.y1 - 80], { size: 22, align: 'right', cls: 'hot', cap: 'two-stage randomized hadamard' }); } },
  ];
}

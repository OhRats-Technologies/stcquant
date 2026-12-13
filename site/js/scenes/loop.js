import { Scene, Cam, C, COSET, clamp, lerp, rng, trellis, TAU, SERIF } from '../engine.js';
import { viterbi } from './trellis.js';

const NU = 2, D = 16;

function bestLoop(T, y) {
  let best = null;
  for (let s0 = 0; s0 < T.S; s0++) {
    const r = viterbi(T, y, s0, s0);
    if (r.total < (best ? best.total : Infinity)) best = r;
  }
  return best;
}

export class Loop extends Scene {
  constructor(app) {
    super(app);
    this.title = 'close the loop';
    this.T = trellis(NU);
    this.r = rng(77);
    this.y = Array.from({ length: D }, () => this.r.gauss() * 1.2);
    this.cam = new Cam({ dist: 7, spin: 0.1, pitch: 0.5, yaw: 0.2 });
    this.bend = this.tw(0); this.vis = this.tw(0); this.mc = this.tw(0); this.prune = this.tw(0); this.pruneK = this.tw(0);
    this.acc = { pin: new Array(D).fill(0), tb: new Array(D).fill(0), n: 0 };
    this.sRoll = this.slider({ label: 'roll', min: 0, max: 1, value: 0, fmt: v => (v * 100).toFixed(0) + '%', onChange: v => this.bend.snap(v), color: C.phos });
    this.btnNew = this.button({ label: 'new vector', onClick: () => { this.y = Array.from({ length: D }, () => this.r.gauss() * 1.2); this.lp = null; } });
    this.lp = null;
    const pr = rng(5);
    this.loops = Array.from({ length: 128 }, (_, i) => ({ k: pr(), keep: i === 37 || i === 90 || i === 101 }));
  }
  layout(W, H, A) {
    this.A = A;
    const split = A.x0 + (A.x1 - A.x0) * 0.58;
    this.cam.cx = (A.x0 + split) / 2; this.cam.cy = (A.y0 + A.y1) / 2 - 10;
    this.cam.scale = Math.min(split - A.x0, A.y1 - A.y0) * 0.27;
    this.mcBox = { x0: split + 40, x1: A.x1 - 10, y0: A.y0 + 40, y1: A.y0 + (A.y1 - A.y0) * 0.42 };
    this.prBox = { x0: split + 40, x1: A.x1 - 10, y0: A.y0 + (A.y1 - A.y0) * 0.58, y1: A.y1 - 10 };
    Object.assign(this.sRoll, { x: A.x0 + 10, y: A.y1 - 6, len: 220 });
    Object.assign(this.btnNew, { x: A.x0 + 280, y: A.y1 });
  }
  reset() {
    for (const k of ['bend', 'vis', 'mc', 'prune', 'pruneK']) this[k].snap(0);
    this.sRoll.vis.snap(0); this.btnNew.vis.snap(0); this.sRoll.value = 0;
  }
  update(dt) {
    this.sRoll.value = this.bend.v;
    if (this.mc.v > 0.01 && this.acc.n < 6000) {
      for (let k = 0; k < 24; k++) {
        const y = Array.from({ length: D }, () => this.r.gauss() * 1.6);
        const a = viterbi(this.T, y, 0, null), b = bestLoop(this.T, y);
        for (let t = 0; t < D; t++) { this.acc.pin[t] += (y[t] - a.path[t].u) ** 2; this.acc.tb[t] += (y[t] - b.path[t].u) ** 2; }
        this.acc.n++;
      }
    }
  }
  pos(tt, s) {
    const step = 0.42, b = Math.max(0.001, this.bend.v);
    const R = (D * step) / TAU, r = R / b;
    const x = (tt - D / 2) * step, phi = x / r;
    const y = (s - (this.T.S - 1) / 2) * 0.55;
    return [r * Math.sin(phi), y, r * Math.cos(phi) - r + R * b];
  }
  draw(g, t) {
    const va = this.vis.v, T = this.T, cam = this.cam;
    if (va > 0.01) {
      if (!this.lp) this.lp = bestLoop(T, this.y);
      // all edges
      for (let k = 0; k < D; k++) for (let s = 0; s < T.S; s++) for (let b = 0; b < 2; b++) {
        const ns = T.next[s][b];
        const pts = [];
        for (let i = 0; i <= 6; i++) { const f = i / 6; pts.push(cam.project(this.pos(k + f, lerp(s, ns, f)))); }
        const depth = (pts[3][2] + 3) / 6;
        g.path(pts, COSET[T.cos[s][b]], 1, (0.1 + 0.18 * (1 - clamp(depth))) * va);
      }
      // nodes
      for (let k = 0; k < D; k++) for (let s = 0; s < T.S; s++) {
        const p = cam.project(this.pos(k, s));
        g.dot(p[0], p[1], 1.8, C.paper, 0.5 * va);
      }
      // the best closed loop
      const pts = [];
      for (let k = 0; k < D; k++) {
        const e = this.lp.path[k];
        for (let i = 0; i <= 6; i++) { const f = i / 6; pts.push(cam.project(this.pos(k + f, lerp(e.s, e.ns, f)))); }
      }
      g.beamPath(pts, C.phos, 2, va);
      const s0 = this.lp.path[0].s, a0 = cam.project(this.pos(0, s0)), aD = cam.project(this.pos(D, s0));
      g.glow(a0[0], a0[1], 24, C.amber, 0.8 * va); g.dot(a0[0], a0[1], 3.5, C.amber, va);
      g.glow(aD[0], aD[1], 24, C.amber, 0.8 * va); g.dot(aD[0], aD[1], 3.5, C.amber, va);
      g.label(`s₀ = s_D = ${s0}`, a0[0] + 10, a0[1] - 12, { a: va, color: C.amber });
    }
    if (this.mc.v > 0.01) this.drawMC(g, this.mc.v);
    if (this.prune.v > 0.01) this.drawPrune(g, this.prune.v, t);
  }
  drawMC(g, a) {
    const b = this.mcBox, n = Math.max(1, this.acc.n);
    const mx = Math.max(...this.acc.pin, ...this.acc.tb) / n || 1;
    const w = (b.x1 - b.x0) / D;
    const h = (b.y1 - b.y0) / 2 - 18;
    const tbMean = this.acc.tb.reduce((s, v) => s + v, 0) / D / n;
    const rows = [['pinned start', this.acc.pin, C.amber, b.y0 + h + 4], ['tail-biting', this.acc.tb, C.phos, b.y1]];
    for (const [lab, arr, col, base] of rows) {
      for (let t = 0; t < D; t++) {
        const v = arr[t] / n / mx, x = b.x0 + (t + 0.5) * w;
        const steps = Math.round(v * (h - 14) / 5);
        for (let j = 0; j < steps; j++) g.dot(x, base - j * 5, 1.7, col, 0.85 * a);
      }
      const ry = base - (tbMean / mx) * (h - 14);
      g.line(b.x0, ry, b.x1, ry, C.paper, 1, 0.35 * a, [2, 4]);
      g.label(lab, b.x0, base - h + 2, { a, color: col });
    }
    const spike = this.acc.pin[0] / (this.acc.tb.reduce((s, v) => s + v, 0) / D);
    g.label(`error per coordinate  ·  ${this.acc.n} vectors  ·  ${this.T.S} states`, b.x0, b.y0 - 16, { a });
    g.text(`first coordinate: ${spike.toFixed(2)}x the closed loop`, b.x1, b.y0 - 32, { size: 12, color: C.amber, a, align: 'right', weight: 400 });
  }
  drawPrune(g, a, t) {
    const b = this.prBox, cols = 16, rows = 8;
    const dx = (b.x1 - b.x0) / cols, dy = Math.min(dx, (b.y1 - b.y0 - 60) / rows);
    const k = this.pruneK.v;
    g.label('128 closed loops at S = 64, both signs', b.x0, b.y0 - 6, { a });
    this.loops.forEach((l, i) => {
      const x = b.x0 + (i % cols + 0.5) * dx, y = b.y0 + 16 + (Math.floor(i / cols) + 0.5) * dy;
      const dead = !l.keep && l.k < k;
      const col = l.keep && k > 0.98 ? C.amber : C.phos;
      g.dot(x, y, dead ? 2.2 : 3, dead ? C.dim : col, a * (dead ? 0.25 : 0.95));
      if (!dead) g.glow(x, y, 12, col, 0.45 * a);
    });
    if (k > 0.98) {
      g.text('> 98% pruned by the dual bound', b.x0, b.y1 - 14, { size: 13, color: C.amber, a, weight: 400 });
      g.text('about 2.5 loops left to verify, answer certified exact', b.x0, b.y1 + 6, { size: 11, color: C.dim, a });
    }
  }
  beats = [
    { run: s => { s.vis.set(1, 0.8); s.bend.set(1, 4); } },
    {},
    { cut: true, run: s => s.mc.set(1, 1) },
    { cut: true, run: s => s.prune.set(1, 1) },
    { run: s => s.tex('lb', 'L_\\phi(\\sigma,s) \;\\le\; C(\\sigma,s)', () => [s.prBox.x1, s.prBox.y0 - 58], { size: 20, align: 'right', cls: 'hot', cap: 'dual-split lower bound' }) },
    { run: s => s.pruneK.set(1, 3.2, t => t) },
  ];
}

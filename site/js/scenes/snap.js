import { Scene, C, clamp, lerp, rng, phi, uniformMSE, optimalStep, SERIF } from '../engine.js';

const dB = x => 10 * Math.log10(x);

export class Snap extends Scene {
  constructor(app, part = 1) {
    super(app);
    this.part = part;
    this.beats = Snap.BEATS(part);
    this.title = part === 1 ? 'one number, R bits' : 'the gap';
    this.wide = this.tw(0);
    this.read = this.tw(0);
    this.r = rng(5);
    this.opt = {};
    for (let R = 1; R <= 6; R++) this.opt[R] = optimalStep(1 << R);
    this.R = 2; this.mul = 1;
    this.curve = this.tw(0);
    this.lev = this.tw(0);
    this.rain = this.tw(0);
    this.plot = this.tw(0);
    this.best = this.tw(0);
    this.perBit = this.tw(0);
    this.parts = [];
    this.sR = this.slider({ label: 'bits  R', min: 1, max: 6, step: 1, value: 2, ticks: 5, fmt: v => v.toFixed(0), onChange: v => { this.R = v; } });
    this.sD = this.slider({ label: 'spacing  (x optimal)', min: 0.4, max: 2.2, value: 1, fmt: v => v.toFixed(2) + 'x', onChange: v => { this.mul = v; }, color: C.phos });
  }
  layout(W, H, A) {
    this.A = A;
    const split = A.x0 + (A.x1 - A.x0) * 0.6, w = A.x1 - A.x0, h = A.y1 - A.y0;
    this.axS = { x0: A.x0 + 10, x1: split - 30, y: A.y0 + h * 0.66, h: h * 0.42 };
    this.axH = { x0: A.x0 + w * 0.08, x1: A.x1 - w * 0.08, y: A.y0 + h * 0.74, h: h * 0.6 };
    this.pl = { x0: split + 40, x1: A.x1 - 10, y0: A.y0 + 70, y1: A.y0 + (A.y1 - A.y0) * 0.66 };
    const S = this.axS, L = Math.min(240, (S.x1 - S.x0) * 0.42);
    Object.assign(this.sR, { x: S.x0, y: A.y1 - 18, len: L });
    Object.assign(this.sD, { x: S.x1 - L, y: A.y1 - 18, len: L });
  }
  reset() {
    for (const k of ['curve', 'lev', 'rain', 'plot', 'best', 'perBit', 'wide', 'read']) this[k].snap(0);
    if (this.part === 2) { this.curve.snap(1); this.lev.snap(1); this.rain.snap(1); }
    this.parts = [];
    this.sR.vis.snap(0); this.sD.vis.snap(0);
    this.sR.value = this.R = 2; this.sD.value = this.mul = 1;
  }
  get ax() {
    const k = this.wide.v, a = this.axH, b = this.axS;
    return { x0: lerp(a.x0, b.x0, k), x1: lerp(a.x1, b.x1, k), y: lerp(a.y, b.y, k), h: lerp(a.h, b.h, k) };
  }
  setR(R) { this.R = this.sR.value = R; }
  get step() { return this.opt[this.R] * this.mul; }
  levels() {
    const N = 1 << this.R, d = this.step;
    return Array.from({ length: N }, (_, i) => (i - (N - 1) / 2) * d);
  }
  X(v) { const ax = this.ax; return lerp(ax.x0, ax.x1, (v + 4) / 8); }
  update(dt) {
    if (this.rain.v > 0.5) {
      this.acc = (this.acc || 0) + dt * 22;
      while (this.acc > 1) {
        this.acc--;
        const x = this.r.gauss();
        this.parts.push({ x, y: -this.r() * 40, vy: 0, stage: 0, life: 1, q: null });
      }
    }
    const lv = this.levels(), AH = this.ax.h;
    for (const p of this.parts) {
      if (p.stage === 0) {
        p.vy += 900 * dt; p.y += p.vy * dt;
        if (p.y >= AH) { p.y = AH; p.stage = 1; p.q = lv.reduce((b, q) => (Math.abs(q - p.x) < Math.abs(b - p.x) ? q : b), lv[0]); p.t = 0; }
      } else {
        p.t += dt * 2.2;
        if (p.t > 1) p.life -= dt * 1.4;
      }
    }
    this.parts = this.parts.filter(p => p.life > 0);
  }
  draw(g, t) {
    const ax = this.ax, top = ax.y - ax.h;
    // number line
    const ca = this.curve.v;
    if (ca > 0.01) {
      g.line(ax.x0, ax.y, ax.x1, ax.y, C.dim, 1, 0.6 * ca);
      for (let v = -4; v <= 4; v++) {
        g.line(this.X(v), ax.y, this.X(v), ax.y + 5, C.dim, 1, 0.5 * ca);
        g.text(v === 0 ? '0' : v + 'σ', this.X(v), ax.y + 20, { size: 11, color: C.dim, a: ca, align: 'center' });
      }
      const pts = [];
      for (let i = 0; i <= 160 * ca; i++) {
        const v = -4 + (8 * i) / 160;
        pts.push([this.X(v), ax.y - phi(v) / phi(0) * ax.h * 0.82]);
      }
      g.beamPath(pts, C.glow, 1.3, 0.75 * ca);
    }
    // levels and decision thresholds
    const la = this.lev.v;
    if (la > 0.01) {
      const lv = this.levels();
      for (let i = 0; i < lv.length; i++) {
        const x = this.X(lv[i]);
        if (x < ax.x0 - 2 || x > ax.x1 + 2) continue;
        g.line(x, ax.y, x, ax.y - 16, C.amber, 2, la);
        g.glow(x, ax.y, 16, C.amber, 0.5 * la);
        if (i > 0) {
          const xt = this.X((lv[i] + lv[i - 1]) / 2);
          g.line(xt, ax.y - 6, xt, top + 20, C.amber, 1, 0.1 * la, [2, 5]);
        }
      }
      g.label(`${lv.length} levels = 2^${this.R}`, ax.x0, top + 4, { a: la, color: C.amber });
    }
    // falling samples, snapping to their level
    g.add();
    for (const p of this.parts) {
      const x0 = this.X(p.x);
      if (p.stage === 0) {
        g.dot(x0, top + p.y, 1.8, C.phos, 0.9);
      } else {
        const xq = this.X(p.q), k = Math.min(1, p.t);
        const x = lerp(x0, xq, k * k);
        g.line(x0, ax.y + 1, x, ax.y + 1, C.blood, 1.6, 0.8 * p.life);
        g.dot(x, ax.y, 2, C.phos, p.life);
      }
    }
    g.norm();
    if (this.plot.v > 0.01) this.drawPlot(g, this.plot.v);
    const ra = this.read.v;
    if (ra > 0.01) {
      const m = uniformMSE(1 << this.R, this.step), x = this.A.x1 - 10, y = this.A.y0 + 50;
      g.label('mean squared error', x, y, { a: ra, align: 'right' });
      g.text(m.toFixed(4), x, y + 52, { font: SERIF, size: 54, color: C.blood, a: ra, align: 'right', glow: 14 });
      g.text(`${1 << this.R} levels, spacing ${this.step.toFixed(3)}`, x, y + 76, { size: 11, color: C.dim, a: ra, align: 'right' });
    }
  }
  drawPlot(g, a) {
    const p = this.pl;
    const X = R => lerp(p.x0, p.x1, (R - 0.5) / 5.5);
    const Y = d => lerp(p.y0, p.y1, clamp(-d / 34, 0, 1.05)); // 0 dB at top, -34 dB at bottom
    g.line(p.x0, p.y1, p.x1, p.y1, C.dim, 1, 0.5 * a);
    g.line(p.x0, p.y0, p.x0, p.y1, C.dim, 1, 0.5 * a);
    for (let R = 1; R <= 6; R++) g.text(String(R), X(R), p.y1 + 18, { size: 11, color: C.dim, a, align: 'center' });
    g.label('bits R', p.x1, p.y1 + 36, { a, align: 'right' });
    g.label('error, dB', p.x0 + 8, p.y0 - 12, { a });
    // Shannon floor
    g.beam(X(0.5), Y(dB(Math.pow(4, -0.5))), X(6), Y(dB(Math.pow(4, -6))), C.phos, 1.3, a);
    g.label('shannon floor  4^-R', X(1.3), Y(dB(Math.pow(4, -1.3))) + 24, { a, color: C.phos });
    if (this.perBit.v > 0.01) {
      const b = this.perBit.v * a, x3 = X(3), x4 = X(4), y3 = Y(dB(Math.pow(4, -3))), y4 = Y(dB(Math.pow(4, -4)));
      g.line(x3, y3, x4, y3, C.phos, 1, 0.8 * b); g.line(x4, y3, x4, y4, C.phos, 1, 0.8 * b);
      g.text('+1 bit', (x3 + x4) / 2, y3 - 8, { size: 11, color: C.phos, a: b, align: 'center' });
      g.text('-6.02 dB', x4 + 8, (y3 + y4) / 2 + 4, { size: 11, color: C.phos, a: b });
    }
    // best scalar quantizer at high rate: +4.35 dB
    if (this.best.v > 0.01) {
      const b = this.best.v * a, off = 4.35;
      g.line(X(0.5), Y(dB(Math.pow(4, -0.5)) + off), X(6), Y(dB(Math.pow(4, -6)) + off), C.amber, 1, 0.7 * b, [4, 5]);
      g.label('best scalar, high rate: +4.35 dB', X(6), Y(dB(Math.pow(4, -6)) + off) - 10, { a: b, color: C.amber, align: 'right' });
    }
    // optimal uniform grid at each R
    const pts = [];
    for (let R = 1; R <= 6; R++) pts.push([X(R), Y(dB(uniformMSE(1 << R, this.opt[R])))]);
    g.path(pts, C.paper, 1, 0.3 * a, false, [2, 4]);
    for (const q of pts) g.dot(q[0], q[1], 2.2, C.paper, 0.5 * a);
    // current
    const mse = uniformMSE(1 << this.R, this.step), floor = Math.pow(4, -this.R);
    const cx = X(this.R), cy = Y(dB(mse)), fy = Y(dB(floor));
    g.line(cx, cy, cx, fy, C.blood, 2, 0.9 * a);
    g.glow(cx, cy, 20, C.blood, 0.7 * a); g.dot(cx, cy, 4, C.blood, a);
    const gap = dB(mse / floor);
    g.label('gap to the floor', p.x0, p.y1 + 70, { a });
    g.text('+' + gap.toFixed(2) + ' dB', p.x0, p.y1 + 118, { font: SERIF, size: 50, color: C.blood, a, glow: 16 });
    g.text(`mse ${mse.toExponential(2)}   floor ${floor.toExponential(2)}   ratio ${(mse / floor).toFixed(2)}x`, p.x0, p.y1 + 142, { size: 11, color: C.dim, a });
  }
  static BEATS = p => p === 1 ? [
    { run: s => { s.curve.set(1, 1.5); s.lev.set(1, 1.2); } },
    { run: s => s.rain.set(1, 0.3), hold: 2.5 },
    { run: s => { s.read.set(1, 1); s.tex('mse', 'D \\;=\\; \\mathbb{E}\\big[(x - Q(x))^2\\big]', () => [s.A.x1 - 10, s.A.y0 + 200], { size: 24, align: 'right', cls: 'hot', cap: 'distortion' }); }, hold: 1.5 },
    { run: s => s.setR(3), hold: 2.5 },
    { run: s => s.setR(4), hold: 2.5 },
    { run: s => { s.setR(2); s.hideTex('mse'); } },
  ] : [
    { cut: true, run: s => { s.wide.set(1, 1.8); s.plot.set(1, 1.4); s.tex('floor', 'D(R) \\;\\ge\\; \\sigma^2\\, 4^{-R}', () => [s.pl.x1, s.pl.y0 + 24], { size: 24, align: 'right', cls: 'hot', cap: 'the floor we just derived' }); }, hold: 1.5 },
    { run: s => s.perBit.set(1, 1), hold: 1.5 },
    {},
    { run: s => { s.sR.show(); s.sD.show(); } },
    { run: s => { s.sR.show(false); s.sD.show(false); s.setR(2); s.mul = s.sD.value = 1; s.best.set(1, 1.2); }, hold: 1.5 },
    {},
  ];
}

export class Gap extends Snap {
  constructor(app) { super(app, 2); }
}

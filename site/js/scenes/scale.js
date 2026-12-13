import { Scene, C, clamp, lerp, SERIF } from '../engine.js';

const dot = (a, b) => a[0] * b[0] + a[1] * b[1];

export class Scale extends Scene {
  constructor(app) {
    super(app);
    this.title = 'one number for length';
    this.y = [1.7, 1.25];
    this.c = [1.15, 0.3];
    this.mu = 0;
    this.plane = this.tw(0); this.mse = this.tw(0); this.ip = this.tw(0); this.wall = this.tw(0);
    this.muT = this.tw(0);
    this.sMu = this.slider({ label: 'bias weight  μ', min: 0, max: 1, value: 0, onChange: v => { this.mu = v >= 0.999 ? Infinity : v / (1 - v); this.muT.snap(v); },
      fmt: v => (v >= 0.999 ? '∞' : (v / (1 - v)).toFixed(2)), color: C.phos });
  }
  layout(W, H, A) {
    this.A = A;
    const split = A.x0 + (A.x1 - A.x0) * 0.55;
    this.o = [A.x0 + (split - A.x0) * 0.25, A.y0 + (A.y1 - A.y0) * 0.75];
    this.u = Math.min(split - A.x0, A.y1 - A.y0) * 0.26;
    this.pp = { x0: split + 60, x1: A.x1 - 20, y0: A.y0 + 60, y1: A.y1 - 80 };
    Object.assign(this.sMu, { x: this.pp.x0, y: A.y1 - 10, len: Math.min(300, this.pp.x1 - this.pp.x0) });
  }
  reset() {
    for (const k of ['plane', 'mse', 'ip', 'wall']) this[k].snap(0);
    this.y = [1.7, 1.25]; this.c = [1.15, 0.3]; this.muT.snap(0); this.mu = 0; this.sMu.value = 0; this.sMu.vis.snap(0);
  }
  update() {
    if (this.muT.v !== this._lastMu) { this._lastMu = this.muT.v; const v = this.muT.v; this.sMu.value = v; this.mu = v >= 0.999 ? Infinity : v / (1 - v); }
  }
  S(p) { return [this.o[0] + p[0] * this.u, this.o[1] - p[1] * this.u]; }
  P(sx, sy) { return [(sx - this.o[0]) / this.u, (this.o[1] - sy) / this.u]; }
  cEff() { return dot(this.y, this.c) >= 0 ? this.c : [-this.c[0], -this.c[1]]; }
  scales() {
    const y = this.y, c = this.cEff(), yc = dot(y, c), cc = dot(c, c), yy = dot(y, y);
    const sStar = mu => (mu === Infinity ? yy / yc : (yc * (1 + mu)) / (cc + (mu * yc * yc) / yy));
    return { yc, cc, yy, mse: yc / cc, norm: Math.sqrt(yy / cc), ip: yy / yc, cur: sStar(this.mu), sStar };
  }
  pointerDown(px, py) {
    if (this.plane.v < 0.5) return null;
    for (const key of ['y', 'c']) {
      const tip = this.S(this[key]);
      if (Math.hypot(px - tip[0], py - tip[1]) < 22) {
        return { move: (mx, my) => { const p = this.P(mx, my); const n = Math.hypot(p[0], p[1]); if (n > 0.3) this[key] = n > 3.2 ? [p[0] * 3.2 / n, p[1] * 3.2 / n] : p; }, cursor: 'grabbing' };
      }
    }
    return null;
  }
  hover(px, py) {
    if (this.plane.v < 0.5) return null;
    for (const key of ['y', 'c']) { const tip = this.S(this[key]); if (Math.hypot(px - tip[0], py - tip[1]) < 22) return { cursor: 'grab' }; }
    return null;
  }
  draw(g, t) {
    const a = this.plane.v;
    if (a < 0.01) return;
    const sc = this.scales(), c = this.cEff(), y = this.y;
    const O = this.S([0, 0]);
    // codeword line through the origin
    const far = 4.2 / Math.hypot(c[0], c[1]);
    const L1 = this.S([-c[0] * 0.4 * far, -c[1] * 0.4 * far]), L2 = this.S([c[0] * far, c[1] * far]);
    g.line(L1[0], L1[1], L2[0], L2[1], C.amber, 1, 0.3 * a, [4, 6]);
    // y and c
    const Y = this.S(y), Cc = this.S(this.c);
    g.beam(O[0], O[1], Y[0], Y[1], C.paper, 1.6, a);
    g.dot(Y[0], Y[1], 5, C.paper, a); g.ring(Y[0], Y[1], 11, C.paper, 1, 0.4 * a);
    g.text('y', Y[0] + 12, Y[1] - 10, { font: SERIF, style: 'italic', size: 24, color: C.paper, a });
    g.line(O[0], O[1], Cc[0], Cc[1], C.amber, 2.4, a);
    g.dot(Cc[0], Cc[1], 5, C.amber, a); g.ring(Cc[0], Cc[1], 11, C.amber, 1, 0.4 * a);
    g.text(this.c === c || dot(y, this.c) >= 0 ? 'c' : 'c  (using −c, also in C*)', Cc[0] + 12, Cc[1] + 22, { font: SERIF, style: 'italic', size: 22, color: C.amber, a });
    // markers along the line
    const mark = (s, lab, col, vis) => {
      if (vis < 0.01) return;
      const p = this.S([c[0] * s, c[1] * s]);
      g.dot(p[0], p[1], 3.5, col, vis * a);
      g.text(lab, p[0] + 8, p[1] + 20, { size: 11, color: col, a: vis * a, weight: 400 });
    };
    const fm = this.S([c[0] * sc.mse, c[1] * sc.mse]);
    if (this.mse.v > 0.01) g.line(Y[0], Y[1], fm[0], fm[1], C.dim, 1, 0.6 * this.mse.v * a, [3, 4]);
    mark(sc.mse, 's_mse', C.phos, this.mse.v);
    mark(sc.ip, 's_ip', C.rose, this.ip.v);
    mark(sc.norm, 's_norm (E_M=0)', C.amber, this.wall.v);
    // the current scaled codeword and its error
    if (this.mse.v > 0.01) {
      const tip = this.S([c[0] * sc.cur, c[1] * sc.cur]);
      g.beam(O[0], O[1], tip[0], tip[1], C.phos, 2, this.mse.v * a);
      g.glow(tip[0], tip[1], 24, C.phos, 0.8 * this.mse.v * a);
      g.line(tip[0], tip[1], Y[0], Y[1], C.blood, 2, 0.9 * this.mse.v * a);
    }
    g.label('drag the tips of y and c', this.A.x0 + 10, this.A.y1 - 10, { a, color: C.amber });
    if (this.wall.v > 0.01 || this.ip.v > 0.01) this.drawWall(g, a * Math.max(this.wall.v, this.ip.v), sc);
  }
  drawWall(g, a, sc) {
    const p = this.pp;
    const nm = s => (s * s * sc.cc - 2 * s * sc.yc + sc.yy) / sc.yy;
    const bias = s => (s * sc.yc - sc.yy) / sc.yy;
    const ss = [];
    for (let i = 0; i <= 100; i++) { const mu = Math.pow(10, -3 + (6 * i) / 100); ss.push(sc.sStar(mu)); }
    ss.unshift(sc.mse); ss.push(sc.ip);
    const pts = ss.map(s => [bias(s) ** 2, nm(s)]);
    const bx = Math.max(...pts.map(q => q[0])) * 1.15 || 1, ny0 = Math.min(...pts.map(q => q[1])), ny1 = Math.max(...pts.map(q => q[1]));
    const X = v => lerp(p.x0, p.x1, v / bx);
    const Y = v => lerp(p.y1, p.y0 + 40, (v - ny0 * 0.9) / (ny1 * 1.1 - ny0 * 0.9 || 1));
    g.line(p.x0, p.y1, p.x1, p.y1, C.dim, 1, 0.5 * a);
    g.line(p.x0, p.y0 + 20, p.x0, p.y1, C.dim, 1, 0.5 * a);
    g.label('bias²  →', p.x1, p.y1 + 20, { a, align: 'right' });
    g.label('nmse', p.x0 - 6, p.y0 + 10, { a });
    if (this.wall.v > 0.01) g.beamPath(pts.map(q => [X(q[0]), Y(q[1])]), C.paper, 1.2, this.wall.v * a);
    const cur = [bias(sc.cur) ** 2, nm(sc.cur)];
    g.glow(X(cur[0]), Y(cur[1]), 22, C.phos, 0.8 * a); g.dot(X(cur[0]), Y(cur[1]), 4, C.phos, a);
    g.dot(X(pts[0][0]), Y(pts[0][1]), 3, C.phos, 0.7 * a);
    g.dot(X(pts[pts.length - 1][0]), Y(pts[pts.length - 1][1]), 3, C.rose, 0.7 * a);
    const x = p.x1;
    g.text(`nmse ${nm(sc.cur).toFixed(4)}`, x, p.y1 + 42, { size: 13, color: C.paper, a, align: 'right', weight: 400 });
    g.text(`bias ${bias(sc.cur) >= 0 ? '+' : ''}${bias(sc.cur).toFixed(4)}`, x, p.y1 + 60, { size: 13, color: Math.abs(bias(sc.cur)) < 1e-6 ? C.rose : C.paper, a, align: 'right', weight: 400 });
  }
  beats = [
    { run: s => s.plane.set(1, 1) },
    { run: s => { s.mse.set(1, 1); s.tex('mse', 's_{\\mathrm{mse}} = \\frac{\\langle y,c\\rangle}{\\|c\\|^2}', () => [s.pp.x0, s.A.y0 + 4], { size: 22, cls: 'hot' }); } },
    {},
    { run: s => { s.ip.set(1, 1); s.muT.set(0.999, 2.4); s.tex('ip', 's_{\\mathrm{ip}} = \\frac{\\|y\\|^2}{\\langle y,c\\rangle}', () => [s.pp.x0 + 200, s.A.y0 + 4], { size: 22 }); } },
    { cut: true, run: s => { s.wall.set(1, 1.2); s.muT.set(0.5, 2.4); s.hideTex('mse'); s.hideTex('ip'); s.tex('star', 's^*(\\mu) = \\frac{\\langle y,c\\rangle\\,(1+\\mu)}{\\|c\\|^2 + \\mu\\,\\langle y,c\\rangle^2/\\|y\\|^2}', () => [s.pp.x0, s.A.y0 + 4], { size: 22, cls: 'hot', cap: 'rational optimal scaling' }); } },
    { run: s => s.muT.set(0.999, 2.4) },
  ];
}

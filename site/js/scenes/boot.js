import { Scene, Cam, C, TAU, rng, lerp, ease, SERIF } from '../engine.js';

export class Boot extends Scene {
  constructor(app) {
    super(app);
    this.title = 'signal';
    const r = rng(3), N = 1400;
    this.pts = Array.from({ length: N }, (_, i) => {
      const y = 1 - (2 * (i + 0.5)) / N, rad = Math.sqrt(1 - y * y), th = i * 2.399963229728653;
      // spread slightly off the sphere: real vectors are near, not on, the shell
      const k = 1 + r.gauss() * 0.035;
      return { p: [Math.cos(th) * rad * k, y * k, Math.sin(th) * rad * k], sx: r(), sy: r(), hot: r() < 0.06, ph: r() * TAU };
    });
    this.cam = new Cam({ dist: 6, spin: 0.09, pitch: 0.28 });
    this.form = this.tw(0);
    this.word = this.tw(0);
    this.rays = this.tw(0);
  }
  layout(W, H, A) {
    this.cam.cx = (A.x0 + A.x1) / 2;
    this.cam.cy = (A.y0 + A.y1) / 2 + 10;
    this.cam.scale = Math.min(A.x1 - A.x0, A.y1 - A.y0) * 0.36;
    this.W = W; this.H = H; this.A = A;
  }
  reset() { this.form.snap(0); this.word.snap(0); this.rays.snap(0); }
  draw(g, t) {
    const f = ease.io(this.form.v), W = this.W, H = this.H;
    const proj = [];
    for (const q of this.pts) {
      const s = this.cam.project(q.p);
      const jx = (Math.random() - 0.5) * 6 * (1 - f), jy = (Math.random() - 0.5) * 6 * (1 - f);
      const x = lerp(q.sx * W, s[0], f) + jx, y = lerp(q.sy * H, s[1], f) + jy;
      const depth = (1 - s[2] / 1.2) * 0.5 + 0.5;
      proj.push([x, y, depth, q]);
    }
    g.add();
    for (const [x, y, depth, q] of proj) {
      const a = lerp(0.35, 0.25 + 0.75 * depth, f);
      const col = q.hot ? C.amber : C.phos;
      g.dot(x, y, q.hot ? 1.6 : 1.1, col, a);
      if (q.hot) g.glow(x, y, 9, C.amber, 0.35 * a * f);
    }
    // a few vectors as rays from the center
    if (this.rays.v > 0.01) {
      const o = this.cam.project([0, 0, 0]);
      let k = 0;
      for (const [x, y, depth, q] of proj) {
        if (!q.hot || k++ > 26) continue;
        g.line(o[0], o[1], lerp(o[0], x, this.rays.v), lerp(o[1], y, this.rays.v), C.amber, 1, 0.22 * depth * this.rays.v);
      }
    }
    g.norm();
    if (this.word.v > 0.01) {
      const a = this.word.v;
      const cx = this.cam.cx, cy = this.cam.cy;
      g.text('STCQuant', cx, cy + 22, { font: SERIF, style: 'italic', weight: 400, size: Math.min(150, this.W * 0.11), align: 'center', color: C.paper, a: a * 0.95, glow: 30 });
      g.label('spherical tail-biting trellis codes', cx, cy + 70, { align: 'center', a: a * 0.9, color: C.amber });
    }
  }
  beats = [
    { run: s => s.form.set(1, 4.5) },
    { run: s => s.rays.set(1, 2) },
    { cut: true, run: s => s.word.set(1, 1.6) },
    { run: s => s.word.set(0, 1.2) },
  ];
}

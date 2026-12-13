import { Scene, Cam, C, rng, TAU, SERIF, MONO } from '../engine.js';
import { LINKS } from '../main.js';

export class Outro extends Scene {
  constructor(app) {
    super(app);
    this.title = 'closed';
    const r = rng(12), N = 700;
    this.pts = [];
    for (let i = 0; i < N; i++) {
      const y = 1 - (2 * (i + 0.5)) / N, rad = Math.sqrt(1 - y * y), th = i * 2.399963229728653;
      const p = [Math.cos(th) * rad, y, Math.sin(th) * rad];
      if (p[0] + p[1] * 0.3 + p[2] * 0.1 > 0) this.pts.push(p);
    }
    this.cam = new Cam({ dist: 6, spin: 0.07, pitch: 0.3 });
    this.vis = this.tw(0); this.halo = this.tw(0); this.end = this.tw(0); this.lean = this.tw(0);
    this.btns = [
      this.button({ label: 'read the paper', onClick: () => open(LINKS.paper, '_blank', 'noopener') }),
      this.button({ label: 'the code', onClick: () => open(LINKS.code, '_blank', 'noopener') }),
      this.button({ label: 'halo fork', onClick: () => open(LINKS.halo, '_blank', 'noopener') }),
      this.button({ label: 'replay from the start', color: C.amber, onClick: () => app.goto(0, 0) }),
    ];
  }
  layout(W, H, A) {
    this.A = A;
    this.cam.cx = A.x0 + (A.x1 - A.x0) * 0.3; this.cam.cy = (A.y0 + A.y1) / 2;
    this.cam.scale = Math.min(A.x1 - A.x0, A.y1 - A.y0) * 0.3;
    this.tx = A.x0 + (A.x1 - A.x0) * 0.56;
    this.btns.forEach((b, i) => { b.x = this.tx + (i % 2) * 220; b.y = A.y1 - 40 + Math.floor(i / 2) * 34; });
  }
  reset() { this.vis.snap(0); this.halo.snap(0); this.end.snap(0); this.lean.snap(0); this.btns.forEach(b => b.vis.snap(0)); }
  draw(g, t) {
    const a = this.vis.v;
    if (a > 0.01) {
      g.add();
      for (const p of this.pts) {
        for (const sgn of [1, -1]) {
          const q = this.cam.project([p[0] * sgn, p[1] * sgn, p[2] * sgn]);
          const col = sgn > 0 ? C.phos : C.amber;
          g.dot(q[0], q[1], 1.3, col, a * (0.3 + 0.6 * (1 - (q[2] + 1) / 2)));
        }
      }
      g.norm();
      const ring = [];
      for (let k = 0; k <= 96; k++) { const th = (k / 96) * TAU; ring.push(this.cam.project([Math.cos(th) * 1.05, Math.sin(th * 3) * 0.12, Math.sin(th) * 1.05])); }
      g.beamPath(ring, C.paper, 1, 0.5 * a);
    }
    const h = this.halo.v;
    if (h > 0.01) {
      const x = this.tx, y = this.A.y0 + 60;
      g.label('in halo', x, y, { a: h });
      g.text('HALO_KV_CACHE_MODE=stcquant', x, y + 40, { font: MONO, size: 20, weight: 400, color: C.phos, a: h, glow: 12 });
      g.text('packed uint8 Gibbs-rANS slots + fp16 scales, resident in VRAM', x, y + 66, { size: 12, color: C.dim, a: h });
      g.text('opt-in; the stock cache stays the default', x, y + 84, { size: 12, color: C.dim, a: h });
      if (this.lean.v > 0.01) g.text('275 verified Lean 4 theorems · 13 modules · 0 sorrys', x, y + 112, { font: MONO, size: 12, color: C.phos, a: this.lean.v });
    }
    const e = this.end.v;
    if (e > 0.01) {
      const x = this.tx, y = this.A.y0 + (this.A.y1 - this.A.y0) * 0.5;
      g.text('STCQuant', x, y + 30, { font: SERIF, style: 'italic', size: 72, color: C.paper, a: e, glow: 14 });
      g.text('exact quantization with spherical tail-biting trellis codes', x, y + 62, { size: 13, color: C.amber, a: e });
      g.label('fernando nogueira, noah sprenger . ohrats technologies', x, y + 92, { a: e });
    }
  }
  beats = [
    { run: s => s.vis.set(1, 1.5) },
    {},
    {},
    { run: s => s.halo.set(1, 1) },
    { run: s => s.lean.set(1, 1) },
    { run: s => { s.end.set(1, 2); s.btns.forEach(b => b.show()); }, hold: 1 },
  ];
}

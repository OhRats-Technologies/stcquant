import { Scene, C, clamp, lerp, ease, SERIF } from '../engine.js';

// All numbers below are from paper/main.tex, which takes them from benchmarks/results/*.json.
const LADDER = [
  { lab: 'best scalar quantizer (high rate)', v: 4.35, col: C.blood },
  { lab: 'E8 lattice', v: 1.38, col: C.amber },
  { lab: 'Λ16 lattice', v: 0.93, col: C.amber },
  { lab: 'leech lattice Λ24', v: 0.68, col: C.amber },
  { lab: 'STCQuant C*  (D=128, R=5, S=256)', v: -0.038, col: C.phos, hero: true },
  { lab: 'finite-D spherical bound', v: -0.124, col: C.dim, dash: true },
];
const KV = {
  title: 'qwen3-4b, 8,192-token wikitext-103, every key and value quantized. KL to bf16 (lower is better)',
  groups: [
    { name: '≈ 3.1 bits', rows: [['TurboQuant-MSE + center', 0.09714, '3.125b'], ['PolarQuant + center', 0.07163, '3.109b'], ['rotated nested E8 + center', 0.05056, '3.098b'], ['STCQuant C*  (S=64)', 0.03087, '3.091b', true]] },
    { name: '≈ 4.1 bits', rows: [['TurboQuant-MSE + center', 0.02296, '4.125b'], ['PolarQuant + center', 0.01966, '4.102b'], ['rotated nested E8 + center', 0.01087, '4.107b'], ['STCQuant C*  (S=64)', 0.00611, '4.102b', true]] },
  ],
};
const RET = {
  title: 'openai text-embedding-3-large, 1536-d, 4 bits: inner-product error / unbiased shannon floor',
  rows: [['Extended RaBitQ', 2.94], ['TurboQuant-MSE / PolarQuant', 2.41], ['rotated nested E8', 1.88], ['STCQuant C*  (S=64)', 1.049, true]],
};
const GPU = {
  title: 'decompression, 1536-d vectors at 3 bits, one RTX 3090 (million vectors per second, higher is better)',
  rows: [['PolarQuant', 2.36], ['TurboQuant-MSE', 3.6], ['STCQuant C*  (S=64)', 4.04, true]],
};
const FD = {
  title: '32K GQA FlashDecode, RTX 3090 (H_kv=8, H_q=32, D=128, FP16), microseconds, lower is better',
  rows: [
    ['KVarN', 731.1, 'amber', '731.1 µs'],
    ['FP16 SDPA (uncompressed)', 349.2, 'dim', '349.2 µs'],
    ['STCQuant 2-Sym (exact C*)', 300.0, 'phos', '300.0 µs · 1.16x FP16 · 2.44x KVarN'],
    ['STCQuant Turbo (2.19b)', 218.1, 'phos', '218.1 µs · 1.60x FP16 · 3.35x KVarN', true],
  ],
};

export class Results extends Scene {
  constructor(app) {
    super(app);
    this.title = 'what it buys';
    this.p = [0, 1, 2, 3].map(() => this.tw(0));
    this.drop = this.tw(0);
    this.grow = this.tw(0);
  }
  layout(W, H, A) { this.A = A; }
  reset() { this.p.forEach(t => t.snap(0)); this.drop.snap(0); this.grow.snap(0); }
  show(i) { this.p.forEach((t, k) => t.set(k === i ? 1 : 0, k === i ? 1.1 : 0.6)); this.grow.snap(0).set(1, 2.2, ease.out); }
  draw(g, t) {
    if (this.p[0].v > 0.01) this.drawLadder(g, this.p[0].v, t);
    if (this.p[1].v > 0.01) this.drawKV(g, this.p[1].v);
    if (this.p[2].v > 0.01) this.drawBars(g, this.p[2].v, RET, false, v => v.toFixed(v < 1.1 ? 3 : 2) + 'x');
    if (this.p[3].v > 0.01) { this.drawBars(g, this.p[3].v, GPU, true, v => v.toFixed(2) + 'M/s', 0, 0.42); this.drawFlash(g, this.p[3].v); }
  }
  drawLadder(g, a, t) {
    const A = this.A, x0 = A.x0 + (A.x1 - A.x0) * 0.32, x1 = A.x1 - 40;
    // asinh scale: linear near the floor, compressed far above it, so -0.038 and -0.124 stay apart
    const k = 0.15, top = Math.asinh(4.6 / k), bot = Math.asinh(-0.3 / k);
    const Y = v => lerp(A.y0 + 40, A.y1 - 20, (top - Math.asinh(v / k)) / (top - bot));
    g.line(x0, Y(4.6), x0, Y(-0.3), C.dim, 1, 0.6 * a);
    const z = Y(0);
    g.beam(x0, z, x1, z, C.phos, 1, 0.5 * a);
    g.label('shannon floor 4^-R', x0 - 10, z + 4, { a, align: 'right', color: C.phos });
    for (const v of [4, 2, 1, 0.5]) { g.line(x0 - 4, Y(v), x0, Y(v), C.dim, 1, 0.6 * a); g.text('+' + v, x0 - 10, Y(v) + 4, { size: 11, color: C.dim, a, align: 'right' }); }
    g.label('db above the floor (asinh scale)', x0 - 10, Y(4.6) - 10, { a, align: 'right' });
    const d = this.drop.v;
    LADDER.forEach((r, i) => {
      const vis = clamp(d * LADDER.length - i);
      if (vis <= 0) return;
      const y = Y(r.v), w = Math.min((x1 - x0) * 0.55, x1 - x0 - 380);
      g.line(x0, y, x0 + w * ease.out(vis), y, r.col, r.hero ? 2.5 : 1.5, (r.dash ? 0.5 : 0.9) * a * vis, r.dash ? [3, 4] : null);
      g.dot(x0, y, r.hero ? 5 : 3.5, r.col, a * vis);
      if (r.hero) g.glow(x0, y, 30, r.col, 0.8 * a * vis);
      g.text(`${r.v > 0 ? '+' : ''}${r.v.toFixed(r.v > 0.5 ? 2 : 3)} dB`, x0 + w + 16, y + 5, { size: r.hero ? 18 : 14, color: r.col, a: a * vis, weight: 400 });
      g.text(r.lab, x0 + w + 130, y + 5, { size: 12, color: r.hero ? C.paper : C.dim, a: a * vis });
    });
  }
  drawKV(g, a) {
    const A = this.A, gx = this.grow.v;
    g.label(KV.title, A.x0 + 10, A.y0 + 10, { a });
    const mx = 0.1;
    const lx = A.x0 + 10, bx = A.x0 + Math.max((A.x1 - A.x0) * 0.3, 330), bw = (A.x1 - bx) * 0.5;
    let y = A.y0 + 56;
    const rowH = Math.min(40, (A.y1 - A.y0 - 120) / 10);
    for (const grp of KV.groups) {
      g.text(grp.name, lx, y, { font: SERIF, style: 'italic', size: 24, color: C.paper, a });
      y += rowH;
      const hero = grp.rows.find(r => r[3])[1];
      for (const [lab, v, bits, isHero] of grp.rows) {
        const col = isHero ? C.phos : C.amber;
        const n = Math.round((v / mx) * 70 * gx);
        for (let k = 0; k < n; k++) g.dot(bx + k * (bw / 70), y - 4, isHero ? 2.4 : 1.8, col, a * (isHero ? 1 : 0.7));
        g.text(lab, lx, y, { size: 15, color: isHero ? C.paper : C.dim, a });
        g.text(bits, bx - 14, y, { size: 11, color: C.dim, a, align: 'right' });
        g.text(v.toFixed(5) + (isHero ? '' : `   ${(v / hero).toFixed(2)}x`), bx + n * (bw / 70) + 14, y, { size: 14, color: col, a: a * clamp(gx * 2 - 1), weight: 400 });
        y += rowH;
      }
      y += rowH * 0.8;
    }
  }
  drawBars(g, a, data, higher, fmt, off = 0, frac = 1) {
    const A = { ...this.A, y1: this.A.y0 + (this.A.y1 - this.A.y0) * frac }, gx = this.grow.v;
    g.label(data.title, A.x0 + 10, A.y0 + 10, { a });
    const mx = Math.max(...data.rows.map(r => r[1]));
    const lx = A.x0 + 10, bx = A.x0 + Math.max((A.x1 - A.x0) * 0.3, 260), bw = (A.x1 - bx) * 0.5;
    const rowH = Math.min(70, (A.y1 - A.y0 - 60) / data.rows.length);
    data.rows.forEach(([lab, v, hero], i) => {
      const y = A.y0 + 70 + i * rowH;
      const col = hero ? C.phos : C.amber;
      const len = (v / mx) * bw * gx;
      g.beam(bx, y - 5, bx + len, y - 5, col, hero ? 3 : 2, a * (hero ? 1 : 0.7));
      if (hero) g.glow(bx + len, y - 5, 26, col, 0.8 * a);
      g.text(lab, lx, y, { size: 14, color: hero ? C.paper : C.dim, a });
      g.text(fmt(v), bx + len + 16, y, { font: SERIF, size: 28, color: col, a: a * clamp(gx * 2 - 1) });
    });
  }
  drawFlash(g, a) {
    const A = this.A, gx = this.grow.v, y0 = A.y0 + (A.y1 - A.y0) * 0.47;
    g.line(A.x0 + 10, y0 - 14, A.x1 - 10, y0 - 14, C.dim, 1, 0.4 * a);
    g.label(FD.title, A.x0 + 10, y0, { a });
    const mx = Math.max(...FD.rows.map(r => r[1]));
    const lx = A.x0 + 10, bx = A.x0 + Math.max((A.x1 - A.x0) * 0.3, 260), bw = (A.x1 - bx) * 0.4;
    const rowH = Math.min(46, (A.y1 - y0 - 30) / FD.rows.length);
    const ref = bx + (349.2 / mx) * bw;
    g.line(ref, y0 + 14, ref, y0 + 14 + rowH * FD.rows.length - 14, C.dim, 1, 0.6 * a * gx, [3, 4]);
    FD.rows.forEach(([lab, v, ck, txt, hero], i) => {
      const y = y0 + 38 + i * rowH, col = C[ck], len = (v / mx) * bw * gx;
      g.beam(bx, y - 5, bx + len, y - 5, col, ck === 'phos' ? 3 : 2, a * (ck === 'dim' ? 0.6 : 0.9));
      if (hero) g.glow(bx + len, y - 5, 26, col, 0.8 * a);
      g.text(lab, lx, y, { size: 13, color: ck === 'phos' ? C.paper : C.dim, a });
      g.text(txt, bx + len + 14, y, { size: 14, color: col, a: a * clamp(gx * 2 - 1), weight: 400 });
    });
  }
  beats = [
    { run: s => { s.show(0); s.drop.snap(0); } },
    { run: s => s.drop.set(4 / 6, 3.5, t => t) },
    { run: s => s.drop.set(1, 1.4, t => t) },
    { cut: true, run: s => s.show(1) },
    {},
    { cut: true, run: s => s.show(2) },
    { cut: true, run: s => s.show(3), hold: 1 },
  ];
}

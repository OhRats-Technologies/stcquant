import { Scene, C, clamp, lerp, ease, rng, SERIF } from '../engine.js';

const NUMS_PER_TOKEN = 2 * 36 * 8 * 128; // K and V, 36 layers, 8 KV heads, head_dim 128 (Qwen3-4B)
const WORDS = 'every token the model reads is kept as a key and a value in every layer so attention can look back at it later and the cache only ever grows as the conversation goes on and on'.split(' ');
const GB = 1e9;

export class Memory extends Scene {
  constructor(app) {
    super(app);
    this.title = 'the cache remembers everything';
    this.flow = this.tw(0);
    this.plot = this.tw(0);
    this.ctxT = this.tw(0);
    this.read = this.tw(0);
    this.wHi = this.tw(0);
    this.bitsT = this.tw(16);
    this.cols = 0;
    this.r = rng(11);
    this.ctx = 4096;
    this.bits = 16;
    this.sCtx = this.slider({ label: 'context length', min: 1024, max: 262144, log: true, value: 4096, unit: 'tokens',
      fmt: v => (v >= 1024 ? Math.round(v / 1024) + 'K' : Math.round(v) + ''), onChange: v => { this.ctx = v; }, color: C.phos });
    this.sBits = this.slider({ label: 'bits per number', min: 2, max: 16, step: 0.125, value: 16,
      fmt: v => v.toFixed(v % 1 ? 3 : 0), onChange: v => { this.bits = v; } });
  }
  layout(W, H, A) {
    this.A = A;
    const mid = A.x0 + (A.x1 - A.x0) * 0.47;
    this.wall = { x0: A.x0 + 10, x1: mid - 30, y0: A.y0 + 40, y1: A.y1 - 76 };
    this.pl = { x0: mid + 40, x1: A.x1 - 20, y0: A.y0 + 150, y1: A.y1 - 110 };
    const len = Math.min(320, (this.pl.x1 - this.pl.x0) * 0.46);
    Object.assign(this.sCtx, { x: this.pl.x0, y: A.y1 - 30, len });
    Object.assign(this.sBits, { x: this.pl.x1 - len, y: A.y1 - 30, len });
  }
  reset() {
    this.flow.snap(0); this.plot.snap(0); this.read.snap(0); this.cols = 0;
    this.sCtx.vis.snap(0); this.sBits.vis.snap(0);
    this.sCtx.value = this.ctx = 4096; this.sBits.value = this.bits = 16;
    this.ctxT.snap(0.25); this._lastCtxT = 0.25;
    this.wHi.snap(0); this.bitsT.snap(16); this._lastBits = 16;
  }
  update(dt) {
    this.cols += dt * 6 * this.flow.v;
    if (this.bitsT.v !== this._lastBits) { this._lastBits = this.bitsT.v; this.sBits.value = this.bits = Math.round(this.bitsT.v * 8) / 8; }
    if (this.ctxT.v !== this._lastCtxT) {
      this._lastCtxT = this.ctxT.v;
      this.sCtx.value = this.ctx = Math.round(1024 * Math.pow(256, this.ctxT.v));
    }
  }
  draw(g, t) {
    const w = this.wall, f = this.flow.v;
    // ---- LED wall: one column per token, 36 layer rows, K (amber) and V (cyan) per cell
    if (f > 0.01) {
      const rows = 36, cell = Math.max(4, Math.min(11, (w.y1 - w.y0) / rows));
      const maxCols = Math.floor((w.x1 - w.x0) / cell);
      const n = Math.floor(this.cols);
      const frac = this.cols - n;
      g.add();
      this._rowL = [];
      for (let k = 0; k < Math.min(n + 1, maxCols); k++) {
        const col = n - k; // newest at the right
        const x = w.x1 - (k + (k === 0 ? 1 - frac : 0)) * cell;
        const fresh = k === 0 ? frac : 1;
        for (let r = 0; r < rows; r++) {
          const y = w.y0 + r * cell;
          const flick = 0.55 + 0.45 * Math.sin(col * 1.7 + r * 2.3 + t * (0.6 + (r % 5) * 0.3));
          const a = f * fresh * (0.25 + 0.5 * flick) * (k < 3 ? 1.4 : 1);
          g.dot(x, y, 1.25, C.amber, a);
          g.dot(x + cell * 0.45, y, 1.25, C.phos, a * 0.9);
        }
        if (k < 14) {
          // token ticker: three rows, a word is skipped if it would touch its row neighbour
          const word = WORDS[col % WORDS.length], row = col % 3, half = g.measure(word, 11) / 2 + 6;
          if (x + half < (this._rowL[row] ?? Infinity)) {
            g.text(word, x, w.y1 + 18 + row * 14, { size: 11, color: k === 0 ? C.phos : C.dim, a: f * (1 - k / 14), align: 'center' });
            this._rowL[row] = x - half;
          }
        }
      }
      g.norm();
      g.label('36 layers', w.x0 - 4, w.y0 - 14, { a: f });
      g.label('k', w.x1 + 10, w.y0 + 4, { a: f, color: C.amber });
      g.label('v', w.x1 + 22, w.y0 + 4, { a: f, color: C.phos });
      g.label('tokens  ->', w.x1, w.y0 - 14, { a: f * 0.8, align: 'right' });
    }
    // ---- readout
    const ra = this.read.v;
    if (ra > 0.01) {
      const bytes = (NUMS_PER_TOKEN * this.bits) / 8;
      const x = this.pl.x0;
      g.label('bytes per token', x, this.A.y0 + 40, { a: ra });
      g.text(Math.round(bytes).toLocaleString('en-US'), x, this.A.y0 + 96, { font: SERIF, size: 58, color: C.paper, a: ra, glow: 14 });
      g.text(`= 2 x 36 x 8 x 128 x ${this.bits.toFixed(this.bits % 1 ? 3 : 0)} / 8`, x, this.A.y0 + 122, { size: 12, color: C.dim, a: ra });
    }
    // ---- plot: cache size vs context
    const pa = this.plot.v;
    if (pa > 0.01) this.drawPlot(g, pa);
  }
  drawPlot(g, a) {
    const p = this.pl, yMax = 28;
    const X = n => lerp(p.x0, p.x1, Math.log(n / 1024) / Math.log(256));
    const Y = gib => lerp(p.y1, p.y0, clamp(gib / yMax, 0, 1.05));
    g.line(p.x0, p.y1, p.x1, p.y1, C.dim, 1, 0.5 * a);
    for (const k of [1, 4, 16, 64, 256]) {
      const x = X(k * 1024);
      g.line(x, p.y1, x, p.y1 + 5, C.dim, 1, 0.6 * a);
      g.text(k + 'K', x, p.y1 + 20, { size: 11, color: C.dim, a, align: 'center' });
    }
    // reference lines
    const refs = [[24, 'rtx 3090: 24 GB', C.blood], [8.04, 'model weights (bf16): 8 GB', this.wHi.v > 0.5 ? C.amber : C.dim]];
    for (const [v, lab, col] of refs) {
      g.line(p.x0, Y(v), p.x1, Y(v), col, 1, (0.55 + 0.4 * this.wHi.v * (v < 10 ? 1 : 0)) * a, [3, 6]);
      g.label(lab, p.x0 + 4, Y(v) - 7, { a, color: col });
    }
    const curve = bits => {
      const pts = [];
      for (let i = 0; i <= 80; i++) {
        const n = 1024 * Math.pow(256, (i / 80) * a);
        pts.push([X(n), Y((n * NUMS_PER_TOKEN * bits) / 8 / GB)]);
      }
      return pts;
    };
    g.beamPath(curve(16), C.amber, 1.4, 0.85 * a);
    if (this.bits < 16) g.beamPath(curve(this.bits), C.phos, 1.6, a);
    // marker at current context
    const gib16 = (this.ctx * NUMS_PER_TOKEN * 16) / 8 / GB;
    const gib = (this.ctx * NUMS_PER_TOKEN * this.bits) / 8 / GB;
    const x = X(this.ctx);
    g.line(x, p.y1, x, Y(Math.max(gib, gib16)), C.paper, 1, 0.25 * a);
    g.glow(x, Y(gib16), 18, C.amber, 0.6 * a); g.dot(x, Y(gib16), 3.5, C.amber, a);
    g.text(gib16.toFixed(1) + ' GB', x + 10, Y(gib16) - 8, { size: 13, color: C.amber, a, weight: 400 });
    if (this.bits < 16) {
      g.glow(x, Y(gib), 18, C.phos, 0.6 * a); g.dot(x, Y(gib), 3.5, C.phos, a);
      g.text(gib.toFixed(2) + ' GB', x + 10, Y(gib) + 18, { size: 13, color: C.phos, a, weight: 400 });
    }
    g.label('kv cache size, qwen3-4b', p.x1, p.y0 - 18, { a, align: 'right' });
  }
  beats = [
    { run: s => s.flow.set(1, 1.5) },
    { run: s => s.tex('per', '2 \\times 36 \\times 8 \\times 128 \\times 2\\ \\text{bytes}', () => [s.pl.x0, s.A.y0 + 150], { size: 22, cls: 'hot', cap: 'k and v, layers, heads, dims, bf16' }) },
    { cut: true, run: s => { s.hideTex('per'); s.read.set(1, 1); s.plot.set(1, 1.4); s.ctxT.snap(Math.log(s.ctx / 1024) / Math.log(256)).set(Math.log(128) / Math.log(256), 3); } },
    { run: s => s.wHi.set(1, 0.8) },
    { run: s => s.bitsT.set(3, 2.5) },
    {},
  ];
}

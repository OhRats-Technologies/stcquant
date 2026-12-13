import { Scene, C, clamp, lerp, rng, tri, SERIF } from '../engine.js';

const Q = 4096, L = 1 << 23, A_MAX = 12, D = 16;

function table(beta) {
  const w = Array.from({ length: A_MAX }, (_, a) => Math.exp(-beta * tri(a)));
  const z = w.reduce((s, v) => s + v, 0);
  const f = w.map(v => Math.max(1, Math.floor((v / z) * Q)));
  let diff = Q - f.reduce((s, v) => s + v, 0);
  f[0] += diff; // the most likely symbol absorbs the rounding
  const cdf = [0];
  for (let a = 0; a < A_MAX; a++) cdf.push(cdf[a] + f[a]);
  return { f, cdf, p: w.map(v => v / z) };
}

export class Bits extends Scene {
  constructor(app) {
    super(app);
    this.title = 'thirty-two bits at a time';
    this.r = rng(17);
    this.beta = 0.35;
    this.tb = table(this.beta);
    this.dist = this.tw(0); this.reg = this.tw(0); this.tape = this.tw(0); this.read = this.tw(0);
    this.sBeta = this.slider({ label: 'gibbs  β', min: 0.08, max: 1.5, value: 0.35, fmt: v => v.toFixed(2), onChange: v => { this.beta = v; this.tb = table(v); this.newVec(); }, color: C.phos });
    this.bNew = this.button({ label: 'new vector', onClick: () => this.newVec() });
    this.bEnc = this.button({ label: 'encode', color: C.amber, onClick: () => this.startEncode() });
    this.newVec();
  }
  sample() {
    const u = this.r() * Q;
    for (let a = 0; a < A_MAX; a++) if (u < this.tb.cdf[a + 1]) return a;
    return A_MAX - 1;
  }
  newVec() {
    this.m = Array.from({ length: D }, () => this.sample());
    this.x = L; this.k = 0; this.bytes = []; this.running = false; this.timer = 0; this.flushed = false;
  }
  startEncode() { this.x = L; this.k = 0; this.bytes = []; this.running = true; this.timer = 0; this.flushed = false; }
  // encode one symbol (rANS encodes in reverse; we walk the vector from the end)
  step() {
    const s = this.m[D - 1 - this.k], f = this.tb.f[s];
    const xmax = ((L >>> 12) << 8) * f;
    while (this.x >= xmax) { this.bytes.push({ v: this.x & 255, born: this.app.t }); this.x = Math.floor(this.x / 256); }
    this.x = Math.floor(this.x / f) * Q + (this.x % f) + this.tb.cdf[s];
    this.k++;
    this.pulse = 1;
  }
  bound() {
    let b = D * Math.log2(1 + Q / L); // renormalized bits, excluding the 32-bit final flush
    for (const s of this.m) b += Math.log2(Q / this.tb.f[s]);
    return b;
  }
  layout(W, H, A) {
    this.A = A;
    this.inY = A.y0 + 40;
    this.regY = A.y0 + (A.y1 - A.y0) * 0.38;
    this.outY = A.y0 + (A.y1 - A.y0) * 0.62;
    this.mid = { x0: A.x0 + (A.x1 - A.x0) * 0.3, x1: A.x1 - 20 };
    this.dp = { x0: A.x0 + 10, x1: A.x0 + (A.x1 - A.x0) * 0.24, y0: A.y0 + 40, y1: A.y1 - 60 };
    Object.assign(this.sBeta, { x: this.dp.x0, y: A.y1 - 6, len: this.dp.x1 - this.dp.x0 });
    Object.assign(this.bNew, { x: this.mid.x0, y: A.y1 });
    Object.assign(this.bEnc, { x: this.mid.x0 + 170, y: A.y1 });
  }
  reset() {
    for (const k of ['dist', 'reg', 'tape', 'read']) this[k].snap(0);
    this.sBeta.vis.snap(0); this.bNew.vis.snap(0); this.bEnc.vis.snap(0);
    this.newVec();
  }
  update(dt) {
    this.pulse = Math.max(0, (this.pulse || 0) - dt * 3);
    if (this.running) {
      this.timer += dt;
      if (this.timer > 0.32) {
        this.timer = 0;
        if (this.k < D) this.step();
        else if (!this.flushed) {
          for (let i = 0; i < 4; i++) this.bytes.push({ v: (this.x >>> (8 * i)) & 255, born: this.app.t, flush: true });
          this.flushed = true; this.running = false;
        }
      }
    }
  }
  draw(g, t) {
    const da = this.dist.v;
    if (da > 0.01) {
      const p = this.dp, w = (p.x1 - p.x0) / A_MAX, mx = Math.max(...this.tb.p);
      for (let a = 0; a < A_MAX; a++) {
        const h = (this.tb.p[a] / mx) * (p.y1 - p.y0 - 40);
        const x = p.x0 + (a + 0.5) * w;
        const n = Math.max(1, Math.round(h / 7));
        for (let j = 0; j < n; j++) g.dot(x, p.y1 - j * 7, 2, C.phos, da * (0.4 + 0.6 * (j / n)));
        g.text(String(a), x, p.y1 + 18, { size: 10, color: C.dim, a: da, align: 'center' });
      }
      g.label('p(a) ∝ exp(-β tri(a))', p.x0, p.y0 - 8, { a: da });
    }
    const ra = this.reg.v;
    if (ra > 0.01) {
      const { x0, x1 } = this.mid;
      // input symbols
      const cw = (x1 - x0) / D;
      for (let i = 0; i < D; i++) {
        const done = i >= D - this.k;
        const x = x0 + (i + 0.5) * cw;
        g.text(String(this.m[i]), x, this.inY + 10, { size: 18, color: done ? C.dim : C.amber, a: ra * (done ? 0.4 : 1), align: 'center', weight: 400 });
      }
      g.label('integers m, folded in from the right', x0, this.inY - 18, { a: ra });
      // 32-bit register
      const bw = (x1 - x0) / 32;
      for (let b = 0; b < 32; b++) {
        const on = (this.x >>> (31 - b)) & 1;
        const x = x0 + (b + 0.5) * bw;
        g.dot(x, this.regY, 4, on ? C.phos : C.deep, ra);
        if (on) g.glow(x, this.regY, 16 + 10 * this.pulse, C.phos, 0.5 * ra);
      }
      g.label('rANS state: one 32-bit register', x0, this.regY - 22, { a: ra });
      g.text('0x' + (this.x >>> 0).toString(16).padStart(8, '0'), x1, this.regY - 20, { size: 13, color: C.phos, a: ra, align: 'right', weight: 400 });
    }
    const ta = this.tape.v;
    if (ta > 0.01) {
      const { x0, x1 } = this.mid;
      g.line(x0, this.outY + 70, x1, this.outY + 70, C.dim, 1, 0.4 * ta);
      const bw = Math.min(84, (x1 - x0) / 12);
      this.bytes.forEach((by, i) => {
        const age = clamp((this.app.t - by.born) * 3);
        const x = x0 + (i + 0.5) * bw;
        const y = lerp(this.regY + 10, this.outY, age);
        for (let b = 0; b < 8; b++) {
          const on = (by.v >>> (7 - b)) & 1;
          g.dot(x - bw * 0.32 + b * bw * 0.09, y + 40, 2.4, on ? (by.flush ? C.amber : C.phos) : C.deep, ta);
        }
        g.text(by.v.toString(16).padStart(2, '0'), x, y + 62, { size: 11, color: by.flush ? C.amber : C.paper, a: ta * age, align: 'center' });
      });
      g.label('byte stream', x0, this.outY + 92, { a: ta });
    }
    const rd = this.read.v;
    if (rd > 0.01 && this.flushed) {
      const used = this.bytes.length * 8, bound = this.bound();
      const x = this.mid.x1;
      g.label('bits used  /  lemma bound for this vector', x, this.outY + 92, { a: rd, align: 'right' });
      g.text(`${used}  /  ${Math.floor(bound) + 32}`, x, this.outY + 136, { font: SERIF, size: 40, color: C.amber, a: rd, align: 'right', glow: 10 });
    }
  }
  beats = [
    { run: s => s.reg.set(1, 1) },
    { run: s => s.tex('big', 'R \\cdot D = 3 \\times 128 = 384\\ \\text{bits}', () => [s.mid.x1, s.A.y1 - 70], { size: 24, align: 'right', cls: 'warm', cap: 'one exact index' }) },
    { cut: true, run: s => { s.hideTex('big'); s.tape.set(1, 1); } },
    { run: s => s.dist.set(1, 1) },
    { run: s => s.startEncode() },
    { run: s => s.read.set(1, 1) },
    { cut: true, run: s => s.tex('thr', '56.5\\,\\text{M vectors/s}', () => [s.mid.x1, s.A.y1 - 70], { size: 30, align: 'right', cls: 'warm', cap: 'fused decompression, D = 128, RTX 3090' }) },
  ];
}

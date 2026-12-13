import { Scene, C, COSET, clamp, lerp, trellis, cosetOf } from '../engine.js';
import { viterbi } from './trellis.js';

const TARGETS = [0.2, -1.3, 1.9];
const SEQ = [1.1, -0.4, 2.2, 0.7, -1.6, -0.2, 1.4, -2.3];
const T = trellis(2);
const near = (y, vals) => vals.reduce((b, v) => (Math.abs(v - y) < Math.abs(b - y) ? v : b), vals[0]);
const halfInts = Array.from({ length: 8 }, (_, i) => i - 3.5);              // -3.5 .. 3.5
const inPair = (u, p) => { const c = cosetOf(2 * u); return c === p || c === p + 2; };

// Where cosets and the state machine come from: a finer grid split into cosets,
// and the past choices deciding which half of it the next number may use.
export class Why extends Scene {
  constructor(app) {
    super(app);
    this.title = 'why cosets and states';
    for (const k of ['coarse', 'fine', 'color', 'pairs', 'free', 'seq', 'path']) this[k] = this.tw(0);
  }
  layout(W, H, A) {
    this.A = A;
    const h = A.y1 - A.y0;
    this.X = u => lerp(A.x0 + 60, A.x1 - 60, (u + 4) / 8);
    this.rows = [0.1, 0.3, 0.5, 0.68, 0.84].map(f => A.y0 + 20 + f * h);
    this.colX = t => lerp(A.x0 + 80, A.x1 - 40, (t + 0.5) / SEQ.length);
    this.uY = u => lerp(A.y1 - 36, A.y0 + 46, (u + 4) / 8);
  }
  reset() { for (const k of ['coarse', 'fine', 'color', 'pairs', 'free', 'seq', 'path']) this[k].snap(0); }
  row(g, y, vals, a, colorFn, label, sub) {
    const A = this.A, X = this.X;
    g.line(X(-4), y, X(4), y, C.dim, 1, 0.4 * a);
    g.label(label, A.x0 + 60, y - 26, { a });
    if (sub) g.text(sub, A.x1 - 60, y - 22, { size: 12, color: C.dim, a, align: 'right' });
    for (const u of vals) {
      const col = colorFn(u);
      g.glow(X(u), y, 16, col, 0.5 * a); g.dot(X(u), y, 4, col, a);
    }
    let err = 0;
    for (const t of TARGETS) {
      const q = near(t, vals);
      err += (t - q) ** 2;
      g.line(X(t), y, X(q), y, C.blood, 2.5, 0.9 * a);
      g.dot(X(t), y, 4, '#ffffff', a); g.ring(X(t), y, 8, C.paper, 1, 0.4 * a);
    }
    return err / TARGETS.length;
  }
  draw(g) {
    const r = this.rows, X = this.X, fade = 1 - this.seq.v;
    const coarseVals = halfInts.filter(u => inPair(u, 0));
    let a = this.coarse.v * fade;
    if (a > 0.01) {
      const e = this.row(g, r[0], coarseVals, a, () => C.amber, 'R bits: a grid with spacing 2');
      g.text(`mean squared error ${e.toFixed(3)}`, this.A.x1 - 60, r[0] - 22, { size: 12, color: C.blood, a, align: 'right' });
    }
    a = this.fine.v * fade;
    if (a > 0.01) {
      const e = this.row(g, r[1], halfInts, a, u => (this.color.v > 0.5 ? COSET[cosetOf(2 * u)] : C.paper), this.color.v > 0.5 ? 'the fine grid, split into four cosets c0 c1 c2 c3' : 'R + 1 bits: twice as fine, spacing 1');
      g.text(`mean squared error ${e.toFixed(3)}`, this.A.x1 - 60, r[1] - 22, { size: 12, color: C.blood, a, align: 'right' });
      if (this.color.v > 0.5) for (const u of halfInts) g.text('c' + cosetOf(2 * u), X(u), r[1] + 20, { size: 10, color: COSET[cosetOf(2 * u)], a: a * this.color.v, align: 'center' });
    }
    a = this.pairs.v * fade;
    if (a > 0.01) {
      this.row(g, r[2], halfInts.filter(u => inPair(u, 0)), a, u => COSET[cosetOf(2 * u)], 'grid A = c0 + c2', 'spacing 2, same bits as before');
      this.row(g, r[3], halfInts.filter(u => inPair(u, 1)), a, u => COSET[cosetOf(2 * u)], 'grid B = c1 + c3', 'spacing 2, shifted by 1');
    }
    a = this.free.v * fade;
    if (a > 0.01) g.text('picking A or B freely for every number costs 1 extra bit per number', X(0), r[4], { size: 14, color: C.amber, a, align: 'center' });
    // a sequence: the state, set by earlier choices, decides whether grid A or B is allowed
    const sa = this.seq.v;
    if (sa > 0.01) this.drawSeq(g, sa);
  }
  drawSeq(g, a) {
    const vi = viterbi(T, SEQ, 0, null), pa = this.path.v * SEQ.length;
    g.label('8 numbers in a row: the state decides which grid each one may use', this.A.x0 + 60, this.A.y0 + 10, { a });
    for (let t = 0; t < SEQ.length; t++) {
      const e = vi.path[t], x = this.colX(t), pair = e.s & 1, shown = pa > t;
      g.line(x, this.uY(-4), x, this.uY(4), C.dim, 1, 0.25 * a);
      for (const u of halfInts) {
        const ok = inPair(u, pair), col = COSET[cosetOf(2 * u)];
        g.dot(x, this.uY(u), ok && shown ? 3.5 : 2, col, a * (ok && shown ? 0.95 : 0.22));
      }
      g.text(shown ? `state ${e.s}` : '', x, this.A.y1 - 16, { size: 11, color: C.paper, a, align: 'center' });
      g.text(shown ? (pair ? 'grid B' : 'grid A') : '', x, this.A.y0 + 30, { size: 11, color: pair ? COSET[1] : COSET[0], a, align: 'center' });
      const y = this.uY(SEQ[t]);
      if (shown) { g.line(x, y, x, this.uY(e.u), C.blood, 2, 0.9 * a); g.glow(x, this.uY(e.u), 16, COSET[e.c], 0.8 * a); }
      g.dot(x, y, 4.5, '#ffffff', a); g.ring(x, y, 8, C.paper, 1, 0.4 * a);
      if (shown && t + 1 < SEQ.length) {
        const nx = this.colX(t + 1);
        g.line(x + 30, this.A.y1 - 20, nx - 30, this.A.y1 - 20, C.amber, 1, 0.5 * a, [3, 4]);
        g.text(`bit ${e.c >> 1}`, (x + nx) / 2, this.A.y1 - 2, { size: 10, color: C.amber, a, align: 'center' });
      }
    }
  }
  beats = [
    { run: s => s.coarse.set(1, 1), hold: 1.5 },
    { run: s => s.fine.set(1, 1), hold: 1.5 },
    { run: s => s.color.set(1, 1), hold: 1.5 },
    { run: s => s.pairs.set(1, 1.2), hold: 1.5 },
    { run: s => s.free.set(1, 1), hold: 1.2 },
    { cut: true, run: s => { s.seq.set(1, 1); s.path.snap(0).set(1, 5, t => t); }, hold: 1.5 },
    { hold: 1.2 },
    { hold: 1.5 },
  ];
}

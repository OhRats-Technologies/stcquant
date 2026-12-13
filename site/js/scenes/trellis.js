import { Scene, C, COSET, clamp, lerp, rng, trellis, cosetOf } from '../engine.js';

const NU = 2, D = 10, URANGE = 2.6;

// nearest point of coset c (v = 2c+1 mod 8, u = v/2) to target y
export function nearestInCoset(y, c) {
  const k = Math.round((2 * y - (2 * c + 1)) / 8);
  return (2 * c + 1 + 8 * k) / 2;
}

// Viterbi over the TCQ trellis. start: fixed start state or null (free). end: fixed end or null.
export function viterbi(T, y, start = 0, end = null) {
  const S = T.S, n = y.length;
  let cost = new Array(S).fill(Infinity);
  if (start === null) cost.fill(0); else cost[start] = 0;
  const back = [];
  for (let t = 0; t < n; t++) {
    const nc = new Array(S).fill(Infinity), bk = new Array(S).fill(null);
    for (let s = 0; s < S; s++) {
      if (cost[s] === Infinity) continue;
      for (let b = 0; b < 2; b++) {
        const c = T.cos[s][b], u = nearestInCoset(y[t], c), ns = T.next[s][b];
        const v = cost[s] + (y[t] - u) ** 2;
        if (v < nc[ns]) { nc[ns] = v; bk[ns] = { s, b, c, u }; }
      }
    }
    back.push(bk);
    cost = nc;
  }
  let s = end !== null ? end : cost.indexOf(Math.min(...cost));
  const total = cost[s];
  const path = [];
  for (let t = n - 1; t >= 0; t--) { const e = back[t][s]; path.unshift({ ...e, ns: s }); s = e.s; }
  return { path, total, costs: cost };
}

export class TrellisScene extends Scene {
  constructor(app) {
    super(app);
    this.title = 'trellis coded quantization';
    this.T = trellis(NU);
    const r = rng(41);
    this.y = Array.from({ length: D }, () => clamp(r.gauss() * 1.0, -2.3, 2.3));
    this.line = this.tw(0); this.graph = this.tw(0); this.sweep = this.tw(0); this.sig = this.tw(0); this.flaw = this.tw(0); this.pulse = this.tw(0);
  }
  layout(W, H, A) {
    this.A = A;
    const h = A.y1 - A.y0;
    this.nl = { x0: A.x0 + 40, x1: A.x1 - 40, y: A.y0 + 30 };
    this.colX = t => lerp(A.x0 + 70, A.x1 - 70, t / D);
    this.sigY = { top: A.y0 + h * 0.2, bot: A.y0 + h * 0.56 };
    this.stY = s => lerp(A.y0 + h * 0.68, A.y1 - 6, s / (this.T.S - 1));
  }
  reset() { for (const k of ['line', 'graph', 'sweep', 'sig', 'flaw', 'pulse']) this[k].snap(0); }
  uY(u) { return lerp(this.sigY.bot, this.sigY.top, (u + URANGE) / (2 * URANGE)); }
  pointerDown(px, py) {
    if (this.sig.v < 0.5) return null;
    for (let t = 0; t < D; t++) {
      const cx = (this.colX(t) + this.colX(t + 1)) / 2;
      if (Math.abs(px - cx) < 18 && py > this.sigY.top - 14 && py < this.sigY.bot + 14) {
        const set = (mx, my) => { this.y[t] = clamp(lerp(-URANGE, URANGE, (this.sigY.bot - my) / (this.sigY.bot - this.sigY.top)), -URANGE, URANGE); };
        set(px, py);
        return { move: set, cursor: 'ns-resize' };
      }
    }
    return null;
  }
  hover(px, py) {
    if (this.sig.v < 0.5) return null;
    for (let t = 0; t < D; t++) if (Math.abs(px - (this.colX(t) + this.colX(t + 1)) / 2) < 18 && py > this.sigY.top - 14 && py < this.sigY.bot + 14) return { cursor: 'ns-resize' };
    return null;
  }
  draw(g, t) {
    const T = this.T;
    // ---- coset number line
    const la = this.line.v;
    if (la > 0.01) {
      const nl = this.nl, X = u => lerp(nl.x0, nl.x1, (u + 4) / 8);
      g.line(nl.x0, nl.y, nl.x1, nl.y, C.dim, 1, 0.4 * la);
      for (let v = -7; v <= 7; v += 2) {
        const c = cosetOf(v), x = X(v / 2);
        const beat = this.pulse.v * Math.max(0, Math.sin(t * 3 - c * 1.57));
        g.glow(x, nl.y, 18 + 22 * beat, COSET[c], (0.6 + 0.4 * beat) * la); g.dot(x, nl.y, 4, COSET[c], la);
        g.text((v / 2).toString(), x, nl.y + 22, { size: 11, color: C.dim, a: la, align: 'center' });
        g.text('c' + c, x, nl.y - 12, { size: 10, color: COSET[c], a: la, align: 'center', weight: 400 });
      }
      g.label('half-integers, four interleaved cosets:  v = 2u ≡ 2c+1 (mod 8)', nl.x1, nl.y - 30, { a: la, align: 'right' });
    }
    const vi = viterbi(T, this.y, 0, null);
    // ---- trellis graph
    const ga = this.graph.v, sw = this.sweep.v;
    if (ga > 0.01) {
      for (let k = 0; k < D; k++) {
        const xa = this.colX(k), xb = this.colX(k + 1);
        for (let s = 0; s < T.S; s++) for (let b = 0; b < 2; b++) {
          const ns = T.next[s][b], c = T.cos[s][b];
          g.line(xa, this.stY(s), xb, this.stY(ns), COSET[c], 1, 0.22 * ga);
        }
      }
      for (let k = 0; k <= D; k++) for (let s = 0; s < T.S; s++) {
        const pinned = k === 0 && s !== 0;
        g.dot(this.colX(k), this.stY(s), 2.6, pinned ? C.dim : C.paper, (pinned ? 0.3 : 0.7) * ga);
      }
      for (let s = 0; s < T.S; s++) g.text('s' + s, this.colX(0) - 22, this.stY(s) + 4, { size: 11, color: C.dim, a: ga, align: 'right' });
      // viterbi best path, revealed by the sweep
      if (sw > 0.01) {
        const pts = [];
        for (let k = 0; k < D; k++) {
          const e = vi.path[k];
          const f = clamp(sw - k);
          if (f <= 0) break;
          const xa = this.colX(k), xb = this.colX(k + 1), ya = this.stY(e.s), yb = this.stY(e.ns);
          if (!pts.length) pts.push([xa, ya]);
          pts.push([lerp(xa, xb, f), lerp(ya, yb, f)]);
        }
        g.beamPath(pts, C.phos, 2, 0.95);
        const last = pts[pts.length - 1];
        if (last && sw < D) g.glow(last[0], last[1], 26, C.phos, 0.9);
      }
      if (this.flaw.v > 0.01) {
        g.ring(this.colX(0), this.stY(0), 12, C.blood, 1.5, this.flaw.v);
        g.label('pinned start', this.colX(0), this.stY(0) - 18, { a: this.flaw.v, color: C.blood, align: 'center' });
      }
    }
    // ---- signal strip: targets, the coset each step used, and the error
    const sa = this.sig.v;
    if (sa > 0.01) {
      for (let k = 0; k < D; k++) {
        const cx = (this.colX(k) + this.colX(k + 1)) / 2;
        g.line(cx, this.sigY.top, cx, this.sigY.bot, C.dim, 1, 0.25 * sa);
        const e = vi.path[k];
        const reached = sw > k + 0.5;
        for (let v = -5; v <= 5; v += 2) {
          const c = cosetOf(v), allowed = reached && (c === T.cos[e.s][0] || c === T.cos[e.s][1]);
          g.dot(cx, this.uY(v / 2), allowed ? 2.6 : 1.6, COSET[c], sa * (allowed ? 0.9 : 0.25));
        }
        const yy = this.uY(this.y[k]);
        if (reached) {
          const uy = this.uY(e.u);
          g.line(cx, yy, cx, uy, C.blood, 2, 0.9 * sa);
          g.glow(cx, uy, 18, COSET[e.c], 0.8 * sa);
          g.dot(cx, uy, 4, COSET[e.c], sa);
        }
        g.dot(cx, yy, 4.5, '#ffffff', sa);
        g.ring(cx, yy, 8, C.paper, 1, 0.4 * sa);
      }
      g.label('targets  (drag the white dots)', this.colX(0), this.sigY.top - 14, { a: sa, color: C.amber });
      if (sw >= D) g.label(`squared error ${vi.total.toFixed(3)}   ${T.S} states   path of ${D} branch bits`, this.colX(D), this.sigY.top - 14, { a: sa, align: 'right' });
    }
  }
  beats = [
    { run: s => s.line.set(1, 1.2) },
    { run: s => s.pulse.set(1, 0.6) },
    { cut: true, run: s => s.graph.set(1, 1.4) },
    {},
    { run: s => s.sig.set(1, 1) },
    { run: s => s.sweep.snap(0).set(10, 3.5, t => t) },
    {},
    {},
    { run: s => s.flaw.set(1, 0.8) },
  ];
}

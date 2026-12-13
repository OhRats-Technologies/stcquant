// App shell: canvas, timeline of chapters and narrated beats, input routing, transitions.
import { Draw, Tw, clamp } from './engine.js';
import { Ambient, grainLoop, staticLoop } from './ambient.js';
import { Narrator } from './narrator.js';
import { Boot } from './scenes/boot.js';
import { Memory } from './scenes/memory.js';
import { Snap, Gap } from './scenes/snap.js';
import { Floor } from './scenes/floor.js';
import { part } from './scenes/part.js';
import { Tri } from './scenes/tri.js';
import { Why } from './scenes/why.js';
import { Journey } from './scenes/journey.js';
import { Gaps } from './scenes/gaps.js';
import { Rotate } from './scenes/rotate.js';
import { TrellisScene } from './scenes/trellis.js';
import { Loop } from './scenes/loop.js';
import { Sphere } from './scenes/sphere.js';
import { Bits } from './scenes/bits.js';
import { Scale } from './scenes/scale.js';
import { Results } from './scenes/results.js';
import { Outro } from './scenes/outro.js';
import { SCRIPT } from './script.js';

// Edit these before publishing.
export const LINKS = {
  paper: 'https://github.com/OhRats-Technologies/stcquant/blob/main/paper/main.pdf',
  code: 'https://github.com/OhRats-Technologies/stcquant',
  halo: 'https://github.com/seofernando25/halo',
};

class App {
  constructor() {
    this.canvas = document.getElementById('stage');
    this.ctx = this.canvas.getContext('2d');
    this.texEl = document.getElementById('tex');
    this.g = new Draw(this.ctx);
    this.ambient = new Ambient();
    this.narr = new Narrator(document.getElementById('narr'));
    this.scenes = [Boot, Memory, Snap, part(Floor, 0, 5, 'thin shells'), part(Floor, 5, 10, 'counting small balls'), part(Floor, 10, 16, 'solving for the floor'), Gap, part(Gaps, 0, 7, 'packing'), part(Gaps, 7, 12, 'shaping'), Rotate, part(Journey, 0, 7, 'one vector, rotated'), Why, TrellisScene, part(Journey, 7, 12, 'encoding our vector'), Loop, part(Journey, 12, 16, 'closing our vector'), Tri, Sphere, part(Journey, 16, 19, 'our vector as integers'), Bits, part(Journey, 19, 23, 'our vector in bytes'), Scale, part(Journey, 23, 26, 'our vector, scaled'), part(Journey, 26, 32, 'decoding it back'), Results, Outro].map(S => new S(this));
    // narration lives in SCRIPT.md (built into script.js); scenes own only the visuals of each beat
    this.scenes.forEach((s, i) => {
      const lines = SCRIPT[i] ? SCRIPT[i].lines : [];
      if (lines.length !== s.beats.length) console.warn(`chapter ${i}: ${lines.length} script lines, ${s.beats.length} beats`);
      s.beats = lines.map((ln, k) => ({ ...(s.beats[k] || {}), say: ln.text, play: ln.play, audio: ln.audio, dur: ln.dur }));
    });
    this.ci = -1; this.bi = 0;
    this.playing = false;
    this.waiting = false;
    this.started = false;
    this.glitch = new Tw(0);
    this.drag = null;
    this.hoverCursor = '';
    this.t = 0;
    this.resize();
    addEventListener('resize', () => this.resize());
    this.bindInput();
    this.buildRail();
    this.frame = this.frame.bind(this);
    requestAnimationFrame(this.frame);
  }

  get scene() { return this.scenes[this.ci]; }

  resize() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    this.W = innerWidth; this.H = innerHeight; this.dpr = dpr;
    if (this.g) this.g.W = this.W;
    this.canvas.width = Math.round(this.W * dpr);
    this.canvas.height = Math.round(this.H * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const narrow = this.W < 760;
    // free area for scene content (CSS px), clear of rail, title and subtitles
    this.area = { x0: narrow ? 50 : 110, y0: narrow ? 70 : 92, x1: this.W - (narrow ? 14 : 40), y1: this.H - (narrow ? 175 : 200) };
    for (const s of this.scenes) s.layout(this.W, this.H, this.area);
  }

  buildRail() {
    const rail = document.getElementById('rail');
    this.railBtns = this.scenes.map((s, i) => {
      const b = document.createElement('button');
      b.innerHTML = `<span>${String(i).padStart(2, '0')} ${s.title}</span>`;
      b.setAttribute('aria-label', s.title);
      b.addEventListener('click', () => this.started && this.goto(i, 0));
      rail.appendChild(b);
      return b;
    });
  }

  // ---------- timeline ----------
  goto(ci, bi = 0) {
    const changing = ci !== this.ci;
    this.narr.stop();
    this.setWaiting(false);
    if (changing) {
      if (this.scene) this.scene.exit();
      this.ci = ci;
      this.glitch.snap(1).set(0, 0.7);
      this.showChapter();
    }
    const s = this.scene;
    s.clearTex();
    s.reset();
    s.enter();
    Tw.instant = true;
    for (let k = 0; k < bi; k++) s.beats[k].run && s.beats[k].run(s);
    Tw.instant = false;
    this.bi = bi;
    this.railBtns.forEach((b, i) => { b.classList.toggle('now', i === ci); if (i < ci) b.classList.add('seen'); });
    this.playing = true;
    this.playBeat();
  }
  showChapter() {
    const el = document.getElementById('chapter');
    const s = this.scene;
    el.querySelector('.num').textContent = String(this.ci).padStart(2, '0');
    el.querySelector('.name').textContent = s.title;
    el.classList.remove('on');
    el.classList.add('big');
    void el.offsetWidth;
    el.classList.add('on');
    clearTimeout(this._chT);
    this._chT = setTimeout(() => el.classList.remove('big'), 1900);
  }
  playBeat(rerun = true) {
    const s = this.scene, beat = s.beats[this.bi];
    if (!beat) return this.nextChapter();
    if (rerun && beat.run) beat.run(s);
    this._drift = { k: (this._drift?.k || 0) + 1, play: !!beat.play };
    if (rerun && beat.cut) this.glitch.snap(0.55).set(0, 0.35);
    this.preload(this.bi + 1);
    this.narr.setState(beat.play ? 'interactive' : '');
    const my = (this._beatToken = (this._beatToken || 0) + 1);
    // Pacing: let a cut land before speaking, then after the line wait for the
    // scene's animations to settle and hold so the viewer can look at the result.
    const lead = rerun ? (beat.lead ?? (beat.cut ? 0.7 : 0.25)) : 0;
    const settle = () => {
      if (my !== this._beatToken || !this.playing) return;
      if (s.tweens.some(tw => tw.busy)) return setTimeout(settle, 120);
      setTimeout(() => {
        if (my !== this._beatToken || !this.playing) return;
        if (beat.play) this.setWaiting(true);
        else this.next();
      }, Math.min(beat.hold ?? 0.5, 0.8) * 1000);
    };
    setTimeout(() => {
      if (my !== this._beatToken || !this.playing) return;
      this.narr.say(beat.say, beat.audio, beat.dur, () => { if (my === this._beatToken) settle(); });
    }, lead * 1000);
  }
  preload(bi) {
    const s = this.scene, b = s && s.beats[bi];
    const next = b ? b : this.scenes[this.ci + 1] && this.scenes[this.ci + 1].beats[0];
    if (next && next.audio && this.narr.voiceOn) this.narr.preload(next.audio);
  }
  setWaiting(on) {
    this.waiting = on;
    document.getElementById('narr').classList.toggle('waiting', on);
  }
  next() {
    this.setWaiting(false);
    const s = this.scene;
    if (this.bi + 1 < s.beats.length) { this.bi++; this.playBeat(); }
    else this.nextChapter();
  }
  nextChapter() {
    if (this.ci + 1 < this.scenes.length) this.goto(this.ci + 1, 0);
    else { this.playing = false; this.narr.setState('end'); }
  }
  prev() {
    if (this.bi > 0) this.goto(this.ci, this.bi - 1);
    else if (this.ci > 0) this.goto(this.ci - 1, this.scenes[this.ci - 1].beats.length - 1);
  }
  togglePause() {
    if (this.waiting) return this.next();
    this.playing = !this.playing;
    this._beatToken++;
    if (this.playing) { this.narr.setState(''); this.playBeat(false); }
    else { this.narr.stop(); this.narr.setState('paused'); this.narr.shown = this.narr.text.length; }
  }
  setVoice(on) {
    this.narr.voiceOn = on && this.narr.canSpeak;
    document.querySelector('#hud .voice i').textContent = this.narr.voiceOn ? 'on' : 'off';
  }

  // ---------- input ----------
  bindInput() {
    const pos = e => [e.clientX, e.clientY];
    let last = null, lastT = 0;
    this.canvas.addEventListener('pointerdown', e => {
      if (!this.started || !this.scene) return;
      const [x, y] = pos(e);
      const h = this.hitTest(x, y);
      if (h && h.click) { h.click(); return; }
      if (h && h.move) { this.drag = h; h.move(x, y); this.canvas.setPointerCapture(e.pointerId); return; }
      const sd = this.scene.pointerDown(x, y);
      if (sd) { this.drag = sd; this.canvas.setPointerCapture(e.pointerId); return; }
      if (this.scene.cam) {
        this.scene.cam.held = true;
        last = [x, y]; lastT = performance.now();
        this.drag = {
          move: (mx, my) => {
            const now = performance.now();
            this.scene.cam.drag(mx - last[0], my - last[1], (now - lastT) / 1000);
            last = [mx, my]; lastT = now;
          },
          up: () => { this.scene.cam.held = false; },
        };
        this.canvas.setPointerCapture(e.pointerId);
      }
    });
    this.canvas.addEventListener('pointermove', e => {
      const [x, y] = pos(e);
      this.mouse = [x, y];
      if (this.drag) { this.drag.move && this.drag.move(x, y); return; }
      if (!this.scene) return;
      const h = this.hitTest(x, y) || (this.scene.hover && this.scene.hover(x, y));
      const cur = h ? h.cursor || 'pointer' : this.scene.cam ? 'grab' : '';
      if (cur !== this.hoverCursor) { this.hoverCursor = cur; this.canvas.style.cursor = cur; }
    });
    const end = () => { if (this.drag) { this.drag.up && this.drag.up(); this.drag = null; } };
    this.canvas.addEventListener('pointerup', end);
    this.canvas.addEventListener('pointercancel', end);

    addEventListener('keydown', e => {
      if (!this.started) return;
      if (e.code === 'Space') { e.preventDefault(); this.togglePause(); }
      else if (e.code === 'ArrowRight' || e.code === 'Enter') { e.preventDefault(); this.next(); }
      else if (e.code === 'ArrowLeft') { e.preventDefault(); this.prev(); }
      else if (e.key === 'v' || e.key === 'V') this.setVoice(!this.narr.voiceOn);
    });
    document.querySelector('#narr .cont').addEventListener('click', () => this.waiting && this.next());
    document.querySelector('#narr .line').addEventListener('click', () => this.waiting && this.next());
    document.querySelector('#hud .voice').addEventListener('click', () => this.setVoice(!this.narr.voiceOn));

    const gate = document.getElementById('gate');
    let gateAlive = true;
    staticLoop(document.getElementById('gatenoise'), () => gateAlive);
    gate.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => {
      this.setVoice(b.dataset.go === 'voice');
      if (this.narr.voiceOn) { // unlock speech inside the user gesture
        const u = new SpeechSynthesisUtterance(' ');
        u.volume = 0;
        speechSynthesis.speak(u);
      }
      gate.classList.add('gone');
      setTimeout(() => { gateAlive = false; }, 1500);
      this.started = true;
      this.goto(0, 0);
    }));
    grainLoop(document.getElementById('grain'));
  }
  hitTest(x, y) {
    const s = this.scene;
    if (!s) return null;
    for (let i = s.widgets.length - 1; i >= 0; i--) {
      const h = s.widgets[i].hit(x, y, this.g);
      if (h) return h;
    }
    return null;
  }

  // Layout audit: render every beat at its settled state and report text boxes that collide
  // with each other, with formulas, with the narrator, or with the viewport edge.
  async audit() {
    const out = [], g = this.g, W = this.W, H = this.H;
    this._auditing = true; this._cam = { z: 1, x: 0 }; if (this.texEl) this.texEl.style.transform = '';
    const dom = sel => [...document.querySelectorAll(sel)].map(e => e.getBoundingClientRect()).filter(r => r.width > 0);
    const hit = (a, b) => a.x0 < b.x1 - 1 && b.x0 < a.x1 - 1 && a.y0 < b.y1 - 1 && b.y0 < a.y1 - 1;
    for (let ci = 0; ci < this.scenes.length; ci++) for (let bi = 0; bi < this.scenes[ci].beats.length; bi++) {
      this.goto(ci, bi);
      this.playing = false; this._beatToken++; this.narr.stop();
      const s = this.scene;
      for (const tw of s.tweens) tw.snap(tw.to);
      s.tick(0.5, this.t);
      document.getElementById('chapter').classList.remove('big');
      const ln = document.querySelector('#narr .line'); if (ln) ln.textContent = s.beats[bi].say || '';
      await new Promise(r => setTimeout(r, 900));
      for (const tw of s.tweens) tw.snap(tw.to);
      g.boxes = [];
      s.draw(g, this.t, 0.016);
      for (const w of s.widgets) w.draw(g, 0);
      const boxes = g.boxes; g.boxes = null;
      const f = dom('#tex .f.on').map(r => ({ s: '[formula]', x0: r.left, y0: r.top, x1: r.right, y1: r.bottom }));
      const n = dom('#narr, #chapter .name, #rail').map(r => ({ s: '[chrome]', x0: r.left, y0: r.top, x1: r.right, y1: r.bottom }));
      const all = [...boxes, ...f];
      const issues = [];
      for (let i = 0; i < all.length; i++) {
        const a = all[i];
        if (a.x0 < -1 || a.x1 > W + 1 || a.y0 < -1 || a.y1 > H + 1) issues.push(`clipped: ${a.s}`);
        for (const b of n) if (hit(a, b)) issues.push(`under chrome: ${a.s}`);
        for (let j = i + 1; j < all.length; j++) if (hit(a, all[j])) issues.push(`${a.s}  ×  ${all[j].s}`);
      }
      if (issues.length) out.push({ ci, bi, title: s.title, issues: [...new Set(issues)] });
    }
    this._auditing = false;
    return out;
  }
  // ---------- frame ----------
  frame(ts) {
    const now = ts / 1000;
    const dt = Math.min(0.05, this._last ? now - this._last : 0.016);
    this._last = now;
    this.t += dt;
    const g = this.g, W = this.W, H = this.H;
    this.ambient.draw(g, W, H, this.t);
    const s = this.scene;
    if (s) {
      s.tick(dt, this.t);
      g.norm(); g.alpha(1);
      // slow continuous camera drift so no frame is ever static; off for interactive beats
      // (pointer hit tests) and while paused or auditing (layout measurement)
      const d = this._drift, live = d && !d.play && this.playing && !this._auditing;
      const tz = live ? (d.k % 2 ? 1.035 : 1.0) : 1, tx = live ? ((d.k % 3) - 1) * 10 : 0;
      const cm = (this._cam = this._cam || { z: 1, x: 0 }), r = clamp(dt * 0.35);
      cm.z += (tz - cm.z) * r; cm.x += (tx - cm.x) * r;
      const ctx = this.ctx, ox = W / 2, oy = H * 0.45;
      ctx.save(); ctx.translate(ox + cm.x, oy); ctx.scale(cm.z, cm.z); ctx.translate(-ox, -oy);
      if (this.texEl) this.texEl.style.transform = `translate(${cm.x}px,0) scale(${cm.z})`;
      s.draw(g, this.t, dt);
      ctx.restore();
      for (const w of s.widgets) {
        if (w.hover !== undefined && this.mouse) {
          const h = w.hit && w.hit(this.mouse[0], this.mouse[1], g);
          w.hover += ((h ? 1 : 0) - w.hover) * clamp(dt * 10);
        }
        w.draw(g, dt);
      }
      g.norm(); g.alpha(1);
    }
    this.glitch.update(dt);
    if (this.glitch.v > 0.02) this.drawGlitch(this.glitch.v);
    this.narr.update(dt, this.t);
    requestAnimationFrame(this.frame);
  }
  drawGlitch(k) {
    const c = this.ctx, cv = this.canvas, dpr = this.dpr;
    const n = 7;
    c.save();
    c.setTransform(1, 0, 0, 1, 0, 0);
    for (let i = 0; i < n; i++) {
      const y = Math.random() * cv.height, h = (4 + Math.random() * 40) * dpr * k;
      const dx = (Math.random() - 0.5) * 120 * dpr * k;
      c.drawImage(cv, 0, y, cv.width, h, dx, y, cv.width, h);
    }
    c.globalCompositeOperation = 'lighter';
    c.globalAlpha = 0.25 * k;
    c.drawImage(cv, 6 * dpr * k, 0);
    c.restore();
  }
}

window.__app = new App();

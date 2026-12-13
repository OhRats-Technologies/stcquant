import { Tw } from '../engine.js';

// A chapter made from beats [from, to) of a longer scene. On entry it replays the
// earlier beats instantly, so the picture and formulas continue where the last part ended.
export function part(Base, from, to, title) {
  return class extends Base {
    constructor(app) {
      super(app);
      this.title = title;
      this._pre = this.beats.slice(0, from);
      this.beats = this.beats.slice(from, to);
    }
    reset() {
      super.reset();
      if (!this._pre) return;
      const was = Tw.instant;
      Tw.instant = true;
      for (const b of this._pre) b.run && b.run(this);
      Tw.instant = was;
    }
  };
}

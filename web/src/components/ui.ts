export const esc = (s: unknown): string =>
  String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

let _popSeq = 0;

/** Native HTML Popover API with tactical HUD badge and CSS anchor positioning. */
export function info(text: string): string {
  return infoRich(esc(text));
}

/** Rich HTML Popover for structured math formulas and clickable Lean proof links. */
export function infoRich(html: string): string {
  const id = `pop-${++_popSeq}`;
  const anchor = `--info-${_popSeq}`;
  return `<span class="info-wrap"><button class="info-btn" type="button" style="anchor-name:${anchor};" popovertarget="${id}" aria-label="Info"><svg width="11" height="11" viewBox="0 0 11 11" fill="none" aria-hidden="true"><rect x="4.85" y="1.75" width="1.3" height="1.3" fill="currentColor"></rect><rect x="4.85" y="4.5" width="1.3" height="4.75" fill="currentColor"></rect></svg></button><span id="${id}" popover="auto" class="info-tip" style="position-anchor:${anchor};"><span class="info-tip-body">${html}</span></span></span>`;
}

export function fmtTime(ts: number): string {
  if (!ts) return "—";
  return new Date(ts * 1000).toLocaleTimeString([], { hour12: false });
}

export function fmtDuration(sec: number): string {
  if (!sec || sec <= 0) return "—";
  if (sec < 60) return `${Math.round(sec)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}m ${s}s`;
}

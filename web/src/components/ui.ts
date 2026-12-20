export const esc = (s: unknown): string =>
  String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

let _popSeq = 0;

/** Native HTML Popover API (interest/click-accessible, top-layer, zero z-index hacks). */
export function info(text: string): string {
  const id = `pop-${++_popSeq}`;
  return `<span class="info-wrap"><button class="info-btn" type="button" popovertarget="${id}" aria-label="Info">i</button><span id="${id}" popover="auto" class="info-tip">${esc(text)}</span></span>`;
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

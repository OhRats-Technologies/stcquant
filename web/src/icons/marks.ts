import type { ModelEntry } from "../generated/types";

const SVG_ATTRS =
  'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';

const MARKS: Record<string, string> = {
  qwen: `<svg ${SVG_ATTRS}><polygon points="12 2 15.5 7.5 22 8.5 17.5 13.5 18.5 20 12 17 5.5 20 6.5 13.5 2 8.5 8.5 7.5 12 2" fill="currentColor" fill-opacity="0.12"/><circle cx="12" cy="12" r="2.2" fill="currentColor" stroke="none"/></svg>`,
  meta: `<svg ${SVG_ATTRS}><path d="M4.2 15.8c0-4 2.4-8.3 4.8-8.3 1.9 0 3.2 2.4 4.5 4.8 1.2 2.2 2.3 3.8 3.6 3.8 1.5 0 2.7-1.7 2.7-4.1 0-2.7-1.4-4.5-3-4.5-1.5 0-2.7 1.4-3.8 3.3"/><path d="M19.8 12c0 2.8-1.4 4.5-3 4.5-1.9 0-3.2-2.4-4.5-4.8-1.2-2.2-2.3-3.8-3.6-3.8-1.5 0-2.7 1.8-2.7 4.2 0 2.4 1.2 4.1 2.7 4.1 1.4 0 2.6-1.3 3.6-3.1"/></svg>`,
  deepseek: `<svg ${SVG_ATTRS}><path d="M3 13c0-3.8 3.5-6.5 8.2-6.5 4.2 0 7.3 2.4 8.3 5.5l1.5-2.2v4.7c-1.8 2.2-5 3.5-9.5 3.5C6.5 18 3 16 3 13z" fill="currentColor" fill-opacity="0.12"/><circle cx="8.5" cy="11.5" r="1" fill="currentColor" stroke="none"/></svg>`,
  google: `<svg ${SVG_ATTRS}><path d="M20 12.2c0 4.5-3.1 7.8-7.8 7.8a8 8 0 1 1 5.6-13.7"/><path d="M12.2 12.2H20"/></svg>`,
  dflash: `<svg ${SVG_ATTRS}><path d="M13 2L5.5 13h5.5L10 22l8.5-11.5H13L13 2z" fill="currentColor" fill-opacity="0.14"/></svg>`,
  ohrats: `<svg ${SVG_ATTRS}><circle cx="7.5" cy="7.5" r="3"/><circle cx="16.5" cy="7.5" r="3"/><path d="M6.5 10.2C5.8 14.5 8.5 19 12 20.5c3.5-1.5 6.2-6 5.5-10.3"/><circle cx="10" cy="13.5" r="0.9" fill="currentColor" stroke="none"/><circle cx="14" cy="13.5" r="0.9" fill="currentColor" stroke="none"/></svg>`,
  generic: `<svg ${SVG_ATTRS}><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg>`,
};

export function modelMark(m: Pick<ModelEntry, "name" | "org" | "model_type" | "kind">): string {
  const s = `${m.name} ${m.org} ${m.model_type}`.toLowerCase();
  if (m.kind === "water_drafter" || s.includes("dflash") || s.includes("radixark")) return MARKS.dflash;
  if (s.includes("qwen")) return MARKS.qwen;
  if (s.includes("muse") || s.includes("llama") || s.includes("meta")) return MARKS.meta;
  if (s.includes("deepseek")) return MARKS.deepseek;
  if (s.includes("gemma") || s.includes("google")) return MARKS.google;
  if (m.kind === "water_quant" || s.includes("ohrats")) return MARKS.ohrats;
  return MARKS.generic;
}

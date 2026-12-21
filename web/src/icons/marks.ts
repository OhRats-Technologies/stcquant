import type { ModelEntry } from "../generated/types";
import { NAV_ICONS } from "./nav";

export interface BrandMark {
  id: string;
  hfOrg: string;
  svg: string;
  bg: string;
  fg: string;
  border: string;
}

const BRANDS: Record<string, BrandMark> = {
  meta: {
    id: "meta",
    hfOrg: "meta-models",
    bg: "rgba(0, 129, 251, 0.14)",
    fg: "#1877F2",
    border: "rgba(0, 129, 251, 0.30)",
    svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M4.2 15.6c0-4.1 2.2-8.1 4.6-8.1 1.7 0 2.9 1.8 4.2 4.1 1.3-2.3 2.5-4.1 4.2-4.1 2.4 0 4.6 4 4.6 8.1 0 2.2-1.1 3.7-2.8 3.7-1.6 0-2.7-1.2-4.1-3.5l-.9-1.5-.9 1.5c-1.4 2.3-2.5 3.5-4.1 3.5-1.7 0-2.8-1.5-2.8-3.7z" stroke="#0081FB" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  },
  qwen: {
    id: "qwen",
    hfOrg: "Qwen",
    bg: "rgba(97, 92, 237, 0.15)",
    fg: "#7C74FF",
    border: "rgba(97, 92, 237, 0.34)",
    svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 2.6l2.6 4.7 5.3.7-3.6 4 1.1 5.2L12 14.9l-5.4 2.3 1.1-5.2-3.6-4 5.3-.7L12 2.6z" fill="#615CED" fill-opacity="0.22" stroke="#7C74FF" stroke-width="1.7" stroke-linejoin="round"/><circle cx="12" cy="11.6" r="2.3" fill="#7C74FF"/></svg>`,
  },
  dflash: {
    id: "dflash",
    hfOrg: "RadixArk",
    bg: "rgba(245, 158, 11, 0.15)",
    fg: "#F59E0B",
    border: "rgba(245, 158, 11, 0.34)",
    svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M13.2 2.5L5.8 13h5.2L9.8 21.5 18.2 10.6h-5.2l.2-8.1z" fill="#F59E0B" fill-opacity="0.24" stroke="#F59E0B" stroke-width="1.7" stroke-linejoin="round"/></svg>`,
  },
  deepseek: {
    id: "deepseek",
    hfOrg: "deepseek-ai",
    bg: "rgba(77, 107, 254, 0.15)",
    fg: "#4D6BFE",
    border: "rgba(77, 107, 254, 0.34)",
    svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M3.2 13.3c0-4 3.6-6.8 8.4-6.8 4.1 0 7.1 2.2 8.1 5.2l1.6-2v4.8c-1.8 2.2-5 3.6-9.5 3.6-5.2 0-8.6-2-8.6-4.8z" fill="#4D6BFE" fill-opacity="0.22" stroke="#4D6BFE" stroke-width="1.7" stroke-linejoin="round"/><circle cx="8.6" cy="11.7" r="1.15" fill="#4D6BFE"/></svg>`,
  },
  google: {
    id: "google",
    hfOrg: "google",
    bg: "rgba(66, 133, 244, 0.14)",
    fg: "#4285F4",
    border: "rgba(66, 133, 244, 0.30)",
    svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M19.8 12.2c0-.6-.1-1.2-.2-1.7H12v3.3h4.4c-.2 1.1-.8 2-1.8 2.6v2.2h2.9c1.7-1.6 2.3-3.9 2.3-6.4z" fill="#4285F4"/><path d="M12 20c2.4 0 4.4-.8 5.9-2.1l-2.9-2.2c-.8.5-1.8.9-3 .9-2.3 0-4.3-1.6-5-3.7H4.1v2.3C5.6 18.1 8.6 20 12 20z" fill="#34A853"/><path d="M7 12.9c-.2-.5-.3-1.1-.3-1.7s.1-1.2.3-1.7V7.2H4.1C3.4 8.6 3 10.2 3 12s.4 3.4 1.1 4.8l2.9-2.3z" fill="#FBBC05"/><path d="M12 6.8c1.3 0 2.5.5 3.4 1.3l2.6-2.6C16.4 4 14.4 3.2 12 3.2 8.6 3.2 5.6 5.1 4.1 8l2.9 2.3c.7-2.1 2.7-3.5 5-3.5z" fill="#EA4335"/></svg>`,
  },
  mistral: {
    id: "mistral",
    hfOrg: "mistralai",
    bg: "rgba(249, 115, 22, 0.14)",
    fg: "#F97316",
    border: "rgba(249, 115, 22, 0.32)",
    svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="4" y="5" width="3.2" height="3.2" fill="#FACC15"/><rect x="16.8" y="5" width="3.2" height="3.2" fill="#FACC15"/><rect x="4" y="8.8" width="6.4" height="3.2" fill="#F97316"/><rect x="13.6" y="8.8" width="6.4" height="3.2" fill="#F97316"/><rect x="4" y="12.6" width="16" height="3.2" fill="#EA580C"/><rect x="4" y="16.4" width="3.2" height="3.2" fill="#DC2626"/><rect x="10.4" y="16.4" width="3.2" height="3.2" fill="#DC2626"/><rect x="16.8" y="16.4" width="3.2" height="3.2" fill="#DC2626"/></svg>`,
  },
  nvidia: {
    id: "nvidia",
    hfOrg: "nvidia",
    bg: "rgba(118, 185, 0, 0.14)",
    fg: "#76B900",
    border: "rgba(118, 185, 0, 0.32)",
    svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M4 12c2.2-4 5.5-6 8.5-6 4 0 7.5 2.7 7.5 6s-3.5 6-7.5 6c-2.6 0-4.9-1.4-6.3-3.4" stroke="#76B900" stroke-width="2" stroke-linecap="round"/><path d="M8.5 12c1.2-2 2.9-3 4.5-3 2.1 0 3.8 1.3 3.8 3s-1.7 3-3.8 3c-1.2 0-2.3-.6-3-1.5" stroke="#76B900" stroke-width="1.8" stroke-linecap="round"/><circle cx="13" cy="12" r="1.2" fill="#76B900"/></svg>`,
  },
  ohrats: {
    id: "ohrats",
    hfOrg: "OhRats",
    bg: "rgba(226, 122, 59, 0.15)",
    fg: "#E27A3B",
    border: "rgba(226, 122, 59, 0.35)",
    svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3.2C9.5 7.4 6 10.7 6 14.3a6 6 0 1 0 12 0c0-3.6-3.5-6.9-6-11.1z" fill="#E27A3B" fill-opacity="0.22" stroke="#E27A3B" stroke-width="1.8" stroke-linejoin="round"/><path d="M9.4 14.8a2.6 2.6 0 0 0 2.6 2.6" stroke="#E27A3B" stroke-width="1.6" stroke-linecap="round"/></svg>`,
  },
  generic: {
    id: "generic",
    hfOrg: "",
    bg: "rgba(148, 163, 184, 0.12)",
    fg: "var(--or-text-muted)",
    border: "var(--or-border-soft)",
    svg: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg>`,
  },
};

function pickBrand(text: string, kind?: string): BrandMark {
  const s = text.toLowerCase();
  if (kind === "water_drafter" || s.includes("dflash") || s.includes("radixark")) return BRANDS.dflash;
  if (s.includes("qwen")) return BRANDS.qwen;
  if (s.includes("muse") || s.includes("glimmer") || s.includes("llama") || s.includes("meta")) return BRANDS.meta;
  if (s.includes("deepseek")) return BRANDS.deepseek;
  if (s.includes("gemma") || s.includes("google") || s.includes("medgemma")) return BRANDS.google;
  if (s.includes("mistral") || s.includes("mixtral") || s.includes("devstral")) return BRANDS.mistral;
  if (s.includes("nemotron") || s.includes("nemochonk") || s.includes("nvidia")) return BRANDS.nvidia;
  if (kind === "water_quant" || s.includes("ohrats") || s.includes("water")) return BRANDS.ohrats;
  return BRANDS.generic;
}

function resolveHfOrg(text: string, kind?: string, explicitAuthor?: string): string {
  const brand = pickBrand(text, kind);
  if (brand.hfOrg) return brand.hfOrg;
  if (explicitAuthor && /^[A-Za-z0-9._-]{1,100}$/.test(explicitAuthor)) {
    const low = explicitAuthor.toLowerCase();
    if (low !== "base bf16" && low !== "hf cache") return explicitAuthor;
  }
  return "";
}

function renderBrandBadge(b: BrandMark, hfOrg: string, size: "sm" | "md" | "lg" = "md"): string {
  const cls = size === "lg" ? "brand-badge lg" : size === "sm" ? "brand-badge sm" : "brand-badge";
  const img = hfOrg
    ? `<img class="brand-avatar" src="/api/v1/hub/avatar?org=${encodeURIComponent(hfOrg)}" alt="" loading="lazy" onerror="this.style.display='none'" />`
    : "";
  return `<span class="${cls}" style="background:${b.bg};border-color:${b.border};color:${b.fg};">${b.svg}${img}</span>`;
}

export function modelMark(
  m: Pick<ModelEntry, "name" | "org" | "model_type" | "kind">,
  size: "sm" | "md" | "lg" = "md"
): string {
  const text = `${m.name} ${m.org} ${m.model_type}`;
  const brand = pickBrand(text, m.kind);
  const hfOrg = resolveHfOrg(text, m.kind, m.org);
  return renderBrandBadge(brand, hfOrg, size);
}

export function modelMarkFromText(
  text: string,
  kind?: string,
  size: "sm" | "md" | "lg" = "md",
  author?: string
): string {
  const brand = pickBrand(text, kind);
  const hfOrg = resolveHfOrg(text, kind, author);
  return renderBrandBadge(brand, hfOrg, size);
}

const UI_ATTRS =
  'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';

export function navIcon(id: string): string {
  const hud = NAV_ICONS[id];
  if (hud) return hud;
  switch (id) {
    case "settings":
      return `<svg ${UI_ATTRS}><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>`;
    default:
      return `<svg ${UI_ATTRS}><circle cx="12" cy="12" r="4"/></svg>`;
  }
}

export function sidebarToggleIcon(collapsed: boolean): string {
  return collapsed
    ? `<svg ${UI_ATTRS}><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/><path d="M13 9l3 3-3 3"/></svg>`
    : `<svg ${UI_ATTRS}><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/><path d="M16 9l-3 3 3 3"/></svg>`;
}

export function menuIcon(): string {
  return `<svg ${UI_ATTRS}><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>`;
}

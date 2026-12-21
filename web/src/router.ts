import type { PageId } from "./state/store";
import { schedulePreflight, store } from "./state/store";

export interface FragmentSpec {
  id: PageId;
  title: string;
  flush?: boolean;
  render: () => string;
  bind: (signal: AbortSignal) => void;
  onEnter?: (url: URL) => void;
}

type Loader = () => Promise<FragmentSpec>;

const ROUTES: Record<string, Loader> = {
  "/": () => import("./pages/models").then((m) => ({
    id: "models",
    title: "Models",
    flush: true,
    render: m.renderModels,
    bind: m.bindModelsEvents,
  })),
  "/models": () => import("./pages/models").then((m) => ({
    id: "models",
    title: "Models",
    flush: true,
    render: m.renderModels,
    bind: m.bindModelsEvents,
  })),
  "/server": () => import("./pages/server").then((m) => ({
    id: "server",
    title: "Server",
    flush: true,
    render: m.renderServer,
    bind: m.bindServerEvents,
  })),
  "/quantize": () => import("./pages/quantize").then((m) => ({
    id: "quantize",
    title: "Quantize",
    render: m.renderQuantize,
    bind: m.bindQuantizeEvents,
    onEnter: (url) => {
      const src = url.searchParams.get("source");
      const name = url.searchParams.get("name");
      if (src) store.qSource = src;
      if (name) store.qOut = `${name.toLowerCase()}-trellis-m4`;
      if (store.qSource) schedulePreflight();
    },
  })),
  "/analyze": () => import("./pages/analyze").then((m) => ({
    id: "analyze",
    title: "Analyze",
    render: m.renderAnalyze,
    bind: m.bindAnalyzeEvents,
    onEnter: (url) => {
      const p = url.searchParams.get("path");
      if (p) store.analyzeModelPath = p;
    },
  })),
  "/evaluate": () => import("./pages/evaluate").then((m) => ({
    id: "evaluate",
    title: "Evaluate",
    render: m.renderEvaluate,
    bind: m.bindEvaluateEvents,
  })),
  "/logs": () => import("./pages/logs").then((m) => ({
    id: "logs",
    title: "Logs",
    flush: true,
    render: m.renderLogs,
    bind: m.bindLogsEvents,
  })),
  "/settings": () => import("./pages/settings").then((m) => ({
    id: "settings",
    title: "Settings",
    render: m.renderSettings,
    bind: m.bindSettingsEvents,
  })),
};

const _cache = new Map<string, Promise<FragmentSpec>>();

export function hasFragmentRoute(pathname: string): boolean {
  return Object.prototype.hasOwnProperty.call(ROUTES, pathname);
}

export function loadFragment(pathname: string): Promise<FragmentSpec> | null {
  const loader = ROUTES[pathname];
  if (!loader) return null;
  let cached = _cache.get(pathname);
  if (!cached) {
    cached = loader().catch((err) => {
      _cache.delete(pathname);
      throw err;
    });
    _cache.set(pathname, cached);
  }
  return cached;
}

import type { AppSnapshot, EvalRun, JobRecord, LogEntry, QuantPreflight } from "../generated/types";
import { fmtTime } from "../components/ui";
import { captureTelemetry } from "./telemetry";

export type PageId = "models" | "server" | "quantize" | "analyze" | "evaluate" | "logs" | "settings";
export type ThemeMode = "light" | "dark" | "system";

export interface ConfirmModalState {
  title: string;
  body: string;
  confirmLabel: string;
  onConfirm: () => Promise<void>;
}

export interface HubRepoEntry {
  id: string;
  name: string;
  author: string;
  likes: number;
  downloads: number;
  last_modified: string;
  pipeline_tag: string;
  tags: string[];
  is_ohrats: boolean;
}

export interface HubVariantEntry {
  subdir: string;
  label: string;
  local_name: string;
  kind: "water_quant" | "water_drafter" | "base_bf16";
  format: string;
  has_manifest: boolean;
  n_files: number;
  n_shards: number;
  size_gb: number;
  size_bytes: number;
}

export interface HubRepoDetail {
  repo: HubRepoEntry;
  variants: HubVariantEntry[];
  readme_excerpt: string;
  url: string;
}

export interface TelemetryEvent {
  id: number;
  ts: number;
  source: string;
  level: string;
  category: string;
  code: string;
  message: string;
  page: string;
  route: string;
  duration_ms: number;
  stack: string;
  context: Record<string, unknown>;
  fingerprint: string;
}

export interface TelemetryIssue {
  fingerprint: string;
  source: string;
  level: string;
  category: string;
  code: string;
  message: string;
  route: string;
  count: number;
  last_ts: number;
  first_ts: number;
  max_ms: number;
  stack: string;
}

/** A coding agent on the server's computer that Water can be added to. */
export interface AgentState { id: string; name: string; installed: boolean; connected: boolean; error: string }

export const store = {
  page: "models" as PageId,
  snap: null as AppSnapshot | null,
  authRequired: false,
  authError: "",
  theme: ((localStorage.getItem("theme") as ThemeMode) || "system") as ThemeMode,

  // Navigation & shell UI (rc pattern: html[data-sidebar="open"|"closed"])
  sidebarCollapsed: document.documentElement.dataset.sidebar === "closed",
  mobileMenuOpen: false,
  showSettingsModal: false,
  settingsTab: "storage" as "storage" | "credentials" | "network" | "appearance",

  // Models page (On Device + OhRats Hub)
  modelsTab: "local" as "local" | "hub",
  modelFilter: "all" as "all" | "water_quant" | "water_drafter" | "base_bf16",
  modelSearch: "",
  selectedModelId: null as string | null,
  selectedDrafterId: "" as string,
  modelMsg: "",
  modelErr: "",
  showDownloadModal: false,

  // OhRats / Hugging Face Hub
  hubAuthor: "OhRats" as "OhRats" | "all",
  hubQuery: "",
  hubModels: [] as HubRepoEntry[],
  hubLoaded: false,
  hubLoading: false,
  hubError: "",
  hubSelectedId: "",
  hubDetail: null as HubRepoDetail | null,
  hubDetailLoading: false,
  hubDetailError: "",

  // Server page
  serverMsg: "",
  serverErr: "",
  showLoadModal: false,
  loadModelId: "",
  loadDrafterChoice: "auto",
  loadContextMode: "auto" as "auto" | "custom",
  loadContextLen: 0,
  loadCpuEmbed: false,
  loadEstimate: null as any,
  loadEstimateLoading: false,
  loadEstimateError: "",
  showServerSettingsModal: false,
  serverLogAutoScroll: true,
  agents: null as null | AgentState[],
  serveStats: null as null | { prompt_tokens: number; cached_tokens: number; gen_tokens: number; ttft_ms: number; decode_tok_s: number; tau: number; ts: number },

  // Quantize page
  qSource: "",
  qOut: "",
  qDense: 4.0,
  qMoe: 3.0,
  qTargetGib: null as number | null,
  qDesiredCtx: 0,
  qThreads: 8,
  qMaxRam: 40,
  qGpu: true,
  preflight: null as QuantPreflight | null,
  quantMsg: "",
  quantErr: "",

  // Analyze page
  analyzeTab: "pareto" as "pareto" | "anatomy" | "budget" | "runtime",
  analyzeModelPath: "",
  analyzeReport: null as any,
  paretoLogY: false,
  paretoIdeal: true,
  paretoHoverIdx: -1,
  anatomyMetric: "db_above_ideal" as "db_above_ideal" | "rate_bpw" | "rel_mse",
  selectedTensor: null as any,

  // Evaluate page
  evalTab: "probe" as "probe" | "kl" | "diff",
  evalModelId: "",
  evalDrafterId: "",
  evalCompareId: "",
  evalPromptPreset: "math",
  evalPrompt: "Solve step by step: Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15.",
  evalMaxTokens: 256,
  evalActiveId: null as string | null,
  evalErr: "",

  // Logs & Telemetry page
  logsTab: "logs" as "logs" | "telemetry",
  logs: [] as LogEntry[],
  logSource: "",
  logLevel: "",
  logSearch: "",
  logAutoScroll: true,
  telemetryEvents: [] as TelemetryEvent[],
  telemetryIssues: [] as TelemetryIssue[],
  telemetrySummary: { total: 0, errors: 0, warns: 0, unique_issues: 0 },

  // Settings messages
  settingsMsg: {} as Record<string, { text: string; kind: "ok" | "err" }>,

  // Shared modal
  confirmModal: null as ConfirmModalState | null,
};

let _renderFn: () => void = () => {};
export function setRenderCallback(fn: () => void): void {
  _renderFn = fn;
}
export function triggerRender(): void {
  _renderFn();
}

export function setSidebarState(next: "open" | "closed"): void {
  store.sidebarCollapsed = next === "closed";
  document.documentElement.dataset.sidebar = next;
  document.cookie = `water_sidebar=${next}; Path=/; SameSite=Lax; Max-Age=31536000${location.protocol === "https:" ? "; Secure" : ""}`;
  try {
    localStorage.setItem("water_sidebar", next);
  } catch {
    // ignore storage errors
  }
}

export function applyTheme(mode: ThemeMode): void {
  store.theme = mode;
  const ohratsTheme = (window as unknown as { OhRatsTheme?: { apply: (t: string, p: boolean) => void } }).OhRatsTheme;
  if (mode === "light" || mode === "dark") {
    if (ohratsTheme) {
      ohratsTheme.apply(mode, true);
    } else {
      document.documentElement.dataset.theme = mode;
      document.documentElement.classList.toggle("dark", mode === "dark");
    }
  }
}

export async function api<T>(url: string, opts?: RequestInit & { timeoutMs?: number }): Promise<T> {
  const timeoutMs = opts?.timeoutMs ?? 20000;
  const ctrl = new AbortController();
  const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
  const t0 = performance.now();
  try {
    const res = await fetch(url, { ...opts, signal: opts?.signal ?? ctrl.signal });
    const dt = performance.now() - t0;
    if (res.status === 401) {
      store.authRequired = true;
      triggerRender();
      throw new Error("Authentication required");
    }
    let data: any = {};
    try {
      data = await res.json();
    } catch {
      data = { error: `Invalid JSON response (HTTP ${res.status})` };
    }
    if (!res.ok) {
      if (!url.startsWith("/api/v1/telemetry")) {
        captureTelemetry({
          source: "http",
          level: res.status >= 500 ? "error" : "warn",
          category: "http.error",
          code: String(res.status),
          route: url,
          duration_ms: dt,
          message: String(data?.error || `HTTP ${res.status} on ${url}`),
        });
      }
      const err = new Error(data.error || `HTTP ${res.status}`) as Error & { busy?: boolean; lease?: any };
      err.busy = data.busy;
      err.lease = data.lease;
      throw err;
    }
    if (dt >= 1500 && !url.startsWith("/api/v1/telemetry")) {
      captureTelemetry({
        source: "http",
        level: "warn",
        category: "http.slow",
        code: String(res.status),
        route: url,
        duration_ms: dt,
        message: `Slow API request (${Math.round(dt)}ms): ${url}`,
      });
    }
    return data as T;
  } catch (err: any) {
    const dt = performance.now() - t0;
    if (err?.name === "AbortError" && !url.startsWith("/api/v1/telemetry")) {
      captureTelemetry({
        source: "http",
        level: "error",
        category: "http.timeout",
        code: "TIMEOUT",
        route: url,
        duration_ms: dt,
        message: `Request timed out after ${Math.round(dt)}ms: ${url}`,
      });
      throw new Error(`Request timed out (${url})`);
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function loadState(rescan = false): Promise<void> {
  const snap = await api<AppSnapshot>(`/api/v1/state${rescan ? "?rescan=1" : ""}`);
  store.snap = snap;
  store.authRequired = false;

  if (!store.selectedModelId && snap.models.length > 0) {
    store.selectedModelId = snap.models[0].id;
  }
  if (!store.qSource) {
    const base = snap.models.find((m) => m.kind === "base_bf16");
    if (base) {
      store.qSource = base.path;
      store.qOut = `${base.name.toLowerCase()}-trellis-m4`;
    }
    store.qThreads = Math.max(1, Math.floor(snap.hardware.cpu_cores / 2));
    store.qMaxRam = Math.max(8, Math.round(snap.hardware.ram_total_gb * 0.7));
  }
  if (!store.evalModelId) {
    const wq = snap.models.find((m) => m.kind === "water_quant");
    if (wq) store.evalModelId = wq.id;
  }
  if (!store.analyzeModelPath) {
    const wq = snap.models.find((m) => m.kind === "water_quant" && m.has_manifest);
    if (wq) store.analyzeModelPath = wq.path;
  }
  triggerRender();
}

let _hubSearchSeq = 0;
export async function loadHubModels(force = false): Promise<void> {
  const seq = ++_hubSearchSeq;
  store.hubLoading = true;
  store.hubError = "";
  triggerRender();
  try {
    const qs = new URLSearchParams({
      author: store.hubAuthor,
      q: store.hubQuery.trim(),
      force: force ? "1" : "0",
    });
    const res = await api<{ models: HubRepoEntry[] }>(`/api/v1/hub/models?${qs.toString()}`);
    if (seq !== _hubSearchSeq) return;
    store.hubModels = res.models || [];
    store.hubLoaded = true;
    store.hubLoading = false;
    if (store.hubModels.length > 0) {
      const stillExists = store.hubModels.some((m) => m.id === store.hubSelectedId);
      const nextId = stillExists ? store.hubSelectedId : store.hubModels[0].id;
      if (nextId !== store.hubSelectedId || !store.hubDetail || force) {
        store.hubSelectedId = nextId;
        loadHubRepoDetail(nextId, force).catch(() => {});
      }
    } else {
      store.hubSelectedId = "";
      store.hubDetail = null;
    }
    triggerRender();
  } catch (err) {
    if (seq !== _hubSearchSeq) return;
    store.hubLoading = false;
    store.hubError = (err as Error)?.message || "Failed to load OhRats Hub.";
    triggerRender();
  }
}

let _hubDetailSeq = 0;
export async function loadHubRepoDetail(repoId: string, force = false): Promise<void> {
  if (!repoId) return;
  const seq = ++_hubDetailSeq;
  store.hubSelectedId = repoId;
  store.hubDetailLoading = true;
  store.hubDetailError = "";
  triggerRender();
  try {
    const qs = new URLSearchParams({ repo_id: repoId, force: force ? "1" : "0" });
    const detail = await api<HubRepoDetail>(`/api/v1/hub/repo?${qs.toString()}`);
    if (seq !== _hubDetailSeq) return;
    store.hubDetail = detail;
    store.hubDetailLoading = false;
    triggerRender();
  } catch (err) {
    if (seq !== _hubDetailSeq) return;
    store.hubDetailLoading = false;
    store.hubDetailError = (err as Error)?.message || "Failed to load repository files.";
    triggerRender();
  }
}

export async function loadAnalyzeReport(): Promise<void> {
  const qs = store.analyzeModelPath ? `?path=${encodeURIComponent(store.analyzeModelPath)}` : "";
  store.analyzeReport = await api(`/api/v1/analyze/report${qs}`);
  store.selectedTensor = null;
  triggerRender();
}

export async function loadLogs(): Promise<void> {
  const qs = store.logSource ? `?source=${encodeURIComponent(store.logSource)}` : "";
  const data = await api<{ logs: LogEntry[] }>(`/api/v1/logs${qs}`);
  store.logs = data.logs;
  triggerRender();
}

export async function loadTelemetry(): Promise<void> {
  const data = await api<{
    events: TelemetryEvent[];
    issues: TelemetryIssue[];
    summary: { total: number; errors: number; warns: number; unique_issues: number };
  }>("/api/v1/telemetry?limit=200");
  store.telemetryEvents = data.events || [];
  store.telemetryIssues = data.issues || [];
  store.telemetrySummary = data.summary || { total: 0, errors: 0, warns: 0, unique_issues: 0 };
  triggerRender();
}

let _preflightTimer: number | null = null;
export function schedulePreflight(): void {
  if (_preflightTimer !== null) window.clearTimeout(_preflightTimer);
  _preflightTimer = window.setTimeout(async () => {
    if (!store.qSource) return;
    try {
      store.preflight = await api<QuantPreflight>("/api/v1/quantize/preflight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_path: store.qSource,
          output_name: store.qOut || "water-quant",
          dense_rate: store.qDense,
          moe_rate: store.qMoe,
          target_gib: store.qTargetGib,
          desired_context: store.qDesiredCtx,
          max_threads: store.qThreads,
          max_ram_gb: store.qMaxRam,
          gpu_offload: store.qGpu,
        }),
      });
      if (store.page === "quantize") {
        window.dispatchEvent(new CustomEvent("water:preflight"));
      }
    } catch {
      // ignore transient errors
    }
  }, 150);
}

function appendServerLogLine(entry: LogEntry): void {
  if (entry.source !== "engine") return;
  const box = document.getElementById("server-log-stream");
  if (!box) return;
  box.querySelector(".srv-log-empty")?.remove();
  const line = document.createElement("div");
  line.className = `log-line ${entry.level}`;
  line.textContent = `${fmtTime(entry.ts)} [${entry.level.toUpperCase()}] [${entry.source}] ${entry.message}`;
  box.appendChild(line);
  while (box.childElementCount > 80) {
    box.firstElementChild?.remove();
  }
  if (store.serverLogAutoScroll) box.scrollTop = box.scrollHeight;
}

let _activeEventSource: EventSource | null = null;

export function closeSSE(): void {
  if (_activeEventSource) {
    try {
      _activeEventSource.close();
    } catch {
      // ignore
    }
    _activeEventSource = null;
  }
}

export function connectSSE(onHwTick: () => void): void {
  closeSSE();
  let lastSeq = 0;
  let unloading = false;
  const es = new EventSource("/api/v1/events");
  _activeEventSource = es;

  const onUnload = () => {
    unloading = true;
    closeSSE();
  };
  window.addEventListener("pagehide", onUnload, { once: true });
  window.addEventListener("beforeunload", onUnload, { once: true });

  es.addEventListener("error", () => {
    if (!unloading && es.readyState === EventSource.CONNECTING) {
      captureTelemetry({
        source: "sse",
        level: "warn",
        category: "sse.disconnect",
        code: "SSE_RECONNECT",
        route: "/api/v1/events",
        message: "EventSource disconnected and reconnecting",
      });
    }
  });

  const checkGap = (seq: number) => {
    if (lastSeq > 0 && seq > lastSeq + 1) {
      loadState(false).catch(() => {});
    }
    lastSeq = seq;
  };
  es.addEventListener("hello", (ev) => {
    const msg = JSON.parse((ev as MessageEvent).data);
    lastSeq = msg.seq || 0;
  });
  es.addEventListener("hw.tick", (ev) => {
    if (!store.snap) return;
    const msg = JSON.parse((ev as MessageEvent).data);
    checkGap(msg.seq);
    store.snap.hardware = msg.data;
    store.snap.seq = msg.seq;
    onHwTick();
  });
  es.addEventListener("engine.state", (ev) => {
    if (!store.snap) return;
    const msg = JSON.parse((ev as MessageEvent).data);
    checkGap(msg.seq);
    store.snap.lease = msg.data;
    triggerRender();
  });
  es.addEventListener("job.progress", (ev) => {
    if (!store.snap) return;
    const msg = JSON.parse((ev as MessageEvent).data);
    checkGap(msg.seq);
    const job: JobRecord = msg.data;
    const idx = store.snap.jobs.findIndex((j) => j.id === job.id);
    if (idx >= 0) store.snap.jobs[idx] = job;
    else store.snap.jobs.unshift(job);
    if (store.page === "quantize" || store.page === "models") triggerRender();
  });
  const onEval = (ev: Event) => {
    if (!store.snap) return;
    const msg = JSON.parse((ev as MessageEvent).data);
    checkGap(msg.seq);
    const run: EvalRun = msg.data;
    const idx = store.snap.eval_runs.findIndex((r) => r.id === run.id);
    if (idx >= 0) store.snap.eval_runs[idx] = run;
    else store.snap.eval_runs.unshift(run);
    if (store.page === "evaluate") triggerRender();
  };
  es.addEventListener("eval.progress", onEval);
  es.addEventListener("eval.result", onEval);
  es.addEventListener("job.log", (ev) => {
    const msg = JSON.parse((ev as MessageEvent).data);
    checkGap(msg.seq);
    const entry: LogEntry = msg.data;
    store.logs.push(entry);
    if (store.logs.length > 400) store.logs.shift();
    if (store.page === "logs" && store.logsTab === "logs") triggerRender();
    else if (store.page === "server") appendServerLogLine(entry);
  });
  es.addEventListener("telemetry.event", (ev) => {
    const msg = JSON.parse((ev as MessageEvent).data);
    const item: TelemetryEvent = msg.data;
    store.telemetryEvents.unshift(item);
    if (store.telemetryEvents.length > 200) store.telemetryEvents.pop();
    store.telemetrySummary.total += 1;
    if (item.level === "error" || item.level === "fatal") store.telemetrySummary.errors += 1;
    else if (item.level === "warn") store.telemetrySummary.warns += 1;
    if (store.page === "logs" && store.logsTab === "telemetry") triggerRender();
  });
  es.addEventListener("serve.stats", (ev) => {
    const msg = JSON.parse((ev as MessageEvent).data);
    store.serveStats = msg.data;
    if (store.page === "server") triggerRender();
  });
  es.addEventListener("models.changed", () => {
    loadState(true).catch(() => {});
  });
}

let _loadEstTimer: number | null = null;
export function scheduleLoadEstimate(): void {
  if (_loadEstTimer !== null) window.clearTimeout(_loadEstTimer);
  _loadEstTimer = window.setTimeout(async () => {
    const s = store.snap;
    if (!s || !store.showLoadModal) return;
    const quants = s.models.filter((m) => m.kind === "water_quant" && m.has_manifest && !m.is_partial);
    const selId = quants.some((m) => m.id === store.loadModelId) ? store.loadModelId : quants[0]?.id || "";
    if (!selId) return;
    const sel = quants.find((m) => m.id === selId);
    const autoD = s.models.find((d) => d.kind === "water_drafter" && d.has_manifest && d.name === sel?.compatible_drafter);
    const did = store.loadDrafterChoice === "auto" ? autoD?.id || "" : store.loadDrafterChoice === "none" ? "" : store.loadDrafterChoice;
    const reqCtx = store.loadContextMode === "custom" ? store.loadContextLen : 0;
    store.loadEstimateLoading = true;
    store.loadEstimateError = "";
    try {
      const est: any = await api("/api/v1/serve/estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: selId,
          drafter_id: did || undefined,
          max_seq_len: reqCtx,
          cpu_embed: store.loadCpuEmbed,
        }),
      });
      store.loadEstimate = est;
      if (!store.loadContextLen && est?.chosen_context) {
        store.loadContextLen = est.chosen_context;
      }
    } catch (err) {
      store.loadEstimate = null;
      store.loadEstimateError = (err as Error)?.message || "Failed to estimate VRAM.";
    } finally {
      store.loadEstimateLoading = false;
      if (store.showLoadModal) triggerRender();
    }
  }, 80);
}

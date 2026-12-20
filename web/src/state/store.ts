import type { AppSnapshot, EvalRun, JobRecord, LogEntry, QuantPreflight } from "../generated/types";

export type PageId = "models" | "quantize" | "analyze" | "evaluate" | "logs" | "settings";
export type ThemeMode = "light" | "dark" | "system";

export interface ConfirmModalState {
  title: string;
  body: string;
  confirmLabel: string;
  onConfirm: () => Promise<void>;
}

export const store = {
  page: "models" as PageId,
  snap: null as AppSnapshot | null,
  authRequired: false,
  authError: "",
  theme: (localStorage.getItem("water_theme") as ThemeMode) || "system",

  // Models page
  modelFilter: "all" as "all" | "water_quant" | "water_drafter" | "base_bf16",
  modelSearch: "",
  selectedModelId: null as string | null,
  selectedDrafterId: "" as string,
  modelMsg: "",
  modelErr: "",
  showDownloadModal: false,

  // Quantize page
  qSource: "",
  qOut: "",
  qDense: 4.0,
  qMoe: 3.0,
  qMode: 4,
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

  // Logs page
  logs: [] as LogEntry[],
  logSource: "",
  logLevel: "",
  logSearch: "",
  logAutoScroll: true,

  // Settings page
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

export function applyTheme(mode: ThemeMode): void {
  store.theme = mode;
  localStorage.setItem("water_theme", mode);
  if (mode === "system") {
    delete document.documentElement.dataset.theme;
  } else {
    document.documentElement.dataset.theme = mode;
  }
}

export async function api<T>(url: string, opts?: RequestInit): Promise<T> {
  const res = await fetch(url, opts);
  if (res.status === 401) {
    store.authRequired = true;
    triggerRender();
    throw new Error("Authentication required");
  }
  const data = await res.json();
  if (!res.ok) {
    const err = new Error(data.error || `HTTP ${res.status}`) as Error & { busy?: boolean; lease?: any };
    err.busy = data.busy;
    err.lease = data.lease;
    throw err;
  }
  return data as T;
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
          mode: store.qMode,
          max_threads: store.qThreads,
          max_ram_gb: store.qMaxRam,
          gpu_offload: store.qGpu,
        }),
      });
      if (store.page === "quantize") triggerRender();
    } catch {
      // ignore transient errors
    }
  }, 150);
}

export function connectSSE(onHwTick: () => void): void {
  let lastSeq = 0;
  const es = new EventSource("/api/v1/events");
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
    if (store.page === "logs") triggerRender();
  });
  es.addEventListener("models.changed", () => {
    loadState(true).catch(() => {});
  });
}

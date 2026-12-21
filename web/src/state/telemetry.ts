export type TelemetryLevel = "info" | "warn" | "error" | "fatal";
export type TelemetrySource = "frontend" | "backend" | "http" | "sse" | "hub" | "engine";
export type TelemetryCategory =
  | "runtime.exception"
  | "runtime.rejection"
  | "http.error"
  | "http.slow"
  | "http.timeout"
  | "sse.disconnect"
  | "sse.reconnect"
  | "nav.slow"
  | "nav.stall"
  | "ui.longtask"
  | "hub.error"
  | "backend.exception"
  | "backend.slow"
  | "engine.error";

export interface TelemetryPayload {
  source: TelemetrySource;
  level: TelemetryLevel;
  category: TelemetryCategory;
  message: string;
  code?: string;
  page?: string;
  route?: string;
  duration_ms?: number;
  stack?: string;
  context?: Record<string, unknown>;
  ts?: number;
}

const _queue: TelemetryPayload[] = [];
let _flushTimer: number | null = null;
let _installed = false;

function currentPage(): string {
  return window.location.pathname || "/";
}

export function captureTelemetry(ev: TelemetryPayload): void {
  _queue.push({
    ...ev,
    page: ev.page || currentPage(),
    ts: ev.ts || Date.now() / 1000,
  });
  if (_queue.length >= 10) {
    flushTelemetry(false);
    return;
  }
  if (_flushTimer === null) {
    _flushTimer = window.setTimeout(() => {
      _flushTimer = null;
      flushTelemetry(false);
    }, 1500);
  }
}

export function flushTelemetry(useBeacon = false): void {
  if (_queue.length === 0) return;
  const batch = _queue.splice(0, 40);
  const body = JSON.stringify({ events: batch });
  if (useBeacon && typeof navigator.sendBeacon === "function") {
    try {
      const blob = new Blob([body], { type: "application/json" });
      navigator.sendBeacon("/api/v1/telemetry", blob);
      return;
    } catch {
      // fall through
    }
  }
  fetch("/api/v1/telemetry", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
    keepalive: true,
  }).catch(() => {});
}

export function installTelemetryHooks(): void {
  if (_installed) return;
  _installed = true;

  window.addEventListener("error", (event) => {
    const err = event.error as Error | undefined;
    captureTelemetry({
      source: "frontend",
      level: "error",
      category: "runtime.exception",
      code: err?.name || "ErrorEvent",
      message: event.message || err?.message || "Uncaught window error",
      route: event.filename ? `${event.filename}:${event.lineno}:${event.colno}` : currentPage(),
      stack: err?.stack || "",
    });
  });

  window.addEventListener("unhandledrejection", (event) => {
    const reason = event.reason;
    const isErr = reason instanceof Error;
    captureTelemetry({
      source: "frontend",
      level: "error",
      category: "runtime.rejection",
      code: isErr ? reason.name : "UnhandledRejection",
      message: isErr ? reason.message : String(reason || "Unhandled promise rejection"),
      stack: isErr ? reason.stack || "" : "",
    });
  });

  // Track slow page navigations (> 1200ms)
  window.addEventListener("load", () => {
    window.setTimeout(() => {
      const nav = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming | undefined;
      if (nav && nav.domContentLoadedEventEnd > 1200) {
        captureTelemetry({
          source: "frontend",
          level: "warn",
          category: "nav.slow",
          code: "DOMContentLoaded",
          message: `Slow page load on ${currentPage()} (${Math.round(nav.domContentLoadedEventEnd)}ms)`,
          route: currentPage(),
          duration_ms: nav.domContentLoadedEventEnd,
          context: {
            ttfb_ms: Math.round(nav.responseStart - nav.requestStart),
            dcl_ms: Math.round(nav.domContentLoadedEventEnd),
            load_ms: Math.round(nav.loadEventEnd),
          },
        });
      }
    }, 0);
  });

  // Track UI main-thread freezes (> 250ms longtask)
  if ("PerformanceObserver" in window) {
    try {
      const po = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          if (entry.duration >= 250) {
            captureTelemetry({
              source: "frontend",
              level: "warn",
              category: "ui.longtask",
              code: "LongTask",
              message: `Main thread blocked for ${Math.round(entry.duration)}ms on ${currentPage()}`,
              route: currentPage(),
              duration_ms: entry.duration,
            });
          }
        }
      });
      po.observe({ entryTypes: ["longtask"] });
    } catch {
      // browser does not support longtask observer
    }
  }

  window.addEventListener("pagehide", () => flushTelemetry(true));
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") flushTelemetry(true);
  });
}

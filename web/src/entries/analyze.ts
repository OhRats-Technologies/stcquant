import { bindAnalyzeEvents, renderAnalyze } from "../pages/analyze";
import { mountPage } from "../shell";
import { loadAnalyzeReport, store } from "../state/store";

const qs = new URLSearchParams(window.location.search);
const p = qs.get("path");
if (p) store.analyzeModelPath = p;

mountPage("analyze", "Analyze", renderAnalyze, bindAnalyzeEvents, {
  onStateLoaded: () => {
    loadAnalyzeReport().catch(() => {});
  },
});

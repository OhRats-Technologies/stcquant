import { bindQuantizeEvents, renderQuantize } from "../pages/quantize";
import { mountPage } from "../shell";
import { schedulePreflight, store } from "../state/store";

const qs = new URLSearchParams(window.location.search);
const src = qs.get("source");
const name = qs.get("name");
if (src) store.qSource = src;
if (name) store.qOut = `${name.toLowerCase()}-trellis-m4`;

mountPage("quantize", "Quantize", renderQuantize, bindQuantizeEvents, {
  onStateLoaded: () => {
    if (store.qSource) schedulePreflight();
  },
});

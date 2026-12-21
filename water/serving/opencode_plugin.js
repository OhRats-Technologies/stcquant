// Optional OpenCode plugin to isolate foreground, title, and compaction
// requests in Water's session-aware prefix cache.
export default {
  id: "water-session-affinity",
  async setup(ctx) {
    await ctx.session.hook("model.request", (event) => {
      event.headers["x-session-id"] = `${event.sessionID}:${event.kind}`;
    }, { providerID: "water" });
  },
};

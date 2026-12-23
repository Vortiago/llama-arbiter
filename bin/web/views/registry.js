// @ts-check
// A view's id is its path under /router/, so it cannot be a name the router
// answers itself: json, live, events, stats, bench-runs, hold, release, drain,
// resume, config.
/** @type {{ id: string, title: string, load: () => Promise<any> }[]} */
export const views = [
  { id: "now", title: "Now", load: () => import("./now/index.js") },
  { id: "flow", title: "Flow", load: () => import("./flow/index.js") },
  { id: "statistics", title: "Stats", load: () => import("./statistics/index.js") },
  { id: "caches", title: "Caches", load: () => import("./caches/index.js") },
  { id: "benches", title: "Benches", load: () => import("./benches/index.js") },
  { id: "settings", title: "Settings", load: () => import("./settings/index.js") },
  { id: "chat", title: "Chat", load: () => import("./chat/index.js") },
  { id: "ask", title: "Ask", load: () => import("./ask/index.js") },
];

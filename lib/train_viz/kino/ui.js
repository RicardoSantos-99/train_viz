// Small helpers shared by the widgets.

export const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export const epochName = e => (e == null ? "start" : `epoch ${e}`);

export const CATEGORY10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];

// Colors of a finding or an alert, by level.
export const LEVEL = {
  critical: { color: "#dc2626", bg: "#fef2f2", label: "critical" },
  warning: { color: "#d97706", bg: "#fffbeb", label: "warning" },
  info: { color: "#2563eb", bg: "#eff6ff", label: "info" },
};

const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];

// t in [0, 1] → [r, g, b].
export function viridis(t) {
  t = Math.max(0, Math.min(1, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(t));
  const f = t - i;
  return VIRIDIS[i].map((c, k) => c + (VIRIDIS[i + 1][k] - c) * f);
}

// t in [0, 1] → a CSS color.
export function viridisCss(t) {
  const [r, g, b] = viridis(t);
  return `rgb(${r | 0},${g | 0},${b | 0})`;
}

// Sizes a canvas to width × height CSS pixels, sharp on high-density screens, and
// returns its 2D context, cleared, drawing in CSS pixels.
export function sizeCanvas(canvas, width, height) {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = width * dpr; canvas.height = height * dpr;
  canvas.style.width = width + "px"; canvas.style.height = height + "px";
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return g;
}

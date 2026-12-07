// Numbers, durations and line charts, shared by the runs table and the report.
import { sizeCanvas, esc } from "./ui.js";

export const STATUS = {
  completed: ["#166534", "#dcfce7"],
  halted: ["#92400e", "#fef3c7"],
  stopped: ["#374151", "#f3f4f6"],
  running: ["#1d4ed8", "#dbeafe"],
  interrupted: ["#991b1b", "#fee2e2"],
};

export function fmt(v) {
  if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a < 0.001 || a >= 100000) return v.toExponential(2).replace("e+", "e");
  if (Number.isInteger(v)) return String(v);
  return String(+v.toPrecision(4));
}

export function duration(ms) {
  if (ms === null || ms === undefined) return "–";
  const s = ms / 1000;
  if (s < 1) return `${ms} ms`;
  if (s < 60) return `${s.toFixed(1)} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${Math.round(s - 60 * m)}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

export const params = n => (n === null || n === undefined ? "–" : n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} k` : String(n));

// Lower is better for these metrics.
export const lower = name => /loss|error|mse|mae|perplexity/.test(name);

// "Round" ticks over [a, b].
export function ticks(a, b, n = 5) {
  if (!(b > a)) return [a];
  const step0 = (b - a) / n;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 5, 10].map(k => k * mag).find(s => s >= step0) || 10 * mag;
  const out = [];
  for (let t = Math.ceil(a / step) * step; t <= b + step * 1e-9; t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : +t.toPrecision(12));
  return out;
}

// Exponential moving average of [x, y] points, as TensorBoard smooths (alpha in [0, 1)).
export function smooth(points, alpha) {
  let last = null;
  return points.map(([x, y]) => [x, (last = last === null ? y : last * alpha + y * (1 - alpha))]);
}

// Draws series of [x, y] points on a canvas: grid, axes, lines (dots when few points).
// series: [{label, color, points, dashed, faint, band}], band an optional [[x, lo, hi]]
// filled behind the line (a spread: over seeds, over directions). Returns what hover() needs, or null
// when there is nothing to draw.
export function lineChart(canvas, { series, width = 560, height = 220, xLabel = "", log = false, integerX = false, empty = "No data." }) {
  const g = sizeCanvas(canvas, width, height);
  const pad = { l: 56, r: 12, t: 10, b: 28 };
  g.font = "11px Inter, system-ui, sans-serif";
  const T = v => (log ? Math.log10(v) : v);
  const banded = series.flatMap(s => (s.band || []).flatMap(([x, lo, hi]) => [[x, lo], [x, hi]]));
  const all = series.flatMap(s => s.points).concat(banded).filter(([, v]) => typeof v === "number" && isFinite(v) && (!log || v > 0));

  if (!all.length) {
    g.fillStyle = "#9ca3af";
    g.fillText(empty, pad.l, height / 2);
    return null;
  }

  const xs = all.map(p => p[0]), ys = all.map(p => T(p[1]));
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) { y0 -= 0.5; y1 += 0.5; }
  const span = y1 - y0; y0 -= span * 0.05; y1 += span * 0.05;
  const X = x => pad.l + ((x - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const Y = y => pad.t + (1 - (y - y0) / (y1 - y0)) * (height - pad.t - pad.b);

  g.strokeStyle = "#f3f4f6"; g.fillStyle = "#6b7280"; g.lineWidth = 1;
  g.textAlign = "right"; g.textBaseline = "middle";
  for (const t of ticks(y0, y1)) {
    g.beginPath(); g.moveTo(pad.l, Y(t)); g.lineTo(width - pad.r, Y(t)); g.stroke();
    g.fillText(log ? fmt(Math.pow(10, t)) : fmt(t), pad.l - 6, Y(t));
  }
  g.textAlign = "center"; g.textBaseline = "top";
  for (const t of ticks(x0, x1, 8).filter(t => !integerX || Number.isInteger(t))) g.fillText(fmt(t), X(t), height - pad.b + 6);
  if (xLabel) g.fillText(xLabel, width - pad.r - 16, height - 12);

  const ok = v => typeof v === "number" && isFinite(v) && (!log || v > 0);
  for (const s of series) {
    const band = (s.band || []).filter(([, lo, hi]) => ok(lo) && ok(hi));
    if (band.length < 2) continue;
    g.fillStyle = s.color; g.globalAlpha = 0.14;
    g.beginPath();
    band.forEach(([x, lo], i) => (i ? g.lineTo(X(x), Y(T(lo))) : g.moveTo(X(x), Y(T(lo)))));
    for (let i = band.length - 1; i >= 0; i--) g.lineTo(X(band[i][0]), Y(T(band[i][2])));
    g.closePath(); g.fill();
    g.globalAlpha = 1;
  }

  for (const s of series) {
    const pts = s.points.filter(([, v]) => typeof v === "number" && isFinite(v) && (!log || v > 0));
    g.strokeStyle = s.color; g.fillStyle = s.color;
    g.lineWidth = s.faint ? 1 : 2;
    g.globalAlpha = s.faint ? 0.3 : 1;
    g.setLineDash(s.dashed ? [5, 4] : []);
    g.beginPath();
    pts.forEach(([x, v], i) => (i ? g.lineTo(X(x), Y(T(v))) : g.moveTo(X(x), Y(T(v)))));
    g.stroke();
    g.setLineDash([]);
    if (!s.faint && pts.length < 40) for (const [x, v] of pts) { g.beginPath(); g.arc(X(x), Y(T(v)), 2.5, 0, 2 * Math.PI); g.fill(); }
    g.globalAlpha = 1;
  }
  return { series: series.filter(s => !s.faint), X, Y, T, log };
}

// A tooltip over a chart: the nearest point of each series to the mouse's x.
export function hover(canvas, tip, geometry, xName = "x") {
  canvas.onmousemove = e => {
    const geo = geometry();
    if (!geo) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const rows = [];
    let at = null;
    for (const s of geo.series) {
      let best = null;
      for (const p of s.points) if (typeof p[1] === "number" && (!best || Math.abs(geo.X(p[0]) - mx) < Math.abs(geo.X(best[0]) - mx))) best = p;
      if (best && Math.abs(geo.X(best[0]) - mx) < 30) { rows.push(`<span style="color:${s.color}">■</span> ${esc(s.label)} ${fmt(best[1])}`); at = best[0]; }
    }
    if (!rows.length) { tip.hidden = true; return; }
    tip.innerHTML = `${esc(xName)} ${fmt(at)}<br>${rows.join("<br>")}`;
    tip.hidden = false;
    tip.style.left = `${Math.min(mx + 12, rect.width - 160)}px`;
    tip.style.top = `${e.clientY - rect.top + 12}px`;
  };
  canvas.onmouseleave = () => (tip.hidden = true);
}

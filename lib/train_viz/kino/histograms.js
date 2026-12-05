// Widget for TrainViz.Kino.Histograms: distribution of weights, gradients and
// activations per layer, every epoch.

import { forward, weightsFromTopology } from "./network.js";

const NS = "http://www.w3.org/2000/svg";
const CW = 136, CH = 84;          // size of each chart
const PAD = { l: 6, r: 6, t: 6, b: 16 };
const BINS = 30, MAX_HISTORY = 500;
const PERCENTILES = [0, 7, 16, 31, 50, 69, 84, 93, 100]; // the same as TensorBoard

const COLOR = { weight: "#2563eb", start: "#9ca3af", grad: "#db2777", act: "#f59e0b", bad: "#dc2626" };

function el(tag, attrs = {}) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

const flatten = kernel => kernel.flat();
const fmt = v => (Math.abs(v) >= 1e-2 || v === 0 ? v.toFixed(3) : v.toExponential(1));

function stats(vs) {
  const n = vs.length;
  const mean = vs.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(vs.reduce((a, b) => a + (b - mean) ** 2, 0) / n);
  let mn = Infinity, mx = -Infinity;
  for (const v of vs) { if (v < mn) mn = v; if (v > mx) mx = v; }
  return { mean, sd, mn, mx };
}

function count(vs, a, b) {
  const h = new Array(BINS).fill(0);
  const width = (b - a) || 1;
  for (const v of vs) {
    const i = Math.min(BINS - 1, Math.max(0, Math.floor(((v - a) / width) * BINS)));
    h[i]++;
  }
  return h;
}

function percentiles(vs) {
  const o = Float64Array.from(vs).sort();
  return PERCENTILES.map(p => o[Math.min(o.length - 1, Math.round((p / 100) * (o.length - 1)))]);
}

const norm = vs => Math.sqrt(vs.reduce((a, v) => a + v * v, 0));

export function init(ctx, payload) {
  const opts = payload.opts;
  const topo = opts.topology;
  const history = payload.history;
  const X = opts.samples || [];
  const activations = topo ? topo.layers.map(l => l.activation) : null;

  let index = history.length - 1;
  let live = true;

  ctx.root.innerHTML = `
    <style>
      .th { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 12px; }
      .th-top { display: flex; align-items: baseline; gap: 12px; margin-bottom: 6px; }
      .th-title { font-weight: 600; font-size: 15px; }
      .th-epoch { color: #6b7280; font-variant-numeric: tabular-nums; }
      .th-grid { display: grid; gap: 4px 10px; align-items: start; overflow-x: auto; }
      .th-head { color: #6b7280; font-weight: 600; font-size: 12px; }
      .th-name { font-weight: 600; padding-top: 4px; }
      .th-name small { display: block; font-weight: 400; color: #6b7280; }
      .th-cell svg { display: block; }
      .th-txt { color: #6b7280; font-variant-numeric: tabular-nums; line-height: 1.35; }
      .th-bad { color: ${COLOR.bad}; font-weight: 600; }
      .th-warn { color: #b45309; font-weight: 600; }
      .th-row { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
      .th-epochs { flex: 1; }
      .th-legend { color: #6b7280; margin-top: 6px; display: flex; gap: 14px; flex-wrap: wrap; }
      .th-swatch { display: inline-block; width: 14px; height: 8px; margin-right: 4px; vertical-align: middle; }
      .th-empty { color: #9ca3af; padding: 20px 0; }
    </style>
    <div class="th">
      <div class="th-top"><span class="th-title">Distributions</span><span class="th-epoch"></span></div>
      <div class="th-grid"></div>
      <div class="th-row">
        <span>epoch</span>
        <input type="range" class="th-epochs" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="th-live" checked> live</label>
      </div>
      <div class="th-legend"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const grid = $(".th-grid"), slider = $(".th-epochs"), liveBox = $(".th-live"), label = $(".th-epoch");

  slider.addEventListener("input", () => {
    index = Number(slider.value);
    live = index === history.length - 1;
    liveBox.checked = live;
    draw();
  });
  liveBox.addEventListener("change", () => {
    live = liveBox.checked;
    if (live) { index = history.length - 1; draw(); }
  });
  let clearCache = false;
  // Events only store the snapshot; drawing happens later, in a setTimeout: an event
  // delivered while init is still running then never touches anything not yet defined,
  // and a burst of events turns into a single draw.
  let scheduled = false;
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    setTimeout(() => { scheduled = false; if (clearCache) { cache.clear(); clearCache = false; } draw(); }, 30);
  }
  ctx.handleEvent("snapshot", snap => {
    history.push(snap);
    if (history.length > MAX_HISTORY) { history.shift(); index = Math.max(0, index - 1); clearCache = true; }
    slider.max = history.length - 1;
    if (live) { index = history.length - 1; }
    schedule();
  });

  // Percentiles per (epoch, layer), computed only once.
  const cache = new Map();
  function percentilesOf(i, name) {
    const k = `${i}|${name}`;
    if (!cache.has(k)) {
      const l = history[i].layers.find(l => l.name === name);
      cache.set(k, l ? percentiles(flatten(l.kernel)) : null);
    }
    return cache.get(k);
  }

  // ---------- charts ----------

  function histogram(series, a, b, ticks = true) {
    // series: [{ h, color, outline }]
    const svg = el("svg", { width: CW, height: CH });
    const w = CW - PAD.l - PAD.r, h = CH - PAD.t - PAD.b;
    const max = Math.max(1, ...series.flatMap(s => s.h));
    const bw = w / BINS;
    for (const s of series) {
      if (s.outline) {
        const d = s.h.map((c, i) => {
          const y = PAD.t + h - (c / max) * h;
          return `${i ? "L" : "M"}${PAD.l + i * bw},${y} L${PAD.l + (i + 1) * bw},${y}`;
        }).join(" ");
        svg.append(el("path", { d, fill: "none", stroke: s.color, "stroke-width": 1.2, "stroke-dasharray": "3 2" }));
      } else {
        s.h.forEach((c, i) => {
          if (!c) return;
          const bh = (c / max) * h;
          svg.append(el("rect", { x: PAD.l + i * bw + 0.5, y: PAD.t + h - bh, width: Math.max(0.5, bw - 1), height: bh, fill: s.color, opacity: 0.8 }));
        });
      }
    }
    svg.append(el("line", { x1: PAD.l, y1: PAD.t + h, x2: PAD.l + w, y2: PAD.t + h, stroke: "#d1d5db" }));
    if (ticks) {
      [[a, "start"], [(a + b) / 2, "middle"], [b, "end"]].forEach(([v, anchor], i) => {
        const t = el("text", { x: PAD.l + (i * w) / 2, y: CH - 3, "text-anchor": anchor, "font-size": 10, fill: "#9ca3af" });
        t.textContent = fmt(v);
        svg.append(t);
      });
    }
    return svg;
  }

  function bandsOverTime(name, m) {
    const svg = el("svg", { width: CW, height: CH });
    const w = CW - PAD.l - PAD.r, h = CH - PAD.t - PAD.b;
    const n = history.length;
    const xs = i => PAD.l + (n === 1 ? w / 2 : (i / (n - 1)) * w);
    const ys = v => PAD.t + h / 2 - (v / (m || 1)) * (h / 2);
    const pcts = history.map((_, i) => percentilesOf(i, name));
    // Symmetric bands: (0,100), (7,93), (16,84), (31,69); darker near the median.
    [[0, 8], [1, 7], [2, 6], [3, 5]].forEach(([lo, hi], k) => {
      const top = pcts.map((p, i) => p && `${xs(i)},${ys(p[hi])}`).filter(Boolean);
      const bottom = pcts.map((p, i) => p && `${xs(i)},${ys(p[lo])}`).filter(Boolean).reverse();
      if (top.length) svg.append(el("polygon", { points: [...top, ...bottom].join(" "), fill: COLOR.weight, opacity: 0.12 + k * 0.1 }));
    });
    const med = pcts.map((p, i) => p && `${xs(i)},${ys(p[4])}`).filter(Boolean);
    if (med.length) svg.append(el("polyline", { points: med.join(" "), fill: "none", stroke: COLOR.weight, "stroke-width": 1.4 }));
    svg.append(el("line", { x1: PAD.l, y1: ys(0), x2: PAD.l + w, y2: ys(0), stroke: "#e5e7eb" }));
    svg.append(el("line", { x1: xs(index), y1: PAD.t, x2: xs(index), y2: PAD.t + h, stroke: "#111827", "stroke-width": 1, "stroke-dasharray": "2 2" }));
    const t = el("text", { x: PAD.l, y: CH - 3, "font-size": 10, fill: "#9ca3af" });
    t.textContent = `epochs → ±${fmt(m)}`;
    svg.append(t);
    return svg;
  }

  // Activations of each layer on the samples, with the weights of the epoch shown.
  function activationsOnSamples(weights) {
    if (!topo || !X.length || weights.some(p => !p)) return null;
    const byLayer = topo.layers.map(l => Array.from({ length: l.units }, () => []));
    for (const x of X) {
      const acts = forward(weights, activations, x);
      for (let l = 1; l < acts.length; l++) acts[l].forEach((v, j) => byLayer[l - 1][j].push(v));
    }
    return byLayer;
  }

  // Dead neurons (ReLU always zero) and saturated ones (tanh/sigmoid stuck at the extremes).
  function diagnose(activation, units) {
    const dead = [], saturated = [];
    units.forEach((vs, j) => {
      if (["relu", "relu6"].includes(activation) && vs.every(v => v <= 1e-6)) dead.push(j);
      const extreme = ["tanh", "softsign", "hard_tanh"].includes(activation) ? v => Math.abs(v) > 0.97
        : ["sigmoid", "hard_sigmoid"].includes(activation) ? v => v < 0.03 || v > 0.97 : null;
      if (extreme && vs.filter(extreme).length >= 0.95 * vs.length) saturated.push(j);
    });
    return { dead, saturated };
  }

  function activationRange(activation, vs) {
    if (["sigmoid", "hard_sigmoid", "softmax"].includes(activation)) return [0, 1];
    if (["tanh", "softsign", "hard_tanh"].includes(activation)) return [-1, 1];
    const s = stats(vs);
    return s.mn >= 0 ? [0, Math.max(s.mx, 1e-6)] : [s.mn, s.mx];
  }

  // ---------- drawing ----------

  function layerNames() {
    if (topo) return topo.layers.map(l => ({ name: l.name, activation: l.activation }));
    const snap = history[history.length - 1];
    return snap ? snap.layers.map(l => ({ name: l.name, activation: null })) : [];
  }

  function draw() {
    grid.innerHTML = "";
    const layers = layerNames();
    const snap = index >= 0 ? history[index] : null;
    slider.max = Math.max(0, history.length - 1);
    slider.value = Math.max(0, index);

    if (!snap || !layers.length) {
      grid.innerHTML = `<div class="th-empty">waiting for the first epoch…</div>`;
      label.textContent = "";
      return;
    }
    label.textContent = `epoch ${snap.epoch ?? index} · ${index + 1}/${history.length}`;

    const hasGrad = !!(snap.gradients && snap.gradients.length);
    const topoWeights = topo ? weightsFromTopology(topo, snap) : null;
    const acts = topo ? activationsOnSamples(topoWeights) : null;

    const columns = ["weights: now × start", "weights over time"];
    if (hasGrad) columns.push("gradients");
    if (acts) columns.push(`activations (${X.length} samples)`);
    grid.style.gridTemplateColumns = `76px repeat(${columns.length}, ${CW}px)`;
    grid.append(Object.assign(document.createElement("div"), { className: "th-head" }));
    columns.forEach(c => grid.append(Object.assign(document.createElement("div"), { className: "th-head", textContent: c })));

    layers.forEach(({ name, activation }, l) => {
      const current = snap.layers.find(x => x.name === name);
      const first = history[0].layers.find(x => x.name === name);
      const head = document.createElement("div");
      head.className = "th-name";
      head.innerHTML = `${name}${activation ? `<small>${activation}</small>` : ""}`;
      grid.append(head);
      if (!current) {
        columns.forEach(() => grid.append(document.createElement("div")));
        return;
      }

      // Fixed scale per layer: the largest |weight| in the whole history, to compare epochs.
      let m = 1e-9;
      for (const s of history) {
        const x = s.layers.find(x => x.name === name);
        if (x) for (const v of flatten(x.kernel)) m = Math.max(m, Math.abs(v));
      }

      const ws = flatten(current.kernel);
      const st = stats(ws);
      const previous = index > 0 ? history[index - 1].layers.find(x => x.name === name) : null;
      const wsPrev = previous ? flatten(previous.kernel) : null;
      const ratio = wsPrev && wsPrev.length === ws.length ? norm(ws.map((v, i) => v - wsPrev[i])) / (norm(ws) || 1) : null;

      grid.append(cell(
        histogram([
          { h: count(ws, -m, m), color: COLOR.weight },
          { h: count(flatten(first.kernel), -m, m), color: COLOR.start, outline: true },
        ], -m, m),
        `mean ${fmt(st.mean)}<br>sd ${fmt(st.sd)}<br>` +
        (ratio === null ? "&nbsp;" : `<span title="‖ΔW‖ / ‖W‖ since the previous epoch">change ${ratio.toExponential(1)}</span>`)
      ));

      grid.append(cell(bandsOverTime(name, m), `${ws.length} weights`));

      if (hasGrad) {
        const g = snap.gradients.find(x => x.name === name);
        if (g) {
          const gs = flatten(g.kernel);
          const gm = Math.max(1e-12, ...gs.map(Math.abs));
          const tiny = norm(gs) < 1e-6;
          grid.append(cell(
            histogram([{ h: count(gs, -gm, gm), color: COLOR.grad }], -gm, gm),
            `norm <span class="${tiny ? "th-bad" : ""}">${norm(gs).toExponential(2)}</span>` +
            (tiny ? ' <span class="th-bad">vanishing</span>' : "")
          ));
        } else grid.append(document.createElement("div"));
      }

      if (acts) {
        const units = acts[l];
        const vs = units.flat();
        const [a, b] = activationRange(activation, vs);
        const { dead, saturated } = diagnose(activation, units);
        // Amber for a few; red above 25% of the layer.
        const cls = n => (n === 0 ? "" : n > 0.25 * units.length ? "th-bad" : "th-warn");
        const parts = [];
        if (["relu", "relu6"].includes(activation))
          parts.push(`<span class="${cls(dead.length)}" title="units: ${dead.join(", ") || "none"}">dead ${dead.length}/${units.length}</span>`);
        if (saturated.length || ["tanh", "sigmoid", "softsign", "hard_tanh", "hard_sigmoid"].includes(activation))
          parts.push(`<span class="${cls(saturated.length)}" title="units: ${saturated.join(", ") || "none"}">saturated ${saturated.length}/${units.length}</span>`);
        grid.append(cell(histogram([{ h: count(vs, a, b), color: COLOR.act }], a, b), parts.join(" · ") || "&nbsp;"));
      }
    });

    $(".th-legend").innerHTML =
      `<span><span class="th-swatch" style="background:${COLOR.weight}"></span>weights now</span>
       <span><span class="th-swatch" style="border-top:2px dashed ${COLOR.start}"></span>weights at the 1st epoch</span>
       <span>bands: percentiles 0–100, 7–93, 16–84, 31–69 and median</span>
       ${hasGrad ? `<span><span class="th-swatch" style="background:${COLOR.grad}"></span>gradients</span>` : ""}
       ${acts ? `<span><span class="th-swatch" style="background:${COLOR.act}"></span>activations</span>` : ""}`;
  }

  function cell(svg, text) {
    const d = document.createElement("div");
    d.className = "th-cell";
    d.append(svg);
    const t = document.createElement("div");
    t.className = "th-txt";
    t.innerHTML = text;
    d.append(t);
    return d;
  }

  draw();
}

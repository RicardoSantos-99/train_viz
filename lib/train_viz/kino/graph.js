// Widget for TrainViz.Kino.Graph: draws the network as SVG from the topology
// (if there is one) and from the parameters emitted every epoch.

import { ACTIVATIONS, forward as forwardNetwork, pushThinned, budgetFor } from "./network.js";

const NS = "http://www.w3.org/2000/svg";
const W = 700, H = 400, MY = 34;
const ACTIVE_THRESHOLD = 0.5;

// ---------- helpers ----------

function el(tag, attrs = {}) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

function fmt(v) {
  if (!Number.isFinite(v)) return String(v);
  return (v >= 0 ? "+" : "") + v.toFixed(3);
}

function clamp(t) { return Math.max(-1, Math.min(1, t)); }

// Weights: blue (+) / red (−).
function weightColor(t) {
  t = clamp(t);
  const a = 0.12 + 0.88 * Math.abs(t);
  return t >= 0 ? `rgba(37, 99, 235, ${a})` : `rgba(220, 38, 38, ${a})`;
}

// Activations: amber (+) / purple (−), white near zero.
function activationColor(t) {
  t = clamp(t);
  const a = 0.06 + 0.94 * Math.abs(t);
  return t >= 0 ? `rgba(245, 158, 11, ${a})` : `rgba(124, 58, 237, ${a})`;
}

// Brings an activation to [-1, 1] for coloring. Bounded functions use their own range;
// unbounded ones (relu, linear...) are divided by the largest |value| in the layer.
const BOUNDED_01 = new Set(["sigmoid", "softmax", "hard_sigmoid"]);
const BOUNDED_11 = new Set(["tanh", "softsign", "hard_tanh"]);

function normalize(name, values) {
  if (BOUNDED_01.has(name) || BOUNDED_11.has(name)) return values.map(clamp);
  const m = Math.max(1e-9, ...values.map(Math.abs));
  return values.map(v => v / m);
}

// ---------- widget ----------

export function init(ctx, payload) {
  const opts = payload.opts;
  const topo = opts.topology;
  const history = payload.history;
  const samples = opts.samples;
  const labels = opts.labels;

  let maxAbs = 0;
  history.forEach(s => (maxAbs = Math.max(maxAbs, maxOf(s))));
  let index = history.length - 1;
  let live = true;
  let mode = topo ? "activations" : "weights";
  let currentSample = null;

  const nInputs = topo
    ? topo.input.units
    : (samples && samples[0] ? samples[0].length : 0);

  // Range of each input: from the samples, if any; otherwise the :range option.
  const ranges = Array.from({ length: nInputs }, (_, i) => {
    if (samples && samples.length) {
      const col = samples.map(r => r[i]);
      return [Math.min(...col), Math.max(...col)];
    }
    return opts.range;
  });
  let input = samples && samples.length
    ? samples[0].slice()
    : ranges.map(([a, b]) => (a + b) / 2);
  if (samples && samples.length) currentSample = 0;

  ctx.root.innerHTML = `
    <style>
      .tv { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; max-width: ${W}px; }
      .tv-top { display: flex; align-items: baseline; gap: 12px; margin-bottom: 4px; flex-wrap: wrap; }
      .tv-title { font-weight: 600; font-size: 15px; }
      .tv-epoch { color: #6b7280; font-variant-numeric: tabular-nums; }
      .tv-modes { margin-left: auto; display: inline-flex; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; }
      .tv-modes button { border: 0; background: white; padding: 3px 10px; font: inherit; cursor: pointer; color: #374151; }
      .tv-modes button.active { background: #1f2937; color: white; }
      .tv-modes button:disabled { color: #d1d5db; cursor: not-allowed; }
      .tv-svg { width: 100%; height: auto; display: block; }
      .tv-svg line { transition: stroke .25s, stroke-width .25s; }
      .tv-svg .tv-node { transition: fill .25s, stroke .25s, stroke-width .25s; }
      .tv-svg line:hover { stroke: #111827 !important; }
      .tv-svg text { font-size: 12px; fill: #374151; }
      .tv-svg .tv-value { font-size: 10px; fill: #6b7280; font-variant-numeric: tabular-nums; }
      .tv-svg .tv-footer { fill: #9ca3af; }
      .tv-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 4px; }
      .tv-epochs { flex: 1; min-width: 200px; }
      .tv-input { display: inline-flex; align-items: center; gap: 4px; font-variant-numeric: tabular-nums; }
      .tv-input input { width: 110px; }
      .tv-input span { width: 48px; display: inline-block; }
      .tv-panel { border-top: 1px solid #e5e7eb; margin-top: 6px; padding-top: 6px; }
      .tv-btn { border: 1px solid #d1d5db; background: white; border-radius: 6px; padding: 3px 10px; font: inherit; cursor: pointer; }
      .tv-btn:hover { background: #f3f4f6; }
      .tv-output { color: #374151; font-variant-numeric: tabular-nums; }
      .tv-legend { display: flex; gap: 14px; color: #6b7280; margin-top: 6px; flex-wrap: wrap; }
      .tv-swatch { display: inline-block; width: 16px; height: 4px; vertical-align: middle; margin-right: 4px; border-radius: 2px; }
      .tv-dot { display: inline-block; width: 10px; height: 10px; vertical-align: middle; margin-right: 4px; border-radius: 50%; border: 1px solid #374151; }
      .tv-square .tv-dot { border-radius: 2px; }
      .tv-empty { fill: #9ca3af; }
      .tv-warning { color: #b45309; }
    </style>
    <div class="tv">
      <div class="tv-top">
        <span class="tv-title">Network</span>
        <span class="tv-epoch"></span>
        <span class="tv-modes">
          <button data-mode="weights">weights</button>
          <button data-mode="activations">activations</button>
        </span>
      </div>
      <svg class="tv-svg" viewBox="0 0 ${W} ${H}"></svg>
      <div class="tv-row">
        <span>epoch</span>
        <input type="range" class="tv-epochs" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="tv-live" checked> live</label>
      </div>
      <div class="tv-panel">
        <div class="tv-row tv-inputs"></div>
        <div class="tv-row">
          <button class="tv-btn tv-random">random sample</button>
          <span class="tv-output"></span>
        </div>
      </div>
      <div class="tv-legend"></div>
      <div class="tv-warning"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const svg = $(".tv-svg");
  const epochLabel = $(".tv-epoch");
  const epochSlider = $(".tv-epochs");
  const liveBox = $(".tv-live");
  const panel = $(".tv-panel");
  const legend = $(".tv-legend");
  const warning = $(".tv-warning");
  const output = $(".tv-output");
  const randomButton = $(".tv-random");
  const modeButtons = [...ctx.root.querySelectorAll(".tv-modes button")];

  if (!topo) {
    modeButtons.find(b => b.dataset.mode === "activations").disabled = true;
    modeButtons.find(b => b.dataset.mode === "activations").title =
      "Pass the Axon model to Graph.new/2 to see activations";
  }
  if (!samples || !samples.length) randomButton.style.display = "none";
  if (opts.shape === "square") ctx.root.querySelector(".tv").classList.add("tv-square");

  const unknown = topo
    ? topo.layers.map(l => l.activation).filter(a => !(a in ACTIVATIONS) && a !== "softmax" && a !== "log_softmax")
    : [];
  if (unknown.length) {
    warning.textContent = `Unknown activation (${[...new Set(unknown)].join(", ")}) treated as linear.`;
  }

  // Input controls.
  const controls = [];
  const inputsBox = $(".tv-inputs");
  for (let i = 0; i < nInputs; i++) {
    const [a, b] = ranges[i];
    const name = (opts.inputs && opts.inputs[i]) || `x${i + 1}`;
    const wrap = document.createElement("label");
    wrap.className = "tv-input";
    wrap.innerHTML = `${name} <input type="range" min="${a}" max="${b}" step="${(b - a) / 200 || 0.01}"> <span></span>`;
    const slider = wrap.querySelector("input");
    const value = wrap.querySelector("span");
    slider.value = input[i];
    slider.addEventListener("input", () => {
      input[i] = Number(slider.value);
      currentSample = null;
      draw();
    });
    inputsBox.append(wrap);
    controls.push({ slider, value });
  }

  randomButton.addEventListener("click", () => {
    currentSample = Math.floor(Math.random() * samples.length);
    input = samples[currentSample].slice();
    controls.forEach((c, i) => (c.slider.value = input[i]));
    draw();
  });

  modeButtons.forEach(b => b.addEventListener("click", () => {
    if (b.disabled) return;
    mode = b.dataset.mode;
    draw();
  }));

  epochSlider.addEventListener("input", () => {
    index = Number(epochSlider.value);
    live = index === history.length - 1;
    liveBox.checked = live;
    draw();
  });

  liveBox.addEventListener("change", () => {
    live = liveBox.checked;
    if (live) { index = history.length - 1; draw(); }
  });

  // Events only store the snapshot; drawing happens later, in a setTimeout: an event
  // delivered while init is still running then never touches anything not yet defined,
  // and a burst of events turns into a single draw.
  let scheduled = false;
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    setTimeout(() => { scheduled = false; draw(); }, 30);
  }
  ctx.handleEvent("snapshot", snap => {
    const shown = history[index];
    if (pushThinned(history, snap, budgetFor(snap)) && !live) index = Math.max(0, history.indexOf(shown));
    maxAbs = Math.max(maxAbs, maxOf(snap));
    epochSlider.max = history.length - 1;
    if (live) { index = history.length - 1; schedule(); }
  });

  // ---------- structure ----------

  // Network structure: from the topology, if any; otherwise from the snapshot's layer chain.
  function structure(snap) {
    if (topo) {
      return {
        sizes: [topo.input.units, ...topo.layers.map(l => l.units)],
        names: topo.layers.map(l => l.name),
        activations: topo.layers.map(l => l.activation),
      };
    }
    if (!snap) return null;
    const ch = chain(snap.layers);
    if (!ch.length) return null;
    return {
      sizes: [ch[0].kernel.length, ...ch.map(l => l.kernel[0].length)],
      names: ch.map(l => l.name),
      activations: null,
    };
  }

  // The weights of each layer in the structure, or null when missing or mismatched.
  function weightsOf(st, snap) {
    if (!snap) return st.names.map(() => null);
    const byName = new Map(snap.layers.map(l => [l.name, l]));
    return st.names.map((name, l) => {
      const p = byName.get(name);
      if (!p || p.kernel.length !== st.sizes[l] || (p.kernel[0] || []).length !== st.sizes[l + 1]) return null;
      return p;
    });
  }

  let key = null, edges = [], nodes = [], outputLabels = [];

  // Edge width: from 0.3 px up to opts.thickness px, proportional to t ∈ [0, 1].
  const maxWidth = Number(opts.thickness) > 0 ? Number(opts.thickness) : 3;
  function width(t) { return 0.3 + (maxWidth - 0.3) * Math.min(1, t); }

  function inputName(j) { return (opts.inputs && opts.inputs[j]) || `x${j + 1}`; }
  function outputName(j, n) { return (opts.outputs && opts.outputs[j]) || (n === 1 ? "ŷ" : `ŷ${j + 1}`); }

  function build(st) {
    svg.innerHTML = "";
    edges = []; nodes = []; outputLabels = [];
    const { sizes } = st;
    const nOutputs = sizes[sizes.length - 1];
    const largest = Math.max(...sizes);
    const functions = st.activations ? (opts.activations || false) : false;
    const top = { plot: 46, name: 32, both: 60 }[functions] || MY;
    const bottom = H - 22;
    const spacing = Math.min(58, (bottom - top) / largest);
    const useMaps = mapsEnabled(st);
    const r = useMaps ? Math.max(6, Math.min(22, spacing * 0.36)) : Math.max(3, Math.min(13, spacing * 0.3));

    // Margins sized to the labels (about 6.6 px per character at 12 px).
    const textWidth = s => s.length * 6.6;
    const inNames = Array.from({ length: sizes[0] }, (_, j) => inputName(j));
    const outNames = Array.from({ length: nOutputs }, (_, j) => outputName(j, nOutputs));
    const leftMargin = Math.min(W * 0.3, Math.max(40, Math.max(...inNames.map(textWidth)) + r + 14));
    const rightMargin = Math.min(W * 0.3, Math.max(40, Math.max(...outNames.map(textWidth)) + 52 + r + 14));
    const xs = sizes.map((_, i) => leftMargin + i * (W - leftMargin - rightMargin) / (sizes.length - 1));
    const ys = sizes.map(n => Array.from({ length: n }, (_, j) => (top + bottom) / 2 + (j - (n - 1) / 2) * spacing));
    // Values under the nodes only when they fit between one node and the next.
    const showValues = largest <= 12 && (largest === 1 || spacing - 2 * r >= 13);
    const square = opts.shape === "square";

    const defs = el("defs");
    const gEdges = el("g"), gNodes = el("g"), gText = el("g");
    svg.append(defs, gEdges, gNodes, gText);
    mapCache = null;

    for (let l = 0; l < sizes.length - 1; l++) {
      for (let i = 0; i < sizes[l]; i++) {
        for (let j = 0; j < sizes[l + 1]; j++) {
          const [x1, y1, x2, y2] = endpoints(xs[l], ys[l][i], xs[l + 1], ys[l + 1][j], opts.edges === "border" ? r + 0.5 : 0, square);
          const line = el("line", { x1, y1, x2, y2, stroke: "#e5e7eb", "stroke-width": 0.6 });
          const title = el("title");
          line.append(title);
          gEdges.append(line);
          edges.push({ line, title, l, i, j });
        }
      }
    }

    sizes.forEach((n, l) => {
      for (let j = 0; j < n; j++) {
        const style = { fill: "#f3f4f6", stroke: "#374151", "stroke-width": 1, class: "tv-node" };
        const shape = square
          ? el("rect", { x: xs[l] - r, y: ys[l][j] - r, width: 2 * r, height: 2 * r, rx: Math.min(4, r / 3), ...style })
          : el("circle", { cx: xs[l], cy: ys[l][j], r, ...style });
        const title = el("title");
        shape.append(title);
        let img = null, marker = null;
        if (useMaps) {
          img = el("image", { x: xs[l] - r, y: ys[l][j] - r, width: 2 * r, height: 2 * r, preserveAspectRatio: "none" });
          if (!square) {
            const id = `tv-clip-${l}-${j}`;
            const clip = el("clipPath", { id });
            clip.append(el("circle", { cx: xs[l], cy: ys[l][j], r }));
            defs.append(clip);
            img.setAttribute("clip-path", `url(#${id})`);
          }
          img.style.display = "none";
          gNodes.append(img);
        }
        gNodes.append(shape);
        if (useMaps) {
          marker = el("circle", { r: Math.max(2, r * 0.14), fill: "white", stroke: "#111827", "stroke-width": 1.2 });
          marker.style.display = "none";
          marker.style.pointerEvents = "none";
          gNodes.append(marker);
        }
        let value = null;
        if (showValues) {
          value = el("text", { x: xs[l], y: ys[l][j] + r + 11, "text-anchor": "middle", class: "tv-value" });
          gText.append(value);
        }
        nodes.push({ shape, title, value, img, marker, l, j, cx: xs[l], cy: ys[l][j], r });
      }
    });

    inNames.forEach((txt, j) => {
      const t = el("text", { x: xs[0] - (r + 7), y: ys[0][j] + 4, "text-anchor": "end" });
      t.textContent = txt;
      gText.append(t);
    });
    const last = sizes.length - 1;
    outNames.forEach((txt, j) => {
      const t = el("text", { x: xs[last] + r + 7, y: ys[last][j] + 4, "text-anchor": "start" });
      t.textContent = txt;
      gText.append(t);
      outputLabels.push({ t, name: txt });
    });

    if (functions) {
      st.activations.forEach((a, l) => {
        const x = xs[l + 1];
        if (functions === "plot" || functions === "both") gText.append(glyph(a, x, 8));
        if (functions === "name" || functions === "both") gText.append(pill(a, x, functions === "both" ? 38 : 8));
      });
    }

    // Footer: name, activation and units of each layer, under its column.
    sizes.forEach((n, l) => {
      const t = el("text", { x: xs[l], y: H - 4, "text-anchor": "middle", class: "tv-footer" });
      if (l === 0) t.textContent = `input · ${n}`;
      else {
        const act = st.activations ? ` · ${st.activations[l - 1]}` : "";
        t.textContent = `${st.names[l - 1]}${act} · ${n}`;
      }
      gText.append(t);
    });
  }

  // ---------- heatmaps ----------

  const axes = Array.isArray(opts.axes) ? opts.axes : [0, 1];
  const resolution = Math.max(8, Math.min(64, Number(opts.resolution) || 24));
  let mapCache = null;

  function mapsEnabled(st) {
    return !!(opts.heatmaps && st.activations && nInputs >= 2);
  }

  // Opaque color (blended with white) for t ∈ [-1, 1]: amber +, purple −.
  function rgb(t) {
    t = clamp(t);
    const a = Math.abs(t);
    const c = t >= 0 ? [245, 158, 11] : [124, 58, 237];
    return c.map(v => Math.round(255 * (1 - a) + v * a));
  }

  // For each pixel of the grid, runs the network and stores each neuron's activation.
  // Only recomputed when the weights (epoch) or the inputs outside the axes change.
  function computeMaps(st, weights) {
    const [a, b] = axes;
    const fixed = input.map((v, i) => (i === a || i === b ? null : v));
    const mapKey = `${index}|${JSON.stringify(fixed)}|${key}`;
    if (mapCache && mapCache.key === mapKey) return;

    const N = resolution;
    const [a0, a1] = ranges[a], [b0, b1] = ranges[b];
    const values = st.sizes.map(n => Array.from({ length: n }, () => new Float32Array(N * N)));
    const x = input.slice();
    for (let py = 0; py < N; py++) {
      for (let px = 0; px < N; px++) {
        x[a] = a0 + ((px + 0.5) / N) * (a1 - a0);
        x[b] = b1 - ((py + 0.5) / N) * (b1 - b0);
        const acts = forwardPass(st, weights, x);
        for (let l = 0; l < acts.length; l++)
          for (let j = 0; j < acts[l].length; j++) values[l][j][py * N + px] = acts[l][j];
      }
    }

    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = N;
    const c2d = canvas.getContext("2d");
    const urls = values.map((layer, l) => layer.map((v, j) => {
      let scale;
      if (l === 0) scale = Math.max(Math.abs(ranges[j][0]), Math.abs(ranges[j][1]), 1e-9);
      else {
        const f = st.activations[l - 1];
        scale = BOUNDED_01.has(f) || BOUNDED_11.has(f) ? 1 : Math.max(1e-9, ...Array.from(v, Math.abs));
      }
      const img = c2d.createImageData(N, N);
      for (let p = 0; p < N * N; p++) {
        const [r, g, bb] = rgb(v[p] / scale);
        img.data[4 * p] = r; img.data[4 * p + 1] = g; img.data[4 * p + 2] = bb; img.data[4 * p + 3] = 255;
      }
      c2d.putImageData(img, 0, 0);
      return canvas.toDataURL();
    }));
    mapCache = { key: mapKey, urls };
  }

  function drawMaps(st, weights, withMarker) {
    computeMaps(st, weights);
    const [a, b] = axes;
    const [a0, a1] = ranges[a], [b0, b1] = ranges[b];
    const fx = (input[a] - a0) / ((a1 - a0) || 1);
    const fy = (input[b] - b0) / ((b1 - b0) || 1);
    for (const n of nodes) {
      if (!n.img) continue;
      n.img.setAttribute("href", mapCache.urls[n.l][n.j]);
      n.img.style.display = "";
      n.shape.setAttribute("fill", "transparent");
      if (withMarker) {
        n.marker.setAttribute("cx", n.cx - n.r + fx * 2 * n.r);
        n.marker.setAttribute("cy", n.cy + n.r - fy * 2 * n.r);
        n.marker.style.display = "";
      } else {
        n.marker.style.display = "none";
      }
    }
  }

  // ---------- forward pass ----------

  function forwardPass(st, weights, x) {
    return forwardNetwork(weights, st.activations, x);
  }

  // ---------- drawing ----------

  function draw() {
    const snap = index >= 0 ? history[index] : null;
    const st = structure(snap);

    if (!st) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" class="tv-empty">waiting for training…</text>`;
      key = null;
      epochLabel.textContent = "";
      panel.style.display = "none";
      return;
    }

    const newKey = JSON.stringify(st);
    if (newKey !== key) { build(st); key = newKey; }

    const weights = weightsOf(st, snap);
    const complete = weights.every(p => p);
    const showActivations = mode === "activations" && st.activations;

    modeButtons.forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
    panel.style.display = showActivations ? "" : "none";
    controls.forEach((c, i) => (c.value.textContent = input[i].toFixed(2)));

    if (showActivations && complete) drawActivations(st, weights);
    else drawWeights(st, weights);
    const withMaps = mapsEnabled(st) && complete;
    if (withMaps) drawMaps(st, weights, showActivations);

    if (snap) {
      const ep = snap.epoch === null || snap.epoch === undefined ? index : snap.epoch;
      epochLabel.textContent = `epoch ${ep} · ${index + 1}/${history.length}`;
    } else {
      epochLabel.textContent = "before training";
    }
    epochSlider.max = Math.max(0, history.length - 1);
    epochSlider.value = Math.max(0, index);

    if (showActivations && !complete) output.textContent = "activations show up once the first epoch arrives";
    legend.innerHTML = showActivations
      ? `<span><span class="tv-dot" style="background:rgba(245,158,11,1)"></span>positive activation</span>
         <span><span class="tv-dot" style="background:rgba(124,58,237,1)"></span>negative</span>
         <span><span class="tv-dot" style="background:white;border:3px solid #b45309"></span>ring = active (≥ ${ACTIVE_THRESHOLD * 100}% of the range)</span>
         <span>edge = signal (weight × source activation), blue + / red −</span>`
      : `<span><span class="tv-swatch" style="background:#2563eb"></span>positive weight</span>
         <span><span class="tv-swatch" style="background:#dc2626"></span>negative weight</span>
         <span>width = |weight|</span>
         <span>${withMaps ? "" : "node color = bias"}</span>`;
    if (withMaps) {
      const [a, b] = axes;
      legend.innerHTML += `<span>node = map of the neuron's response: horizontal ${inputName(a)}, vertical ${inputName(b)}${showActivations ? "; white dot = current input" : ""}${nInputs > 2 ? "; other inputs fixed by the controls" : ""}</span>`;
    }
  }

  function drawWeights(st, weights) {
    for (const o of outputLabels) {
      o.t.textContent = o.name;
      o.t.style.fontWeight = "";
      o.t.style.fill = "";
    }
    for (const e of edges) {
      const p = weights[e.l];
      if (!p) {
        e.line.setAttribute("stroke", "#e5e7eb");
        e.line.setAttribute("stroke-width", 0.6);
        e.title.textContent = `${st.names[e.l]}[${e.i} → ${e.j}]`;
        continue;
      }
      const w = p.kernel[e.i][e.j];
      e.line.setAttribute("stroke", weightColor(w / (maxAbs || 1)));
      e.line.setAttribute("stroke-width", width(Math.abs(w) / (maxAbs || 1)));
      e.title.textContent = `${st.names[e.l]}[${e.i} → ${e.j}]  weight ${fmt(w)}`;
    }
    for (const n of nodes) {
      n.shape.setAttribute("stroke", "#374151");
      n.shape.setAttribute("stroke-width", 1);
      if (n.value) n.value.textContent = "";
      if (n.l === 0) {
        n.shape.setAttribute("fill", "#f3f4f6");
        n.title.textContent = `input ${n.j}`;
        continue;
      }
      const p = weights[n.l - 1];
      const b = p && p.bias ? p.bias[n.j] : null;
      n.shape.setAttribute("fill", b === null ? "#f3f4f6" : weightColor(b / (maxAbs || 1)));
      n.title.textContent = `${st.names[n.l - 1]} unit ${n.j}` + (b === null ? "" : `  bias ${fmt(b)}`);
    }
  }

  function drawActivations(st, weights) {
    const acts = forwardPass(st, weights, input);

    // Per-layer normalization: the input by its range; the rest by their activation.
    const norm = acts.map((a, l) => {
      if (l === 0) return a.map((v, i) => {
        const m = Math.max(Math.abs(ranges[i][0]), Math.abs(ranges[i][1]), 1e-9);
        return v / m;
      });
      return normalize(st.activations[l - 1], a);
    });

    // Signal on each edge, normalized by the largest |signal| in the same layer.
    const maxSignal = weights.map((p, l) => {
      let m = 1e-9;
      for (let i = 0; i < st.sizes[l]; i++)
        for (let j = 0; j < st.sizes[l + 1]; j++) m = Math.max(m, Math.abs(p.kernel[i][j] * acts[l][i]));
      return m;
    });

    for (const e of edges) {
      const w = weights[e.l].kernel[e.i][e.j];
      const s = w * acts[e.l][e.i];
      const t = s / maxSignal[e.l];
      e.line.setAttribute("stroke", weightColor(t));
      e.line.setAttribute("stroke-width", width(Math.abs(t)));
      e.title.textContent = `${st.names[e.l]}[${e.i} → ${e.j}]  weight ${fmt(w)} × ${fmt(acts[e.l][e.i])} = signal ${fmt(s)}`;
    }

    for (const n of nodes) {
      const v = acts[n.l][n.j];
      const t = norm[n.l][n.j];
      const active = Math.abs(t) >= ACTIVE_THRESHOLD;
      n.shape.setAttribute("fill", activationColor(t));
      n.shape.setAttribute("stroke", active ? (t >= 0 ? "#b45309" : "#5b21b6") : "#9ca3af");
      n.shape.setAttribute("stroke-width", active ? 3 : 1);
      if (n.value) n.value.textContent = v.toFixed(2);
      n.title.textContent = n.l === 0
        ? `input ${n.j} = ${fmt(v)}`
        : `${st.names[n.l - 1]} unit ${n.j}: ${st.activations[n.l - 1]} = ${fmt(v)}${active ? " (active)" : ""}`;
    }

    const last = acts[acts.length - 1];
    const chosen = choose(st.activations[st.activations.length - 1], last);
    outputLabels.forEach((o, j) => {
      const won = chosen.has(j);
      o.t.textContent = `${o.name}  ${last[j].toFixed(2)}${won ? "  ◀" : ""}`;
      o.t.style.fontWeight = won ? "700" : "";
      o.t.style.fill = won ? "#b45309" : "";
    });

    let text = chosen.size
      ? `network's choice: ${[...chosen].map(j => outputLabels[j].name).join(", ")}`
      : "no output above 0.5";
    if (currentSample !== null) {
      text = `sample #${currentSample} · ` + text;
      if (labels && labels[currentSample] !== undefined) {
        const v = labels[currentSample];
        const name = last.length > 1 && Number.isInteger(v) && outputLabels[v] ? outputLabels[v].name : v;
        text += ` · correct answer: ${name}`;
      }
    }
    output.textContent = text;
  }

  draw();
}

// Chained layers: stops at the first kernel whose size does not match the previous layer.
function chain(layers) {
  const ok = [];
  for (const l of layers) {
    if (!l.kernel.length || !l.kernel[0].length) break;
    if (ok.length && ok[ok.length - 1].kernel[0].length !== l.kernel.length) break;
    ok.push(l);
  }
  return ok;
}

function maxOf(snap) {
  let m = 0;
  for (const l of snap.layers) {
    for (const row of l.kernel) for (const w of row) m = Math.max(m, Math.abs(w));
    if (l.bias) for (const b of l.bias) m = Math.max(m, Math.abs(b));
  }
  return m;
}

// Which outputs "won": with several exclusive outputs (softmax, linear...) it is the largest;
// with a sigmoid each output is independent and counts when above 0.5.
function choose(activation, values) {
  const independent = activation === "sigmoid" || activation === "hard_sigmoid";
  if (independent) return new Set(values.flatMap((v, j) => (v >= 0.5 ? [j] : [])));
  if (values.length === 1) return new Set(values[0] >= 0.5 ? [0] : []);
  let m = 0;
  values.forEach((v, j) => { if (v > values[m]) m = j; });
  return new Set([m]);
}

// A small plot of the activation function, drawn above the layer's column.
function glyph(name, cx, y) {
  const w = 48, h = 26, x0 = cx - w / 2, mid = y + h / 2;
  const g = el("g");
  const title = el("title");
  title.textContent = `activation: ${name}`;
  g.append(title);
  g.append(el("rect", { x: x0, y, width: w, height: h, rx: 5, fill: "#f9fafb", stroke: "#e5e7eb" }));
  g.append(el("line", { x1: x0 + 3, y1: mid, x2: x0 + w - 3, y2: mid, stroke: "#e5e7eb" }));
  g.append(el("line", { x1: cx, y1: y + 3, x2: cx, y2: y + h - 3, stroke: "#e5e7eb" }));

  if (name === "softmax" || name === "log_softmax") {
    // Softmax is not per neuron: draw the bars of a distribution.
    [0.15, 0.6, 0.25].forEach((p, i) => {
      const bh = p * (h - 6);
      g.append(el("rect", { x: x0 + 12 + i * 9, y: y + h - 3 - bh, width: 6, height: bh, fill: "#4b5563", rx: 1 }));
    });
    return g;
  }

  const f = ACTIVATIONS[name] || ACTIVATIONS.linear;
  const zs = Array.from({ length: 41 }, (_, i) => -3 + (6 * i) / 40);
  const vs = zs.map(f);
  const m = Math.max(1e-9, ...vs.map(Math.abs));
  const d = zs.map((z, i) => {
    const px = cx + (z / 3) * (w / 2 - 4);
    const py = mid - (vs[i] / m) * (h / 2 - 3);
    return `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`;
  }).join(" ");
  g.append(el("path", { d, fill: "none", stroke: "#4b5563", "stroke-width": 1.6 }));
  return g;
}

// Edge endpoints: at the node centers (inset 0) or at the border (inset = radius, or half
// the square's side: then the inset grows along the diagonal to touch the square's edge).
function endpoints(x1, y1, x2, y2, inset, square = false) {
  if (!inset) return [x1, y1, x2, y2];
  const dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1;
  const cx = dx / d, cy = dy / d;
  const k = square ? inset / Math.max(Math.abs(cx), Math.abs(cy), 1e-9) : inset;
  const ux = cx * k, uy = cy * k;
  return [x1 + ux, y1 + uy, x2 - ux, y2 - uy];
}

// The activation name in a label, above the layer's column.
function pill(name, cx, y) {
  const w = Math.max(40, name.length * 7 + 14), h = 18;
  const g = el("g");
  g.append(el("rect", { x: cx - w / 2, y, width: w, height: h, rx: 9, fill: "#f3f4f6", stroke: "#e5e7eb" }));
  const t = el("text", { x: cx, y: y + 13, "text-anchor": "middle" });
  t.style.fontSize = "11px";
  t.style.fill = "#374151";
  t.textContent = name;
  g.append(t);
  return g;
}

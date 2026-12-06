// Widget for TrainViz.Kino.Embeddings: the samples as seen by one layer, projected on the
// server (PCA in 2D or 3D, t-SNE or UMAP in 2D), epoch by epoch, colored by class.

import { createScene } from "./scene3d.js";
import { pushThinned } from "./network.js";
import { createImages } from "./image.js";

const CATEGORY10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];

function viridis(t) {
  t = Math.max(0, Math.min(1, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(t));
  const f = t - i;
  const [r, g, b] = VIRIDIS[i].map((c, k) => c + (VIRIDIS[i + 1][k] - c) * f);
  return `rgb(${r | 0},${g | 0},${b | 0})`;
}

const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pct = v => (v == null ? "–" : `${Math.round(v * 100)}%`);
const epochName = e => (e == null ? "start" : `epoch ${e}`);
const METHOD_NAMES = { pca: "PCA", tsne: "t-SNE", umap: "UMAP" };
const key = (method, layer) => `${method}/${layer}`;

export function init(ctx, state) {
  ctx.root.innerHTML = `
    <style>
      .te { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .te-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .te-title { font-weight: 600; font-size: 15px; }
      .te-status { color: #6b7280; }
      .te-tools { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin: 8px 0 6px; }
      .te-seg { display: inline-flex; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; flex-wrap: wrap; }
      .te-seg button { border: 0; background: white; padding: 3px 10px; font: inherit; cursor: pointer; color: #374151; }
      .te-seg button + button { border-left: 1px solid #e5e7eb; }
      .te-seg button.on { background: #eef2ff; color: #4338ca; font-weight: 600; }
      .te-seg button:disabled { color: #d1d5db; cursor: default; }
      .te-seg button small { color: #9ca3af; font-weight: 400; margin-left: 4px; }
      .te-play { border: 1px solid #d1d5db; background: white; border-radius: 6px; width: 28px; height: 24px; cursor: pointer; }
      .te-epoch { font-variant-numeric: tabular-nums; color: #374151; min-width: 70px; }
      .te-legend { display: flex; gap: 14px; flex-wrap: wrap; margin: 2px 0 6px; }
      .te-legend span { display: inline-flex; align-items: center; gap: 5px; }
      .te-legend i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
      .te-stage { position: relative; }
      .te-stage canvas { display: block; }
      .te-tip { position: absolute; pointer-events: none; background: rgba(17,24,39,.92); color: white; padding: 4px 8px; border-radius: 5px; font-size: 12px; white-space: nowrap; display: none; }
      .te-empty { color: #6b7280; padding: 40px 0; text-align: center; border: 1px dashed #d1d5db; border-radius: 8px; }
      .te-error { color: #991b1b; padding: 8px 12px; border: 1px solid #fecaca; background: #fef2f2; border-radius: 8px; margin: 6px 0; }
      .te-note { color: #6b7280; font-size: 12px; margin-top: 4px; line-height: 1.45; }
    </style>
    <div class="te">
      <div class="te-top"><span class="te-title">Hidden layers</span><span class="te-status"></span></div>
      <div class="te-tools">
        <span class="te-seg te-layers"></span>
        <span class="te-seg te-methods"></span>
        <span class="te-seg te-mode"><button data-mode="2d">2D</button><button data-mode="3d">3D</button></span>
        <span style="display:inline-flex;align-items:center;gap:6px">
          <button class="te-play" title="Play the training">▶</button>
          <input type="range" class="te-slider" min="0" max="0" value="0" style="width:200px">
          <span class="te-epoch"></span>
        </span>
      </div>
      <div class="te-legend"></div>
      <div class="te-error" style="display:none"></div>
      <div class="te-stage">
        <canvas class="te-2d"></canvas>
        <canvas class="te-3d"></canvas>
        <div class="te-tip"></div>
        <div class="te-empty">The points appear when training starts.</div>
      </div>
      <canvas class="te-spark"></canvas>
      <div class="te-note"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const canvas2d = $(".te-2d"), canvas3d = $(".te-3d"), spark = $(".te-spark");
  const g = canvas2d.getContext("2d");
  const tip = $(".te-tip");
  const HEIGHT = 440;

  const s = state;
  const images = createImages(s.images);
  let layer = state.layer;
  let method = "pca";
  let mode = "2d";
  const cache = { [key("pca", layer)]: state.frames }; // frames by method and layer, oldest first
  let index = Infinity; // the frame shown (Infinity: the latest)
  let playing = null;
  let width = 0;
  let shown = null; // the positions on screen, for the transition between frames
  let tween = null;
  let picked = null; // the example picked here or in a linked widget (its position)
  let pickNote = "";
  const scene = createScene(canvas3d);

  // Colors: one per class, or a scale for continuous values.
  const labels = s.labels.values;
  let colorOf;
  if (s.labels.kind === "classes") {
    const order = (s.classes || []).map(c => c.id);
    colorOf = i => CATEGORY10[Math.max(0, order.indexOf(labels[i])) % 10];
  } else {
    const lo = Math.min(...labels), hi = Math.max(...labels);
    colorOf = i => viridis((labels[i] - lo) / (hi - lo || 1));
  }
  const className = v => {
    const c = (s.classes || []).find(c => c.id === v);
    return c ? c.name : String(v);
  };

  // Layer buttons.
  $(".te-layers").innerHTML = s.layers
    .map(l => `<button data-layer="${esc(l.name)}">${esc(l.name)}<small>${l.units}</small></button>`)
    .join("");
  const methods = s.methods || ["pca"];
  $(".te-methods").innerHTML = methods.map(m => `<button data-method="${m}">${METHOD_NAMES[m] || m}</button>`).join("");
  $(".te-methods").style.display = methods.length > 1 ? "" : "none";

  // Switching layer or method: fetch its frames the first time, from the latest one.
  function show() {
    stop();
    shown = null;
    index = Infinity;
    if (!cache[key(method, layer)]) ctx.pushEvent("history", { layer, method });
    draw();
  }

  ctx.root.querySelectorAll(".te-layers button").forEach(b =>
    b.addEventListener("click", () => { layer = b.dataset.layer; show(); }));
  ctx.root.querySelectorAll(".te-methods button").forEach(b =>
    b.addEventListener("click", () => { method = b.dataset.method; show(); }));
  ctx.root.querySelectorAll(".te-mode button").forEach(b =>
    b.addEventListener("click", () => { mode = b.dataset.mode; draw(); }));
  $(".te-slider").addEventListener("input", e => {
    stop();
    const i = Number(e.target.value);
    index = i >= frames().length - 1 ? Infinity : i;
    draw();
  });
  $(".te-play").addEventListener("click", () => (playing ? stop() : play()));

  function play() {
    const n = frames().length;
    if (n < 2) return;
    let i = 0;
    $(".te-play").textContent = "❚❚";
    playing = setInterval(() => {
      index = i >= n - 1 ? Infinity : i;
      draw();
      if (++i >= n) stop();
    }, Math.max(120, Math.min(400, 8000 / n)));
  }

  function stop() {
    if (playing) clearInterval(playing);
    playing = null;
    $(".te-play").textContent = "▶";
  }

  const frames = () => cache[key(method, layer)] || [];
  // t-SNE and UMAP are drawn in 2D only.
  const view = () => (method === "pca" ? mode : "2d");
  const current = () => {
    const f = frames();
    return f.length ? f[Math.min(index, f.length - 1)] : null;
  };

  // Every frame of a layer is drawn on the same scale: the largest coordinate (99th
  // percentile) over the whole training, so the cloud does not jump.
  function extent(key) {
    let m = 1e-9;
    for (const f of frames()) {
      const a = f[key].map(Math.abs).sort((x, y) => x - y);
      m = Math.max(m, a[Math.floor((a.length - 1) * 0.99)] || 0);
    }
    return m * 1.08;
  }

  function draw() {
    const f = current();
    const info = s.layers.find(l => l.name === layer);
    ctx.root.querySelectorAll(".te-layers button").forEach(b => b.classList.toggle("on", b.dataset.layer === layer));
    ctx.root.querySelectorAll(".te-methods button").forEach(b => b.classList.toggle("on", b.dataset.method === method));
    ctx.root.querySelectorAll(".te-mode button").forEach(b => {
      b.classList.toggle("on", b.dataset.mode === view());
      b.disabled = method !== "pca" && b.dataset.mode === "3d";
      b.title = b.disabled ? "t-SNE and UMAP are drawn in 2D" : "";
    });

    const n = frames().length;
    const slider = $(".te-slider");
    slider.max = Math.max(0, n - 1);
    slider.value = index === Infinity ? n - 1 : index;
    $(".te-epoch").textContent = f ? epochName(f.epoch) : "";
    $(".te-status").textContent = f
      ? `${s.n} samples · ${info.name} (${info.units} units) · ` + linearText(f.linear) + pickNote
      : "waiting for training…";

    $(".te-legend").innerHTML = s.labels.kind === "classes"
      ? (s.classes || []).map((c, k) => `<span><i style="background:${CATEGORY10[k % 10]}"></i>${esc(c.name)}</span>`).join("")
      : `<span>colored by target value</span>`;

    $(".te-empty").style.display = f ? "none" : "block";
    $(".te-empty").textContent = method === "pca"
      ? "The points appear when training starts."
      : `The ${METHOD_NAMES[method]} layout appears a moment after each epoch.`;
    canvas2d.style.display = f && view() === "2d" ? "block" : "none";
    canvas3d.style.display = f && view() === "3d" ? "block" : "none";
    width = Math.max(320, ctx.root.querySelector(".te").clientWidth || 640);
    $(".te-note").innerHTML = f ? note(f, info) : "";
    drawSpark();
    if (!f) return;
    if (view() === "2d") animate2d(f); else draw3d(f);
  }

  function linearText(v) {
    return s.labels.kind === "classes"
      ? `a straight cut gets ${pct(v)} of the classes right here`
      : `a linear fit explains ${pct(v)} of the target here`;
  }

  function note(f, info) {
    if (method !== "pca") return neighborNote(info);
    const k = mode === "2d" ? 2 : 3;
    const carried = mode === "2d" ? f.explained2 : f.explained3;
    const what = info.op === "input" ? "the input itself, the same every epoch: the starting point" : `the output of ${esc(info.name)}`;
    const probe = s.labels.kind === "classes"
      ? "The line below is the accuracy of a linear classifier trained on this layer's values: how close the layer is to separating the classes with a straight cut, which is all the layers after it need."
      : "The line below is the R² of a linear fit on this layer's values.";
    return `Showing ${what}. The ${k} directions drawn (PCA of this epoch) carry ${pct(carried)} of its variance; each epoch is turned to match the previous one and scaled to the same size, so what changes is the shape of the cloud. ${probe}`;
  }

  function neighborNote(info) {
    const what = info.op === "input" ? "the input itself" : `the output of ${esc(info.name)}`;
    const name = METHOD_NAMES[method];
    const latest = (cache[key("pca", layer)] || []).slice(-1)[0];
    const last = frames().slice(-1)[0];
    const behind = latest && last && latest.epoch !== last.epoch
      ? ` The training is at ${epochName(latest.epoch)}: ${name} takes longer than an epoch, so some epochs are skipped.`
      : "";
    return `Showing ${what}, laid out by ${name}: points that are neighbors in this layer stay neighbors in the picture, so groups that PCA flattens into each other come apart. The distances between groups and their sizes mean little; PCA shows those. Each epoch starts from the previous layout.${behind}`;
  }

  // 2D, with a short transition from the positions on screen to the new ones.
  function animate2d(f) {
    const target = f.p2;
    if (!shown || shown.length !== target.length) { shown = target.slice(); draw2d(); return; }
    const from = shown.slice();
    const start = performance.now();
    if (tween) cancelAnimationFrame(tween);
    const step = now => {
      const t = Math.min(1, (now - start) / 220);
      const e = t * (2 - t);
      for (let i = 0; i < target.length; i++) shown[i] = from[i] + (target[i] - from[i]) * e;
      draw2d();
      if (t < 1) tween = requestAnimationFrame(step);
    };
    tween = requestAnimationFrame(step);
  }

  let hits = [];
  function draw2d() {
    const dpr = window.devicePixelRatio || 1;
    canvas2d.width = width * dpr; canvas2d.height = HEIGHT * dpr;
    canvas2d.style.width = width + "px"; canvas2d.style.height = HEIGHT + "px";
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, HEIGHT);

    const m = extent("p2");
    const size = Math.min(width, HEIGHT) - 20;
    const cx = width / 2, cy = HEIGHT / 2;
    const X = v => cx + (v / m) * (size / 2), Y = v => cy - (v / m) * (size / 2);

    g.strokeStyle = "#f3f4f6"; g.lineWidth = 1;
    g.strokeRect(cx - size / 2, cy - size / 2, size, size);
    g.beginPath(); g.moveTo(cx - size / 2, cy); g.lineTo(cx + size / 2, cy); g.moveTo(cx, cy - size / 2); g.lineTo(cx, cy + size / 2); g.stroke();

    hits = [];
    for (let i = 0; i < shown.length / 2; i++) {
      const x = X(shown[2 * i]), y = Y(shown[2 * i + 1]);
      g.beginPath();
      g.arc(x, y, 3.4, 0, Math.PI * 2);
      g.fillStyle = colorOf(i); g.fill();
      g.strokeStyle = "rgba(255,255,255,0.9)"; g.lineWidth = 0.8; g.stroke();
      hits.push([x, y, i]);
    }
    if (picked != null && picked < shown.length / 2) {
      g.beginPath();
      g.arc(X(shown[2 * picked]), Y(shown[2 * picked + 1]), 8, 0, Math.PI * 2);
      g.strokeStyle = "#111827"; g.lineWidth = 2; g.stroke();
    }
  }

  function nearest(e) {
    const rect = canvas2d.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bestD = 49;
    for (const h of hits) {
      const d = (h[0] - mx) ** 2 + (h[1] - my) ** 2;
      if (d < bestD) { best = h; bestD = d; }
    }
    return { best, mx, my };
  }

  // A point clicked here picks its example in the linked widgets.
  canvas2d.addEventListener("click", e => {
    const { best } = nearest(e);
    if (!best) return;
    picked = best[2];
    pickNote = ` · circled: row ${s.indices[picked]}`;
    if (s.linked) ctx.pushEvent("select", { row: s.indices[picked] });
    draw();
  });

  canvas2d.addEventListener("mousemove", e => {
    const { best, mx, my } = nearest(e);
    canvas2d.style.cursor = best ? "pointer" : "default";
    if (!best) { tip.style.display = "none"; return; }
    const i = best[2];
    const label = s.labels.kind === "classes" ? className(labels[i]) : labels[i];
    const input = s.inputs[i].join(", ") + (s.inputs[i].length < s.input_width ? ", …" : "");
    tip.innerHTML = images
      ? `<img src="${images.url(i)}" width="56" style="image-rendering:pixelated;display:block;margin-bottom:3px;background:white">row ${s.indices[i]} · <b>${esc(label)}</b>`
      : `row ${s.indices[i]} · <b>${esc(label)}</b> · input (${esc(input)})`;
    tip.style.display = "block";
    tip.style.left = Math.min(mx + 12, width - tip.offsetWidth - 4) + "px";
    tip.style.top = my + 12 + "px";
  });
  canvas2d.addEventListener("mouseleave", () => (tip.style.display = "none"));

  let sized = 0;
  function draw3d(f) {
    if (sized !== width) { scene.resize(width, HEIGHT); sized = width; }
    const m = extent("p3");
    const points = [];
    for (let i = 0; i < f.p3.length / 3; i++) {
      points.push({ p: [f.p3[3 * i], f.p3[3 * i + 1], f.p3[3 * i + 2]], color: colorOf(i), r: i === picked ? 7 : undefined });
    }
    scene.set({
      bounds: { x: [-m, m], y: [-m, m], z: [-m, m] },
      cube: true,
      ticks: false,
      points,
      labels: { x: "direction 1", y: "direction 2", z: "direction 3" },
    });
  }

  // How linearly separable the classes are in this layer, over the epochs.
  function drawSpark() {
    const f = frames();
    const values = f.map(x => x.linear);
    const show = values.length > 1 && values[0] != null;
    spark.style.display = show ? "block" : "none";
    if (!show) return;
    const h = 70, dpr = window.devicePixelRatio || 1;
    spark.width = width * dpr; spark.height = h * dpr;
    spark.style.width = width + "px"; spark.style.height = h + "px";
    const c = spark.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const left = 160, right = width - 50, top = 10, bottom = h - 16;
    const max = 1;
    const X = i => left + ((right - left) * i) / (values.length - 1);
    const Y = v => bottom - ((bottom - top) * v) / max;
    c.fillStyle = "#6b7280";
    c.font = "11px Inter, system-ui, sans-serif";
    c.textBaseline = "middle";
    c.fillText(s.labels.kind === "classes" ? "linearly separable" : "linear fit (R²)", 0, (top + bottom) / 2);
    c.textAlign = "left";
    c.fillText(pct(max), right + 6, top);
    c.fillText("0%", right + 6, bottom);
    c.strokeStyle = "#e5e7eb"; c.lineWidth = 1;
    c.beginPath(); c.moveTo(left, bottom); c.lineTo(right, bottom); c.stroke();
    c.strokeStyle = "#6366f1"; c.lineWidth = 2;
    c.beginPath();
    values.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))));
    c.stroke();
    const at = index === Infinity ? values.length - 1 : index;
    c.beginPath(); c.arc(X(at), Y(values[at]), 4, 0, Math.PI * 2);
    c.fillStyle = "#6366f1"; c.fill();
    c.textAlign = "center"; c.fillStyle = "#374151";
    c.fillText(`${epochName(f[at].epoch)}`, X(at), h - 6);
  }

  new ResizeObserver(() => {
    const w = ctx.root.querySelector(".te").clientWidth;
    if (w && Math.abs(w - width) > 2) { shown = null; draw(); }
  }).observe(ctx.root.querySelector(".te"));

  // Last: events that arrived before the module loaded are delivered right away.
  ctx.handleEvent("frame", ({ reset, method: m = "pca", layers }) => {
    if (reset) { for (const k of Object.keys(cache)) cache[k] = []; index = Infinity; shown = null; }
    for (const [name, frame] of Object.entries(layers)) {
      // The same budget as the server (TrainViz.History), so both keep the same frames.
      const list = cache[key(m, name)];
      if (list && pushThinned(list, frame, s.max) && m === method && name === layer && index !== Infinity) index = Infinity;
    }
    $(".te-error").style.display = "none";
    if (!playing) draw();
  });
  ctx.handleEvent("history", ({ layer: name, method: m = "pca", frames }) => {
    cache[key(m, name)] = frames;
    if (name === layer && m === method) draw();
  });
  ctx.handleEvent("select", ({ row }) => {
    const i = s.indices.indexOf(row);
    picked = i < 0 ? null : i;
    pickNote = i < 0 ? ` · row ${row}, picked elsewhere, is not among the ${s.n} projected` : ` · circled: row ${row}`;
    if (!playing) draw();
  });
  ctx.handleEvent("error", ({ message }) => {
    $(".te-error").textContent = `Could not project the layers: ${message}`;
    $(".te-error").style.display = "block";
  });
  if (state.error) {
    $(".te-error").textContent = `Could not project the layers: ${state.error}`;
    $(".te-error").style.display = "block";
  }

  draw();
}

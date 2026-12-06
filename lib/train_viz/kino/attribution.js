// Widget for TrainViz.Kino.Attribution: which inputs pushed the prediction for one
// example (computed on the server on request), over the image or as bars per feature.

import { createImages, pixelCanvas, drawPixels, bytes, diverging } from "./image.js";

const CATEGORY10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = v => (v == null ? "–" : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : Math.abs(v) >= 0.001 ? v.toFixed(3) : v.toExponential(1));
const METHODS = [["integrated", "Integrated gradients"], ["gradient_x_input", "Gradient × input"], ["gradient", "Gradient"]];
const epochName = e => (e == null ? "start" : `epoch ${e}`);

export function init(ctx, state) {
  ctx.root.innerHTML = `
    <style>
      .ta [hidden] { display: none !important; }
      .ta { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .ta-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .ta-title { font-weight: 600; font-size: 15px; }
      .ta-status { color: #6b7280; }
      .ta-examples { display: flex; gap: 6px; flex-wrap: wrap; margin: 8px 0; }
      .ta-examples button { border: 2px solid transparent; background: white; padding: 2px; border-radius: 6px; cursor: pointer; font: inherit; color: #374151; }
      .ta-examples button.text { border: 1px solid #d1d5db; padding: 3px 8px; }
      .ta-examples button.on { border-color: #4338ca; background: #eef2ff; }
      .ta-tools { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 4px 0 8px; }
      .ta-seg { display: inline-flex; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; }
      .ta-seg button { border: 0; background: white; padding: 3px 10px; font: inherit; cursor: pointer; color: #374151; }
      .ta-seg button + button { border-left: 1px solid #e5e7eb; }
      .ta-seg button.on { background: #eef2ff; color: #4338ca; font-weight: 600; }
      .ta select { font: inherit; padding: 2px 4px; border: 1px solid #d1d5db; border-radius: 6px; }
      .ta-main { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }
      .ta-panel { display: flex; flex-direction: column; gap: 4px; align-items: center; color: #6b7280; font-size: 12px; }
      .ta-bars { min-width: 220px; }
      .ta-bar { display: flex; align-items: center; gap: 6px; margin: 2px 0; cursor: pointer; }
      .ta-bar span.name { width: 70px; text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .ta-bar .track { position: relative; flex: 1; height: 14px; background: #f3f4f6; border-radius: 3px; min-width: 120px; }
      .ta-bar .fill { position: absolute; top: 0; bottom: 0; border-radius: 3px; }
      .ta-bar.on span.name { font-weight: 600; color: #4338ca; }
      .ta-feat { display: grid; grid-template-columns: auto auto 1fr auto; gap: 2px 8px; align-items: center; font-variant-numeric: tabular-nums; }
      .ta-feat .track { position: relative; height: 12px; min-width: 200px; }
      .ta-feat .axis { position: absolute; left: 50%; top: -2px; bottom: -2px; border-left: 1px solid #d1d5db; }
      .ta-feat .fill { position: absolute; top: 0; bottom: 0; }
      .ta-note { color: #6b7280; font-size: 12px; margin-top: 8px; line-height: 1.45; }
      .ta-error { color: #991b1b; padding: 8px 12px; border: 1px solid #fecaca; background: #fef2f2; border-radius: 8px; margin: 6px 0; display: none; }
      .ta-empty { color: #6b7280; padding: 30px 0; text-align: center; border: 1px dashed #d1d5db; border-radius: 8px; }
    </style>
    <div class="ta">
      <div class="ta-top"><span class="ta-title">Why this prediction</span><span class="ta-status"></span></div>
      <div class="ta-examples"></div>
      <div class="ta-tools">
        <span class="ta-seg ta-methods"></span>
        <label>explain <select class="ta-class"></select></label>
        <span style="display:inline-flex;align-items:center;gap:6px">
          <input type="range" class="ta-slider" min="0" max="0" value="0" style="width:180px">
          <span class="ta-epoch"></span>
        </span>
      </div>
      <div class="ta-error"></div>
      <div class="ta-empty">The attributions appear when training starts.</div>
      <div class="ta-main"></div>
      <div class="ta-note"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const s = state;
  const images = createImages(s.images);
  let epochs = state.epochs; // [{key, epoch}]
  let example = 0;
  let method = "integrated";
  let target = null; // null: the predicted class
  let index = Infinity; // the epoch shown (Infinity: the latest)
  let result = null;
  let waiting = false;
  let stale = false; // a newer epoch arrived while computing

  const className = c => (s.classes && s.classes[c] != null ? s.classes[c] : String(c));

  // Examples.
  const ex = $(".ta-examples");
  function button(row, i) {
    const b = document.createElement("button");
    const label = s.labels ? ` · ${className(s.labels[i])}` : "";
    if (images) { b.appendChild(images.element(i, 1.6)); b.title = `row ${row}${label}`; }
    else { b.className = "text"; b.textContent = `row ${row}${label}`; }
    // Clicking one picks it in the linked widgets too.
    b.addEventListener("click", () => {
      example = i;
      if (s.linked) ctx.pushEvent("select", { row });
      request();
    });
    ex.appendChild(b);
  }
  s.indices.forEach(button);

  $(".ta-methods").innerHTML = METHODS.map(([k, name]) => `<button data-m="${k}">${name}</button>`).join("");
  ctx.root.querySelectorAll(".ta-methods button").forEach(b =>
    b.addEventListener("click", () => { method = b.dataset.m; request(); }));

  $(".ta-class").addEventListener("change", e => {
    target = e.target.value === "" ? null : Number(e.target.value);
    request();
  });

  let timer = null;
  $(".ta-slider").addEventListener("input", e => {
    const i = Number(e.target.value);
    index = i >= epochs.length - 1 ? Infinity : i;
    clearTimeout(timer);
    timer = setTimeout(request, 120);
    tools();
  });

  const current = () => (epochs.length ? epochs[Math.min(index, epochs.length - 1)] : null);

  function request() {
    const e = current();
    tools();
    if (!e) return;
    waiting = true;
    status();
    ctx.pushEvent("explain", { example, key: e.key, method, class: target });
  }

  function tools() {
    ctx.root.querySelectorAll(".ta-examples button").forEach((b, i) => b.classList.toggle("on", i === example));
    ctx.root.querySelectorAll(".ta-methods button").forEach(b => b.classList.toggle("on", b.dataset.m === method));
    const n = epochs.length;
    const slider = $(".ta-slider");
    slider.max = Math.max(0, n - 1);
    slider.value = index === Infinity ? n - 1 : index;
    const e = current();
    $(".ta-epoch").textContent = e ? epochName(e.epoch) : "";
    $(".ta-empty").style.display = n ? "none" : "block";
    const classes = result ? result.probabilities.length : (s.classes || []).length;
    const select = $(".ta-class");
    if (select.options.length !== classes + 1) {
      const count = Math.max(classes, 2);
      select.innerHTML = `<option value="">the predicted class</option>` +
        Array.from({ length: count }, (_, c) => `<option value="${c}">class ${esc(className(c))}</option>`).join("");
    }
    select.value = target == null ? "" : String(target);
  }

  function status() {
    const e = current();
    $(".ta-status").textContent = !e ? "waiting for training…" : waiting ? "computing…" : `row ${s.indices[example]} at ${epochName(e.epoch)}`;
  }

  function draw() {
    tools();
    status();
    const main = $(".ta-main");
    main.innerHTML = "";
    if (!result) { $(".ta-note").innerHTML = ""; return; }
    if (images) drawImage(main); else drawFeatures(main);
    main.appendChild(predictionBars());
    note();
  }

  // The scale: the 99th percentile of |attribution|, so one extreme pixel does not wash
  // out the rest.
  function scaleOf(values) {
    const a = values.map(Math.abs).sort((x, y) => x - y);
    return a[Math.floor((a.length - 1) * 0.99)] || a[a.length - 1] || 1;
  }

  function drawImage(main) {
    const { w, h } = images;
    const size = Math.max(140, Math.min(260, 9 * Math.max(w, h)));
    const values = result.values;
    const m = scaleOf(values) || 1;
    const px = bytes(s.images.data[result.example]);
    const c = images.c;
    const gray = (x, y) => {
      const k = (y * w + x) * c;
      return c === 3 ? (px[k] + px[k + 1] + px[k + 2]) / 3 : px[k];
    };
    const map = pixelCanvas(w, h, (x, y) => {
      const t = Math.max(-1, Math.min(1, values[y * w + x] / m));
      const [r, g, b] = diverging(t);
      // A faint copy of the input underneath, to see where the strokes are.
      const k = 0.78 + 0.22 * (1 - gray(x, y) / 255);
      return [r * k, g * k, b * k];
    });

    for (const [label, paint] of [
      ["input", g => images.draw(g, result.example, 0, 0, size)],
      ["attribution (red: toward the class, blue: away)", g => drawPixels(g, map, 0, 0, size * (w / Math.max(w, h)), size * (h / Math.max(w, h)))],
    ]) {
      const panel = document.createElement("div");
      panel.className = "ta-panel";
      const canvas = document.createElement("canvas");
      const dpr = window.devicePixelRatio || 1;
      canvas.width = size * dpr; canvas.height = size * dpr;
      canvas.style.width = size + "px"; canvas.style.height = size + "px";
      const g = canvas.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      paint(g);
      panel.appendChild(canvas);
      const caption = document.createElement("span");
      caption.textContent = label;
      panel.appendChild(caption);
      main.appendChild(panel);
    }
  }

  function drawFeatures(main) {
    const values = result.values;
    const inputs = s.values[result.example];
    const names = s.features || values.map((_, i) => `input ${i}`);
    const order = values.map((v, i) => i).sort((a, b) => Math.abs(values[b]) - Math.abs(values[a])).slice(0, 20);
    const m = Math.max(...values.map(Math.abs)) || 1;
    const rows = order.map(i => {
      const t = values[i] / m;
      const [r, g, b] = diverging(Math.sign(t) * 0.85);
      const left = t >= 0 ? 50 : 50 + 50 * t;
      return `<span>${esc(names[i])}</span><span style="color:#6b7280">= ${fmt(inputs[i])}</span>
        <span class="track"><span class="axis"></span><span class="fill" style="left:${left}%;width:${Math.abs(t) * 50}%;background:rgb(${r},${g},${b})"></span></span>
        <span>${values[i] >= 0 ? "+" : ""}${fmt(values[i])}</span>`;
    }).join("");
    const box = document.createElement("div");
    box.innerHTML = `<div style="color:#6b7280;font-size:12px;margin-bottom:4px">${values.length > 20 ? "the 20 largest of " + values.length + " inputs" : "inputs"}, largest first (red: toward the class, blue: away)</div><div class="ta-feat">${rows}</div>`;
    main.appendChild(box);
  }

  function predictionBars() {
    const box = document.createElement("div");
    box.className = "ta-bars";
    const truth = s.labels ? s.labels[result.example] : null;
    const head = document.createElement("div");
    head.style.cssText = "color:#6b7280;font-size:12px;margin-bottom:4px";
    head.textContent = `prediction${truth != null ? ` (true class: ${className(truth)})` : ""}, click to explain a class`;
    box.appendChild(head);
    result.probabilities.forEach((p, c) => {
      const row = document.createElement("div");
      row.className = "ta-bar" + (c === result.class ? " on" : "");
      row.innerHTML = `<span class="name">${esc(className(c))}</span><span class="track"><span class="fill" style="left:0;width:${p * 100}%;background:${c === result.class ? "#4338ca" : "#9ca3af"}"></span></span><span style="width:42px;text-align:right">${Math.round(p * 100)}%</span>`;
      row.addEventListener("click", () => { target = c; request(); });
      box.appendChild(row);
    });
    return box;
  }

  function note() {
    const r = result;
    const what = {
      integrated: "Integrated gradients: the gradient of the class score averaged along a straight path from a baseline (all zeros) to this example, times the difference.",
      gradient_x_input: "Gradient × input: how much the class score moves per unit of each input, times the input. A first-order estimate; noisy.",
      gradient: "Gradient (saliency): how much the class score would move if one input changed a little. It says where the network is sensitive, not what this example contains.",
    }[r.method];
    let check = "";
    if (r.check != null) {
      check = ` <b>Check</b>: the attributions add up to ${fmt(r.check)}; the score went from ${fmt(r.baseline_score)} at the baseline to ${fmt(r.score)}, a change of ${fmt(r.score - r.baseline_score)}.`;
    }
    $(".ta-note").innerHTML = `Explaining class <b>${esc(className(r.class))}</b>: its score before the final softmax or sigmoid. ${what}${check}`;
  }

  // Last: events that arrived before the module loaded are delivered right away.
  ctx.handleEvent("epochs", ({ reset, epochs: list }) => {
    const latest = index === Infinity;
    epochs = list;
    if (reset) { index = Infinity; result = null; }
    // During training, one request at a time: the newest epoch once the last answer is in.
    if ((latest || reset) && waiting) stale = true;
    else if (latest || reset) request();
    else tools();
  });
  ctx.handleEvent("explained", r => {
    waiting = false;
    result = r;
    $(".ta-error").style.display = "none";
    draw();
    // Ask again for a newer epoch, or for an example picked while this one was computed.
    const moved = r.example !== example;
    if (stale || moved) { stale = false; if (moved || index === Infinity) request(); }
  });
  // An example picked in a linked widget; added to the examples when it was not one.
  ctx.handleEvent("select", ({ example: i, row, added }) => {
    if (added && i === s.indices.length) {
      s.indices.push(row);
      if (s.labels) s.labels.push(added.label);
      if (s.values) s.values.push(added.values);
      if (s.images) s.images.data.push(added.image);
      button(row, i);
    }
    if (i >= s.indices.length) return;
    example = i;
    if (!waiting) request();
  });
  ctx.handleEvent("error", ({ message }) => {
    waiting = false;
    const err = $(".ta-error");
    err.textContent = `Could not explain: ${message}`;
    err.style.display = "block";
    status();
  });

  if (epochs.length) request(); else draw();
}

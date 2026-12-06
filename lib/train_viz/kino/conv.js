// Widget for TrainViz.Kino.Conv: the filters of each convolution, epoch by epoch, and
// the feature maps they produce for a picked example. Filters come with every epoch;
// maps are computed on the server when asked for (an example at an epoch).

import { createImages, signedBytes, bytes, diverging, heat, pixelCanvas } from "./image.js";

const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(2));

export function init(ctx, data) {
  ctx.root.innerHTML = `
    <style>
      .tc { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .tc-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .tc-title { font-weight: 600; font-size: 15px; }
      .tc-status { color: #6b7280; }
      .tc-controls { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin: 8px 0; }
      .tc-controls input[type=range] { width: 260px; }
      .tc-controls label { display: inline-flex; gap: 5px; align-items: center; cursor: pointer; color: #374151; }
      .tc-epoch { font-variant-numeric: tabular-nums; font-weight: 600; min-width: 70px; }
      .tc-h { font-weight: 600; margin: 12px 0 4px; }
      .tc-sub { color: #6b7280; font-weight: 400; font-size: 12px; }
      .tc-layer { margin: 6px 0 10px; }
      .tc-layer-head { font-size: 12px; color: #374151; margin-bottom: 4px; }
      .tc-layer-head b { font-weight: 600; }
      .tc-grid { display: flex; flex-wrap: wrap; gap: 4px; }
      .tc-tile { border: 1px solid #e5e7eb; border-radius: 3px; padding: 2px; cursor: pointer; line-height: 0; background: white; position: relative; }
      .tc-tile:hover { border-color: #9ca3af; }
      .tc-tile.on { border-color: #4f46e5; box-shadow: 0 0 0 2px #c7d2fe; }
      .tc-tile canvas { display: block; }
      .tc-tile span { position: absolute; left: 3px; top: 2px; font-size: 9px; line-height: 1; color: #6b7280; background: rgba(255,255,255,.8); border-radius: 2px; padding: 0 2px; }
      .tc-legend { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; color: #6b7280; margin-left: 8px; vertical-align: middle; }
      .tc-legend canvas { border: 1px solid #e5e7eb; }
      .tc-detail { border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px 10px; margin: 6px 0 10px; display: none; }
      .tc-detail .row { display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; }
      .tc-detail .slices { display: flex; flex-wrap: wrap; gap: 6px; }
      .tc-detail .slices div { text-align: center; font-size: 10px; color: #6b7280; line-height: 1.3; }
      .tc-note { color: #6b7280; font-size: 12px; line-height: 1.45; max-width: 900px; }
      .tc-examples { display: flex; flex-wrap: wrap; gap: 4px; margin: 4px 0 8px; }
      .tc-examples button { border: 1px solid #e5e7eb; background: white; border-radius: 4px; padding: 2px; cursor: pointer; line-height: 0; font: inherit; }
      .tc-examples button.text { line-height: normal; padding: 2px 8px; }
      .tc-examples button.on { border-color: #4f46e5; box-shadow: 0 0 0 2px #c7d2fe; }
      .tc-input { display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap; margin-bottom: 6px; }
      .tc-input canvas { border: 1px solid #e5e7eb; }
      .tc-probs { font-size: 12px; min-width: 220px; }
      .tc-probs div { display: flex; align-items: center; gap: 6px; margin: 2px 0; font-variant-numeric: tabular-nums; }
      .tc-probs i { display: inline-block; height: 10px; background: #a5b4fc; border-radius: 2px; }
      .tc-probs i.true { background: #16a34a; }
      .tc-probs span { width: 70px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .tc-empty { color: #6b7280; padding: 40px 0; text-align: center; border: 1px dashed #d1d5db; border-radius: 8px; }
      .tc-error { color: #991b1b; padding: 8px 12px; border: 1px solid #fecaca; background: #fef2f2; border-radius: 8px; margin: 6px 0; display: none; }
      .tc-wait { color: #6b7280; font-size: 12px; }
    </style>
    <div class="tc">
      <div class="tc-top"><span class="tc-title">Inside the convolutions</span><span class="tc-status"></span></div>
      <div class="tc-error"></div>
      <div class="tc-empty">The filters appear when training starts.</div>
      <div class="tc-body" style="display:none">
        <div class="tc-controls">
          <span class="tc-epoch"></span>
          <input type="range" min="0" max="0" step="1" value="0">
          <label><input type="checkbox" class="tc-follow" checked> follow the training</label>
          <label><input type="radio" name="tc-mode" value="weights" checked> weights</label>
          <label><input type="radio" name="tc-mode" value="change"> change since start</label>
        </div>
        <div class="tc-h">Filters <span class="tc-sub">one picture per filter; in a deeper layer, one small square per input channel</span></div>
        <div class="tc-filters"></div>
        <div class="tc-detail"></div>
        <div class="tc-h">Feature maps <span class="tc-sub">what each channel sees in the example, at the epoch of the slider</span></div>
        <div class="tc-examples"></div>
        <div class="tc-input"></div>
        <div class="tc-maps"></div>
      </div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const slider = $(".tc-controls input[type=range]");
  const images = createImages(data.images);
  const mapMeta = data.maps || [];
  let snapshots = [];
  let at = 0; // position in snapshots
  let follow = true;
  let mode = "weights";
  let example = 0;
  let selected = null; // { layer, filter }
  let maps = null; // the last maps received
  let asked = null; // the last request, "example/key"
  let askTimer = null;

  const decoded = new Map(); // "key/layer" → Float32Array (filter, in, row, col)
  function weights(snap, f) {
    const id = `${snap.key}/${f.name}`;
    if (!decoded.has(id)) {
      const raw = signedBytes(f.data);
      const out = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) out[i] = (raw[i] / 127) * f.scale;
      decoded.set(id, out);
    }
    return decoded.get(id);
  }

  function addSnapshots(added) {
    for (const s of added) snapshots.push(s);
  }

  addSnapshots(data.snapshots || []);
  at = Math.max(0, snapshots.length - 1);
  if (data.error) showError(data.error);

  function showError(message) {
    $(".tc-error").style.display = "block";
    $(".tc-error").textContent = message;
  }

  const epochLabel = s => (s.start ? "start" : `epoch ${s.epoch}`);
  const className = i => (data.classes && data.classes[i] != null ? data.classes[i] : String(i));

  function render() {
    const ready = snapshots.length > 0;
    $(".tc-empty").style.display = ready ? "none" : "block";
    $(".tc-body").style.display = ready ? "block" : "none";
    if (!ready) { $(".tc-status").textContent = ""; return; }
    const last = snapshots[snapshots.length - 1];
    $(".tc-status").textContent = `${snapshots.length} snapshots · last: ${epochLabel(last)}`;
    slider.max = String(snapshots.length - 1);
    slider.value = String(at);
    $(".tc-epoch").textContent = epochLabel(snapshots[at]);
    renderFilters();
    renderDetail();
    renderExamples();
    renderMaps();
  }

  // The values a filter grid shows: the weights, or what training added to them.
  function shown(snap, f) {
    const w = weights(snap, f);
    if (mode === "weights") return w;
    const first = snapshots[0].filters.find(g => g.name === f.name);
    if (!first || first.data.length !== f.data.length) return w;
    const w0 = weights(snapshots[0], first);
    return w.map((v, i) => v - w0[i]);
  }

  const maxAbs = values => values.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1;

  // One filter as a canvas: its input channels side by side, in a square-ish grid.
  function filterCanvas(f, values, vmax, j, cell) {
    const per = f.kh * f.kw;
    const cols = Math.ceil(Math.sqrt(f.shown_in));
    const rows = Math.ceil(f.shown_in / cols);
    const gap = f.shown_in > 1 ? 1 : 0;
    const W = cols * f.kw + (cols - 1) * gap, H = rows * f.kh + (rows - 1) * gap;
    return pixelCanvas(W, H, (x, y) => {
      const cx = Math.floor(x / (f.kw + gap)), cy = Math.floor(y / (f.kh + gap));
      const px = x - cx * (f.kw + gap), py = y - cy * (f.kh + gap);
      const c = cy * cols + cx;
      if (px >= f.kw || py >= f.kh || c >= f.shown_in) return [255, 255, 255];
      const v = values[(j * f.shown_in + c) * per + py * f.kw + px];
      return diverging(v / vmax);
    }, cell);
  }

  function legend(vmax) {
    const bar = pixelCanvas(60, 1, x => diverging((x / 59) * 2 - 1), 1);
    bar.style.height = "8px";
    const el = document.createElement("span");
    el.className = "tc-legend";
    el.append(`−${fmt(vmax)}`, bar, `+${fmt(vmax)}`);
    return el;
  }

  function renderFilters() {
    const snap = snapshots[at];
    const box = $(".tc-filters");
    box.innerHTML = "";
    for (const f of snap.filters) {
      const values = shown(snap, f);
      const vmax = maxAbs(values);
      const cols = Math.ceil(Math.sqrt(f.shown_in));
      const cell = Math.max(2, Math.min(14, Math.floor(44 / (cols * f.kw))));
      const layer = document.createElement("div");
      layer.className = "tc-layer";
      const more = f.shown_out < f.out ? ` (first ${f.shown_out} shown)` : "";
      const moreIn = f.shown_in < f.in ? `, first ${f.shown_in} input channels shown` : "";
      layer.innerHTML = `<div class="tc-layer-head"><b>${esc(f.name)}</b> · ${f.out} filters of ${f.kh}×${f.kw}×${f.in}${more}${moreIn}</div><div class="tc-grid"></div>`;
      layer.querySelector(".tc-layer-head").append(legend(vmax));
      const grid = layer.querySelector(".tc-grid");
      for (let j = 0; j < f.shown_out; j++) {
        const tile = document.createElement("div");
        const on = selected && selected.layer === f.name && selected.filter === j;
        tile.className = "tc-tile" + (on ? " on" : "");
        tile.title = `${f.name}, filter ${j}`;
        tile.append(filterCanvas(f, values, vmax, j, cell));
        tile.addEventListener("click", () => {
          selected = on ? null : { layer: f.name, filter: j };
          renderFilters(); renderDetail(); renderMaps();
        });
        grid.append(tile);
      }
      box.append(layer);
    }
  }

  // The selected filter, large, and the size of its weights over the snapshots.
  function renderDetail() {
    const box = $(".tc-detail");
    const snap = snapshots[at];
    const f = selected && snap.filters.find(g => g.name === selected.layer);
    if (!f) { box.style.display = "none"; return; }
    box.style.display = "block";
    const j = selected.filter;
    const per = f.kh * f.kw;
    const values = shown(snap, f);
    let vmax = 0;
    for (let k = j * f.shown_in * per; k < (j + 1) * f.shown_in * per; k++) vmax = Math.max(vmax, Math.abs(values[k]));
    vmax = vmax || 1;
    const cell = Math.max(4, Math.floor(72 / Math.max(f.kh, f.kw)));
    const used = mapMeta.filter(m => m.source === f.name).map(m => m.name);

    box.innerHTML = `
      <div style="font-weight:600;margin-bottom:4px">${esc(f.name)}, filter ${j} · ${epochLabel(snap)} · ${mode === "weights" ? "weights" : "change since start"}</div>
      <div class="row"><div class="slices"></div><div><canvas class="tc-norm"></canvas></div></div>
      <div class="tc-note">${f.shown_in > 1 ? "One square per input channel: how much this filter weighs each map of the layer before. " : "Red where the filter wants bright pixels, blue where it wants dark ones. "}${used.length ? `Its output is channel ${j} of ${used.map(esc).join(", ")}, outlined below.` : ""}</div>`;
    const slices = box.querySelector(".slices");
    for (let c = 0; c < f.shown_in; c++) {
      const div = document.createElement("div");
      const cv = pixelCanvas(f.kw, f.kh, (x, y) => diverging(values[(j * f.shown_in + c) * per + y * f.kw + x] / vmax), cell);
      cv.style.border = "1px solid #e5e7eb";
      div.append(cv, document.createElement("br"), f.shown_in > 1 ? `in ${c}` : "");
      slices.append(div);
    }
    drawNorm(box.querySelector(".tc-norm"), f.name, j);
  }

  // L2 norm of one filter at every snapshot, and of its change since the start.
  function drawNorm(canvas, name, j) {
    const W = 300, H = 110, pad = { left: 40, right: 10, top: 16, bottom: 22 };
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.width = W + "px"; canvas.style.height = H + "px";
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const first = snapshots[0].filters.find(f => f.name === name);
    const w0 = first && weights(snapshots[0], first);
    const norms = [], changes = [];
    for (const s of snapshots) {
      const f = s.filters.find(g => g.name === name);
      const w = weights(s, f);
      const per = f.kh * f.kw * f.shown_in;
      let a = 0, b = 0;
      for (let k = j * per; k < (j + 1) * per; k++) {
        a += w[k] * w[k];
        if (w0 && w0.length === w.length) b += (w[k] - w0[k]) ** 2;
      }
      norms.push(Math.sqrt(a)); changes.push(Math.sqrt(b));
    }
    const top = Math.max(...norms, ...changes) || 1;
    const pw = W - pad.left - pad.right, ph = H - pad.top - pad.bottom;
    const X = i => pad.left + (snapshots.length > 1 ? (i / (snapshots.length - 1)) * pw : pw / 2);
    const Y = v => pad.top + (1 - v / top) * ph;
    g.font = "10px Inter, system-ui, sans-serif";
    g.fillStyle = "#6b7280"; g.textAlign = "right"; g.textBaseline = "middle";
    g.fillText(fmt(top), pad.left - 4, Y(top)); g.fillText("0", pad.left - 4, Y(0));
    g.strokeStyle = "#e5e7eb"; g.strokeRect(pad.left, pad.top, pw, ph);
    g.strokeStyle = "#9ca3af"; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(X(at), pad.top); g.lineTo(X(at), pad.top + ph); g.stroke();
    g.setLineDash([]);
    for (const [series, color] of [[norms, "#4f46e5"], [changes, "#ea580c"]]) {
      g.strokeStyle = color; g.lineWidth = 1.6; g.beginPath();
      series.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))));
      g.stroke();
    }
    g.textAlign = "left"; g.textBaseline = "top";
    g.fillStyle = "#4f46e5"; g.fillText("size of the weights", pad.left, 2);
    g.fillStyle = "#ea580c"; g.fillText("change since start", pad.left + 110, 2);
    g.fillStyle = "#6b7280"; g.textAlign = "center";
    g.fillText(epochLabel(snapshots[0]), X(0) + 14, pad.top + ph + 6);
    g.fillText(epochLabel(snapshots[snapshots.length - 1]), X(snapshots.length - 1) - 20, pad.top + ph + 6);
  }

  function renderExamples() {
    const box = $(".tc-examples");
    box.innerHTML = "";
    data.indices.forEach((index, i) => {
      const b = document.createElement("button");
      b.className = (i === example ? "on" : "") + (images ? "" : " text");
      b.title = `row ${index}` + (data.labels ? ` · class ${className(data.labels[i])}` : "");
      if (images) b.append(images.element(i, Math.max(1, Math.round(28 / Math.max(images.w, images.h)))));
      else b.textContent = `row ${index}`;
      b.addEventListener("click", () => { example = i; renderExamples(); ask(0); renderMaps(); });
      box.append(b);
    });
  }

  function renderMaps() {
    const input = $(".tc-input"), box = $(".tc-maps");
    const snap = snapshots[at];
    const current = maps && maps.example === example && maps.key === snap.key;
    input.innerHTML = "";
    if (images) {
      const scale = Math.max(1, Math.floor(112 / Math.max(images.w, images.h)));
      input.append(images.element(example, scale));
    }
    const probs = document.createElement("div");
    probs.className = "tc-probs";
    const label = data.labels ? data.labels[example] : null;
    let head = `<div style="font-weight:600">row ${data.indices[example]}${label != null ? ` · class ${esc(className(label))}` : ""}</div>`;
    if (current && maps.probs) {
      const order = maps.probs.map((p, k) => [p, k]).sort((a, b) => b[0] - a[0]).slice(0, 4);
      head += `<div class="tc-sub" style="display:block">prediction at ${esc(epochLabel(snap))}:</div>`;
      head += order.map(([p, k]) => `<div><span>${esc(className(k))}</span><i class="${k === label ? "true" : ""}" style="width:${Math.max(1, p * 120)}px"></i>${(p * 100).toFixed(1)}%</div>`).join("");
    }
    probs.innerHTML = head;
    input.append(probs);

    box.innerHTML = "";
    if (!maps) { box.innerHTML = `<div class="tc-wait">Computing the maps…</div>`; return; }
    if (!current) box.innerHTML = `<div class="tc-wait">Computing…</div>`;
    for (const m of maps.layers) {
      const meta = mapMeta.find(x => x.name === m.name) || {};
      const px = bytes(m.data);
      const signed = m.lo < 0;
      const per = m.h * m.w;
      const scale = Math.max(1, Math.floor(60 / Math.max(m.h, m.w)));
      const layer = document.createElement("div");
      layer.className = "tc-layer";
      const from = meta.source && meta.source !== m.name ? ` (from ${esc(meta.source)})` : "";
      const more = m.shown < m.channels ? `, first ${m.shown} shown` : "";
      layer.innerHTML = `<div class="tc-layer-head"><b>${esc(m.name)}</b>${from} · ${m.channels} maps of ${m.h}×${m.w}${more} · values ${fmt(m.lo)} to ${fmt(m.hi)}</div><div class="tc-grid"></div>`;
      const grid = layer.querySelector(".tc-grid");
      for (let c = 0; c < m.shown; c++) {
        const tile = document.createElement("div");
        const on = selected && meta.source === selected.layer && selected.filter === c;
        tile.className = "tc-tile" + (on ? " on" : "");
        tile.title = `${m.name}, channel ${c}`;
        tile.append(pixelCanvas(m.w, m.h, (x, y) => {
          const t = px[c * per + y * m.w + x] / 255;
          return signed ? diverging(t * 2 - 1) : heat(t);
        }, scale));
        const tag = document.createElement("span");
        tag.textContent = c;
        tile.append(tag);
        if (meta.source) {
          tile.style.cursor = "pointer";
          tile.addEventListener("click", () => {
            selected = on ? null : { layer: meta.source, filter: c };
            renderFilters(); renderDetail(); renderMaps();
          });
        }
        grid.append(tile);
      }
      box.append(layer);
    }
    if (!current) box.style.opacity = "0.55"; else box.style.opacity = "1";
  }

  // Asks the server for the maps of the current example at the current snapshot.
  function ask(delay = 120) {
    if (!snapshots.length) return;
    clearTimeout(askTimer);
    askTimer = setTimeout(() => {
      const key = snapshots[at].key;
      const id = `${example}/${key}`;
      if (id === asked) return;
      asked = id;
      ctx.pushEvent("maps", { example, key });
    }, delay);
  }

  slider.addEventListener("input", () => {
    at = Number(slider.value);
    follow = at === snapshots.length - 1;
    $(".tc-follow").checked = follow;
    render();
    ask();
  });
  $(".tc-follow").addEventListener("change", e => {
    follow = e.target.checked;
    if (follow) { at = snapshots.length - 1; render(); ask(0); }
  });
  ctx.root.querySelectorAll("input[name=tc-mode]").forEach(r =>
    r.addEventListener("change", () => { mode = r.value; renderFilters(); renderDetail(); }));

  render();
  ask(0);

  ctx.handleEvent("reset", () => {
    snapshots = []; at = 0; maps = null; asked = null; decoded.clear();
    render();
  });

  ctx.handleEvent("snapshots", ({ added, kept }) => {
    const key = snapshots[at] && snapshots[at].key;
    addSnapshots(added);
    const keep = new Set(kept);
    snapshots = snapshots.filter(s => keep.has(s.key));
    for (const id of [...decoded.keys()]) if (!keep.has(Number(id.split("/")[0]))) decoded.delete(id);
    if (follow || key == null) at = snapshots.length - 1;
    else {
      const i = snapshots.findIndex(s => s.key >= key);
      at = i < 0 ? snapshots.length - 1 : i;
    }
    render();
    ask(follow ? 300 : 0);
  });

  ctx.handleEvent("maps", payload => {
    maps = payload;
    renderMaps();
  });

  ctx.handleEvent("error", ({ message }) => showError(message));
}

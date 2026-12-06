// Widget for TrainViz.Kino.Attention: a grid of attention maps (layers × heads, plus the
// mean of the heads and the rollout) and one map large, as a matrix with the tokens on
// its axes or as lines from each query token to the keys it attends to.

import { bytes, pixelCanvas } from "./image.js";

const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// t in [0, 1] → white to deep blue.
function blue(t) {
  t = Math.max(0, Math.min(1, t));
  const e = Math.pow(t, 0.75);
  return [255 + (23 - 255) * e, 255 + (37 - 255) * e, 255 + (84 - 255) * e].map(Math.round);
}

export function init(ctx, state) {
  ctx.root.innerHTML = `
    <style>
      .ta [hidden] { display: none !important; }
      .ta { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .ta-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .ta-title { font-weight: 600; font-size: 15px; }
      .ta-status { color: #6b7280; }
      .ta-tools { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 8px 0 8px; }
      .ta-seg { display: inline-flex; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; flex-wrap: wrap; }
      .ta-seg button { border: 0; background: white; padding: 3px 10px; font: inherit; cursor: pointer; color: #374151; }
      .ta-seg button + button { border-left: 1px solid #e5e7eb; }
      .ta-seg button.on { background: #eef2ff; color: #4338ca; font-weight: 600; }
      .ta-slider { display: flex; align-items: center; gap: 8px; }
      .ta-slider input { width: 220px; }
      .ta-label { color: #6b7280; }
      .ta-body { display: flex; gap: 24px; align-items: flex-start; flex-wrap: wrap; }
      .ta-grid { display: grid; gap: 4px; align-items: center; }
      .ta-grid .h { color: #6b7280; font-size: 11px; text-align: center; }
      .ta-grid .r { color: #6b7280; font-size: 11px; text-align: right; padding-right: 4px; white-space: nowrap; }
      .ta-grid canvas { display: block; border: 2px solid transparent; border-radius: 3px; cursor: pointer; box-shadow: 0 0 0 1px #e5e7eb; }
      .ta-grid canvas.on { border-color: #4338ca; }
      .ta-grid canvas:hover { border-color: #a5b4fc; }
      .ta-detail { position: relative; }
      .ta-dhead { display: flex; gap: 12px; align-items: baseline; margin-bottom: 6px; flex-wrap: wrap; }
      .ta-dtitle { font-weight: 600; }
      .ta-detail canvas { display: block; }
      .ta-tip { position: absolute; pointer-events: none; background: rgba(17,24,39,.92); color: white; padding: 4px 8px; border-radius: 5px; font-size: 12px; white-space: nowrap; display: none; }
      .ta-empty { color: #6b7280; padding: 40px 0; text-align: center; border: 1px dashed #d1d5db; border-radius: 8px; }
      .ta-error { color: #991b1b; padding: 8px 12px; border: 1px solid #fecaca; background: #fef2f2; border-radius: 8px; margin: 6px 0; }
      .ta-note { color: #6b7280; font-size: 12px; margin-top: 8px; line-height: 1.45; max-width: 760px; }
    </style>
    <div class="ta">
      <div class="ta-top"><span class="ta-title">Attention</span><span class="ta-status"></span></div>
      <div class="ta-tools">
        <span class="ta-seg ta-examples"></span>
        <span class="ta-slider" hidden><span class="ta-label">epoch</span><input type="range" min="0" value="0" step="1"><span class="ta-epoch"></span></span>
        <span class="ta-seg ta-scale"><button data-s="map">Each map to its max</button><button data-s="abs">0 to 1</button></span>
      </div>
      <div class="ta-error" hidden></div>
      <div class="ta-empty" hidden></div>
      <div class="ta-body">
        <div class="ta-grid"></div>
        <div class="ta-detail">
          <div class="ta-dhead"><span class="ta-dtitle"></span><span class="ta-seg ta-view"><button data-v="matrix">Matrix</button><button data-v="lines">Lines</button></span></div>
          <canvas></canvas><div class="ta-tip"></div>
        </div>
      </div>
      <div class="ta-note"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const canvas = $(".ta-detail canvas");
  const tip = $(".ta-tip");
  const slider = $(".ta-slider input");

  const tokens = state.tokens;
  let epochs = state.epochs;
  let example = 0;
  let follow = true; // the slider stays on the newest epoch
  let maps = null; // the last answer of the server
  let sel = { layer: 0, head: 0 }; // head "mean" or layer "rollout" too
  let scale = "map";
  let view = "matrix";
  let busy = false, stale = false, timer = null;
  let geometry = null;

  // Examples.
  if (tokens && tokens.length > 1) {
    $(".ta-examples").innerHTML = tokens.map((t, i) => {
      const text = t.slice(0, 6).join(" ") + (t.length > 6 ? " …" : "");
      return `<button data-i="${i}" title="${esc(t.join(" "))}">${esc(text)}</button>`;
    }).join("");
    $(".ta-examples").addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b) return;
      example = +b.dataset.i;
      request();
    });
  } else {
    $(".ta-examples").hidden = true;
  }

  ctx.root.querySelectorAll(".ta-scale button").forEach(b =>
    b.addEventListener("click", () => { scale = b.dataset.s; draw(); }));
  ctx.root.querySelectorAll(".ta-view button").forEach(b =>
    b.addEventListener("click", () => { view = b.dataset.v; draw(); }));

  slider.addEventListener("input", () => {
    follow = +slider.value === epochs.length - 1;
    $(".ta-epoch").textContent = epochLabel(+slider.value);
    clearTimeout(timer);
    timer = setTimeout(request, 120);
  });

  canvas.addEventListener("mousemove", hover);
  canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; if (view === "lines" && geometry && geometry.hi != null) { geometry.hi = null; drawDetail(); } });

  const epochLabel = i => (epochs[i] && epochs[i].epoch != null ? String(epochs[i].epoch) : state.live ? "start" : "");

  function request() {
    if (!epochs.length) return;
    if (busy) { stale = true; return; }
    busy = true;
    const i = Math.min(+slider.value, epochs.length - 1);
    ctx.pushEvent("view", { example, key: epochs[i].key });
  }

  function syncSlider() {
    const live = state.live && epochs.length > 0;
    $(".ta-slider").hidden = !live;
    slider.max = Math.max(0, epochs.length - 1);
    if (follow) slider.value = slider.max;
    $(".ta-epoch").textContent = epochLabel(+slider.value);
  }

  // The selected map: { data (Uint8Array), max, q, k, title }.
  function current() {
    if (!maps) return null;
    const { q, k } = maps;
    if (sel.layer === "rollout" && maps.rollout) return { ...maps.rollout, q, k, title: "Rollout through the layers" };
    const l = Math.min(sel.layer === "rollout" ? 0 : sel.layer, maps.layers - 1);
    if (sel.head === "mean") return { ...maps.means[l], q, k, title: `Layer ${l + 1} · mean of the heads` };
    const h = Math.min(sel.head, maps.heads - 1);
    return { ...maps.maps[l][h], q, k, title: `Layer ${l + 1} · head ${h + 1}` };
  }

  const decoded = new WeakMap();
  function values(m) {
    if (!decoded.has(m)) decoded.set(m, bytes(m.data));
    return decoded.get(m);
  }
  // The weight at (i, j), and its color value under the chosen scale.
  const weight = (m, px, i, j) => (px[i * m.k + j] / 255) * m.max;
  const shade = (m, px, i, j) => (scale === "map" ? px[i * m.k + j] / 255 : weight(m, px, i, j));

  function thumb(m, size) {
    const px = values(m);
    const c = pixelCanvas(m.k, m.q, (x, y) => blue(shade(m, px, y, x)));
    const s = size / Math.max(m.q, m.k);
    c.style.width = `${Math.round(m.k * s)}px`;
    c.style.height = `${Math.round(m.q * s)}px`;
    c.style.imageRendering = "pixelated";
    return c;
  }

  function draw() {
    ctx.root.querySelectorAll(".ta-scale button").forEach(b => b.classList.toggle("on", b.dataset.s === scale));
    ctx.root.querySelectorAll(".ta-view button").forEach(b => b.classList.toggle("on", b.dataset.v === view));
    ctx.root.querySelectorAll(".ta-examples button").forEach(b => b.classList.toggle("on", +b.dataset.i === example));
    syncSlider();

    if (!maps) {
      $(".ta-body").hidden = true;
      $(".ta-empty").hidden = false;
      $(".ta-empty").textContent = state.live && !epochs.length ? "Waiting for the first epoch…" : "Loading…";
      $(".ta-status").textContent = "";
      return;
    }
    $(".ta-body").hidden = false;
    $(".ta-empty").hidden = true;
    const { layers, heads, q } = maps;
    $(".ta-status").textContent = `${layers} layer${layers > 1 ? "s" : ""} × ${heads} head${heads > 1 ? "s" : ""} · ${q} tokens`;

    // The grid.
    const grid = $(".ta-grid");
    const size = Math.max(36, Math.min(88, Math.floor(560 / (heads + 1.6))));
    grid.style.gridTemplateColumns = `auto repeat(${heads + 1}, ${size + 4}px)`;
    grid.innerHTML = `<span></span>` +
      Array.from({ length: heads }, (_, h) => `<span class="h">head ${h + 1}</span>`).join("") +
      `<span class="h">mean</span>`;
    const cell = (m, layer, head) => {
      const c = thumb(m, size);
      if (sel.layer === layer && sel.head === head) c.classList.add("on");
      c.addEventListener("click", () => { sel = { layer, head }; draw(); });
      return c;
    };
    for (let l = 0; l < layers; l++) {
      const label = document.createElement("span");
      label.className = "r"; label.textContent = `layer ${l + 1}`;
      grid.append(label);
      for (let h = 0; h < heads; h++) grid.append(cell(maps.maps[l][h], l, h));
      grid.append(cell(maps.means[l], l, "mean"));
    }
    if (maps.rollout && layers > 1) {
      const label = document.createElement("span");
      label.className = "r"; label.textContent = "rollout";
      grid.append(label);
      grid.append(cell(maps.rollout, "rollout", "rollout"));
    }

    drawDetail();
    $(".ta-note").textContent =
      "Rows are queries (the token that is looking), columns are keys (the tokens it looks at); every row adds up to 1. " +
      (scale === "map" ? "Each map is scaled to its own largest weight (the lines always show the weight itself). " : "The color is the weight itself, from 0 to 1. ") +
      "The rollout multiplies the layers (heads averaged, plus the residual connection): a rough idea of which input tokens each position draws on in the end.";
  }

  const qLabel = i => (tokens && tokens[example] && tokens[example][i] != null ? tokens[example][i] : String(i));
  const kLabel = j => (state.keys && state.keys[j] != null ? state.keys[j] : qLabel(j));

  function drawDetail() {
    const m = current();
    if (!m) return;
    $(".ta-dtitle").textContent = m.title;
    const px = values(m);
    const g0 = canvas.getContext("2d");
    g0.font = "12px Inter, system-ui, sans-serif";
    const widest = n => Math.min(140, Math.max(16, ...Array.from({ length: n }, (_, i) => g0.measureText(n === m.q ? qLabel(i) : kLabel(i)).width)));
    const dpr = window.devicePixelRatio || 1;
    let width, height;

    if (view === "matrix") {
      const cellSize = Math.max(8, Math.min(30, Math.floor(420 / Math.max(m.q, m.k))));
      const left = widest(m.q) + 10, top = widest(m.k) + 10;
      width = left + m.k * cellSize + 4; height = top + m.q * cellSize + 4;
      setSize(width, height, dpr);
      const g = canvas.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, width, height);
      for (let i = 0; i < m.q; i++) for (let j = 0; j < m.k; j++) {
        const [r, gg, b] = blue(shade(m, px, i, j));
        g.fillStyle = `rgb(${r},${gg},${b})`;
        g.fillRect(left + j * cellSize, top + i * cellSize, cellSize, cellSize);
      }
      g.strokeStyle = "#e5e7eb"; g.strokeRect(left - 0.5, top - 0.5, m.k * cellSize + 1, m.q * cellSize + 1);
      g.font = `${Math.min(12, cellSize)}px Inter, system-ui, sans-serif`;
      g.fillStyle = "#374151";
      if (cellSize >= 9) {
        g.textAlign = "right"; g.textBaseline = "middle";
        for (let i = 0; i < m.q; i++) g.fillText(clip(g, qLabel(i), left - 10), left - 6, top + (i + 0.5) * cellSize);
        g.save();
        g.textAlign = "left";
        for (let j = 0; j < m.k; j++) {
          g.save();
          g.translate(left + (j + 0.5) * cellSize, top - 6);
          g.rotate(-Math.PI / 2);
          g.fillText(clip(g, kLabel(j), top - 10), 0, 0);
          g.restore();
        }
        g.restore();
      }
      geometry = { kind: "matrix", left, top, cellSize, m, px };
    } else {
      const row = Math.max(14, Math.min(22, Math.floor(480 / Math.max(m.q, m.k))));
      const lw = widest(m.q) + 8, rw = widest(m.k) + 8, gap = 200;
      width = lw + gap + rw; height = Math.max(m.q, m.k) * row + 8;
      setSize(width, height, dpr);
      const hi = geometry && geometry.kind === "lines" ? geometry.hi : null;
      geometry = { kind: "lines", lw, gap, row, m, px, hi };
      const g = canvas.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, width, height);
      const y = i => 4 + (i + 0.5) * row;
      for (let i = 0; i < m.q; i++) {
        if (hi != null && i !== hi) continue;
        for (let j = 0; j < m.k; j++) {
          // Lines always show the weight itself: scaled to the map's maximum, a nearly
          // uniform map would draw every line at full strength.
          const v = weight(m, px, i, j);
          if (v < 0.01) continue;
          g.strokeStyle = `rgba(37,99,235,${Math.min(1, Math.sqrt(v) * (hi != null ? 1 : 0.85))})`;
          g.lineWidth = 0.5 + 3 * v;
          g.beginPath(); g.moveTo(lw, y(i)); g.lineTo(lw + gap, y(j)); g.stroke();
        }
      }
      g.font = "12px Inter, system-ui, sans-serif"; g.textBaseline = "middle";
      for (let i = 0; i < m.q; i++) {
        g.fillStyle = hi === i ? "#4338ca" : "#374151";
        g.textAlign = "right"; g.fillText(clip(g, qLabel(i), lw - 8), lw - 6, y(i));
      }
      g.fillStyle = "#374151";
      for (let j = 0; j < m.k; j++) { g.textAlign = "left"; g.fillText(clip(g, kLabel(j), rw - 8), lw + gap + 6, y(j)); }
    }
  }

  function setSize(w, h, dpr) {
    canvas.width = Math.ceil(w * dpr); canvas.height = Math.ceil(h * dpr);
    canvas.style.width = `${Math.ceil(w)}px`; canvas.style.height = `${Math.ceil(h)}px`;
  }

  function hover(e) {
    if (!geometry) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const { m, px } = geometry;
    if (geometry.kind === "matrix") {
      const { left, top, cellSize } = geometry;
      const j = Math.floor((x - left) / cellSize), i = Math.floor((y - top) / cellSize);
      if (i < 0 || j < 0 || i >= m.q || j >= m.k) { tip.style.display = "none"; return; }
      tip.innerHTML = `<b>${esc(qLabel(i))}</b> (${i}) → <b>${esc(kLabel(j))}</b> (${j}): ${weight(m, px, i, j).toFixed(3)}`;
    } else {
      const i = Math.floor((y - 4) / geometry.row);
      const onLeft = x < geometry.lw + 20;
      const hi = onLeft && i >= 0 && i < m.q ? i : null;
      if (hi !== geometry.hi) { geometry.hi = hi; drawDetail(); }
      if (hi == null) { tip.style.display = "none"; return; }
      const top = Array.from({ length: m.k }, (_, j) => [j, weight(m, px, hi, j)]).sort((a, b) => b[1] - a[1]).slice(0, 3);
      tip.innerHTML = `<b>${esc(qLabel(hi))}</b> (${hi}) looks at ` + top.map(([j, v]) => `${esc(kLabel(j))} (${j}) ${v.toFixed(2)}`).join(", ");
    }
    tip.style.display = "block";
    tip.style.left = Math.min(x + 14, canvas.clientWidth - tip.offsetWidth - 4) + "px";
    tip.style.top = y + 14 + "px";
  }

  function clip(g, text, w) {
    text = String(text);
    if (g.measureText(text).width <= w) return text;
    while (text.length > 1 && g.measureText(text + "…").width > w) text = text.slice(0, -1);
    return text + "…";
  }

  draw();
  request();

  ctx.handleEvent("epochs", next => {
    if (next.reset) { follow = true; maps = null; }
    epochs = next.epochs;
    syncSlider();
    if (follow) request(); else draw();
  });
  ctx.handleEvent("maps", answer => {
    busy = false;
    // Every map carries its shape, for drawing and hovering.
    const shape = m => { if (m) { m.q = answer.q; m.k = answer.k; } };
    answer.maps.forEach(row => row.forEach(shape));
    answer.means.forEach(shape);
    shape(answer.rollout);
    maps = answer;
    $(".ta-error").hidden = true;
    draw();
    if (stale) { stale = false; request(); }
  });
  ctx.handleEvent("error", ({ message }) => {
    busy = false;
    const el = $(".ta-error"); el.hidden = false; el.textContent = message;
    if (stale) { stale = false; request(); }
  });
}

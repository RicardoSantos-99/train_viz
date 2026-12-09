// Widget for Tycho.Kino.GradientFlow: a heatmap of layers (rows, input side at the
// top) by epochs (columns), colored by the log of the gradient norm or of the relative
// weight update.

import { heat } from "./image.js";
import { sizeCanvas, esc, mount } from "./ui.js";

const sci = v => (v === 0 ? "0" : Math.abs(v) >= 0.01 && Math.abs(v) < 1000 ? v.toPrecision(3) : v.toExponential(2));
const VANISHING = 1e-7;

const MEASURES = {
  gradient: {
    label: "Gradient norm",
    tip: "‖∂loss/∂W‖",
    note: "The norm of each layer's loss gradient on the fixed sample. Rows that fade toward the top are vanishing gradients: those layers barely learn. Rows that get darker epoch after epoch are exploding; crossed cells are NaN or infinite.",
    empty: "No gradients yet: pass gradients: {x, y} to Tycho.Axon.attach/2.",
  },
  update: {
    label: "Update ratio",
    tip: "‖ΔW‖ / ‖W‖",
    note: "How much each layer's weights changed in the epoch, relative to their size (averaged over the epochs in between when the widget skipped some to keep up with the training). A row far lighter than the rest is a layer that stopped learning; a row far darker is being thrown around.",
    empty: "The update ratio starts at the second epoch (or the first, when the run sends its starting weights).",
  },
};

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .tf [hidden] { display: none !important; }
      .tf-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .tf-title { font-weight: 600; font-size: 15px; }
      .tf-status { color: #666666; }
      .tf-tools { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 8px 0 6px; }
      .tf-stage { position: relative; }
      .tf-stage canvas { display: block; }
      .tf-tip { display: none; line-height: 1.5; }
      .tf-empty { color: #666666; padding: 40px 0; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
      .tf-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; }
      .tf-note { color: #666666; font-size: 12px; margin-top: 6px; line-height: 1.45; max-width: 760px; }
    </style>
    <div class="tf">
      <div class="tf-top"><span class="tf-title">Gradient flow</span><span class="tf-status"></span></div>
      <div class="tf-tools">
        <span class="tf-seg tv-seg">${Object.entries(MEASURES).map(([k, m]) => `<button data-m="${k}">${m.label}</button>`).join("")}</span>
      </div>
      <div class="tf-error" hidden></div>
      <div class="tf-stage"><canvas></canvas><div class="tf-tip tv-tip"></div></div>
      <div class="tf-empty" hidden></div>
      <div class="tf-note"></div>
    </div>`);
  const canvas = $("canvas");
  const tip = $(".tf-tip");
  let rows = state.rows;
  let columns = state.columns;
  let measure = null; // chosen by the user; null follows the data
  let layout = null;
  let pending = false;

  ctx.root.querySelectorAll(".tf-seg button").forEach(b =>
    b.addEventListener("click", () => { measure = b.dataset.m; draw(); }));

  canvas.addEventListener("mousemove", e => hover(e));
  canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; });

  const has = m => columns.some(c => c[m] && c[m].some(v => v != null));
  const current = () => measure || (has("gradient") || !has("update") ? "gradient" : "update");

  function schedule() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; draw(); });
  }

  function draw() {
    const m = current();
    ctx.root.querySelectorAll(".tf-seg button").forEach(b => {
      b.classList.toggle("on", b.dataset.m === m);
      b.disabled = !has(b.dataset.m) && b.dataset.m !== m;
    });
    const epochs = columns.length;
    $(".tf-status").textContent = rows.length
      ? `${rows.length} ${rows.some(r => r.members > 1) ? "rows (blocks of layers)" : "layers"} · ${epochs} epoch${epochs === 1 ? "" : "s"}`
      : "waiting for training…";
    $(".tf-note").textContent = rows.length ? MEASURES[m].note : "";

    if (!rows.length || !has(m)) {
      $(".tf-stage").hidden = true;
      $(".tf-empty").hidden = false;
      $(".tf-empty").textContent = rows.length ? MEASURES[m].empty : "Waiting for the first epoch…";
      layout = null;
      return;
    }
    $(".tf-stage").hidden = false;
    $(".tf-empty").hidden = true;
    render(m);
  }

  function render(m) {
    const g0 = canvas.getContext("2d");
    g0.font = "12px Inter, system-ui, sans-serif";
    const labelW = Math.min(220, Math.max(60, ...rows.map(r => g0.measureText(label(r)).width))) + 12;
    const legendW = 70;
    const total = Math.max(420, Math.min(1000, (ctx.root.clientWidth || 760) - 4));
    const n = columns.length;
    const cellW = Math.max(1, Math.min(72, (total - labelW - legendW - 10) / n));
    const cellH = rows.length > 24 ? 12 : rows.length > 8 ? 20 : 30;
    const top = 6, plotH = rows.length * cellH;
    const width = Math.ceil(labelW + n * cellW + 10 + legendW);
    const height = top + plotH + 22;

    // The color scale: log10 over the finite, positive values.
    let lo = Infinity, hi = -Infinity;
    for (const c of columns) for (const v of c[m] || []) {
      if (typeof v === "number" && v > 0) { const l = Math.log10(v); if (l < lo) lo = l; if (l > hi) hi = l; }
    }
    if (!isFinite(lo)) { lo = -1; hi = 0; }
    if (hi - lo < 1e-6) { lo -= 0.5; hi += 0.5; }
    const t = v => (Math.log10(v) - lo) / (hi - lo);

    const g = sizeCanvas(canvas, width, height);
    g.clearRect(0, 0, width, height);
    g.font = "12px Inter, system-ui, sans-serif";
    g.textBaseline = "middle";

    rows.forEach((r, i) => {
      const y = top + i * cellH;
      const last = lastValue(m, i);
      g.fillStyle = typeof last === "number" && last < VANISHING ? "#a86500" : last === "nan" ? "#d23637" : "#3d3d42";
      g.textAlign = "right";
      g.fillText(clip(g, label(r), labelW - 12), labelW - 8, y + cellH / 2);
    });

    columns.forEach((c, j) => {
      const x = labelW + j * cellW;
      rows.forEach((_, i) => {
        const y = top + i * cellH;
        const v = c[m] ? c[m][i] : null;
        if (v === "nan") {
          g.fillStyle = "#f2f2f4"; g.fillRect(x, y, cellW, cellH);
          g.strokeStyle = "#d23637"; g.lineWidth = 1.2;
          g.beginPath(); g.moveTo(x + 1, y + 1); g.lineTo(x + cellW - 1, y + cellH - 1);
          g.moveTo(x + cellW - 1, y + 1); g.lineTo(x + 1, y + cellH - 1); g.stroke();
        } else if (typeof v === "number") {
          const [R, G, B] = heat(v > 0 ? t(v) : 0);
          g.fillStyle = `rgb(${R},${G},${B})`;
          g.fillRect(x, y, Math.ceil(cellW), cellH);
        } else {
          g.fillStyle = "#f7f7f8"; g.fillRect(x, y, Math.ceil(cellW), cellH);
        }
      });
    });
    // A hairline of the surface between the cells, so each one reads as one value.
    g.strokeStyle = "white"; g.lineWidth = 1;
    g.beginPath();
    if (cellH >= 12) for (let i = 1; i < rows.length; i++) { const y = top + i * cellH + 0.5; g.moveTo(labelW, y); g.lineTo(labelW + n * cellW, y); }
    if (cellW >= 10) for (let j = 1; j < n; j++) { const x = Math.round(labelW + j * cellW) + 0.5; g.moveTo(x, top); g.lineTo(x, top + plotH); }
    g.stroke();

    g.fillStyle = "#666666"; g.textAlign = "center"; g.textBaseline = "top";
    const every = Math.max(1, Math.ceil(46 / cellW));
    for (let j = 0; j < n; j += every) {
      g.fillText(String(columns[j].epoch ?? j), labelW + (j + 0.5) * cellW, top + plotH + 4);
    }
    g.textAlign = "right";
    g.fillText("epoch", labelW - 8, top + plotH + 4);

    // Legend: the ramp with powers of ten.
    const lx = labelW + n * cellW + 18, lh = Math.max(60, plotH);
    for (let k = 0; k < lh; k++) {
      const [R, G, B] = heat(1 - k / lh);
      g.fillStyle = `rgb(${R},${G},${B})`; g.fillRect(lx, top + k, 12, 1);
    }
    g.fillStyle = "#666666"; g.textBaseline = "middle"; g.textAlign = "left";
    const step = Math.max(1, Math.ceil((hi - lo) / 6));
    for (let p = Math.ceil(lo); p <= hi; p += step) {
      const y = top + (1 - (p - lo) / (hi - lo)) * lh;
      g.fillText(p >= -3 && p <= 3 ? String(+(10 ** p).toPrecision(1)) : `1e${p}`, lx + 16, y);
    }
    if (Math.ceil(lo) > hi) {
      g.fillText(sci(10 ** hi), lx + 16, top + 4);
      g.fillText(sci(10 ** lo), lx + 16, top + lh - 4);
    }

    layout = { m, labelW, cellW, cellH, top, n };
  }

  function hover(e) {
    if (!layout) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const j = Math.floor((x - layout.labelW) / layout.cellW);
    const i = Math.floor((y - layout.top) / layout.cellH);
    if (j < 0 || j >= layout.n || i < 0 || i >= rows.length) { tip.style.display = "none"; return; }
    const c = columns[j], m = layout.m;
    const v = c[m] ? c[m][i] : null;
    const first = columns.map(col => col[m] && col[m][i]).find(u => typeof u === "number" && u > 0);
    let text = v === "nan" ? "NaN or infinite" : typeof v === "number" ? `${MEASURES[m].tip} = ${sci(v)}` : "no value";
    if (typeof v === "number" && first && j > 0) text += ` · ${sci(v / first)}× the first epoch`;
    if (typeof v === "number" && v < VANISHING && m === "gradient") text += " · vanishing";
    const r = rows[i];
    tip.innerHTML = `<b>${esc(r.name)}</b>${r.members > 1 ? ` (${r.members} layers)` : ""} · epoch ${esc(c.epoch ?? j)}<br>${esc(text)}`;
    tip.style.display = "block";
    tip.style.left = Math.min(x + 14, canvas.clientWidth - tip.offsetWidth - 4) + "px";
    tip.style.top = y + 14 + "px";
  }

  function lastValue(m, i) {
    for (let j = columns.length - 1; j >= 0; j--) {
      const v = columns[j][m] && columns[j][m][i];
      if (v != null) return v;
    }
    return null;
  }

  const label = r => (r.members > 1 ? `${r.name} (${r.members})` : r.name);

  function clip(g, text, w) {
    if (g.measureText(text).width <= w) return text;
    while (text.length > 1 && g.measureText("…" + text).width > w) text = text.slice(1);
    return "…" + text;
  }

  draw();

  ctx.handleEvent("reset", next => { rows = next.rows; columns = next.columns; $(".tf-error").hidden = true; draw(); });
  ctx.handleEvent("column", c => { columns.push(c); schedule(); });
  ctx.handleEvent("error", ({ message }) => { const el = $(".tf-error"); el.hidden = false; el.textContent = message; });
}

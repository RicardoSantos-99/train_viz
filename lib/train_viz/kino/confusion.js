// Widget for TrainViz.Kino.Confusion: confusion matrix per epoch, per-class metrics
// and the examples in each cell (most confident errors first).

import { pushThinned } from "./network.js";
import { createImages } from "./image.js";

const MAX_LIST = 25;
const MAX_GALLERY = 60;

export function init(ctx, payload) {
  const opts = payload.opts;
  const history = payload.history;
  const MAX_HISTORY = opts.max_history || 500;
  const X = opts.samples, Y = opts.labels;
  const images = createImages(opts.images);
  // Predictions come from the server: the number of classes is the width of the
  // probabilities (2 for a single sigmoid output).
  let K = 2, classes = [];
  function setClasses(k) {
    K = Math.max(k, ...Y.map(c => c + 1));
    classes = Array.from({ length: K }, (_, i) => (opts.classes && opts.classes[i]) ?? (K === 2 ? String(i) : `class ${i}`));
  }
  setClasses(history.length ? history[0].probs[0].length : 2);
  const inputName = i => (opts.inputs && opts.inputs[i]) || `x${i + 1}`;

  let index = history.length - 1;
  let live = true;
  let selected = null; // [actual, predicted]
  let picked = null; // the example picked here or in a linked widget (its row)
  let pickNote = "";

  ctx.root.innerHTML = `
    <style>
      .tc { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .tc-top { display: flex; gap: 12px; align-items: baseline; margin-bottom: 8px; flex-wrap: wrap; }
      .tc-title { font-weight: 600; font-size: 15px; }
      .tc-info { color: #6b7280; font-variant-numeric: tabular-nums; }
      .tc-body { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }
      table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .tc-mat td, .tc-mat th { padding: 0; }
      .tc-mat th { font-weight: 500; color: #4b5563; font-size: 12px; padding: 3px 6px; }
      .tc-mat th.tc-row-head { text-align: right; }
      .tc-cell { width: 70px; height: 52px; text-align: center; cursor: pointer; border: 2px solid white; border-radius: 6px; }
      .tc-cell:hover { border-color: #111827; }
      .tc-cell.sel { border-color: #111827; box-shadow: inset 0 0 0 1px #111827; }
      .tc-cell b { display: block; font-size: 15px; }
      .tc-cell small { opacity: .8; }
      .tc-axis { color: #6b7280; font-size: 12px; }
      .tc-met td, .tc-met th { padding: 3px 8px; text-align: right; border-bottom: 1px solid #f3f4f6; }
      .tc-met th { color: #6b7280; font-weight: 500; }
      .tc-met td:first-child, .tc-met th:first-child { text-align: left; }
      .tc-list { margin-top: 12px; max-height: 320px; overflow: auto; }
      .tc-list table { font-size: 12px; }
      .tc-list td, .tc-list th { padding: 3px 8px; text-align: right; border-bottom: 1px solid #f3f4f6; }
      .tc-list th { color: #6b7280; font-weight: 500; position: sticky; top: 0; background: white; }
      .tc-hint { color: #9ca3af; }
      .tc-row { display: flex; gap: 8px; align-items: center; margin-top: 10px; }
      .tc-epochs { flex: 1; }
      .tc-ex { cursor: pointer; }
      .tc-ex.picked img { outline: 2px solid #4338ca; outline-offset: 1px; }
      .tc-list tr.tc-ex:hover { background: #f9fafb; }
      .tc-list tr.picked { background: #eef2ff; }
      .tc-pick { color: #4338ca; }
    </style>
    <div class="tc">
      <div class="tc-top"><span class="tc-title">Confusion matrix</span><span class="tc-info tc-epoch"></span><span class="tc-info tc-acc"></span><span class="tc-pick"></span></div>
      <div class="tc-body">
        <div>
          <div class="tc-axis" style="margin-left:90px">predicted by the network →</div>
          <table class="tc-mat"></table>
          <div class="tc-axis">↑ actual class (rows) · % of the row</div>
        </div>
        <div><table class="tc-met"></table></div>
      </div>
      <div class="tc-list"><span class="tc-hint">click a cell to see its examples</span></div>
      <div class="tc-row">
        <span>epoch</span>
        <input type="range" class="tc-epochs" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="tc-live" checked> live</label>
      </div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const mat = $(".tc-mat"), met = $(".tc-met"), list = $(".tc-list");
  const slider = $(".tc-epochs"), liveBox = $(".tc-live");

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
    if (!history.length) setClasses(snap.probs[0].length);
    if (pushThinned(history, snap, MAX_HISTORY) && !live) index = Math.max(0, history.indexOf(shown));
    slider.max = history.length - 1;
    if (live) { index = history.length - 1; schedule(); }
  });
  ctx.handleEvent("error", message => { $(".tc-epoch").textContent = message; });
  ctx.handleEvent("select", ({ row }) => {
    const i = opts.indices.indexOf(row);
    if (i >= 0) { pick(i, false); return; }
    picked = null;
    pickNote = `· row ${row}, picked elsewhere, is not among the ${Y.length} rows here`;
    draw();
  });

  function predictions(snap) {
    return snap.pred.map((cls, i) => ({ cls, probs: snap.probs[i] }));
  }

  function draw() {
    const snap = index >= 0 ? history[index] : null;
    slider.max = Math.max(0, history.length - 1);
    slider.value = Math.max(0, index);
    if (!snap) {
      $(".tc-epoch").textContent = payload.error || "waiting for the first epoch…";
      return;
    }
    $(".tc-epoch").textContent = `epoch ${snap.epoch ?? index} · ${index + 1}/${history.length}`;

    const preds = predictions(snap);
    const M = Array.from({ length: K }, () => new Array(K).fill(0));
    preds.forEach((p, i) => { const c = Y[i]; if (c >= 0 && c < K) M[c][p.cls]++; });
    const total = X.length;
    const right = M.reduce((s, row, k) => s + row[k], 0);
    $(".tc-acc").textContent = `· accuracy ${((right / total) * 100).toFixed(1)}% (${right}/${total})`;

    // Matrix: diagonal in green, errors in red, intensity by the fraction of the row.
    let html = `<tr><th></th>${classes.map(c => `<th>${c}</th>`).join("")}</tr>`;
    M.forEach((row, c) => {
      const sum = row.reduce((a, b) => a + b, 0) || 1;
      html += `<tr><th class="tc-row-head">${classes[c]}</th>`;
      row.forEach((n, p) => {
        const f = n / sum;
        const color = c === p ? `rgba(16, 185, 129, ${0.1 + 0.8 * f})` : `rgba(220, 38, 38, ${n ? 0.12 + 0.8 * f : 0.03})`;
        const dark = f > 0.55;
        const sel = selected && selected[0] === c && selected[1] === p ? " sel" : "";
        html += `<td class="tc-cell${sel}" data-c="${c}" data-p="${p}" style="background:${color};color:${dark ? "white" : "#111827"}">
                   <b>${n}</b><small>${(f * 100).toFixed(0)}%</small></td>`;
      });
      html += "</tr>";
    });
    mat.innerHTML = html;
    mat.querySelectorAll(".tc-cell").forEach(td => td.addEventListener("click", () => {
      selected = [Number(td.dataset.c), Number(td.dataset.p)];
      draw();
    }));

    // Precision, recall and F1 per class.
    let m = `<tr><th>class</th><th>precision</th><th>recall</th><th>F1</th><th>samples</th></tr>`;
    for (let k = 0; k < K; k++) {
      const tp = M[k][k];
      const predicted = M.reduce((s, row) => s + row[k], 0);
      const actual = M[k].reduce((a, b) => a + b, 0);
      const prec = predicted ? tp / predicted : 0, rec = actual ? tp / actual : 0;
      const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
      const pct = v => `${(v * 100).toFixed(1)}%`;
      m += `<tr><td>${classes[k]}</td><td>${pct(prec)}</td><td>${pct(rec)}</td><td>${pct(f1)}</td><td>${actual}</td></tr>`;
    }
    met.innerHTML = m;

    if (selected) showExamples(preds, ...selected);
    $(".tc-pick").textContent = pickNote;
  }

  // An example clicked here goes to the linked widgets; one picked there opens its cell.
  function pick(i, publish) {
    picked = i;
    pickNote = "";
    if (publish) ctx.pushEvent("select", { row: opts.indices[i] });
    const snap = index >= 0 ? history[index] : null;
    if (snap && i < Y.length) selected = [Y[i], snap.pred[i]];
    draw();
    // Scroll the list only, not the page.
    const el = list.querySelector(".picked");
    if (el && !publish) list.scrollTop += el.getBoundingClientRect().top - list.getBoundingClientRect().top - list.clientHeight / 2;
  }

  // Examples of the chosen cell; for errors, the most confident first.
  function showExamples(preds, c, p) {
    const items = [];
    preds.forEach((r, i) => { if (Y[i] === c && r.cls === p) items.push({ i, conf: r.probs[p], r }); });
    items.sort((a, b) => b.conf - a.conf);
    // The first `cap`, and the picked example even when it comes later.
    const first = cap => {
      const shown = items.slice(0, cap);
      const it = items.find(t => t.i === picked);
      return it && !shown.includes(it) ? shown.concat([it]) : shown;
    };
    const title = c === p
      ? `${items.length} correct “${classes[c]}”`
      : `${items.length} errors: was “${classes[c]}”, the network said “${classes[p]}” (most confident first)`;
    if (!items.length) { list.innerHTML = `<b>${title}</b>`; return; }
    if (images) {
      const shown = first(MAX_GALLERY);
      const size = Math.max(42, Math.min(images.w * 2, 64));
      const tiles = shown.map(({ i, r }) =>
        `<div class="tc-ex${i === picked ? " picked" : ""}" data-i="${i}" title="row ${opts.indices[i]}: ${classes.map((k, j) => `p(${k}) ${r.probs[j].toFixed(3)}`).join(", ")}" style="text-align:center;font-size:10px;color:#6b7280;line-height:1.3">
          <img src="${images.url(i)}" width="${size}" style="image-rendering:pixelated;display:block;border:1px solid #e5e7eb">${(r.probs[p] * 100).toFixed(0)}%</div>`).join("");
      const more = items.length > shown.length ? `<div class="tc-hint">showing ${shown.length} of ${items.length}</div>` : "";
      list.innerHTML = `<b>${title}</b><div class="tc-hint">under each one: the probability of “${classes[p]}”; hover for all${opts.linked ? "; click one to pick it in the linked widgets" : ""}</div><div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px">${tiles}</div>${more}`;
      clickable();
      return;
    }
    const nIn = X[0].length;
    const hidden = opts.n_inputs - nIn;
    const head = `<tr><th>#</th>${Array.from({ length: nIn }, (_, j) => `<th>${inputName(j)}</th>`).join("")}
                 ${hidden > 0 ? `<th title="only the first ${nIn} inputs are shown">+${hidden}</th>` : ""}
                 ${classes.map(k => `<th>p(${k})</th>`).join("")}</tr>`;
    const listed = first(MAX_LIST);
    const rows = listed.map(({ i, r }) =>
      `<tr class="tc-ex${i === picked ? " picked" : ""}" data-i="${i}"><td>${opts.indices[i]}</td>${X[i].map(v => `<td>${v.toFixed(3)}</td>`).join("")}${hidden > 0 ? "<td>…</td>" : ""}
       ${r.probs.map((q, k) => `<td style="${k === p ? "font-weight:700" : ""}">${q.toFixed(3)}</td>`).join("")}</tr>`).join("");
    const more = items.length > listed.length ? `<div class="tc-hint">showing ${listed.length} of ${items.length}</div>` : "";
    list.innerHTML = `<b>${title}</b><table>${head}${rows}</table>${more}`;
    clickable();
  }

  function clickable() {
    list.querySelectorAll(".tc-ex").forEach(el => el.addEventListener("click", () => pick(Number(el.dataset.i), true)));
  }

  draw();
}

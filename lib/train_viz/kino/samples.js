// Widget for TrainViz.Kino.Samples: what the model produces, epoch by epoch.

import { createImages } from "./image.js";

const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const label = e => (e.epoch === null || e.epoch === undefined ? "start" : `epoch ${e.epoch}`);

export function init(ctx, state) {
  ctx.root.innerHTML = `
    <style>
      .ts { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .ts [hidden] { display: none !important; }
      .ts-top { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }
      .ts-title { font-weight: 600; font-size: 15px; }
      .ts-status { color: #6b7280; }
      .ts-modes { display: inline-flex; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; margin-left: auto; }
      .ts-modes button { border: none; background: white; padding: 3px 10px; font: inherit; cursor: pointer; color: #374151; }
      .ts-modes button.on { background: #111827; color: white; }
      .ts-slider { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
      .ts-slider input { width: 280px; }
      .ts-epoch { font-weight: 600; min-width: 70px; }
      .ts-score { color: #6b7280; }
      .ts table { border-collapse: collapse; }
      .ts th { text-align: left; font-weight: 600; color: #6b7280; font-size: 12px; padding: 4px 12px 4px 0; border-bottom: 1px solid #e5e7eb; white-space: nowrap; }
      .ts td { padding: 3px 12px 3px 0; border-bottom: 1px solid #f3f4f6; vertical-align: top; }
      .ts .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; white-space: pre-wrap; }
      .ts .ok { color: #15803d; }
      .ts .bad { color: #b91c1c; }
      .ts .cell-ok { background: #f0fdf4; }
      .ts .cell-bad { background: #fef2f2; }
      .ts .changed { font-weight: 700; }
      .ts .muted { color: #9ca3af; }
      .ts-text { border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px 10px; margin-bottom: 6px; max-width: 820px; }
      .ts-grid { display: flex; flex-wrap: wrap; gap: 6px; }
      .ts-row { display: flex; gap: 6px; align-items: center; margin-bottom: 4px; }
      .ts-row .lab { width: 64px; color: #6b7280; font-size: 12px; }
      .ts-row canvas, .ts-grid canvas { border: 1px solid #e5e7eb; }
      .ts-error { color: #991b1b; background: #fef2f2; border: 1px solid #fecaca; border-radius: 6px; padding: 6px 10px; }
      .ts-wrap { overflow-x: auto; }
    </style>
    <div class="ts">
      <div class="ts-top">
        <span class="ts-title">Samples</span><span class="ts-status"></span>
        <span class="ts-modes"><button data-mode="one" class="on">one epoch</button><button data-mode="all">all epochs</button></span>
      </div>
      <div class="ts-slider"><input type="range" min="0" max="0" value="0"><span class="ts-epoch"></span><span class="ts-score"></span></div>
      <div class="ts-wrap ts-body"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  let entries = state.entries;
  let busy = state.busy ? state.busy_epoch : undefined;
  let mode = "one";
  let index = entries.length - 1;
  let follow = true;
  const images = new Map(); // key -> createImages(...)

  const imgs = e => {
    if (!images.has(e.key)) images.set(e.key, createImages(e.images));
    return images.get(e.key);
  };

  ctx.root.querySelectorAll(".ts-modes button").forEach(b => b.addEventListener("click", () => {
    mode = b.dataset.mode;
    ctx.root.querySelectorAll(".ts-modes button").forEach(x => x.classList.toggle("on", x === b));
    draw();
  }));
  $(".ts-slider input").addEventListener("input", ev => {
    index = +ev.target.value;
    follow = index === entries.length - 1;
    draw();
  });

  function status() {
    const parts = [];
    if (busy !== undefined) parts.push(`making samples for ${busy === null ? "the start" : `epoch ${busy}`}…`);
    else if (!entries.length) parts.push("waiting for training…");
    $(".ts-status").textContent = parts.join(" ");
  }

  function draw() {
    status();
    const slider = $(".ts-slider");
    slider.hidden = mode !== "one" || entries.length === 0;
    if (!entries.length) { $(".ts-body").innerHTML = ""; return; }
    if (follow || index >= entries.length) index = entries.length - 1;
    const input = $(".ts-slider input");
    input.max = entries.length - 1;
    input.value = index;
    if (mode === "one") one(entries[index]); else all();
  }

  function score(e) {
    return e.kind === "rows" && e.right !== null && e.right !== undefined ? `${e.right} / ${e.scored} right` : "";
  }

  function one(e) {
    $(".ts-epoch").textContent = label(e);
    $(".ts-score").textContent = score(e);
    const body = $(".ts-body");
    if (e.kind === "error") { body.innerHTML = `<div class="ts-error">${esc(e.message)}</div>`; return; }
    if (e.kind === "text") {
      body.innerHTML = e.items.map(t => `<div class="ts-text mono">${esc(t)}</div>`).join("");
      return;
    }
    if (e.kind === "rows") {
      const hasInput = e.rows.some(r => r.input !== null && r.input !== undefined);
      const hasExpected = e.rows.some(r => "expected" in r);
      body.innerHTML = `<table><tr>${hasInput ? "<th>input</th>" : ""}<th>output</th>${hasExpected ? "<th>expected</th><th></th>" : ""}</tr>` +
        e.rows.map(r => `<tr>${hasInput ? `<td class="mono">${esc(r.input ?? "")}</td>` : ""}<td class="mono ${"ok" in r ? (r.ok ? "ok" : "bad") : ""}">${esc(r.output)}</td>` +
          (hasExpected ? `<td class="mono muted">${esc(r.expected ?? "")}</td><td>${"ok" in r ? (r.ok ? "✓" : "✗") : ""}</td>` : "") + `</tr>`).join("") + `</table>`;
      return;
    }
    if (e.kind === "images") {
      const im = imgs(e);
      const scale = Math.max(1, Math.floor(84 / Math.max(im.w, im.h)));
      body.innerHTML = `<div class="ts-grid"></div>`;
      for (let i = 0; i < im.count; i++) body.firstChild.appendChild(im.element(i, scale));
    }
  }

  // One row per epoch: follow each sample as it forms.
  function all() {
    const body = $(".ts-body");
    const last = entries[entries.length - 1];
    if (last.kind === "images") {
      body.innerHTML = "";
      for (const e of entries) {
        const row = document.createElement("div");
        row.className = "ts-row";
        row.innerHTML = `<span class="lab">${label(e)}</span>`;
        if (e.kind === "images") {
          const im = imgs(e);
          const scale = Math.max(1, Math.floor(42 / Math.max(im.w, im.h)));
          for (let i = 0; i < im.count; i++) row.appendChild(im.element(i, scale));
        } else if (e.kind === "error") {
          row.insertAdjacentHTML("beforeend", `<span class="bad">${esc(e.message)}</span>`);
        }
        body.appendChild(row);
      }
      return;
    }
    // Text and rows: a table, epochs down, samples across; a sample that changed since
    // the previous epoch in bold.
    const outputs = e => (e.kind === "rows" ? e.rows.map(r => r.output) : e.kind === "text" ? e.items : []);
    const n = Math.max(...entries.map(e => outputs(e).length));
    const heads = last.kind === "rows" ? last.rows.map(r => r.input ?? "") : null;
    let html = `<table><tr><th></th>${last.kind === "rows" && last.right !== null ? "<th>score</th>" : ""}` +
      Array.from({ length: n }, (_, i) => `<th class="mono">${heads ? esc(heads[i] ?? "") : `#${i + 1}`}</th>`).join("") + `</tr>`;
    if (last.kind === "rows" && last.rows.some(r => "expected" in r)) {
      html += `<tr><td class="muted">expected</td>${last.right !== null ? "<td></td>" : ""}` + last.rows.map(r => `<td class="mono muted">${esc(r.expected ?? "")}</td>`).join("") + `</tr>`;
    }
    let prev = null;
    for (const e of entries) {
      const outs = outputs(e);
      html += `<tr><td class="muted" style="white-space:nowrap">${label(e)}</td>`;
      if (last.kind === "rows" && last.right !== null) html += `<td class="muted">${e.kind === "rows" && e.right !== null ? `${e.right}/${e.scored}` : ""}</td>`;
      if (e.kind === "error") html += `<td colspan="${n}" class="bad">${esc(e.message)}</td>`;
      else {
        for (let i = 0; i < n; i++) {
          const r = e.kind === "rows" ? e.rows[i] : null;
          const cls = [r && "ok" in r ? (r.ok ? "cell-ok" : "cell-bad") : "", prev && prev[i] !== outs[i] ? "changed" : ""].join(" ");
          html += `<td class="mono ${cls}">${esc(outs[i] ?? "")}</td>`;
        }
      }
      html += `</tr>`;
      prev = outs;
    }
    body.innerHTML = html + `</table>`;
  }

  draw();

  ctx.handleEvent("reset", next => { entries = next.entries; images.clear(); follow = true; busy = undefined; draw(); });
  ctx.handleEvent("busy", ({ epoch }) => { busy = epoch; status(); });
  ctx.handleEvent("entry", ({ entry, keys }) => {
    const kept = new Set(keys);
    entries = entries.filter(e => kept.has(e.key)).concat([entry]);
    for (const k of [...images.keys()]) if (!kept.has(k)) images.delete(k);
    busy = undefined;
    draw();
  });
}

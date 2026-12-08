// Widget for TrainViz.Kino.Fork: a metric by epoch with a line per branch (each starts
// where it forked from its parent), the branches with Stop / Keep only this, and a Fork
// button per set of variants.
import { esc, CATEGORY10 } from "./ui.js";
import { fmt, lower, lineChart, hover } from "./chart.js";

const STATUS = {
  waiting: ["#9ca3af", "waiting"],
  starting: ["#9ca3af", "starting"],
  running: ["#16a34a", "running"],
  completed: ["#2563eb", "done"],
  halted: ["#dc2626", "stopped"],
  failed: ["#b91c1c", "failed"],
};

export function init(ctx, data) {
  ctx.root.innerHTML = `
    <style>
      .fk { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .fk .muted { color: #6b7280; }
      .fk-bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }
      .fk select { font-size: 12px; }
      .fk button { font: inherit; font-size: 12px; border: 1px solid #d1d5db; background: white; border-radius: 5px; padding: 1px 9px; cursor: pointer; }
      .fk button:hover:not(:disabled) { background: #f3f4f6; }
      .fk button:disabled { opacity: .4; cursor: default; }
      .fk button.stop { color: #b91c1c; border-color: #fecaca; }
      .fk-cell { position: relative; display: inline-block; }
      .fk-tip { position: absolute; pointer-events: none; background: rgba(17,24,39,.92); color: white; font-size: 12px; padding: 4px 8px; border-radius: 5px; white-space: nowrap; z-index: 2; }
      .fk table { border-collapse: collapse; margin-top: 8px; font-size: 12px; }
      .fk th, .fk td { padding: 3px 9px; text-align: left; border-bottom: 1px solid #f3f4f6; }
      .fk td.n { text-align: right; font-variant-numeric: tabular-nums; }
      .fk tr.best td.v { font-weight: 700; }
      .fk-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 5px; }
      .fk-forks { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
    </style>
    <div class="fk">
      <div class="fk-bar"><b>Forks</b><label class="muted">metric <select class="metric"></select></label><label class="muted"><input type="checkbox" class="log"> log scale</label><span class="muted summary"></span></div>
      <div class="fk-cell"><canvas class="chart"></canvas><div class="fk-tip" hidden></div></div>
      <div class="muted" style="font-size:12px">each branch starts at its parent's value where it forked · dashed: stopped · bold in the table: the best now</div>
      <div class="table"></div>
      <div class="fk-forks"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  let metric = data.metric, geo = null, from = null, log = null; // null: chosen from the values

  $(".metric").onchange = e => { metric = e.target.value; log = null; draw(); };
  $(".log").onchange = e => { log = e.target.checked; draw(); };

  const color = i => CATEGORY10[i % 10];
  const value = (b, e) => { const h = b.history.find(([x]) => x === e); return h ? h[1][metric] : undefined; };
  const last = b => { for (let i = b.history.length - 1; i >= 0; i--) { const v = b.history[i][1][metric]; if (typeof v === "number") return [b.history[i][0], v]; } return null; };

  function draw() {
    const sel = $(".metric");
    const opts = data.metrics.length ? data.metrics : [metric];
    sel.innerHTML = opts.map(m => `<option${m === metric ? " selected" : ""}>${esc(m)}</option>`).join("");

    const bs = data.branches;
    const byName = Object.fromEntries(bs.map(b => [b.name, b]));
    // A fork process that is gone (closed, or replaced by a cell evaluated again): what
    // it showed last, without the buttons.
    const open = data.alive !== false;
    const running = open ? bs.filter(b => b.status === "running").length : 0;
    $(".summary").textContent = (bs.length ? `${bs.length} branch${bs.length > 1 ? "es" : ""}, ${running} running` : "") + (open ? "" : " · closed");

    // Each branch's line starts at its parent's point at the epoch it forked.
    const series = bs.map((b, i) => {
      const pts = b.history.map(([e, m]) => [e, m[metric]]);
      const parent = byName[b.parent];
      if (parent && b.forked_at != null) {
        const v = value(parent, b.forked_at);
        if (typeof v === "number") pts.unshift([b.forked_at, v]);
      }
      // A stopped branch, dashed: it ends where it was stopped.
      return { label: b.name, color: color(i), dashed: b.status === "halted" || b.status === "failed", points: pts };
    });
    // A log scale when the values span a wide range (a loss that fell a lot before the
    // forks), so that the branches, close to each other, can be told apart.
    const values = series.flatMap(s => s.points.map(p => p[1])).filter(v => typeof v === "number" && isFinite(v));
    const positive = values.length && values.every(v => v > 0);
    const useLog = positive && (log ?? Math.max(...values) / Math.min(...values) > 4);
    $(".log").checked = !!useLog;
    $(".log").disabled = !positive;
    geo = lineChart($(".chart"), { series, width: 620, height: 260, xLabel: "epoch", integerX: true, log: useLog, empty: "No epochs yet: the forks start when the base run reaches their epoch." });

    // The best branch by its last value.
    const better = (a, b) => (lower(metric) ? a < b : a > b);
    let best = null;
    for (const b of bs) { const l = last(b); if (l && (!best || better(l[1], best[1]))) best = [b.name, l[1]]; }

    $(".table").innerHTML = bs.length ? `<table>
      <tr><th></th><th>branch</th><th>state</th><th>forked at</th><th>epoch</th><th>${esc(metric)}</th><th></th></tr>
      ${bs.map((b, i) => {
        const [c, text] = STATUS[b.status] || STATUS.waiting;
        const l = last(b), live = open && b.status === "running";
        return `<tr class="${best && best[0] === b.name ? "best" : ""}">
          <td><span style="color:${color(i)}">■</span></td>
          <td>${esc(b.name)}</td>
          <td><span class="fk-dot" style="background:${c}"></span>${text}</td>
          <td class="n">${b.forked_at ?? "–"}</td>
          <td class="n">${b.epoch ?? "–"}</td>
          <td class="n v">${l ? fmt(l[1]) : "–"}</td>
          <td><button class="stop" data-stop="${esc(b.name)}"${live ? "" : " disabled"}>Stop</button>
              <button data-keep="${esc(b.name)}"${live && running > 1 ? "" : " disabled"}>Keep only this</button></td>
        </tr>`;
      }).join("")}</table>` : `<div class="muted">No branch yet.</div>`;

    ctx.root.querySelectorAll("[data-stop]").forEach(btn => (btn.onclick = () => ctx.pushEvent("stop", { name: btn.dataset.stop })));
    ctx.root.querySelectorAll("[data-keep]").forEach(btn => (btn.onclick = () => ctx.pushEvent("keep", { name: btn.dataset.keep })));

    const live = open ? bs.filter(b => b.status === "running") : [];
    if (!live.some(b => b.name === from)) from = live.length ? live[0].name : null;
    $(".fk-forks").innerHTML = data.variants.length ? `
      <span class="muted">fork from</span>
      <select class="from">${live.map(b => `<option${b.name === from ? " selected" : ""}>${esc(b.name)}</option>`).join("")}</select>
      ${data.variants.map((v, i) => `<button data-set="${i}"${from ? "" : " disabled"}>Fork: ${esc(v)}</button>`).join("")}
      <span class="muted">at the end of its current epoch</span>` : "";
    const fromSel = $(".from");
    if (fromSel) fromSel.onchange = e => (from = e.target.value);
    ctx.root.querySelectorAll("[data-set]").forEach(btn => (btn.onclick = () => ctx.pushEvent("fork", { set: Number(btn.dataset.set), from })));
  }

  hover($(".chart"), $(".fk-tip"), () => geo, "epoch");
  draw();

  // Last: Livebook hands over an event that came early inside this call. The metric
  // picked stays, unless it was the default one.
  ctx.handleEvent("update", next => {
    if (metric === data.metric || !next.metrics.includes(metric)) metric = next.metric;
    data = next;
    draw();
  });
}

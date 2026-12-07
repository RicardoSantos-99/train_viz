// Widget for TrainViz.Kino.Seeds: configurations trained over several seeds, compared as
// distributions. The verdict in words, the curves as a mean with a band (and every seed
// faint), the final values (dots, box, mean with its interval), each seed's gain when
// the seeds are shared, and the tables. Clicking a seed picks it out everywhere.
import { esc, sizeCanvas, CATEGORY10 } from "./ui.js";
import { fmt, duration, ticks, lineChart, hover } from "./chart.js";

const pretty = s => String(s).replace(/_/g, " ");
const color = (data, name) => CATEGORY10[Math.max(0, data.configs.indexOf(name)) % 10];

export function init(ctx, data) {
  ctx.root.innerHTML = `
    <style>
      .sd { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .sd h3 { font-size: 14px; margin: 16px 0 6px; }
      .sd .muted { color: #6b7280; }
      .sd-head { display: flex; gap: 14px; align-items: baseline; flex-wrap: wrap; }
      .sd-head .title { font-weight: 600; font-size: 15px; }
      .sd-legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 12px; }
      .sd-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
      .sd-verdict { border-left: 4px solid; padding: 7px 10px; margin: 8px 0; border-radius: 3px; line-height: 1.45; }
      .sd-chart { position: relative; display: inline-block; }
      .sd-tip { position: absolute; pointer-events: none; background: rgba(17,24,39,.92); color: white; font-size: 12px; padding: 4px 8px; border-radius: 5px; white-space: nowrap; z-index: 2; }
      .sd table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .sd th { text-align: left; color: #6b7280; font-weight: 600; font-size: 12px; padding: 4px 12px 4px 0; border-bottom: 1px solid #e5e7eb; }
      .sd td { padding: 3px 12px 3px 0; border-bottom: 1px solid #f3f4f6; }
      .sd .num { text-align: right; }
      .sd label { font-size: 12px; color: #374151; user-select: none; }
      .sd .seedpick { cursor: pointer; color: #2563eb; }
    </style>
    <div class="sd">
      <div class="sd-head"><span class="title"></span><span class="progress muted"></span><span class="picked muted"></span></div>
      <div class="sd-legend" style="margin-top:4px"></div>
      <div class="verdicts"></div>
      <div class="curves-box"><h3>Curves <label style="font-weight:400;margin-left:10px"><input type="checkbox" class="each" checked> every seed</label></h3>
        <div class="sd-chart"><canvas class="curves"></canvas><div class="sd-tip" hidden></div></div>
        <div class="muted" style="font-size:12px">the mean over the seeds, with a band of one standard deviation</div></div>
      <div class="finals-box"><h3>Final values</h3>
        <div class="sd-chart"><canvas class="finals"></canvas><div class="sd-tip" hidden></div></div>
        <div class="muted finals-note" style="font-size:12px"></div></div>
      <div class="gains-box"></div>
      <h3>Configurations</h3><div class="groups"></div>
      <div class="comparisons"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const width = () => Math.min(640, Math.max(340, ctx.root.clientWidth - 20));
  let picked = null;
  let curveGeo = null;

  function render() {
    const lower = data.mode === "min";
    const done = data.runs.filter(r => r.status !== "running").length;
    $(".title").textContent = data.configs.length ? `${pretty(data.metric)} over ${data.seeds.length} seeds` : "Waiting for TrainViz.Seeds.run/3…";
    $(".progress").textContent = data.configs.length
      ? `${lower ? "lower" : "higher"} is better · the ${data.value === "best" ? "best" : "last"} epoch's value · ${data.done ? `${done} runs` : `${done} of ${data.total} runs`}`
      : "";
    $(".picked").innerHTML = picked === null ? "" : `seed <b>${esc(picked)}</b> picked · <span class="seedpick unpick">clear</span>`;
    const un = $(".unpick"); if (un) un.onclick = () => { picked = null; render(); };
    $(".sd-legend").innerHTML = data.configs.map(c => `<span><i style="background:${color(data, c)}"></i>${esc(c)}${c === data.baseline && data.configs.length > 2 ? " <span class=\"muted\">(baseline)</span>" : ""}</span>`).join("");

    $(".verdicts").innerHTML = data.comparisons.map(c => {
      const [fg, bg] = c.better ? ["#15803d", "#f0fdf4"] : c.n < 3 ? ["#b45309", "#fffbeb"] : ["#6b7280", "#f9fafb"];
      return `<div class="sd-verdict" style="border-color:${fg};background:${bg}">${esc(c.verdict)}</div>`;
    }).join("");

    drawCurves();
    drawFinals();
    drawGains();
    tables();
  }

  // Curves: each configuration's mean with a band, and every seed faint.
  function drawCurves() {
    const each = $(".each").checked;
    const series = [];
    if (each) for (const r of data.runs) {
      const pts = r.history.map((v, e) => [e + 1, v]);
      series.push({ label: `${r.config} seed ${r.seed}`, color: color(data, r.config), points: pts, faint: picked === null || r.seed !== picked });
    }
    for (const g of data.groups) {
      series.push({
        label: `${g.name} (mean)`, color: color(data, g.name),
        points: g.curve.map(p => [p.epoch + 1, p.mean]),
        band: g.curve.filter(p => p.n >= 2).map(p => [p.epoch + 1, p.mean - p.std, p.mean + p.std]),
      });
    }
    const positive = data.runs.every(r => r.history.every(v => v === null || v > 0));
    const spread = data.runs.flatMap(r => r.history).filter(v => typeof v === "number" && v > 0);
    const log = positive && spread.length > 1 && /loss/.test(data.metric) && Math.max(...spread) / Math.min(...spread) > 30;
    curveGeo = lineChart($(".curves"), { series, width: width(), height: 240, xLabel: "epoch", integerX: true, log, empty: "No epochs yet." });
    // The tooltip names the means and the seed picked, not all the faint seeds.
    if (curveGeo) curveGeo.series = series.filter(s => s.band || (picked !== null && s.label.endsWith(` seed ${picked}`)));
  }
  hover($(".curves"), $(".curves-box .sd-tip"), () => curveGeo, "epoch");
  $(".each").onchange = drawCurves;

  // Final values: a row per configuration.
  let finalsHit = [];
  function drawFinals() {
    const canvas = $(".finals");
    const groups = data.groups;
    const rowH = 46, pad = { l: 90, r: 16, t: 8, b: 26 };
    const W = width(), H = pad.t + pad.b + Math.max(1, groups.length) * rowH;
    const g = sizeCanvas(canvas, W, H);
    g.font = "11px Inter, system-ui, sans-serif";
    finalsHit = [];
    const values = data.runs.filter(r => typeof r.value === "number").map(r => r.value);
    if (!values.length) { g.fillStyle = "#9ca3af"; g.fillText("No finished runs yet.", pad.l, H / 2); $(".finals-note").textContent = ""; return; }
    const ci = groups.flatMap(gr => gr.ci || []);
    let lo = Math.min(...values, ...ci), hi = Math.max(...values, ...ci);
    if (hi === lo) { lo -= 0.5 * Math.abs(lo || 1); hi += 0.5 * Math.abs(hi || 1); }
    const span = hi - lo; lo -= span * 0.04; hi += span * 0.04;
    const X = v => pad.l + ((v - lo) / (hi - lo)) * (W - pad.l - pad.r);

    g.strokeStyle = "#f3f4f6"; g.fillStyle = "#6b7280"; g.textAlign = "center"; g.textBaseline = "top";
    for (const t of ticks(lo, hi, 6)) { g.beginPath(); g.moveTo(X(t), pad.t); g.lineTo(X(t), H - pad.b); g.stroke(); g.fillText(fmt(t), X(t), H - pad.b + 6); }

    groups.forEach((gr, i) => {
      const y = pad.t + i * rowH + rowH / 2, c = color(data, gr.name);
      g.fillStyle = "#374151"; g.textAlign = "right"; g.textBaseline = "middle";
      g.fillText(gr.name.length > 13 ? gr.name.slice(0, 12) + "…" : gr.name, pad.l - 8, y);
      if (gr.n === 0) return;
      // Box: first to third quartile, median.
      g.fillStyle = c; g.globalAlpha = 0.12; g.fillRect(X(gr.q1), y - 13, Math.max(1, X(gr.q3) - X(gr.q1)), 26); g.globalAlpha = 1;
      g.strokeStyle = c; g.lineWidth = 1; g.strokeRect(X(gr.q1), y - 13, Math.max(1, X(gr.q3) - X(gr.q1)), 26);
      g.lineWidth = 2; g.beginPath(); g.moveTo(X(gr.median), y - 13); g.lineTo(X(gr.median), y + 13); g.stroke();
      // Dots, spread vertically by seed so they do not hide each other.
      const runs = data.runs.filter(r => r.config === gr.name && typeof r.value === "number");
      runs.forEach((r, k) => {
        const dy = runs.length > 1 ? ((k / (runs.length - 1)) - 0.5) * 18 : 0;
        const on = picked !== null && r.seed === picked;
        g.globalAlpha = picked === null || on ? 0.85 : 0.3;
        g.fillStyle = c; g.beginPath(); g.arc(X(r.value), y + dy, on ? 5 : 3, 0, 2 * Math.PI); g.fill();
        if (on) { g.strokeStyle = "#111827"; g.lineWidth = 1.5; g.stroke(); }
        g.globalAlpha = 1;
        finalsHit.push({ x: X(r.value), y: y + dy, run: r });
      });
      // The mean and its interval, under the box.
      if (gr.ci) {
        const ym = y + 18;
        g.strokeStyle = "#111827"; g.lineWidth = 1.5;
        g.beginPath(); g.moveTo(X(gr.ci[0]), ym); g.lineTo(X(gr.ci[1]), ym); g.stroke();
        for (const v of gr.ci) { g.beginPath(); g.moveTo(X(v), ym - 3); g.lineTo(X(v), ym + 3); g.stroke(); }
        g.fillStyle = "#111827"; g.beginPath(); g.moveTo(X(gr.mean), ym - 4); g.lineTo(X(gr.mean) + 4, ym); g.lineTo(X(gr.mean), ym + 4); g.lineTo(X(gr.mean) - 4, ym); g.closePath(); g.fill();
      }
    });
    $(".finals-note").textContent = `one dot per seed · box: first to third quartile, the median · ◆ the mean, with its ${Math.round(data.confidence * 100)}% interval`;
  }

  function nearest(list, e, canvas) {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, d = 64;
    for (const h of list) { const dd = (h.x - mx) ** 2 + (h.y - my) ** 2; if (dd < d) { d = dd; best = h; } }
    return { best, mx, my, rect };
  }

  function tipOn(canvas, tip, list, text) {
    canvas.onmousemove = e => {
      const { best, mx, my, rect } = nearest(list(), e, canvas);
      if (!best) { tip.hidden = true; canvas.style.cursor = ""; return; }
      canvas.style.cursor = "pointer";
      tip.innerHTML = text(best); tip.hidden = false;
      tip.style.left = `${Math.min(mx + 12, rect.width - 170)}px`; tip.style.top = `${my + 12}px`;
    };
    canvas.onmouseleave = () => (tip.hidden = true);
    canvas.onclick = e => {
      const { best } = nearest(list(), e, canvas);
      const seed = best ? best.seed !== undefined ? best.seed : best.run.seed : null;
      picked = seed === null || seed === picked ? null : seed;
      render();
    };
  }
  tipOn($(".finals"), $(".finals-box .sd-tip"), () => finalsHit, h => `${esc(h.run.config)} · seed ${esc(h.run.seed)}<br>${esc(pretty(data.metric))} ${fmt(h.run.value)}${h.run.seconds != null ? `<br>${duration(Math.round(h.run.seconds * 1000))}` : ""}`);

  // Seed by seed: each paired comparison's gains, sorted, with the interval of the mean.
  let gainsHit = [];
  function drawGains() {
    const paired = data.comparisons.filter(c => c.paired && c.gains.length);
    const box = $(".gains-box");
    if (!paired.length) { box.innerHTML = ""; gainsHit = []; return; }
    box.innerHTML = `<h3>Seed by seed</h3>` + paired.map((c, i) =>
      `<div class="muted" style="font-size:12px;margin-top:4px">gain of <b style="color:${color(data, c.other)}">${esc(c.other)}</b> over <b style="color:${color(data, c.baseline)}">${esc(c.baseline)}</b> on each seed (positive: ${esc(c.other)} is better)</div>
       <div class="sd-chart"><canvas data-i="${i}"></canvas><div class="sd-tip" hidden></div></div>`).join("") +
      `<div class="muted" style="font-size:12px">the band: the ${Math.round(data.confidence * 100)}% interval of the mean gain · the same seed gives both the same start and the same batches</div>`;
    gainsHit = [];
    paired.forEach((c, i) => {
      const canvas = box.querySelector(`canvas[data-i="${i}"]`);
      const sorted = [...c.gains].sort((a, b) => a.gain - b.gain);
      const W = width(), H = 150, pad = { l: 56, r: 12, t: 10, b: 22 };
      const g = sizeCanvas(canvas, W, H);
      g.font = "11px Inter, system-ui, sans-serif";
      const vals = sorted.map(s => s.gain).concat(c.ci || [], [0]);
      let lo = Math.min(...vals), hi = Math.max(...vals);
      if (hi === lo) { lo -= 1; hi += 1; }
      const span = hi - lo; lo -= span * 0.06; hi += span * 0.06;
      const Y = v => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);
      const bw = (W - pad.l - pad.r) / sorted.length;
      g.strokeStyle = "#f3f4f6"; g.fillStyle = "#6b7280"; g.textAlign = "right"; g.textBaseline = "middle";
      for (const t of ticks(lo, hi, 4)) { g.beginPath(); g.moveTo(pad.l, Y(t)); g.lineTo(W - pad.r, Y(t)); g.stroke(); g.fillText(fmt(t), pad.l - 6, Y(t)); }
      if (c.ci) { g.fillStyle = c.better ? "rgba(22,163,74,0.12)" : "rgba(107,114,128,0.12)"; g.fillRect(pad.l, Y(c.ci[1]), W - pad.l - pad.r, Math.max(1, Y(c.ci[0]) - Y(c.ci[1]))); }
      const hits = [];
      sorted.forEach((s, k) => {
        const x = pad.l + k * bw + bw * 0.15, w = Math.max(1, bw * 0.7);
        const on = picked !== null && s.seed === picked;
        g.globalAlpha = picked === null || on ? 1 : 0.35;
        g.fillStyle = s.gain > 0 ? "#16a34a" : s.gain < 0 ? "#dc2626" : "#9ca3af";
        g.fillRect(x, Math.min(Y(0), Y(s.gain)), w, Math.max(1, Math.abs(Y(s.gain) - Y(0))));
        if (on) { g.strokeStyle = "#111827"; g.lineWidth = 1.5; g.strokeRect(x, Math.min(Y(0), Y(s.gain)), w, Math.max(1, Math.abs(Y(s.gain) - Y(0)))); }
        g.globalAlpha = 1;
        hits.push({ x: x + w / 2, y: Y(s.gain), seed: s.seed, gain: s.gain });
      });
      g.strokeStyle = "#374151"; g.lineWidth = 1; g.beginPath(); g.moveTo(pad.l, Y(0)); g.lineTo(W - pad.r, Y(0)); g.stroke();
      if (c.gain != null) { g.strokeStyle = "#111827"; g.setLineDash([4, 3]); g.beginPath(); g.moveTo(pad.l, Y(c.gain)); g.lineTo(W - pad.r, Y(c.gain)); g.stroke(); g.setLineDash([]); }
      g.fillStyle = "#6b7280"; g.textAlign = "left"; g.textBaseline = "top";
      g.fillText(`${c.wins} better · ${c.losses} worse${c.ties ? ` · ${c.ties} equal` : ""} · seeds sorted by gain`, pad.l, H - pad.b + 6);
      gainsHit.push(hits);
      tipOn(canvas, canvas.parentNode.querySelector(".sd-tip"), () => hits.map(h => ({ ...h, y: Math.min(Math.max(h.y, 0), H) })), h => `seed ${esc(h.seed)}<br>gain ${fmt(h.gain)}`);
    });
  }

  function tables() {
    const lower = data.mode === "min";
    const seedCell = b => (b ? `${fmt(b.value)} <span class="muted">seed <span class="seedpick" data-seed="${esc(b.seed)}">${esc(b.seed)}</span></span>` : "–");
    $(".groups").innerHTML = `<table><tr><th>configuration</th><th class="num">runs</th><th class="num">mean ± std</th><th class="num">${Math.round(data.confidence * 100)}% interval</th><th class="num">median</th><th>best</th><th>worst</th><th class="num">time per run</th></tr>` +
      data.groups.map(gr => `<tr><td><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${color(data, gr.name)}"></i> ${esc(gr.name)}</td>
        <td class="num">${gr.n}${gr.diverged ? ` <span style="color:#b91c1c" title="diverged">+${gr.diverged} ✗</span>` : ""}${gr.failed ? ` <span style="color:#b91c1c" title="failed">+${gr.failed} failed</span>` : ""}</td>
        <td class="num">${fmt(gr.mean)} ± ${fmt(gr.std)}</td><td class="num">${gr.ci ? `${fmt(gr.ci[0])} – ${fmt(gr.ci[1])}` : "–"}</td><td class="num">${fmt(gr.median)}</td>
        <td>${seedCell(gr.best)}</td><td>${seedCell(gr.worst)}</td><td class="num">${gr.seconds != null ? duration(Math.round(gr.seconds * 1000)) : "–"}</td></tr>`).join("") + `</table>`;

    $(".comparisons").innerHTML = data.comparisons.length ? `<h3>Comparisons</h3><table><tr><th>against ${esc(data.baseline)}</th><th></th><th class="num">better · worse · equal</th><th class="num">mean gain</th><th class="num">${Math.round(data.confidence * 100)}% interval</th><th class="num">sign test p</th><th class="num">pairs of runs won</th><th class="num">time</th></tr>` +
      data.comparisons.map(c => `<tr><td>${esc(c.other)}</td><td class="muted">${c.paired ? "paired" : "unpaired"}</td>
        <td class="num">${c.paired ? `${c.wins} · ${c.losses} · ${c.ties}` : "–"}</td><td class="num">${fmt(c.gain)}</td>
        <td class="num">${c.ci ? `${fmt(c.ci[0])} – ${fmt(c.ci[1])}` : "–"}</td><td class="num">${c.p != null ? fmt(c.p) : "–"}</td>
        <td class="num">${c.superiority != null ? `${Math.round(c.superiority * 100)}%` : "–"}</td><td class="num">${c.time_ratio != null ? `${fmt(c.time_ratio)}×` : "–"}</td></tr>`).join("") +
      `</table><div class="muted" style="font-size:12px;margin-top:4px">gain: how much better ${esc(lower ? "(lower)" : "(higher)")} the configuration is than ${esc(data.baseline)}, in ${esc(pretty(data.metric))}</div>` : "";

    for (const el of ctx.root.querySelectorAll(".seedpick[data-seed]")) el.onclick = () => { const s = Number(el.dataset.seed); picked = picked === s ? null : s; render(); };
  }

  ctx.handleEvent("update", next => { data = next; if (picked !== null && !data.runs.some(r => r.seed === picked)) picked = null; render(); });
  render();
}

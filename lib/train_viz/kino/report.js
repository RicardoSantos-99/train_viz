// The top of a TrainViz.Report: what the run is (status, configuration, model, data,
// versions), its final and best metrics, and its curves by epoch (training and
// validation) and by step. The widgets of the report follow it, each drawn by its own
// module.
import { esc, CATEGORY10 } from "./ui.js";
import { STATUS, fmt, duration, params, lower, smooth, lineChart, hover } from "./chart.js";

export function init(ctx, data) {
  const r = data.run;
  const [fg, bg] = STATUS[r.status] || STATUS.stopped;
  const row = (k, v) => (v === null || v === undefined || v === "" ? "" : `<dt>${esc(k)}</dt><dd>${v}</dd>`);
  const hyper = Object.entries(r.hyperparams).sort(([a], [b]) => a.localeCompare(b)).map(([k, v]) => `${esc(k)} = <b>${esc(v)}</b>`).join(", ");
  const versions = r.versions ? Object.entries(r.versions).map(([k, v]) => `${esc(k)} ${esc(v)}`).join(", ") : null;
  const started = r.started_at ? new Date(r.started_at) : null;

  ctx.root.innerHTML = `
    <style>
      .rp { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .rp h1 { font-size: 22px; margin: 0 0 4px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
      .rp h2 { font-size: 16px; margin: 22px 0 8px; }
      .rp .chip { font-size: 12px; font-weight: 600; border-radius: 9px; padding: 1px 8px; }
      .rp .muted { color: #6b7280; }
      .rp .tag { display: inline-block; font-size: 11px; border-radius: 9px; padding: 0 6px; margin-right: 3px; background: #f3f4f6; color: #374151; }
      .rp-grid { display: grid; grid-template-columns: max-content 1fr; gap: 3px 16px; margin: 12px 0; }
      .rp-grid dt { color: #6b7280; }
      .rp-grid dd { margin: 0; overflow-wrap: anywhere; }
      .rp code { font-family: ui-monospace, monospace; font-size: 12px; }
      .rp table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .rp th { text-align: left; color: #6b7280; font-weight: 600; font-size: 12px; padding: 4px 12px 4px 0; border-bottom: 1px solid #e5e7eb; }
      .rp td { padding: 3px 12px 3px 0; border-bottom: 1px solid #f3f4f6; }
      .rp td.num, .rp th.num { text-align: right; }
      .rp-charts { display: flex; flex-wrap: wrap; gap: 12px 24px; }
      .rp-chart { position: relative; }
      .rp-chart .title { font-weight: 600; margin-bottom: 2px; }
      .rp-legend { font-size: 12px; display: flex; gap: 12px; margin-top: 2px; }
      .rp-legend .sw { display: inline-block; width: 14px; height: 0; border-top: 2px solid; vertical-align: 3px; }
      .rp-tip { position: absolute; pointer-events: none; background: rgba(17,24,39,.92); color: white; font-size: 12px; padding: 4px 8px; border-radius: 5px; white-space: nowrap; z-index: 2; }
      .rp-toc a { color: #2563eb; text-decoration: none; margin-right: 12px; }
      .rp-note { white-space: pre-wrap; background: #f9fafb; border-left: 3px solid #d1d5db; padding: 6px 10px; margin: 8px 0; }
    </style>
    <div class="rp">
      <h1>${esc(data.title)} <span class="chip" style="color:${fg};background:${bg}">${esc(r.status || "unknown")}</span></h1>
      <div class="muted">${[
        started && esc(started.toLocaleString()),
        r.duration_ms !== null && `took ${duration(r.duration_ms)}`,
        r.epochs !== null && `${r.epochs}${r.epochs_planned && r.epochs_planned !== r.epochs ? ` of ${r.epochs_planned}` : ""} epoch${r.epochs === 1 ? "" : "s"}`,
        r.steps && `${r.steps} steps`,
      ].filter(Boolean).join(" · ")}</div>
      ${r.tags && r.tags.length ? `<div style="margin-top:6px">${r.tags.map(t => `<span class="tag">${esc(t)}</span>`).join("")}</div>` : ""}
      ${r.note ? `<div class="rp-note">${esc(r.note)}</div>` : ""}
      ${data.sections.length ? `<div class="rp-toc" style="margin-top:10px">${data.sections.map(s => `<a href="#${esc(s.id)}">${esc(s.title)}</a>`).join("")}</div>` : ""}
      <dl class="rp-grid">
        ${row("hyperparameters", hyper || null)}
        ${row("model", r.params || r.layers ? `${params(r.params)} parameters${r.layers ? ` · layers ${r.layers.join(" → ")}` : ""}` : null)}
        ${row("data", r.data ? `${esc(r.data.shapes.join(", "))} <span class="muted">fingerprint ${esc(r.data.fingerprint)}</span>` : null)}
        ${row("backend", r.backend ? `<code>${esc(r.backend)}</code>${r.compiler && r.compiler !== "nil" ? ` · <code>${esc(r.compiler)}</code>` : ""}` : null)}
        ${row("versions", versions)}
        ${row("git", r.git ? `<code>${esc(r.git.commit.slice(0, 10))}</code>${r.git.dirty ? " with uncommitted changes" : ""}` : null)}
        ${row("artifacts", r.artifacts.length ? r.artifacts.map(a => `${esc(a.kind)}: <code>${esc(a.path)}</code>`).join("<br>") : null)}
        ${row("recording", r.file ? `<code>${esc(r.file)}</code> <span class="muted">session ${esc(r.session)} · ${r.events} events</span>` : null)}
        ${row("report", `written ${esc(new Date(data.generated_at).toLocaleString())} by TrainViz`)}
      </dl>
      <div class="rp-metrics"></div>
      <div class="rp-epochs"></div>
      <div class="rp-steps"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const width = () => Math.min(560, Math.max(320, ctx.root.clientWidth - 20));

  // Final and best of each metric.
  const names = [...new Set([...Object.keys(r.metrics), ...Object.keys(r.best)])].sort(order);
  if (names.length) {
    $(".rp-metrics").innerHTML = `<h2>Metrics</h2><table><tr><th>metric</th><th class="num">final</th><th class="num">best</th><th>at</th></tr>` +
      names.map(m => `<tr><td>${esc(m)}</td><td class="num">${fmt(r.metrics[m])}</td><td class="num"><b>${fmt(r.best[m] && r.best[m].value)}</b></td><td class="muted">${r.best[m] ? `epoch ${r.best[m].epoch}` : ""}</td></tr>`).join("") +
      `</table>`;
  }

  // By epoch: one chart per metric, training and validation together.
  const bases = [...new Set(r.history.flatMap(([, m]) => Object.keys(m)).map(k => k.replace(/^validation_/, "")))].sort(order);
  if (bases.length) {
    const el = $(".rp-epochs");
    el.innerHTML = `<h2>By epoch</h2><div class="rp-charts"></div>`;
    for (const base of bases) {
      const series = [
        { label: base, color: CATEGORY10[0], points: points(r.history, base) },
        { label: `validation ${base}`, color: CATEGORY10[1], dashed: true, points: points(r.history, `validation_${base}`) },
      ].filter(s => s.points.length);
      chart(el.querySelector(".rp-charts"), base, series, "epoch", true);
    }
  }

  // By step: each metric smoothed, the raw values faint behind.
  const steps = Object.keys(data.steps).sort(order);
  if (steps.length) {
    const el = $(".rp-steps");
    el.innerHTML = `<h2>By step</h2><div class="rp-charts"></div>`;
    steps.forEach((m, i) => {
      const raw = data.steps[m];
      const color = CATEGORY10[i % 10];
      chart(el.querySelector(".rp-charts"), m, [
        { label: `${m} (raw)`, color, faint: true, points: raw },
        { label: m, color, points: smooth(raw, data.smoothing) },
      ], "step", false);
    });
  }

  function chart(parent, title, series, xName, integerX) {
    const box = document.createElement("div");
    box.className = "rp-chart";
    box.innerHTML = `<div class="title">${esc(title)}</div><canvas></canvas><div class="rp-tip" hidden></div>` +
      `<div class="rp-legend">${series.filter(s => !s.faint).map(s => `<span><span class="sw" style="border-color:${s.color};${s.dashed ? "border-top-style:dashed" : ""}"></span> ${esc(s.label)}</span>`).join("")}</div>`;
    parent.appendChild(box);
    const canvas = box.querySelector("canvas");
    const geo = lineChart(canvas, { series, width: width(), height: 220, xLabel: xName, integerX, empty: `No ${title} values.` });
    hover(canvas, box.querySelector(".rp-tip"), () => geo, xName);
  }
}

const points = (history, name) => history.filter(([, m]) => typeof m[name] === "number").map(([e, m]) => [e, m[name]]);

// Losses first, then the rest by name.
function order(a, b) {
  const la = lower(a) ? 0 : 1, lb = lower(b) ? 0 : 1;
  return la - lb || a.localeCompare(b);
}

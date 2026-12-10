// Widget for Tycho.Kino.Versus: two models on the same examples. The findings, the mean
// difference with its interval over all the examples, each group and each slice found (a
// table with a line drawn per row, all on one scale), on how many each one wins, and the
// examples they differ on by most. With several runs of each, a small dot per run under the
// line, and the interval of these very runs as a band inside the one that counts the seeds.
import { esc, mount, note, said, num, niceTicks, tickFormat, seriesColor, INK, INK2, INK3, GRID, AXIS } from "./ui.js";

const PLOT = 300;

export function init(ctx, data) {
  const $ = mount(ctx, `
    <style>
      .vs-body { display: flex; flex-direction: column; gap: 14px; }
      .vs-scroll { position: relative; overflow-x: auto; }
      .vs-lines { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
      .vs-lines th { font-weight: 500; color: ${INK2}; text-align: right; padding: 0 10px 4px; vertical-align: bottom; white-space: nowrap; }
      .vs-lines th.label { text-align: left; padding-left: 0; }
      .vs-lines th i, .vs-examples h4 i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }
      .vs-lines td { padding: 0 10px; text-align: right; white-space: nowrap; }
      .vs-lines td.label { text-align: left; padding: 3px 14px 3px 0; white-space: normal; min-width: 130px; max-width: 250px; line-height: 1.3; }
      .vs-lines td.plot { padding: 0; }
      .vs-lines th.plot { padding: 0 0 4px; }
      .vs-lines td.plot svg { display: block; }
      .vs-lines tr.section td { text-align: left; color: ${INK2}; padding: 9px 0 2px; font-size: 11.5px; }
      .vs-lines tr.all td.label { font-weight: 600; }
      .vs-lines tr.line:hover td { background: #f7f7f9; }
      .vs-lines tr.lost td { color: ${INK3}; }
      .vs-sides { display: flex; justify-content: space-between; width: ${PLOT}px; font-weight: 500; font-size: 11.5px; color: ${INK2}; }
      .vs-share { display: grid; grid-template-columns: max-content minmax(160px, 420px); gap: 5px 12px; align-items: center; font-size: 12px; }
      .vs-share .bar { display: flex; gap: 2px; height: 18px; }
      .vs-share .bar span { border-radius: 4px; min-width: 2px; }
      .vs-share .n { color: ${INK2}; font-variant-numeric: tabular-nums; grid-column: 2; margin-top: -3px; }
      .vs-examples { display: flex; flex-wrap: wrap; gap: 14px 34px; }
      .vs-examples h4 { margin: 0 0 2px; font-size: 12.5px; font-weight: 600; }
    </style>
    <div>
      <div class="tv-head"><span class="tv-title"></span><span class="tv-sub"></span></div>
      <div class="vs-body">
        <div class="findings"></div>
        <div class="vs-scroll"><table class="vs-lines"></table><div class="tv-tip" hidden></div></div>
        <div class="vs-share"></div>
        <div class="vs-examples"></div>
        <div class="muted legend" style="font-size:12px;max-width:820px"></div>
      </div>
    </div>`);

  const [first, second] = data.names;
  const color = name => seriesColor(data.names.indexOf(name));
  const digits = data.n >= 1000 ? 2 : 1;
  const error = v => (typeof v !== "number" ? "-" : data.rate ? `${(v * 100).toFixed(digits)}%` : num(v));
  const signed = (v, text) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${text}`;
  const diff = v => (typeof v !== "number" ? "-" : signed(v, data.rate ? (Math.abs(v) * 100).toFixed(digits) : num(Math.abs(v))));
  const unit = data.rate ? " points" : "";
  const units = n => (data.group && typeof n === "number" ? `, ${data.group.name}: ${n}` : "");
  const dot = name => `<i style="background:${color(name)}"></i>`;
  const runs = data.runs, ROW = runs ? 34 : 26;

  // One scale for every line: all the differences and 0, and the intervals unless one is so
  // wide that it would flatten the rest (it then ends in an arrow at the edge).
  const lines = data.sections.flatMap(s => s.rows).filter(r => typeof r.diff === "number");
  const size = Math.max(...lines.map(r => Math.abs(r.diff)), ...data.sections[0].rows.flatMap(r => (r.interval || []).map(Math.abs)));
  const within = v => Math.max(-2 * size, Math.min(2 * size, v));
  const ends = [0, ...lines.flatMap(r => [r.diff, ...(r.interval || []).map(within), ...(r.dots || []).map(([v]) => within(v))])];
  let lo = Math.min(...ends), hi = Math.max(...ends);
  if (!(hi > lo)) { lo = -1; hi = 1; }
  const room = (hi - lo) * 0.06;
  lo -= room; hi += room;
  const X = v => ((v - lo) / (hi - lo)) * PLOT;
  const ticks = niceTicks(lo, hi, 5);
  const scaled = data.rate ? ticks.map(t => t * 100) : ticks;
  const format = tickFormat(scaled);

  const grid = h => ticks.map(t => `<line x1="${X(t)}" x2="${X(t)}" y1="0" y2="${h}" stroke="${GRID}"/>`).join("") +
    `<line x1="${X(0)}" x2="${X(0)}" y1="0" y2="${h}" stroke="${INK2}"/>`;

  function mark(r) {
    const h = ROW, m = runs && !runs.paired ? h / 2 : runs ? 13 : h / 2;
    if (typeof r.diff !== "number") return `<svg width="${PLOT}" height="${h}">${grid(h)}</svg>`;
    const c = r.better ? color(r.better) : INK3;
    let bar = "", dots = "";
    if (r.dots) {
      // In pairs, the seeds under the line; if not, the runs of each on their own side of it.
      dots = r.dots.filter(([v]) => v >= lo && v <= hi).map(([v, of]) =>
        `<circle cx="${X(v)}" cy="${of === 0 ? m - 11 : m + 11}" r="2.5" fill="${of === null ? INK2 : seriesColor(of)}" fill-opacity="0.65"/>`).join("");
      if (r.these) {
        const [a, b] = r.these.map(v => X(Math.max(lo, Math.min(hi, v))));
        dots += `<rect x="${a}" y="${m - 4}" width="${Math.max(1, b - a)}" height="8" rx="2" fill="${c}" fill-opacity="0.22"/>`;
      }
    }
    if (r.interval) {
      const [a, b] = r.interval.map(v => X(Math.max(lo, Math.min(hi, v))));
      const cap = (x, out, side) => (out
        ? `<path d="M${x} ${m} l${-side * 6} -4 v8 z" fill="${c}"/>`
        : `<line x1="${x}" x2="${x}" y1="${m - 4}" y2="${m + 4}" stroke="${c}" stroke-width="1.5"/>`);
      bar = `<line x1="${a}" x2="${b}" y1="${m}" y2="${m}" stroke="${c}" stroke-width="2"/>` +
        cap(a, r.interval[0] < lo, -1) + cap(b, r.interval[1] > hi, 1);
    }
    const point = r.better
      ? `<circle cx="${X(r.diff)}" cy="${m}" r="5" fill="${c}" stroke="white" stroke-width="2"/>`
      : `<circle cx="${X(r.diff)}" cy="${m}" r="4" fill="white" stroke="${c}" stroke-width="2"/>`;
    return `<svg width="${PLOT}" height="${h}">${grid(h)}${dots}${bar}${point}</svg>`;
  }

  const axis = `<svg width="${PLOT}" height="20"><line x1="0" x2="${PLOT}" y1="0.5" y2="0.5" stroke="${AXIS}"/>${ticks
    .map((t, i) => `<text x="${Math.max(17, Math.min(PLOT - 17, X(t)))}" y="14" text-anchor="middle" font-size="11" fill="${INK2}">${format(scaled[i])}</text>`)
    .join("")}</svg>`;

  $(".tv-title").textContent = `${first} and ${second} on the same examples`;
  $(".tv-sub").textContent = `${data.metric} · ${data.n} examples${units(data.group && data.group.count)}${runs ? ` · ${counted(runs)}` : ""}`;
  $(".findings").innerHTML = data.findings.map(f => note({ level: f.level, title: f.title, text: f.detail, why: f.hint })).join("");

  const all = data.sections.flatMap((s, i) => s.rows.map((r, j) => ({ r, i, j })));
  let k = 0;
  $(".vs-lines").innerHTML = `
    <tr><th class="label"></th><th title="${esc(first)}">${dot(first)}${esc(short(first, 16))}</th><th title="${esc(second)}">${dot(second)}${esc(short(second, 16))}</th>
      <th class="plot"><div class="vs-sides"><span>← ${esc(short(second, 13))} better</span><span>${esc(short(first, 13))} better →</span></div></th>
      <th>difference${unit ? ", points" : ""}</th><th>examples</th></tr>
    ${data.sections.map(s => `
      ${s.title ? `<tr class="section"><td colspan="6">${esc(s.title)}</td></tr>` : ""}
      ${s.rows.map(r => `<tr class="line${s.title ? "" : " all"}${r.held === false ? " lost" : ""}" data-k="${k++}"><td class="label">${esc(r.label)}${r.held === false ? " (did not hold)" : ""}</td>
        <td>${error(r.errors && r.errors[0])}</td><td>${error(r.errors && r.errors[1])}</td><td class="plot">${mark(r)}</td><td>${diff(r.diff)}</td><td>${r.count}</td></tr>`).join("")}`).join("")}
    <tr><td></td><td></td><td></td><td class="plot">${axis}</td><td></td><td></td></tr>`;

  const tip = $(".vs-scroll .tv-tip");
  ctx.root.querySelectorAll(".vs-lines tr.line").forEach(tr => {
    const { r } = all[Number(tr.dataset.k)];
    tr.onmousemove = ev => {
      const said = r.better ? `${r.better} does better` : typeof r.diff === "number" ? "not clearly different" : "no example of it";
      tip.innerHTML = `<b>${esc(r.label)}</b><br>${esc(said)}<br><span class="m">difference</span> ${diff(r.diff)}${unit}` +
        (r.interval ? `<br><span class="m">95% interval</span> ${diff(r.interval[0])} to ${diff(r.interval[1])}${unit}` : "") +
        (r.these ? `<br><span class="m">for these runs</span> ${diff(r.these[0])} to ${diff(r.these[1])}${unit}` : "") +
        (r.dots ? byRun(r) : "") +
        `<br><span class="m">examples</span> ${r.count}${esc(units(r.units))}`;
      tip.hidden = false;
      const box = $(".vs-scroll").getBoundingClientRect();
      tip.style.left = `${Math.max(0, Math.min(ev.clientX - box.left + 14, box.width - tip.offsetWidth - 4))}px`;
      // Over the last lines it goes above the pointer: below there is no room.
      const y = ev.clientY - box.top, over = y + 18 + tip.offsetHeight > box.height;
      tip.style.top = `${over ? Math.max(0, y - tip.offsetHeight - 12) : y + 18}px`;
    };
    tr.onmouseleave = () => (tip.hidden = true);
  });

  // On how many each errs less, the second on the left, as in the lines above.
  const share = (label, [a, even, b]) => {
    const parts = [[b, color(second)], [even, "#dcdce0"], [a, color(first)]].filter(([n]) => n > 0);
    return `<span>${esc(label)}</span><div class="bar">${parts.map(([n, c]) => `<span style="flex:${n};background:${c}"></span>`).join("")}</div>
      <span class="n">${esc(second)} errs less on ${b}, ${esc(first)} on ${a}${even ? `, even on ${even}` : ""}</span>`;
  };
  $(".vs-share").innerHTML = share("by example", data.wins.rows) + (data.wins.groups ? share(`by ${data.group.name}`, data.wins.groups) : "") +
    (runs ? share(runs.paired ? "by seed" : runs.counts.every(Boolean) ? "by pair of runs" : "by run", runs.wins) : "");

  const text = list => typeof list[0].text === "string";
  const top = (name, list) => (list.length ? `<div><h4>${dot(name)}Where ${esc(name)} wins by most</h4>
    <table class="tv-table"><tr><th class="n">row</th>${text(list) ? "<th>text</th>" : ""}<th class="n" title="${esc(first)}">${esc(short(first, 16))}</th><th class="n" title="${esc(second)}">${esc(short(second, 16))}</th><th class="n">difference</th></tr>
    ${list.slice(0, 8).map(e => `<tr><td class="n">${e.row}</td>${text(list) ? `<td>${said(e.text)}</td>` : ""}<td class="n">${cell(e.errors[0])}</td><td class="n">${cell(e.errors[1])}</td><td class="n">${data.rate ? diff(e.diff) : signed(e.diff, num(Math.abs(e.diff)))}</td></tr>`).join("")}</table></div>` : "");
  // Right or wrong has no "by most": the rows are enough.
  const right = (name, list) => (!list.length ? "" : text(list) ? `<div><h4>${dot(name)}Only ${esc(name)} gets right</h4>
    <table class="tv-table">${list.slice(0, 8).map(e => `<tr><td class="n">${e.row}</td><td>${said(e.text)}</td></tr>`).join("")}</table>${wins(name) > 8 ? `<div class="muted" style="font-size:12px">8 of ${wins(name)}</div>` : ""}</div>` : `<div><h4>${dot(name)}Only ${esc(name)} gets right</h4>
    <div class="muted" style="font-size:12px;max-width:360px">rows ${list.slice(0, 20).map(e => e.row).join(", ")}${wins(name) > Math.min(20, list.length) ? "…" : ""}</div></div>`);
  const wins = name => data.wins.rows[name === first ? 0 : 2];
  const cell = data.rate ? error : num;
  const list = data.rate && !runs ? right : top;
  $(".vs-examples").innerHTML = list(second, data.examples[1]) + list(first, data.examples[0]);
  $(".legend").innerHTML = `The difference is the ${esc(data.metric)} of ${esc(second)} less that of ${esc(first)}, example by example: to the left of 0, ${esc(second)} does better. The bars are 95% intervals${data.group ? `, with the rows of the same ${esc(data.group.name)} counted together` : ""}. A full dot: clearly better there, allowing for how many groups were looked at; a hollow one: it may be chance.${runs ? legend() : ""}`;

  // "3 runs of each", "new: 3 runs, old as it is".
  function counted({ counts: [a, b], paired }) {
    if (a === b) return `${a} ${paired ? "seeds, the same for both" : "runs of each"}`;
    return `${esc(first)}: ${a ? `${a} runs` : "one model"}, ${esc(second)}: ${b ? `${b} runs` : "one model"}`;
  }

  function legend() {
    const each = runs.paired
      ? "The small dots are the seeds: the difference between the two runs of each."
      : `The small dots are the runs, in the color of their own: each against the mean of the other.`;
    return ` Errors are means over the runs. ${each} The bar counts their luck: it is for other runs of the same training. The band inside is for these very ones.`;
  }

  function byRun(r) {
    const of = who => r.dots.filter(d => d[1] === who).map(d => d[0]);
    const list = all => (all.length > 6 ? `${diff(Math.min(...all))} to ${diff(Math.max(...all))} (${all.length})` : all.map(diff).join(", "));
    const line = (label, all) => (all.length ? `<br><span class="m">${esc(label)}</span> ${list(all)}` : "");
    return runs.paired ? line("by seed", of(null)) : line(`runs of ${short(second, 16)}`, of(1)) + line(`runs of ${short(first, 16)}`, of(0));
  }

  function short(s, n) { return s.length > n ? `${s.slice(0, n - 1).trim()}…` : s; }
}

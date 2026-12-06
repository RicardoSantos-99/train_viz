// Widget for TrainViz.Kino.Progress: progress, timing, latest metrics and the
// pause / stop buttons. The server sends ready values; the browser only ticks the clock.

const fmtTime = ms => {
  if (ms == null) return "–";
  const s = Math.round(ms / 1000), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
};
const fmtNum = v => (Math.abs(v) >= 1000 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(2) : v.toFixed(4));
const label = k => k.replace(/^validation_/, "val ");

const STATUS = {
  waiting: ["#9ca3af", "waiting for training…"],
  running: ["#16a34a", "running"],
  paused: ["#d97706", "paused"],
  pausing: ["#d97706", "pausing…"],
  stopping: ["#dc2626", "stopping…"],
  stopped: ["#dc2626", "stopped"],
  done: ["#2563eb", "done"],
};

export function init(ctx, state) {
  ctx.root.innerHTML = `
    <style>
      .tp { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; border: 1px solid #e5e7eb; border-radius: 10px; padding: 12px 14px; }
      .tp-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
      .tp-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
      .tp-status { font-weight: 600; }
      .tp-run { color: #6b7280; }
      .tp-buttons { margin-left: auto; display: flex; gap: 6px; }
      .tp button { font: inherit; border: 1px solid #d1d5db; background: white; border-radius: 6px; padding: 3px 12px; cursor: pointer; }
      .tp button:hover:not(:disabled) { background: #f3f4f6; }
      .tp button:disabled { opacity: .4; cursor: default; }
      .tp button.tp-stop { color: #b91c1c; border-color: #fecaca; }
      .tp-bar { height: 8px; background: #f3f4f6; border-radius: 4px; margin: 10px 0 6px; overflow: hidden; }
      .tp-fill { height: 100%; background: #2563eb; }
      .tp-line { display: flex; gap: 18px; flex-wrap: wrap; color: #4b5563; font-variant-numeric: tabular-nums; }
      .tp-line b { color: #111827; font-weight: 600; }
      .tp-metrics { margin-top: 6px; }
    </style>
    <div class="tp">
      <div class="tp-top">
        <span class="tp-dot"></span><span class="tp-status"></span><span class="tp-run"></span>
        <span class="tp-buttons">
          <button class="tp-pause">Pause</button>
          <button class="tp-stop">Stop</button>
        </span>
      </div>
      <div class="tp-bar"><div class="tp-fill" style="width:0"></div></div>
      <div class="tp-line tp-times"></div>
      <div class="tp-line tp-metrics"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  let s = state, receivedAt = Date.now();

  $(".tp-pause").addEventListener("click", () => {
    ctx.pushEvent("control", { action: s.control === "pause" ? "resume" : "pause" });
  });
  $(".tp-stop").addEventListener("click", () => ctx.pushEvent("control", { action: "stop" }));

  ctx.handleEvent("state", next => { s = next; receivedAt = Date.now(); draw(); });

  function status() {
    if (s.status === "running" && s.control === "pause") return "paused";
    if (s.status === "running" && s.control === "stop") return "stopping";
    return s.status;
  }

  function draw() {
    const st = status();
    const [color, text] = STATUS[st] || STATUS.waiting;
    $(".tp-dot").style.background = color;
    $(".tp-status").textContent = text;
    $(".tp-run").textContent = s.run ? `· ${s.run}` : "";

    const active = s.status === "running";
    $(".tp-pause").disabled = !active || s.control === "stop";
    $(".tp-pause").textContent = s.control === "pause" ? "Resume" : "Pause";
    $(".tp-stop").disabled = !active || s.control === "stop";

    const frac = s.total ? Math.min(1, s.completed / s.total) : 0;
    $(".tp-fill").style.width = `${(s.status === "done" ? 1 : frac) * 100}%`;
    $(".tp-fill").style.background = color;

    // The clock keeps ticking between events, except when paused or finished.
    const ticking = active && s.control === "run";
    const elapsed = s.elapsed + (ticking ? Date.now() - receivedAt : 0);
    const eta = s.eta != null && ticking ? Math.max(0, s.eta - (Date.now() - receivedAt)) : s.eta;

    const parts = [];
    if (s.epoch != null) parts.push(`epoch <b>${s.completed}</b>${s.total ? ` / ${s.total}` : ""}${s.total ? ` (${Math.round(frac * 100)}%)` : ""}`);
    if (s.step) parts.push(`step <b>${s.step.toLocaleString()}</b>`);
    if (s.rate) parts.push(`<b>${s.rate >= 10 ? Math.round(s.rate) : s.rate.toFixed(1)}</b> steps/s`);
    parts.push(`elapsed <b>${fmtTime(elapsed)}</b>`);
    if (eta != null) parts.push(`left ≈ <b>${fmtTime(eta)}</b>`);
    $(".tp-times").innerHTML = parts.map(p => `<span>${p}</span>`).join("");

    $(".tp-metrics").innerHTML = (s.metrics || []).map(([k, v]) => `<span>${label(k)} <b>${fmtNum(v)}</b></span>`).join("");
  }

  setInterval(() => { if (s.status === "running") draw(); }, 1000);
  draw();
}

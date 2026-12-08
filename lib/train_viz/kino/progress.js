// Widget for TrainViz.Kino.Progress: progress, timing, latest metrics and the
// pause / stop buttons. The server sends ready values; the browser only ticks the clock.

const fmtTime = ms => {
  if (ms == null) return "–";
  const s = Math.round(ms / 1000), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
};
const fmtNum = v => (Math.abs(v) >= 1000 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(2) : v.toFixed(4));
const label = k => k.replace(/^validation_/, "val ");
const fmtLr = v => (v >= 0.01 && v < 100 ? +v.toPrecision(3) + "" : v.toExponential(2));
const esc = t => String(t).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const STATUS = {
  waiting: ["#9ca3af", "waiting for training…"],
  running: ["#16a34a", "running"],
  paused: ["#d97706", "paused"],
  pausing: ["#d97706", "pausing…"],
  stopping: ["#dc2626", "stopping…"],
  stopped: ["#dc2626", "stopped"],
  failed: ["#b91c1c", "failed"],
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
      .tp-tune { display: none; align-items: center; gap: 8px; margin-top: 10px; padding-top: 8px; border-top: 1px solid #f3f4f6; flex-wrap: wrap; }
      .tp-tune input[type=range] { width: 160px; }
      .tp-lr { font-variant-numeric: tabular-nums; min-width: 64px; font-weight: 600; }
      .tp button.tp-small { padding: 1px 7px; }
      .tp-ckpt-info { color: #6b7280; }
      .tp-changes { margin-top: 6px; color: #4b5563; font-size: 12px; }
      .tp-changes div { padding: 1px 0; }
      .tp-changes .tp-at { color: #9ca3af; margin-right: 6px; }
      .tp-changes .tp-err { color: #b91c1c; }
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
      <div class="tp-tune">
        <span class="tp-lr-box">learning rate
          <button class="tp-small tp-half" title="halve the learning rate">÷2</button>
          <input type="range" class="tp-slider" min="-100" max="100" step="1" value="0">
          <button class="tp-small tp-double" title="double the learning rate">×2</button>
          <span class="tp-lr"></span>
        </span>
        <button class="tp-ckpt" title="keep the training's state now">Checkpoint</button>
        <span class="tp-ckpt-info"></span>
      </div>
      <div class="tp-changes"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  let s = state, receivedAt = Date.now();

  $(".tp-pause").addEventListener("click", () => {
    ctx.pushEvent("control", { action: s.control === "pause" ? "resume" : "pause" });
  });
  $(".tp-stop").addEventListener("click", () => ctx.pushEvent("control", { action: "stop" }));

  // The slider spans 1/100 to 100 times the learning rate the run started with.
  let base = s.learning_rate;
  const toSlider = lr => Math.round(50 * Math.log10(lr / base));
  const fromSlider = v => base * Math.pow(10, v / 50);
  const setLr = lr => ctx.pushEvent("learning_rate", { value: lr });
  $(".tp-slider").addEventListener("input", e => { $(".tp-lr").textContent = fmtLr(fromSlider(+e.target.value)); });
  $(".tp-slider").addEventListener("change", e => setLr(fromSlider(+e.target.value)));
  $(".tp-half").addEventListener("click", () => setLr(s.learning_rate / 2));
  $(".tp-double").addEventListener("click", () => setLr(s.learning_rate * 2));
  $(".tp-ckpt").addEventListener("click", () => ctx.pushEvent("checkpoint", {}));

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

    // Changes while it trains: shown for a run that can take them (an Axon loop).
    const tunable = s.learning_rate != null;
    $(".tp-tune").style.display = active || tunable || s.checkpoints ? "flex" : "none";
    $(".tp-lr-box").style.display = tunable ? "" : "none";
    if (tunable) {
      if (document.activeElement !== $(".tp-slider")) $(".tp-slider").value = toSlider(s.learning_rate);
      $(".tp-lr").textContent = fmtLr(s.learning_rate);
    }
    $(".tp-half").disabled = $(".tp-double").disabled = $(".tp-slider").disabled = !active;
    $(".tp-ckpt").disabled = !active;
    const last = s.last_checkpoint;
    $(".tp-ckpt-info").textContent = s.checkpoints
      ? `${s.checkpoints} kept · last at epoch ${last.epoch} (${last.reason})`
      : "";
    $(".tp-changes").innerHTML = (s.changes || []).map(c =>
      `<div><span class="tp-at">${esc(c.at)}</span><span class="${c.error ? "tp-err" : ""}">${esc(c.text)}</span></div>`).join("");
  }

  setInterval(() => { if (s.status === "running") draw(); }, 1000);
  draw();

  // Last: Livebook hands over an event that came early inside this call.
  ctx.handleEvent("state", next => {
    const started = next.status === "running" && s.status !== "running";
    if (next.learning_rate != null && (base == null || started)) base = next.learning_rate;
    s = next; receivedAt = Date.now(); draw();
  });
}

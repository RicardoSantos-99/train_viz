// Widget do TreinoViz.Kino.Geracoes: aptidão da população por geração, distribuição
// da geração escolhida e diversidade dos genes.

const W = 600, H = 250, HW = 150, DH = 84;
const M = { e: 52, d: 12, t: 10, b: 24 };
const COR = {
  ponto: "rgba(75, 85, 99, 0.22)", faixa: "rgba(37, 99, 235, 0.14)",
  melhor: "#16a34a", media: "#2563eb", pior: "#dc2626", recorde: "#14532d",
  div: "#7c3aed", eixo: "#9ca3af", grade: "#f3f4f6", texto: "#6b7280",
};
const MAX_PONTOS_TOTAL = 120000;

function tela(canvas, w, h) {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = w * dpr; canvas.height = h * dpr;
  canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return g;
}

// Marcas "redondas" num intervalo (1, 2, 5 × 10^k).
function marcas(a, b, n = 5) {
  const passo0 = (b - a) / n || 1;
  const mag = Math.pow(10, Math.floor(Math.log10(passo0)));
  const passo = [1, 2, 5, 10].map(m => m * mag).find(p => p >= passo0) || passo0;
  const r = [];
  for (let v = Math.ceil(a / passo) * passo; v <= b + passo * 1e-9; v += passo) r.push(+v.toPrecision(12));
  return r;
}

const fmt = v => {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return a >= 100 ? v.toFixed(1) : a >= 10 ? v.toFixed(2) : v.toFixed(3);
};

export function init(ctx, payload) {
  const opts = payload.opts;
  const hist = payload.historico;
  let foco = null; // índice da geração sob o mouse
  let pendente = false;

  ctx.root.innerHTML = `
    <style>
      .tg { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; position: relative; }
      .tg-topo { display: flex; gap: 14px; align-items: baseline; flex-wrap: wrap; margin-bottom: 6px; }
      .tg-titulo { font-weight: 600; font-size: 15px; }
      .tg-info { color: #4b5563; font-variant-numeric: tabular-nums; }
      .tg-info b { color: #111827; font-weight: 600; }
      .tg-alerta { color: #b45309; }
      .tg-linha { display: flex; gap: 6px; align-items: flex-start; }
      .tg-rotulo { font-size: 12px; color: #6b7280; margin: 2px 0 2px ${M.e}px; }
      .tg-legenda { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: #4b5563; margin: 4px 0 0 ${M.e}px; }
      .tg-legenda i { display: inline-block; width: 14px; height: 3px; margin-right: 5px; vertical-align: middle; }
      .tg-dica { position: absolute; pointer-events: none; background: rgba(17,24,39,.92); color: white;
                 font-size: 12px; padding: 6px 8px; border-radius: 6px; font-variant-numeric: tabular-nums;
                 white-space: nowrap; display: none; z-index: 2; line-height: 1.45; }
      .tg-vazio { color: #9ca3af; padding: 24px 0 24px ${M.e}px; }
      canvas { display: block; }
    </style>
    <div class="tg">
      <div class="tg-topo"><span class="tg-titulo"></span><span class="tg-info"></span></div>
      <div class="tg-vazio">aguardando a primeira geração…</div>
      <div class="tg-graficos" style="display:none">
        <div class="tg-linha">
          <canvas class="tg-apt"></canvas>
          <div><canvas class="tg-hist"></canvas></div>
        </div>
        <div class="tg-legenda">
          <span><i style="background:${COR.melhor}"></i>melhor</span>
          <span><i style="background:${COR.media}"></i>média</span>
          <span><i style="background:${COR.pior}"></i>pior</span>
          <span><i style="background:${COR.faixa};height:9px"></i>1º–3º quartil</span>
          <span><i style="background:${COR.ponto};height:4px;width:4px"></i>indivíduos</span>
          <span><i style="border-top:2px dashed ${COR.recorde};height:0"></i>recorde</span>
        </div>
        <div class="tg-rotulo tg-rotulo-div">diversidade (desvio padrão médio dos genes)</div>
        <canvas class="tg-div"></canvas>
      </div>
      <div class="tg-dica"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  $(".tg-titulo").textContent = opts.titulo;
  const cApt = $(".tg-apt"), cHist = $(".tg-hist"), cDiv = $(".tg-div");
  const gApt = tela(cApt, W, H), gHist = tela(cHist, HW, H), gDiv = tela(cDiv, W, DH);
  const dica = $(".tg-dica");

  // O desenho vem num setTimeout: um evento entregue ainda durante o init não usa nada
  // antes de existir, e uma rajada de gerações vira um desenho só.
  ctx.handleEvent("geracao", r => {
    hist.push(r);
    agendar();
  });

  cApt.addEventListener("mousemove", ev => {
    if (!hist.length) return;
    const caixa = cApt.getBoundingClientRect();
    const px = ev.clientX - caixa.left;
    const { x0, x1 } = dominioX();
    const g = x0 + ((px - M.e) / (W - M.e - M.d)) * (x1 - x0);
    let melhor = 0;
    hist.forEach((r, i) => { if (Math.abs(r.g - g) < Math.abs(hist[melhor].g - g)) melhor = i; });
    foco = melhor;
    desenhar();
    mostrarDica(ev, hist[foco]);
  });
  cApt.addEventListener("mouseleave", () => { foco = null; dica.style.display = "none"; desenhar(); });

  function agendar() {
    if (pendente) return;
    pendente = true;
    setTimeout(() => { pendente = false; desenhar(); }, 30);
  }

  function dominioX() {
    const x0 = hist[0].g, x1 = hist[hist.length - 1].g;
    return { x0, x1: x1 > x0 ? x1 : x0 + 1 };
  }

  function dominioY() {
    if (opts.faixa) return { y0: opts.faixa[0], y1: opts.faixa[1] };
    let y0 = Infinity, y1 = -Infinity;
    for (const r of hist) { if (r.pior < y0) y0 = r.pior; if (r.melhor > y1) y1 = r.melhor; }
    if (y1 - y0 < 1e-9) { y0 -= 1; y1 += 1; }
    const folga = (y1 - y0) * 0.05;
    return { y0: y0 - folga, y1: y1 + folga };
  }

  // Recorde acumulado e a geração em que foi batido pela última vez.
  function recordes() {
    let rec = -Infinity, quando = null;
    const serie = hist.map(r => {
      if (r.melhor > rec + 1e-12) { rec = r.melhor; quando = r.g; }
      return rec;
    });
    return { serie, rec, quando };
  }

  function desenhar() {
    if (!hist.length) return;
    $(".tg-vazio").style.display = "none";
    $(".tg-graficos").style.display = "";

    const { x0, x1 } = dominioX();
    const { y0, y1 } = dominioY();
    const pw = W - M.e - M.d, ph = H - M.t - M.b;
    const X = g => M.e + ((g - x0) / (x1 - x0)) * pw;
    const Y = v => M.t + (1 - (v - y0) / (y1 - y0)) * ph;
    const { serie, rec, quando } = recordes();
    const ultima = hist[hist.length - 1];
    const mostrada = foco === null ? ultima : hist[foco];

    // Topo
    const parado = ultima.g - quando;
    const div = ultima.div === null || ultima.div === undefined ? "" : ` · diversidade <b>${fmt(ultima.div)}</b>`;
    $(".tg-info").innerHTML =
      `geração <b>${ultima.g}</b> · melhor <b>${fmt(ultima.melhor)}</b> · média ${fmt(ultima.media)}` +
      ` · recorde <b>${fmt(rec)}</b> (geração ${quando})${div}` +
      (parado >= 10 ? ` · <span class="tg-alerta">sem melhorar há ${parado} gerações</span>` : "");

    // Eixos e grade
    gApt.clearRect(0, 0, W, H);
    gApt.font = "11px Inter, system-ui, sans-serif";
    gApt.fillStyle = COR.texto;
    gApt.textAlign = "right"; gApt.textBaseline = "middle";
    const ms = marcas(y0, y1);
    const casas = ms.length > 1 ? Math.max(0, Math.min(6, -Math.floor(Math.log10(ms[1] - ms[0]) + 1e-9))) : 2;
    for (const v of ms) {
      const y = Y(v);
      if (y < M.t - 1 || y > H - M.b + 1) continue;
      gApt.fillStyle = COR.grade; gApt.fillRect(M.e, Math.round(y), pw, 1);
      gApt.fillStyle = COR.texto; gApt.fillText(v.toFixed(casas), M.e - 6, y);
    }
    gApt.textAlign = "center"; gApt.textBaseline = "top";
    for (const g of marcas(x0, x1, 8).filter(Number.isInteger)) gApt.fillText(g, X(g), H - M.b + 6);
    gApt.fillStyle = COR.eixo; gApt.fillRect(M.e, H - M.b, pw, 1);

    gApt.save();
    gApt.beginPath(); gApt.rect(M.e, M.t - 2, pw, ph + 4); gApt.clip();

    // Indivíduos (amostra se houver pontos demais)
    const total = hist.reduce((s, r) => s + r.pontos.length, 0);
    const salto = Math.max(1, Math.ceil(total / MAX_PONTOS_TOTAL));
    gApt.fillStyle = COR.ponto;
    for (let i = 0; i < hist.length; i += salto) {
      const x = X(hist[i].g);
      for (const v of hist[i].pontos) gApt.fillRect(x - 1, Y(v) - 1, 2.2, 2.2);
    }

    // Faixa entre os quartis
    if (hist.length > 1) {
      gApt.beginPath();
      hist.forEach((r, i) => (i ? gApt.lineTo(X(r.g), Y(r.q3)) : gApt.moveTo(X(r.g), Y(r.q3))));
      for (let i = hist.length - 1; i >= 0; i--) gApt.lineTo(X(hist[i].g), Y(hist[i].q1));
      gApt.closePath(); gApt.fillStyle = COR.faixa; gApt.fill();
    }

    const linha = (valores, cor, largura, tracejado = []) => {
      gApt.beginPath();
      valores.forEach((v, i) => (i ? gApt.lineTo(X(hist[i].g), Y(v)) : gApt.moveTo(X(hist[i].g), Y(v))));
      gApt.setLineDash(tracejado); gApt.strokeStyle = cor; gApt.lineWidth = largura; gApt.stroke();
      gApt.setLineDash([]);
      if (valores.length === 1) { gApt.fillStyle = cor; gApt.fillRect(X(hist[0].g) - 2, Y(valores[0]) - 2, 4, 4); }
    };
    linha(hist.map(r => r.pior), COR.pior, 1);
    linha(hist.map(r => r.media), COR.media, 1.5);
    linha(serie, COR.recorde, 1, [4, 3]);
    linha(hist.map(r => r.melhor), COR.melhor, 2);

    if (foco !== null) {
      gApt.fillStyle = "rgba(17,24,39,.35)";
      gApt.fillRect(Math.round(X(mostrada.g)), M.t, 1, ph);
    }
    gApt.restore();

    desenharHistograma(mostrada, Y, y0, y1);
    desenharDiversidade(X, mostrada);
  }

  function desenharHistograma(r, Y, y0, y1) {
    gHist.clearRect(0, 0, HW, H);
    const BINS = 24, contagem = new Array(BINS).fill(0);
    for (const v of r.pontos) {
      const i = Math.floor(((v - y0) / (y1 - y0)) * BINS);
      if (i >= 0 && i < BINS) contagem[i]++;
    }
    const max = Math.max(1, ...contagem);
    const altura = (H - M.t - M.b) / BINS, larg = HW - 34;
    gHist.fillStyle = "rgba(75, 85, 99, 0.45)";
    contagem.forEach((c, i) => {
      if (!c) return;
      const y = M.t + (BINS - 1 - i) * altura;
      gHist.fillRect(4, y + 0.5, (c / max) * larg, Math.max(1, altura - 1));
    });
    const marca = (v, cor) => { gHist.fillStyle = cor; gHist.fillRect(0, Math.round(Y(v)), larg + 8, 1.5); };
    marca(r.media, COR.media);
    marca(r.melhor, COR.melhor);
    gHist.fillStyle = COR.eixo; gHist.fillRect(3, M.t, 1, H - M.t - M.b);
    gHist.font = "11px Inter, system-ui, sans-serif"; gHist.fillStyle = COR.texto;
    gHist.textAlign = "left"; gHist.textBaseline = "top";
    gHist.fillText(`geração ${r.g}`, 4, H - M.b + 6);
    if (r.n > r.pontos.length) gHist.fillText(`(${r.pontos.length} de ${r.n})`, 4, H - M.b + 18);
  }

  function desenharDiversidade(X, mostrada) {
    gDiv.clearRect(0, 0, W, DH);
    const comDiv = hist.filter(r => r.div !== null && r.div !== undefined);
    $(".tg-rotulo-div").style.display = comDiv.length ? "" : "none";
    cDiv.style.display = comDiv.length ? "" : "none";
    if (!comDiv.length) return;
    const t = 6, b = 16, ph = DH - t - b;
    const max = Math.max(1e-9, ...comDiv.map(r => r.div)) * 1.08;
    const Y = v => t + (1 - v / max) * ph;
    gDiv.font = "11px Inter, system-ui, sans-serif"; gDiv.fillStyle = COR.texto;
    gDiv.textAlign = "right"; gDiv.textBaseline = "middle";
    gDiv.fillText(fmt(max / 1.08), M.e - 6, Y(max / 1.08)); gDiv.fillText("0", M.e - 6, Y(0));
    gDiv.fillStyle = COR.grade; gDiv.fillRect(M.e, Math.round(Y(max / 1.08)), W - M.e - M.d, 1);
    gDiv.fillStyle = COR.eixo; gDiv.fillRect(M.e, Math.round(Y(0)), W - M.e - M.d, 1);
    gDiv.beginPath();
    comDiv.forEach((r, i) => (i ? gDiv.lineTo(X(r.g), Y(r.div)) : gDiv.moveTo(X(r.g), Y(r.div))));
    gDiv.lineTo(X(comDiv[comDiv.length - 1].g), Y(0)); gDiv.lineTo(X(comDiv[0].g), Y(0)); gDiv.closePath();
    gDiv.fillStyle = "rgba(124, 58, 237, 0.12)"; gDiv.fill();
    gDiv.beginPath();
    comDiv.forEach((r, i) => (i ? gDiv.lineTo(X(r.g), Y(r.div)) : gDiv.moveTo(X(r.g), Y(r.div))));
    gDiv.strokeStyle = COR.div; gDiv.lineWidth = 1.5; gDiv.stroke();
    if (foco !== null) { gDiv.fillStyle = "rgba(17,24,39,.35)"; gDiv.fillRect(Math.round(X(mostrada.g)), t, 1, ph); }
  }

  function mostrarDica(ev, r) {
    const raiz = ctx.root.querySelector(".tg").getBoundingClientRect();
    dica.innerHTML =
      `<b>geração ${r.g}</b> (${r.n} indivíduos)<br>` +
      `melhor ${fmt(r.melhor)}<br>3º quartil ${fmt(r.q3)}<br>mediana ${fmt(r.mediana)}<br>` +
      `média ${fmt(r.media)}<br>1º quartil ${fmt(r.q1)}<br>pior ${fmt(r.pior)}` +
      (r.div === null || r.div === undefined ? "" : `<br>diversidade ${fmt(r.div)}`);
    dica.style.display = "block";
    let x = ev.clientX - raiz.left + 14;
    if (x + 170 > raiz.width) x = ev.clientX - raiz.left - 180;
    dica.style.left = `${x}px`;
    dica.style.top = `${ev.clientY - raiz.top + 10}px`;
  }

  desenhar();
}

// Widget do TreinoViz.Kino.Decisao: mapa de decisão grande da saída da rede,
// com os pontos de dados por cima, redesenhado a cada época.

import { passagem, pesosDaTopologia } from "./rede.js";

const LADO = 400;                       // área do gráfico, em px CSS
const ME = 48, MD = 12, MT = 10, MB = 40; // margens: esquerda, direita, topo, base
const MAX_HIST = 500;
const PALETA = ["#7c3aed", "#f59e0b", "#0ea5e9", "#10b981", "#ef4444", "#64748b", "#db2777", "#84cc16"];

function hexRgb(h) {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function mistura(cor, a) {
  return cor.map(v => Math.round(255 * (1 - a) + v * a));
}

export function init(ctx, payload) {
  const opts = payload.opts;
  const topo = opts.topologia;
  const historico = payload.historico;
  const X = opts.amostras || [];
  const Y = opts.rotulos || [];

  const nIn = topo.entrada.unidades;
  const ultima = topo.camadas[topo.camadas.length - 1];
  const nOut = ultima.unidades;
  const binario = nOut === 1;
  const limiar = ultima.ativacao === "sigmoid" || ultima.ativacao === "hard_sigmoid" ? 0.5 : 0;
  const ativacoes = topo.camadas.map(c => c.ativacao);

  const nClasses = binario ? 2 : nOut;
  const classes = Array.from({ length: nClasses }, (_, k) =>
    (opts.classes && opts.classes[k]) ?? (binario ? String(k) : `classe ${k}`));
  const cores = classes.map((_, k) => hexRgb(PALETA[k % PALETA.length]));

  const nomeEntrada = i => (opts.entradas && opts.entradas[i]) || `x${i + 1}`;
  const [ea, eb] = opts.eixos;
  const N = opts.resolucao;

  // Faixas das entradas a partir das amostras, com 5% de folga.
  const faixas = Array.from({ length: nIn }, (_, i) => {
    if (!X.length) return [-1, 1];
    const col = X.map(r => r[i]);
    const mn = Math.min(...col), mx = Math.max(...col), f = (mx - mn) * 0.05 || 0.5;
    return [mn - f, mx + f];
  });
  // Entradas fora dos eixos ficam fixas: começam na média das amostras.
  const fixas = Array.from({ length: nIn }, (_, i) =>
    X.length ? X.reduce((s, r) => s + r[i], 0) / X.length : 0);

  let indice = historico.length - 1;
  let aoVivo = true;
  let mostrarPontos = true;
  let destacarErros = true;

  ctx.root.innerHTML = `
    <style>
      .td { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; max-width: ${LADO + ME + MD + 250}px; }
      .td-topo { display: flex; align-items: baseline; gap: 12px; margin-bottom: 6px; flex-wrap: wrap; }
      .td-titulo { font-weight: 600; font-size: 15px; }
      .td-info { color: #6b7280; font-variant-numeric: tabular-nums; }
      .td-corpo { display: flex; gap: 14px; align-items: flex-start; flex-wrap: wrap; }
      .td-corpo canvas { flex: none; }
      .td-lado { display: flex; flex-direction: column; gap: 8px; flex: 1 1 160px; min-width: 150px; max-width: 230px; }
      .td-fixa input { width: 100%; }
      .td-legenda div { display: flex; align-items: center; gap: 6px; margin: 2px 0; }
      .td-cor { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
      .td-linha { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 6px; }
      .td-epocas { flex: 1; min-width: 200px; }
      .td-fixa { display: flex; flex-direction: column; font-variant-numeric: tabular-nums; }
      .td-leitura { color: #374151; min-height: 2.6em; font-variant-numeric: tabular-nums; }
      .td-nota { color: #9ca3af; font-size: 12px; }
      canvas { display: block; cursor: crosshair; }
    </style>
    <div class="td">
      <div class="td-topo">
        <span class="td-titulo">Decisão</span>
        <span class="td-info td-epoca"></span>
        <span class="td-info td-acuracia"></span>
      </div>
      <div class="td-corpo">
        <canvas></canvas>
        <div class="td-lado">
          <div class="td-legenda"></div>
          <label><input type="checkbox" class="td-pontos" checked> mostrar amostras</label>
          <label><input type="checkbox" class="td-erros" checked> destacar erros</label>
          <div class="td-fixas"></div>
          <div class="td-leitura">passe o mouse no mapa</div>
          <div class="td-nota"></div>
        </div>
      </div>
      <div class="td-linha">
        <span>época</span>
        <input type="range" class="td-epocas" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="td-vivo" checked> ao vivo</label>
      </div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const canvas = $("canvas");
  const c2d = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const larg = ME + LADO + MD, alt = MT + LADO + MB;
  canvas.width = larg * dpr; canvas.height = alt * dpr;
  canvas.style.width = `${larg}px`; canvas.style.height = `${alt}px`;
  c2d.scale(dpr, dpr);

  const sliderEpoca = $(".td-epocas"), vivo = $(".td-vivo");
  const rotuloEpoca = $(".td-epoca"), rotuloAcc = $(".td-acuracia"), leitura = $(".td-leitura");

  $(".td-legenda").innerHTML = classes.map((c, k) =>
    `<div><span class="td-cor" style="background:${PALETA[k % PALETA.length]}"></span>${c}</div>`).join("") +
    `<div><span class="td-cor" style="background:white;border:2px solid #111827"></span>erro da rede</div>`;

  if (nIn > 2) {
    $(".td-nota").textContent =
      `Mapa em ${nomeEntrada(ea)} × ${nomeEntrada(eb)}; as outras entradas ficam nos controles. ` +
      `As amostras aparecem projetadas, com seus valores reais nas outras entradas.`;
    const caixa = $(".td-fixas");
    for (let i = 0; i < nIn; i++) {
      if (i === ea || i === eb) continue;
      const [a, b] = faixas[i];
      const w = document.createElement("label");
      w.className = "td-fixa";
      w.innerHTML = `<span>${nomeEntrada(i)}: <b></b></span><input type="range" min="${a}" max="${b}" step="${(b - a) / 200}">`;
      const input = w.querySelector("input"), valor = w.querySelector("b");
      input.value = fixas[i];
      valor.textContent = fixas[i].toFixed(2);
      input.addEventListener("input", () => {
        fixas[i] = Number(input.value);
        valor.textContent = fixas[i].toFixed(2);
        cacheGrade = null;
        desenhar();
      });
      caixa.append(w);
    }
  }

  $(".td-pontos").addEventListener("change", e => { mostrarPontos = e.target.checked; desenhar(); });
  $(".td-erros").addEventListener("change", e => { destacarErros = e.target.checked; desenhar(); });

  sliderEpoca.addEventListener("input", () => {
    indice = Number(sliderEpoca.value);
    aoVivo = indice === historico.length - 1;
    vivo.checked = aoVivo;
    cacheGrade = null;
    desenhar();
  });
  vivo.addEventListener("change", () => {
    aoVivo = vivo.checked;
    if (aoVivo) { indice = historico.length - 1; cacheGrade = null; desenhar(); }
  });

  // Os eventos só guardam o snapshot; o desenho vem depois, num setTimeout: assim um
  // evento entregue ainda durante o init não usa nada antes de existir, e uma rajada
  // de eventos vira um desenho só.
  let agendado = false;
  function agendar() {
    if (agendado) return;
    agendado = true;
    setTimeout(() => { agendado = false; cacheGrade = null; desenhar(); }, 30);
  }
  ctx.handleEvent("snapshot", snap => {
    historico.push(snap);
    if (historico.length > MAX_HIST) { historico.shift(); indice = Math.max(0, indice - 1); }
    sliderEpoca.max = historico.length - 1;
    if (aoVivo) { indice = historico.length - 1; agendar(); }
  });

  // ---------- conta ----------

  // Pontuação de cada classe e a classe escolhida para uma entrada.
  function prever(pesos, x) {
    const acts = passagem(pesos, ativacoes, x);
    const out = acts[acts.length - 1];
    if (binario) {
      const p = out[0];
      return { classe: p >= limiar ? 1 : 0, pont: [limiar - p, p - limiar], saida: out };
    }
    let m = 0;
    out.forEach((v, k) => { if (v > out[m]) m = k; });
    return { classe: m, pont: out, saida: out };
  }

  // Confiança em [0, 1] para pintar o fundo.
  function confianca(r) {
    if (binario) {
      const p = r.saida[0];
      return limiar === 0.5 ? Math.min(1, Math.abs(p - 0.5) * 2) : Math.min(1, Math.abs(p) / 3);
    }
    const s = r.saida;
    if (ultima.ativacao === "softmax") return Math.max(0, (Math.max(...s) - 1 / nOut) / (1 - 1 / nOut));
    const ord = [...s].sort((a, b) => b - a);
    return Math.min(1, (ord[0] - ord[1]) / 3);
  }

  const px = v => ME + ((v - faixas[ea][0]) / (faixas[ea][1] - faixas[ea][0])) * LADO;
  const py = v => MT + LADO - ((v - faixas[eb][0]) / (faixas[eb][1] - faixas[eb][0])) * LADO;
  const dx = p => faixas[ea][0] + ((p - ME) / LADO) * (faixas[ea][1] - faixas[ea][0]);
  const dy = p => faixas[eb][0] + ((MT + LADO - p) / LADO) * (faixas[eb][1] - faixas[eb][0]);

  function pontoDaGrade(ix, iy) {
    const x = fixas.slice();
    x[ea] = faixas[ea][0] + ((ix + 0.5) / N) * (faixas[ea][1] - faixas[ea][0]);
    x[eb] = faixas[eb][1] - ((iy + 0.5) / N) * (faixas[eb][1] - faixas[eb][0]);
    return x;
  }

  let cacheGrade = null;

  function calcularGrade(pesos) {
    if (cacheGrade) return cacheGrade;
    const classe = new Uint8Array(N * N);
    const conf = new Float32Array(N * N);
    // Para cada classe, margem = pontuação dela − melhor das outras: a fronteira é onde ela cruza zero.
    const margens = Array.from({ length: nClasses }, () => new Float32Array(N * N));
    for (let iy = 0; iy < N; iy++) {
      for (let ix = 0; ix < N; ix++) {
        const r = prever(pesos, pontoDaGrade(ix, iy));
        const p = iy * N + ix;
        classe[p] = r.classe;
        conf[p] = confianca(r);
        for (let k = 0; k < nClasses; k++) {
          let melhorOutra = -Infinity;
          for (let j = 0; j < nClasses; j++) if (j !== k) melhorOutra = Math.max(melhorOutra, r.pont[j]);
          margens[k][p] = r.pont[k] - melhorOutra;
        }
      }
    }
    // Acurácia nas amostras, com as entradas reais delas.
    let certas = 0;
    const erradas = new Uint8Array(X.length);
    X.forEach((x, i) => {
      const ok = prever(pesos, x).classe === Math.round(Y[i]);
      if (ok) certas++; else erradas[i] = 1;
    });
    cacheGrade = { classe, conf, margens, erradas, acc: X.length ? certas / X.length : null };
    return cacheGrade;
  }

  // ---------- desenho ----------

  function desenhar() {
    const snap = indice >= 0 ? historico[indice] : null;
    const pesos = pesosDaTopologia(topo, snap);
    c2d.clearRect(0, 0, larg, alt);
    sliderEpoca.max = Math.max(0, historico.length - 1);
    sliderEpoca.value = Math.max(0, indice);

    if (!snap || pesos.some(p => !p)) {
      rotuloEpoca.textContent = "aguardando o treino…";
      rotuloAcc.textContent = "";
      c2d.fillStyle = "#f9fafb";
      c2d.fillRect(ME, MT, LADO, LADO);
      eixosEMarcas();
      if (mostrarPontos) pontos(null);
      return;
    }

    const g = calcularGrade(pesos);
    const ep = snap.epoca ?? indice;
    rotuloEpoca.textContent = `época ${ep} · ${indice + 1}/${historico.length}`;
    rotuloAcc.textContent = g.acc === null ? "" : `· acurácia nas amostras ${(g.acc * 100).toFixed(1)}%`;

    // Fundo: cor da classe escolhida, mais forte quanto maior a confiança.
    const img = c2d.createImageData(N, N);
    for (let p = 0; p < N * N; p++) {
      const [r, gg, b] = mistura(cores[g.classe[p]], 0.12 + 0.5 * g.conf[p]);
      img.data[4 * p] = r; img.data[4 * p + 1] = gg; img.data[4 * p + 2] = b; img.data[4 * p + 3] = 255;
    }
    const off = document.createElement("canvas");
    off.width = off.height = N;
    off.getContext("2d").putImageData(img, 0, 0);
    c2d.imageSmoothingEnabled = true;
    c2d.drawImage(off, ME, MT, LADO, LADO);

    fronteira(g.margens);
    eixosEMarcas();
    if (mostrarPontos) pontos(g.erradas);
  }

  // Fronteira suave: marching squares no zero de cada margem.
  function fronteira(margens) {
    const cel = LADO / N;
    const cx = ix => ME + (ix + 0.5) * cel;
    const cy = iy => MT + (iy + 0.5) * cel;
    c2d.strokeStyle = "rgba(17, 24, 39, 0.75)";
    c2d.lineWidth = 1.6;
    c2d.lineJoin = "round";
    c2d.beginPath();
    const corte = (a, b) => a / (a - b);
    for (const m of (binario ? [margens[1]] : margens)) {
      for (let iy = 0; iy < N - 1; iy++) {
        for (let ix = 0; ix < N - 1; ix++) {
          const tl = m[iy * N + ix], tr = m[iy * N + ix + 1];
          const bl = m[(iy + 1) * N + ix], br = m[(iy + 1) * N + ix + 1];
          const pts = [];
          if ((tl > 0) !== (tr > 0)) pts.push([cx(ix) + corte(tl, tr) * cel, cy(iy)]);
          if ((tr > 0) !== (br > 0)) pts.push([cx(ix + 1), cy(iy) + corte(tr, br) * cel]);
          if ((bl > 0) !== (br > 0)) pts.push([cx(ix) + corte(bl, br) * cel, cy(iy + 1)]);
          if ((tl > 0) !== (bl > 0)) pts.push([cx(ix), cy(iy) + corte(tl, bl) * cel]);
          for (let k = 0; k + 1 < pts.length; k += 2) {
            c2d.moveTo(pts[k][0], pts[k][1]);
            c2d.lineTo(pts[k + 1][0], pts[k + 1][1]);
          }
        }
      }
    }
    c2d.stroke();
  }

  function eixosEMarcas() {
    c2d.strokeStyle = "#d1d5db";
    c2d.lineWidth = 1;
    c2d.strokeRect(ME + 0.5, MT + 0.5, LADO - 1, LADO - 1);
    c2d.fillStyle = "#6b7280";
    c2d.font = "11px Inter, system-ui, sans-serif";
    const marcas = (a, b) => Array.from({ length: 5 }, (_, i) => a + ((b - a) * i) / 4);
    c2d.textAlign = "center"; c2d.textBaseline = "top";
    for (const v of marcas(...faixas[ea])) c2d.fillText(v.toFixed(2), px(v), MT + LADO + 4);
    c2d.textAlign = "right"; c2d.textBaseline = "middle";
    for (const v of marcas(...faixas[eb])) c2d.fillText(v.toFixed(2), ME - 4, py(v));
    c2d.fillStyle = "#374151";
    c2d.font = "12px Inter, system-ui, sans-serif";
    c2d.textAlign = "center"; c2d.textBaseline = "bottom";
    c2d.fillText(nomeEntrada(ea), ME + LADO / 2, alt - 2);
    c2d.save();
    c2d.translate(11, MT + LADO / 2);
    c2d.rotate(-Math.PI / 2);
    c2d.textBaseline = "top";
    c2d.fillText(nomeEntrada(eb), 0, -8);
    c2d.restore();
  }

  function pontos(erradas) {
    const r = X.length > 600 ? 2.2 : 3.2;
    X.forEach((x, i) => {
      const k = Math.round(Y[i]);
      const errou = erradas && destacarErros && erradas[i];
      c2d.beginPath();
      c2d.arc(px(x[ea]), py(x[eb]), errou ? r + 1.5 : r, 0, 2 * Math.PI);
      c2d.fillStyle = PALETA[(k >= 0 ? k : 0) % PALETA.length];
      c2d.fill();
      c2d.lineWidth = errou ? 2 : 0.8;
      c2d.strokeStyle = errou ? "#111827" : "white";
      c2d.stroke();
    });
  }

  // Leitura sob o mouse: o que a rede diz naquele ponto.
  canvas.addEventListener("mousemove", e => {
    const b = canvas.getBoundingClientRect();
    const mx = e.clientX - b.left, my = e.clientY - b.top;
    if (mx < ME || mx > ME + LADO || my < MT || my > MT + LADO) { leitura.textContent = "passe o mouse no mapa"; return; }
    const snap = indice >= 0 ? historico[indice] : null;
    const pesos = pesosDaTopologia(topo, snap);
    if (!snap || pesos.some(p => !p)) return;
    const x = fixas.slice();
    x[ea] = dx(mx); x[eb] = dy(my);
    const r = prever(pesos, x);
    const valores = binario
      ? `saída ${r.saida[0].toFixed(3)}`
      : r.saida.map((v, k) => `${classes[k]} ${v.toFixed(2)}`).join(" · ");
    leitura.innerHTML = `${nomeEntrada(ea)} ${x[ea].toFixed(2)}, ${nomeEntrada(eb)} ${x[eb].toFixed(2)}<br>` +
      `<b>${classes[r.classe]}</b> · ${valores}`;
  });
  canvas.addEventListener("mouseleave", () => (leitura.textContent = "passe o mouse no mapa"));

  desenhar();
}

// Widget do TreinoViz.Kino.Histogramas: distribuição de pesos, gradientes e
// ativações por camada, a cada época.

import { passagem, pesosDaTopologia } from "./rede.js";

const NS = "http://www.w3.org/2000/svg";
const CW = 136, CH = 84;          // tamanho de cada gráfico
const PAD = { e: 6, d: 6, t: 6, b: 16 };
const BINS = 30, MAX_HIST = 500;
const PERCENTIS = [0, 7, 16, 31, 50, 69, 84, 93, 100]; // os mesmos do TensorBoard

const COR = { peso: "#2563eb", inicio: "#9ca3af", grad: "#db2777", ativ: "#f59e0b", ruim: "#dc2626" };

function el(tag, attrs = {}) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

const achatar = kernel => kernel.flat();
const fmt = v => (Math.abs(v) >= 1e-2 || v === 0 ? v.toFixed(3) : v.toExponential(1));

function estatisticas(vs) {
  const n = vs.length;
  const media = vs.reduce((a, b) => a + b, 0) / n;
  const dp = Math.sqrt(vs.reduce((a, b) => a + (b - media) ** 2, 0) / n);
  let mn = Infinity, mx = -Infinity;
  for (const v of vs) { if (v < mn) mn = v; if (v > mx) mx = v; }
  return { media, dp, mn, mx };
}

function contar(vs, a, b) {
  const h = new Array(BINS).fill(0);
  const larg = (b - a) || 1;
  for (const v of vs) {
    const i = Math.min(BINS - 1, Math.max(0, Math.floor(((v - a) / larg) * BINS)));
    h[i]++;
  }
  return h;
}

function percentis(vs) {
  const o = Float64Array.from(vs).sort();
  return PERCENTIS.map(p => o[Math.min(o.length - 1, Math.round((p / 100) * (o.length - 1)))]);
}

const norma = vs => Math.sqrt(vs.reduce((a, v) => a + v * v, 0));

export function init(ctx, payload) {
  const opts = payload.opts;
  const topo = opts.topologia;
  const historico = payload.historico;
  const X = opts.amostras || [];
  const ativacoes = topo ? topo.camadas.map(c => c.ativacao) : null;

  let indice = historico.length - 1;
  let aoVivo = true;

  ctx.root.innerHTML = `
    <style>
      .th { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 12px; }
      .th-topo { display: flex; align-items: baseline; gap: 12px; margin-bottom: 6px; }
      .th-titulo { font-weight: 600; font-size: 15px; }
      .th-epoca { color: #6b7280; font-variant-numeric: tabular-nums; }
      .th-grade { display: grid; gap: 4px 10px; align-items: start; overflow-x: auto; }
      .th-cab { color: #6b7280; font-weight: 600; font-size: 12px; }
      .th-nome { font-weight: 600; padding-top: 4px; }
      .th-nome small { display: block; font-weight: 400; color: #6b7280; }
      .th-cel svg { display: block; }
      .th-txt { color: #6b7280; font-variant-numeric: tabular-nums; line-height: 1.35; }
      .th-ruim { color: ${COR.ruim}; font-weight: 600; }
      .th-alerta { color: #b45309; font-weight: 600; }
      .th-linha { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
      .th-epocas { flex: 1; }
      .th-legenda { color: #6b7280; margin-top: 6px; display: flex; gap: 14px; flex-wrap: wrap; }
      .th-amostra { display: inline-block; width: 14px; height: 8px; margin-right: 4px; vertical-align: middle; }
      .th-vazio { color: #9ca3af; padding: 20px 0; }
    </style>
    <div class="th">
      <div class="th-topo"><span class="th-titulo">Distribuições</span><span class="th-epoca"></span></div>
      <div class="th-grade"></div>
      <div class="th-linha">
        <span>época</span>
        <input type="range" class="th-epocas" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="th-vivo" checked> ao vivo</label>
      </div>
      <div class="th-legenda"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const grade = $(".th-grade"), slider = $(".th-epocas"), vivo = $(".th-vivo"), rotulo = $(".th-epoca");

  slider.addEventListener("input", () => {
    indice = Number(slider.value);
    aoVivo = indice === historico.length - 1;
    vivo.checked = aoVivo;
    desenhar();
  });
  vivo.addEventListener("change", () => {
    aoVivo = vivo.checked;
    if (aoVivo) { indice = historico.length - 1; desenhar(); }
  });
  let limparCache = false;
  // Os eventos só guardam o snapshot; o desenho vem depois, num setTimeout: assim um
  // evento entregue ainda durante o init não usa nada antes de existir, e uma rajada
  // de eventos vira um desenho só.
  let agendado = false;
  function agendar() {
    if (agendado) return;
    agendado = true;
    setTimeout(() => { agendado = false; if (limparCache) { cache.clear(); limparCache = false; } desenhar(); }, 30);
  }
  ctx.handleEvent("snapshot", snap => {
    historico.push(snap);
    if (historico.length > MAX_HIST) { historico.shift(); indice = Math.max(0, indice - 1); limparCache = true; }
    slider.max = historico.length - 1;
    if (aoVivo) { indice = historico.length - 1; }
    agendar();
  });

  // Percentis por (época, camada), calculados uma vez só.
  const cache = new Map();
  function percentisDe(i, nome) {
    const k = `${i}|${nome}`;
    if (!cache.has(k)) {
      const c = historico[i].camadas.find(c => c.nome === nome);
      cache.set(k, c ? percentis(achatar(c.kernel)) : null);
    }
    return cache.get(k);
  }

  // ---------- gráficos ----------

  function histograma(series, a, b, marcas = true) {
    // series: [{ h, cor, contorno }]
    const svg = el("svg", { width: CW, height: CH });
    const w = CW - PAD.e - PAD.d, h = CH - PAD.t - PAD.b;
    const max = Math.max(1, ...series.flatMap(s => s.h));
    const bw = w / BINS;
    for (const s of series) {
      if (s.contorno) {
        const d = s.h.map((c, i) => {
          const y = PAD.t + h - (c / max) * h;
          return `${i ? "L" : "M"}${PAD.e + i * bw},${y} L${PAD.e + (i + 1) * bw},${y}`;
        }).join(" ");
        svg.append(el("path", { d, fill: "none", stroke: s.cor, "stroke-width": 1.2, "stroke-dasharray": "3 2" }));
      } else {
        s.h.forEach((c, i) => {
          if (!c) return;
          const bh = (c / max) * h;
          svg.append(el("rect", { x: PAD.e + i * bw + 0.5, y: PAD.t + h - bh, width: Math.max(0.5, bw - 1), height: bh, fill: s.cor, opacity: 0.8 }));
        });
      }
    }
    svg.append(el("line", { x1: PAD.e, y1: PAD.t + h, x2: PAD.e + w, y2: PAD.t + h, stroke: "#d1d5db" }));
    if (marcas) {
      [[a, "start"], [(a + b) / 2, "middle"], [b, "end"]].forEach(([v, ancora], i) => {
        const t = el("text", { x: PAD.e + (i * w) / 2, y: CH - 3, "text-anchor": ancora, "font-size": 10, fill: "#9ca3af" });
        t.textContent = fmt(v);
        svg.append(t);
      });
    }
    return svg;
  }

  function faixasNoTempo(nome, m) {
    const svg = el("svg", { width: CW, height: CH });
    const w = CW - PAD.e - PAD.d, h = CH - PAD.t - PAD.b;
    const n = historico.length;
    const xs = i => PAD.e + (n === 1 ? w / 2 : (i / (n - 1)) * w);
    const ys = v => PAD.t + h / 2 - (v / (m || 1)) * (h / 2);
    const pcts = historico.map((_, i) => percentisDe(i, nome));
    // Faixas simétricas: (0,100), (7,93), (16,84), (31,69); mais escuras perto da mediana.
    [[0, 8], [1, 7], [2, 6], [3, 5]].forEach(([lo, hi], k) => {
      const topo = pcts.map((p, i) => p && `${xs(i)},${ys(p[hi])}`).filter(Boolean);
      const base = pcts.map((p, i) => p && `${xs(i)},${ys(p[lo])}`).filter(Boolean).reverse();
      if (topo.length) svg.append(el("polygon", { points: [...topo, ...base].join(" "), fill: COR.peso, opacity: 0.12 + k * 0.1 }));
    });
    const med = pcts.map((p, i) => p && `${xs(i)},${ys(p[4])}`).filter(Boolean);
    if (med.length) svg.append(el("polyline", { points: med.join(" "), fill: "none", stroke: COR.peso, "stroke-width": 1.4 }));
    svg.append(el("line", { x1: PAD.e, y1: ys(0), x2: PAD.e + w, y2: ys(0), stroke: "#e5e7eb" }));
    svg.append(el("line", { x1: xs(indice), y1: PAD.t, x2: xs(indice), y2: PAD.t + h, stroke: "#111827", "stroke-width": 1, "stroke-dasharray": "2 2" }));
    const t = el("text", { x: PAD.e, y: CH - 3, "font-size": 10, fill: "#9ca3af" });
    t.textContent = `épocas → ±${fmt(m)}`;
    svg.append(t);
    return svg;
  }

  // Ativações de cada camada nas amostras, com os pesos da época mostrada.
  function ativacoesNasAmostras(pesos) {
    if (!topo || !X.length || pesos.some(p => !p)) return null;
    const porCamada = topo.camadas.map(c => Array.from({ length: c.unidades }, () => []));
    for (const x of X) {
      const acts = passagem(pesos, ativacoes, x);
      for (let l = 1; l < acts.length; l++) acts[l].forEach((v, j) => porCamada[l - 1][j].push(v));
    }
    return porCamada;
  }

  // Neurônios mortos (ReLU sempre zero) e saturados (tanh/sigmoide grudados nos extremos).
  function diagnostico(ativacao, unidades) {
    const mortos = [], saturados = [];
    unidades.forEach((vs, j) => {
      if (["relu", "relu6"].includes(ativacao) && vs.every(v => v <= 1e-6)) mortos.push(j);
      const extremo = ["tanh", "softsign", "hard_tanh"].includes(ativacao) ? v => Math.abs(v) > 0.97
        : ["sigmoid", "hard_sigmoid"].includes(ativacao) ? v => v < 0.03 || v > 0.97 : null;
      if (extremo && vs.filter(extremo).length >= 0.95 * vs.length) saturados.push(j);
    });
    return { mortos, saturados };
  }

  function faixaAtivacao(ativacao, vs) {
    if (["sigmoid", "hard_sigmoid", "softmax"].includes(ativacao)) return [0, 1];
    if (["tanh", "softsign", "hard_tanh"].includes(ativacao)) return [-1, 1];
    const s = estatisticas(vs);
    return s.mn >= 0 ? [0, Math.max(s.mx, 1e-6)] : [s.mn, s.mx];
  }

  // ---------- desenho ----------

  function nomesDasCamadas() {
    if (topo) return topo.camadas.map(c => ({ nome: c.nome, ativacao: c.ativacao }));
    const snap = historico[historico.length - 1];
    return snap ? snap.camadas.map(c => ({ nome: c.nome, ativacao: null })) : [];
  }

  function desenhar() {
    grade.innerHTML = "";
    const camadas = nomesDasCamadas();
    const snap = indice >= 0 ? historico[indice] : null;
    slider.max = Math.max(0, historico.length - 1);
    slider.value = Math.max(0, indice);

    if (!snap || !camadas.length) {
      grade.innerHTML = `<div class="th-vazio">aguardando a primeira época…</div>`;
      rotulo.textContent = "";
      return;
    }
    rotulo.textContent = `época ${snap.epoca ?? indice} · ${indice + 1}/${historico.length}`;

    const temGrad = !!(snap.gradientes && snap.gradientes.length);
    const pesosTopo = topo ? pesosDaTopologia(topo, snap) : null;
    const acts = topo ? ativacoesNasAmostras(pesosTopo) : null;

    const colunas = ["pesos: agora × início", "pesos no tempo"];
    if (temGrad) colunas.push("gradientes");
    if (acts) colunas.push(`ativações (${X.length} amostras)`);
    grade.style.gridTemplateColumns = `76px repeat(${colunas.length}, ${CW}px)`;
    grade.append(Object.assign(document.createElement("div"), { className: "th-cab" }));
    colunas.forEach(c => grade.append(Object.assign(document.createElement("div"), { className: "th-cab", textContent: c })));

    camadas.forEach(({ nome, ativacao }, l) => {
      const atual = snap.camadas.find(c => c.nome === nome);
      const primeira = historico[0].camadas.find(c => c.nome === nome);
      const cabeca = document.createElement("div");
      cabeca.className = "th-nome";
      cabeca.innerHTML = `${nome}${ativacao ? `<small>${ativacao}</small>` : ""}`;
      grade.append(cabeca);
      if (!atual) {
        colunas.forEach(() => grade.append(document.createElement("div")));
        return;
      }

      // Escala fixa da camada: maior |peso| em todo o histórico, para comparar épocas.
      let m = 1e-9;
      for (const s of historico) {
        const c = s.camadas.find(c => c.nome === nome);
        if (c) for (const v of achatar(c.kernel)) m = Math.max(m, Math.abs(v));
      }

      const ws = achatar(atual.kernel);
      const st = estatisticas(ws);
      const anterior = indice > 0 ? historico[indice - 1].camadas.find(c => c.nome === nome) : null;
      const wsAnt = anterior ? achatar(anterior.kernel) : null;
      const razao = wsAnt && wsAnt.length === ws.length ? norma(ws.map((v, i) => v - wsAnt[i])) / (norma(ws) || 1) : null;

      grade.append(celula(
        histograma([
          { h: contar(ws, -m, m), cor: COR.peso },
          { h: contar(achatar(primeira.kernel), -m, m), cor: COR.inicio, contorno: true },
        ], -m, m),
        `média ${fmt(st.media)}<br>dp ${fmt(st.dp)}<br>` +
        (razao === null ? "&nbsp;" : `<span title="‖ΔW‖ / ‖W‖ desde a época anterior">mudança ${razao.toExponential(1)}</span>`)
      ));

      grade.append(celula(faixasNoTempo(nome, m), `${ws.length} pesos`));

      if (temGrad) {
        const g = snap.gradientes.find(c => c.nome === nome);
        if (g) {
          const gs = achatar(g.kernel);
          const gm = Math.max(1e-12, ...gs.map(Math.abs));
          const pequeno = norma(gs) < 1e-6;
          grade.append(celula(
            histograma([{ h: contar(gs, -gm, gm), cor: COR.grad }], -gm, gm),
            `norma <span class="${pequeno ? "th-ruim" : ""}">${norma(gs).toExponential(2)}</span>` +
            (pequeno ? ' <span class="th-ruim">sumindo</span>' : "")
          ));
        } else grade.append(document.createElement("div"));
      }

      if (acts) {
        const unidades = acts[l];
        const vs = unidades.flat();
        const [a, b] = faixaAtivacao(ativacao, vs);
        const { mortos, saturados } = diagnostico(ativacao, unidades);
        // Âmbar para poucos; vermelho quando passa de 25% da camada.
        const classe = n => (n === 0 ? "" : n > 0.25 * unidades.length ? "th-ruim" : "th-alerta");
        const partes = [];
        if (["relu", "relu6"].includes(ativacao))
          partes.push(`<span class="${classe(mortos.length)}" title="unidades: ${mortos.join(", ") || "nenhuma"}">mortos ${mortos.length}/${unidades.length}</span>`);
        if (saturados.length || ["tanh", "sigmoid", "softsign", "hard_tanh", "hard_sigmoid"].includes(ativacao))
          partes.push(`<span class="${classe(saturados.length)}" title="unidades: ${saturados.join(", ") || "nenhuma"}">saturados ${saturados.length}/${unidades.length}</span>`);
        grade.append(celula(histograma([{ h: contar(vs, a, b), cor: COR.ativ }], a, b), partes.join(" · ") || "&nbsp;"));
      }
    });

    $(".th-legenda").innerHTML =
      `<span><span class="th-amostra" style="background:${COR.peso}"></span>pesos agora</span>
       <span><span class="th-amostra" style="border-top:2px dashed ${COR.inicio}"></span>pesos na 1ª época</span>
       <span>faixas: percentis 0–100, 7–93, 16–84, 31–69 e mediana</span>
       ${temGrad ? `<span><span class="th-amostra" style="background:${COR.grad}"></span>gradientes</span>` : ""}
       ${acts ? `<span><span class="th-amostra" style="background:${COR.ativ}"></span>ativações</span>` : ""}`;
  }

  function celula(svg, texto) {
    const d = document.createElement("div");
    d.className = "th-cel";
    d.append(svg);
    const t = document.createElement("div");
    t.className = "th-txt";
    t.innerHTML = texto;
    d.append(t);
    return d;
  }

  desenhar();
}

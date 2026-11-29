/** Desenho do painel DUPLO (2 hastes em série): trilho, carrinho, hastes e gráfico de avanço. */


export interface Amostra {
  t: number;
  th1: number;
  th2: number;
  x: number;
}

export const ESCALA_V = 90; // escala MÁXIMA (px por metro) — a câmera só reduz
const COR_CARRINHO = '#6aa9e8';
const COMPRIMENTO_HASTE = 0.8; // metros

export interface Camera {
  escala: number;
  pivoY: number;
}

interface Geometria {
  largura: number;
  altura: number;
  chao: number;
  escala: number;
  px: number;
  pivoY: number;
}

function geometria(largura: number, altura: number, deslocamento: number, camera: Camera, alcanceLateral: number): Geometria {
  const chao = camera.pivoY + 0.14 * camera.escala;
  // Clamp APENAS visual (o HUD mostra o x real): carrinho + alcance das hastes
  // nunca saem da caixa — a folga lateral vem do próprio ajuste de câmera.
  const bruto = largura / 2 + deslocamento * camera.escala;
  const pxMinimo = 18 + alcanceLateral;
  const pxMaximo = largura - 18 - alcanceLateral;
  const px = Math.min(pxMaximo, Math.max(pxMinimo, bruto));
  return { largura, altura, chao, escala: camera.escala, px, pivoY: camera.pivoY };
}

/** Câmera (escala + altura do pivô) que cabe na caixa para ESTA configuração.
 *  Pivô DINÂMICO: fica baixo com o pêndulo em pé e sobe quando ele cai —
 *  assim há sempre room acima E abaixo e a escala nunca desaba. */
function cameraParaCaber(largura: number, altura: number, th1: number, th2: number): Camera {
  const paraCima = Math.max(0, Math.cos(th1)) * COMPRIMENTO_HASTE + Math.max(0, Math.cos(th2)) * COMPRIMENTO_HASTE + 0.3;
  const paraBaixo =
    Math.max(0, -Math.cos(th1)) * COMPRIMENTO_HASTE + Math.max(0, -Math.cos(th2)) * COMPRIMENTO_HASTE + 0.2;
  const paraLado = Math.abs(Math.sin(th1)) * COMPRIMENTO_HASTE + Math.abs(Math.sin(th2)) * COMPRIMENTO_HASTE + 0.24;
  const escalaVertical = (altura - 20) / Math.max(0.1, paraCima + paraBaixo);
  const escalaHorizontal = (largura / 2 - 16) / Math.max(0.1, paraLado);
  const escala = Math.max(18, Math.min(ESCALA_V, escalaVertical, escalaHorizontal));
  const faixaMinima = 14 + paraCima * escala;
  const faixaMaxima = altura - 6 - paraBaixo * escala;
  const pivoY = Math.min(faixaMaxima, Math.max(faixaMinima, (faixaMinima + faixaMaxima) / 2));
  return { escala, pivoY };
}

export interface EstadoDesenho {
  x: number;
  th1: number;
  th2: number;
}

function misturar(a: number, b: number, fator: number): number {
  return a + (b - a) * fator;
}

function amostraEm(amostras: Amostra[], i: number): EstadoDesenho {
  const a = amostras[i];
  return { x: a.x, th1: a.th1, th2: a.th2 };
}

/** Amostra interpolada no instante tAlvo (render a 60 fps entre polls de ~120 ms). */
export function estadoInterpolado(amostras: Amostra[], tAlvo: number): EstadoDesenho | null {
  const total = amostras.length;
  if (total === 0) return null;
  if (total === 1 || tAlvo >= amostras[total - 1].t) return amostraEm(amostras, total - 1);
  if (tAlvo <= amostras[0].t) return amostraEm(amostras, 0);
  for (let i = total - 1; i > 0; i--) {
    const anterior = amostras[i - 1];
    const seguinte = amostras[i];
    if (anterior.t <= tAlvo && tAlvo <= seguinte.t) {
      const fator = (tAlvo - anterior.t) / Math.max(1e-9, seguinte.t - anterior.t);
      return {
        x: misturar(anterior.x, seguinte.x, fator),
        th1: misturar(anterior.th1, seguinte.th1, fator),
        th2: misturar(anterior.th2, seguinte.th2, fator),
      };
    }
  }
  return amostraEm(amostras, total - 1);
}

function desenharTrilho(ctx: CanvasRenderingContext2D, geo: Geometria): void {
  ctx.clearRect(0, 0, geo.largura, geo.altura);
  ctx.strokeStyle = '#3a4052';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(6, geo.chao);
  ctx.lineTo(geo.largura - 6, geo.chao);
  ctx.stroke();
  ctx.strokeStyle = '#4a5064';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(geo.px, geo.pivoY);
  ctx.lineTo(geo.px, Math.max(8, geo.pivoY - 1.6 * geo.escala - 10));
  ctx.stroke();
  ctx.setLineDash([]);
}

function desenharCarrinho(ctx: CanvasRenderingContext2D, geo: Geometria): void {
  ctx.fillStyle = COR_CARRINHO;
  ctx.fillRect(geo.px - 0.18 * geo.escala, geo.pivoY, 0.36 * geo.escala, 0.14 * geo.escala);
}

function desenharCorpo(ctx: CanvasRenderingContext2D, geo: Geometria, th1: number, th2: number, cor: string): void {
  desenharCarrinho(ctx, geo);
  const escala = 0.8 * geo.escala;
  const j1x = geo.px + Math.sin(th1) * escala;
  const j1y = geo.pivoY - Math.cos(th1) * escala;
  const p2x = j1x + Math.sin(th2) * escala;
  const p2y = j1y - Math.cos(th2) * escala;
  ctx.lineWidth = 4;
  ctx.strokeStyle = '#6aa9e8';
  ctx.beginPath();
  ctx.moveTo(geo.px, geo.pivoY);
  ctx.lineTo(j1x, j1y);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(j1x, j1y, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = cor;
  ctx.beginPath();
  ctx.moveTo(j1x, j1y);
  ctx.lineTo(p2x, p2y);
  ctx.stroke();
  ctx.fillStyle = cor;
  ctx.beginPath();
  ctx.arc(p2x, p2y, 6, 0, Math.PI * 2);
  ctx.fill();
}

export function desenharPainelDuplo(
  ctx: CanvasRenderingContext2D,
  largura: number,
  altura: number,
  estado: EstadoDesenho | undefined,
  cor: string,
  cameraRef: { current: Camera },
): void {
  const th1 = estado ? estado.th1 : 0;
  const th2 = estado ? estado.th2 : 0;
  const alvo = cameraParaCaber(largura, altura, th1, th2);
  cameraRef.current.escala += (alvo.escala - cameraRef.current.escala) * 0.18;
  cameraRef.current.pivoY += (alvo.pivoY - cameraRef.current.pivoY) * 0.18;
  const alcanceLateral = (Math.abs(Math.sin(th1)) + Math.abs(Math.sin(th2))) * COMPRIMENTO_HASTE * cameraRef.current.escala;
  const geo = geometria(largura, altura, estado ? estado.x : 0, cameraRef.current, alcanceLateral);
  desenharTrilho(ctx, geo);
  desenharCorpo(ctx, geo, th1, th2, cor);
}

interface JanelaGrafico {
  largura: number;
  altura: number;
  visiveis: Array<{ t: number; th1: number; th2: number }>;
  tInicial: number;
  janela: number;
  minimo: number;
  maximo: number;
}

function prepararJanela(amostras: Amostra[], largura: number, altura: number, janela: number): JanelaGrafico {
  const tFim = amostras[amostras.length - 1].t;
  const tInicial = tFim - janela;
  const visiveis = amostras.filter((a) => a.t >= tInicial);
  let minimo = 0;
  let maximo = 0;
  for (const a of visiveis) {
    minimo = Math.min(minimo, a.th1, a.th2);
    maximo = Math.max(maximo, a.th1, a.th2);
  }
  const margem = Math.max(0.05, (maximo - minimo) * 0.15);
  return { largura, altura, visiveis, tInicial, janela, minimo: minimo - margem, maximo: maximo + margem };
}

function desenharSerie(janela: JanelaGrafico, ctx: CanvasRenderingContext2D, cor: string, campo: 'th1' | 'th2'): void {
  const amplitude = Math.max(1e-9, janela.maximo - janela.minimo);
  const conversorX = (t: number): number => 6 + ((t - janela.tInicial) / janela.janela) * (janela.largura - 12);
  const conversorY = (v: number): number => janela.altura - 6 - ((v - janela.minimo) / amplitude) * (janela.altura - 18);
  ctx.strokeStyle = cor;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  let primeiro = true;
  for (const a of janela.visiveis) {
    const valor = campo === 'th1' ? a.th1 : a.th2;
    if (primeiro) {
      ctx.moveTo(conversorX(a.t), conversorY(valor));
      primeiro = false;
    } else {
      ctx.lineTo(conversorX(a.t), conversorY(valor));
    }
  }
  ctx.stroke();
}

export function desenharGraficoAvanco(
  ctx: CanvasRenderingContext2D,
  largura: number,
  altura: number,
  amostras: Amostra[],
  janelaSegundos = 12,
): void {
  ctx.clearRect(0, 0, largura, altura);
  if (amostras.length < 2) return;
  const jan = prepararJanela(amostras, largura, altura, janelaSegundos);
  if (jan.visiveis.length < 2) return;
  const zeroY = jan.altura - 6 - ((0 - jan.minimo) / (jan.maximo - jan.minimo)) * (jan.altura - 18);
  if (jan.minimo < 0 && jan.maximo > 0) {
    ctx.strokeStyle = '#2a2e3a';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(6, zeroY);
    ctx.lineTo(jan.largura - 6, zeroY);
    ctx.stroke();
  }
  desenharSerie(jan, ctx, '#6aa9e8', 'th1');
  desenharSerie(jan, ctx, '#c9a0dc', 'th2');
  ctx.fillStyle = '#9aa1ad';
  ctx.font = '10px system-ui';
  ctx.fillText('θ1 (azul) · θ2 (lilás) — janela 12 s', 6, 10);
}
/** Desenho do painel DUPLO (2 hastes em série): trilho, carrinho, hastes e gráfico de avanço. */

import type { PainelEstado } from '../tipos';

export interface Amostra {
  t: number;
  th1: number;
  th2: number;
  x: number;
}

export const ESCALA_V = 90; // px por metro — cabe 2 hastes de 0,8 m na caixa 320×230
const COR_CARRINHO = '#6aa9e8';

interface Geometria {
  largura: number;
  altura: number;
  chao: number;
  px: number;
  pivoY: number;
}

function geometria(largura: number, altura: number, deslocamento: number): Geometria {
  const chao = altura - 22;
  const pivoY = chao - 0.14 * ESCALA_V;
  const bruto = largura / 2 + deslocamento * ESCALA_V;
  // Clamp APENAS visual (o HUD mostra o x real): o carrinho nunca sai da caixa.
  const px = Math.min(largura - 18, Math.max(18, bruto));
  return { largura, altura, chao, px, pivoY };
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
  ctx.lineTo(geo.px, geo.pivoY - 1.6 * ESCALA_V - 10);
  ctx.stroke();
  ctx.setLineDash([]);
}

function desenharCarrinho(ctx: CanvasRenderingContext2D, geo: Geometria): void {
  ctx.fillStyle = COR_CARRINHO;
  ctx.fillRect(geo.px - 0.18 * ESCALA_V, geo.pivoY, 0.36 * ESCALA_V, 0.14 * ESCALA_V);
}

function desenharCorpo(ctx: CanvasRenderingContext2D, geo: Geometria, th1: number, th2: number, cor: string): void {
  desenharCarrinho(ctx, geo);
  const escala = 0.8 * ESCALA_V;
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
  painel: PainelEstado | undefined,
  cor: string,
): void {
  const deslocamento = painel ? painel.x : 0;
  const geo = geometria(largura, altura, deslocamento);
  desenharTrilho(ctx, geo);
  const th1 = painel ? painel.th1 : 0;
  const th2 = painel ? painel.th2 : 0;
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
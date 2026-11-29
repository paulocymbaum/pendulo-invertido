/** Desenho DIDÁTICO do pêndulo rotacional invertido (zero física aqui): pivô fixo,
 * haste inclinada, massa na ponta e a vertical de referência tracejada. */

export interface Palheta {
  largura: number;
  altura: number;
}

const COMPRIMENTO_PX = 0.62; // fração da altura usada pela haste

function desenharVertical(ctx: CanvasRenderingContext2D, pivoX: number, pivoY: number, comprimento: number): void {
  ctx.strokeStyle = '#5a5a64';
  ctx.setLineDash([5, 6]);
  ctx.beginPath();
  ctx.moveTo(pivoX, pivoY);
  ctx.lineTo(pivoX, pivoY - comprimento - 14);
  ctx.stroke();
  ctx.setLineDash([]);
}

function desenharHasteMassa(ctx: CanvasRenderingContext2D, pivo: [number, number], ponta: [number, number], cor: string): void {
  const [pivoX, pivoY] = pivo;
  const [pontaX, pontaY] = ponta;
  ctx.strokeStyle = cor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(pivoX, pivoY);
  ctx.lineTo(pontaX, pontaY);
  ctx.stroke();
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(pontaX, pontaY, 11, 0, Math.PI * 2);
  ctx.fillStyle = cor;
  ctx.fill();
}

/** Um quadro da animação didática: pivô, haste, massa e vertical de referência. */
export function desenharPenduloDidatico(
  ctx: CanvasRenderingContext2D,
  largura: number,
  altura: number,
  theta: number,
  cor: string,
): void {
  const pivoX = largura / 2;
  const pivoY = altura * 0.86;
  const comprimento = altura * COMPRIMENTO_PX;
  const pontaX = pivoX + Math.sin(theta) * comprimento;
  const pontaY = pivoY - Math.cos(theta) * comprimento;

  ctx.clearRect(0, 0, largura, altura);

  ctx.fillStyle = '#4a4a52';
  ctx.fillRect(pivoX - 34, pivoY + 8, 68, 10);
  ctx.beginPath();
  ctx.arc(pivoX, pivoY, 7, 0, Math.PI * 2);
  ctx.fillStyle = '#888';
  ctx.fill();

  desenharVertical(ctx, pivoX, pivoY, comprimento);
  desenharHasteMassa(ctx, [pivoX, pivoY], [pontaX, pontaY], cor);

  ctx.fillStyle = '#c9c9d1';
  ctx.font = '12px system-ui';
  ctx.fillText(`θ = ${((theta * 180) / Math.PI).toFixed(1)}°`, 12, 20);
}
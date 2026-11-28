/** Desenho de um pêndulo (cart-pole) num canvas: trilho, carrinho, haste e referência θ=0.
 *  Zero física aqui: só projeção visual dos valores do contrato (m → pixels). */

export interface Mundo {
  largura: number;
  altura: number;
}

const X_MIN = -3.0;
const X_MAX = 3.0;
const POLE_LEN = 1.0; // m, comprimento visual da haste

export function desenharPendulo(
  ctx: CanvasRenderingContext2D,
  mundo: Mundo,
  x: number,
  theta: number,
  cor: string,
): void {
  const chao = mundo.altura * 0.78;
  const escala = mundo.largura / (X_MAX - X_MIN);
  const px = mundo.largura / 2 + x * escala;

  ctx.clearRect(0, 0, mundo.largura, mundo.altura);

  // trilho
  ctx.strokeStyle = '#3a4052';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(10, chao);
  ctx.lineTo(mundo.largura - 10, chao);
  ctx.stroke();

  // referência θ=0 (tracejada) — o alvo do controle
  ctx.strokeStyle = '#4a5064';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(px, chao);
  ctx.lineTo(px, chao - POLE_LEN * escala - 14);
  ctx.stroke();
  ctx.setLineDash([]);

  // carrinho
  const cartW = 0.44 * escala;
  const cartH = 0.22 * escala;
  ctx.fillStyle = cor;
  ctx.fillRect(px - cartW / 2, chao - cartH, cartW, cartH);

  // haste e bob
  const topoX = px + Math.sin(theta) * POLE_LEN * escala;
  const topoY = chao - cartH - Math.cos(theta) * POLE_LEN * escala;
  ctx.strokeStyle = cor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(px, chao - cartH);
  ctx.lineTo(topoX, topoY);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(topoX, topoY, 7, 0, Math.PI * 2);
  ctx.fill();
}

/** Render isométrico do caso 2 eixos: grade do plano, carrinho (x, y) e haste inclinando em θx/θy.
 *  Todas as coordenadas são px CSS (o transform HiDPI do hook aplica o fator de escala) e a
 *  haste parte da MESMA projeção isométrica do carrinho — antes, metros eram usados como
 *  pixels e a haste ficava colada no canto esquerdo, desalinhada do carrinho. */

import type { EstadoEixos } from '../tipos';

const ESCALA_ISO = 110; // px por metro
const COS30 = 0.866;
const SIN30 = 0.5;
const ALTURA_HASTE_M = 1.6; // m, altura visual da referência θ=0

interface Cena {
  largura: number;
  altura: number;
}

function projetarIso(cena: Cena, wx: number, wy: number, wz: number): [number, number] {
  const sx = cena.largura / 2 + (wx - wy) * COS30 * ESCALA_ISO;
  const sy = cena.altura * 0.62 + (wx + wy) * SIN30 * ESCALA_ISO * 0.55 - wz * ESCALA_ISO;
  return [sx, sy];
}

function desenharGradeIso(ctx: CanvasRenderingContext2D, cena: Cena): void {
  ctx.strokeStyle = '#232838';
  ctx.lineWidth = 1;
  for (let g = -2.0; g <= 2.01; g += 0.5) {
    const [ax, ay] = projetarIso(cena, g, -1.5, 0);
    const [bx, by] = projetarIso(cena, g, 1.5, 0);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    const [cx, cy] = projetarIso(cena, -2.0, g, 0);
    const [dx, dy] = projetarIso(cena, 2.0, g, 0);
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(dx, dy);
    ctx.stroke();
  }
}

function desenharCarrinhoIso(ctx: CanvasRenderingContext2D, cena: Cena, cx: number, cy: number): void {
  const a = 0.22;
  const cantos: Array<[number, number]> = [
    projetarIso(cena, cx - a, cy - a, 0),
    projetarIso(cena, cx + a, cy - a, 0),
    projetarIso(cena, cx + a, cy + a, 0),
    projetarIso(cena, cx - a, cy + a, 0),
  ];
  ctx.fillStyle = '#6aa9e8';
  ctx.beginPath();
  ctx.moveTo(cantos[0][0], cantos[0][1]);
  for (const [px, py] of cantos.slice(1)) ctx.lineTo(px, py);
  ctx.closePath();
  ctx.fill();
}

function desenharReferenciaDashed(ctx: CanvasRenderingContext2D, px: number, pivoY: number, alturaReferencia: number): void {
  ctx.strokeStyle = '#4a5064';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(px, pivoY);
  ctx.lineTo(px, pivoY - alturaReferencia);
  ctx.stroke();
  ctx.setLineDash([]);
}

interface EixoIso {
  x: number;
  theta: number;
}

function desenharHasteIso(ctx: CanvasRenderingContext2D, cena: Cena, eixoX: EixoIso, eixoY: EixoIso, cor: string): void {
  const [baseX, pivoY] = projetarIso(cena, eixoX.x, eixoY.x, 0);
  desenharReferenciaDashed(ctx, baseX, pivoY, ALTURA_HASTE_M * ESCALA_ISO);
  const alcanceHaste = 0.8; // m, comprimento visual do traço da haste
  const [pontaX, pontaY] = projetarIso(
    cena,
    eixoX.x + Math.sin(eixoX.theta) * alcanceHaste,
    eixoY.x,
    ALTURA_HASTE_M + Math.cos(eixoX.theta) * Math.cos(eixoY.theta) * alcanceHaste,
  );
  ctx.strokeStyle = cor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(baseX, pivoY);
  ctx.lineTo(pontaX, pontaY);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(pontaX, pontaY, 6, 0, Math.PI * 2);
  ctx.fill();
}

export function desenharCenaEixos(
  ctx: CanvasRenderingContext2D,
  largura: number,
  altura: number,
  estado: EstadoEixos | undefined,
  arrastoPx: number,
): void {
  const cena = { largura, altura };
  ctx.clearRect(0, 0, largura, altura);
  desenharGradeIso(ctx, cena);
  if (!estado) return;
  const eixoX = estado.eixos.x;
  const eixoY = estado.eixos.y;
  desenharCarrinhoIso(ctx, cena, eixoX.x, eixoY.x);
  desenharHasteIso(ctx, cena, eixoX, eixoY, '#b58ee8');
  if (Math.abs(arrastoPx) > 8) {
    const [ax, ay] = projetarIso(cena, eixoX.x, eixoY.x, 0.35);
    ctx.strokeStyle = '#e8b84b';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(ax + arrastoPx * 1.2, ay);
    ctx.stroke();
    ctx.fillStyle = '#e8b84b';
    ctx.font = '12px system-ui';
    ctx.fillText('perturbação eixo X', Math.min(ax, ax + arrastoPx * 1.2), ay - 12);
  }
}
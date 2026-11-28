/** Render isométrico do caso 2 eixos: grade do plano, carrinho (x, y) e haste inclinando em θx/θy. */

import type { EstadoEixos } from '../tipos';

const ESCALA_ISO = 110; // px por metro
const COS30 = 0.866;
const SIN30 = 0.5;

function projetarIso(ctx: CanvasRenderingContext2D, wx: number, wy: number, wz: number): [number, number] {
  const sx = ctx.canvas.width / 2 + (wx - wy) * COS30 * ESCALA_ISO;
  const sy = ctx.canvas.height * 0.62 + (wx + wy) * SIN30 * ESCALA_ISO * 0.55 - wz * ESCALA_ISO;
  return [sx, sy];
}

export function desenharGradeIso(ctx: CanvasRenderingContext2D): void {
  ctx.strokeStyle = '#232838';
  ctx.lineWidth = 1;
  for (let g = -2.0; g <= 2.01; g += 0.5) {
    const [ax, ay] = projetarIso(ctx, g, -1.5, 0);
    const [bx, by] = projetarIso(ctx, g, 1.5, 0);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    const [cx, cy] = projetarIso(ctx, -2.0, g, 0);
    const [dx, dy] = projetarIso(ctx, 2.0, g, 0);
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(dx, dy);
    ctx.stroke();
  }
}

function desenharCarrinhoIso(ctx: CanvasRenderingContext2D, cx: number, cy: number): void {
  const a = 0.22;
  const cantos: Array<[number, number]> = [
    projetarIso(ctx, cx - a, cy - a, 0),
    projetarIso(ctx, cx + a, cy - a, 0),
    projetarIso(ctx, cx + a, cy + a, 0),
    projetarIso(ctx, cx - a, cy + a, 0),
  ];
  ctx.fillStyle = '#6aa9e8';
  ctx.beginPath();
  ctx.moveTo(cantos[0][0], cantos[0][1]);
  for (const [px, py] of cantos.slice(1)) ctx.lineTo(px, py);
  ctx.closePath();
  ctx.fill();
}

interface EixoIso {
  x: number;
  theta: number;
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

function desenharHasteIso(ctx: CanvasRenderingContext2D, eixoX: EixoIso, eixoY: EixoIso, cor: string): void {
  const pivoY = ctx.canvas.height * 0.62 - (eixoX.x + eixoY.x) * SIN30 * ESCALA_ISO * 0.55;
  desenharReferenciaDashed(ctx, eixoX.x, pivoY, 1.6 * ESCALA_ISO);
  const escala = 0.8 * ESCALA_ISO;
  const pontaX = eixoX.x + Math.sin(eixoX.theta) * escala;
  const pontaAltura = 1.6 * ESCALA_ISO + Math.cos(eixoX.theta) * Math.cos(eixoY.theta) * escala * 0.4;
  const pontaY = pivoY - pontaAltura;
  ctx.strokeStyle = cor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(eixoX.x, pivoY);
  ctx.lineTo(pontaX, pontaY);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(pontaX, pontaY, 6, 0, Math.PI * 2);
  ctx.fill();
}

export function desenharCenaEixos(
  ctx: CanvasRenderingContext2D,
  estado: EstadoEixos | undefined,
  arrastoPx: number,
): void {
  const largura = ctx.canvas.width;
  ctx.clearRect(0, 0, largura, ctx.canvas.height);
  desenharGradeIso(ctx);
  if (!estado) return;
  const eixoX = estado.eixos.x;
  const eixoY = estado.eixos.y;
  desenharCarrinhoIso(ctx, eixoX.x, eixoY.x);
  desenharHasteIso(ctx, eixoX, eixoY, '#b58ee8');
  if (Math.abs(arrastoPx) > 8) {
    const [ax, ay] = projetarIso(ctx, eixoX.x, eixoY.x, 0.35);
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
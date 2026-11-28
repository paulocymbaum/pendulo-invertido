/** Pêndulo DUPLO ao vivo: render 2D (duas hastes em série) + perturbação por mouse.
 *  Zero física em TS (regra webSemFisica): estados vêm da API, mouse envia COMANDOS. */

import { obter } from '../util';

interface EstadoDuplo {
  t: number;
  politica: string;
  carrinho: { x: number };
  hastes: { th1: number; th2: number };
  forca: number;
}

const ESCALA = 160; // px por metro
const L1V = 1.0; // m, haste 1 visual
const L2V = 1.0; // m, haste 2 visual
const ALTURA_CART = 0.2; // m

let estadoAtual: EstadoDuplo | null = null;
let arrastando = false;
let arrastoX0 = 0;
let arrastoDx = 0;

function desenharTrilho(ctx: CanvasRenderingContext2D, chao: number, pivoX: number, pivoY: number): void {
  const w = ctx.canvas.width;
  ctx.strokeStyle = '#3a4052';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(10, chao);
  ctx.lineTo(w - 10, chao);
  ctx.stroke();
  ctx.strokeStyle = '#4a5064';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pivoX, pivoY);
  ctx.lineTo(pivoX, pivoY - (L1V + L2V) * ESCALA - 16);
  ctx.stroke();
  ctx.setLineDash([]);
}

function desenharCarrinhoDuplo(ctx: CanvasRenderingContext2D, chao: number, pivoX: number): void {
  ctx.fillStyle = '#6aa9e8';
  ctx.fillRect(pivoX - 0.22 * ESCALA, chao - ALTURA_CART * ESCALA, 0.44 * ESCALA, ALTURA_CART * ESCALA);
}

function desenharHastes(ctx: CanvasRenderingContext2D, pivoX: number, pivoY: number, th1: number, th2: number): void {
  const j1x = pivoX + Math.sin(th1) * L1V * ESCALA;
  const j1y = pivoY - Math.cos(th1) * L1V * ESCALA;
  const p2x = j1x + Math.sin(th2) * L2V * ESCALA;
  const p2y = j1y - Math.cos(th2) * L2V * ESCALA;
  ctx.strokeStyle = '#6fc286';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(pivoX, pivoY);
  ctx.lineTo(j1x, j1y);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(j1x, j1y, 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#b58ee8';
  ctx.beginPath();
  ctx.moveTo(j1x, j1y);
  ctx.lineTo(p2x, p2y);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(p2x, p2y, 8, 0, Math.PI * 2);
  ctx.fill();
}

function desenharSetaPerturbacao(ctx: CanvasRenderingContext2D, pivoX: number, chao: number, arrastoPx: number): void {
  if (Math.abs(arrastoPx) <= 8) return;
  const by = chao - ALTURA_CART * ESCALA * 0.5;
  const bx = pivoX + Math.sign(arrastoPx) * 0.5 * ESCALA;
  ctx.strokeStyle = '#e8b84b';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(bx, by);
  ctx.lineTo(bx + arrastoPx * 0.6, by);
  ctx.stroke();
  ctx.fillStyle = '#e8b84b';
  ctx.font = '12px system-ui';
  ctx.fillText('perturbação X', Math.min(bx, bx + arrastoPx * 0.6), by - 10);
}

function desenharCena(ctx: CanvasRenderingContext2D, estado: EstadoDuplo | null, arrastoPx: number): void {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  ctx.clearRect(0, 0, w, h);
  const chao = h * 0.82;
  const ex = estado ? estado.carrinho.x : 0;
  const pivoX = w / 2 + ex * ESCALA;
  const pivoY = chao - ALTURA_CART * ESCALA;
  desenharTrilho(ctx, chao, pivoX, pivoY);
  desenharCarrinhoDuplo(ctx, chao, pivoX);
  if (!estado) return;
  desenharHastes(ctx, pivoX, pivoY, estado.hastes.th1, estado.hastes.th2);
  desenharSetaPerturbacao(ctx, pivoX, chao, arrastoPx);
}

async function puxarEstado(): Promise<void> {
  const resposta = await fetch('/api/duplo/estado');
  if (!resposta.ok) throw new Error(`HTTP ${resposta.status}`);
  estadoAtual = (await resposta.json()) as EstadoDuplo;
  obter('status').textContent = `ao vivo · política ${estadoAtual.politica}`;
}

async function enviarPerturbacao(impulso: number): Promise<void> {
  const status = obter('status');
  try {
    const resposta = await fetch('/api/duplo/perturbacao', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ impulso }),
    });
    if (!resposta.ok) throw new Error(`HTTP ${resposta.status}`);
  } catch (erro) {
    status.textContent = `falha ao perturbar: ${(erro as Error).message}`;
  }
}

function configurarMouse(canvas: HTMLCanvasElement): void {
  canvas.addEventListener('mousedown', (e) => {
    arrastando = true;
    arrastoX0 = e.clientX;
    arrastoDx = 0;
  });
  window.addEventListener('mousemove', (e) => {
    if (arrastando) arrastoDx = e.clientX - arrastoX0;
  });
  window.addEventListener('mouseup', () => {
    if (!arrastando) return;
    arrastando = false;
    const impulso = Math.max(-2, Math.min(2, (arrastoDx / ESCALA) * 0.9));
    arrastoDx = 0;
    if (Math.abs(impulso) >= 0.05) enviarPerturbacao(impulso);
  });
}

async function iniciar(): Promise<void> {
  const canvas = obter('cena') as HTMLCanvasElement;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const hud = obter('hud');
  const status = obter('status');
  configurarMouse(canvas);
  obter('btn-reiniciar').addEventListener('click', () => {
    fetch('/api/duplo/reiniciar', { method: 'POST' }).catch(() => {
      status.textContent = 'falha ao reiniciar (API offline?)';
    });
  });

  let buscando = false;
  const quadro = (): void => {
    if (!buscando) {
      buscando = true;
      puxarEstado()
        .catch((erro) => {
          status.textContent = `API offline (suba com node dev.mjs): ${(erro as Error).message}`;
        })
        .finally(() => {
          buscando = false;
        });
    }
    desenharCena(ctx, estadoAtual, arrastoDx);
    if (estadoAtual) {
      const g1 = ((estadoAtual.hastes.th1 * 180) / Math.PI).toFixed(1);
      const g2 = ((estadoAtual.hastes.th2 * 180) / Math.PI).toFixed(1);
      hud.textContent = `t = ${estadoAtual.t.toFixed(1)} s · θ1 = ${g1}° · θ2 = ${g2}° · x = ${estadoAtual.carrinho.x.toFixed(2)} m · |F| = ${Math.abs(estadoAtual.forca).toFixed(1)} N`;
    }
    requestAnimationFrame(quadro);
  };
  requestAnimationFrame(quadro);
}

iniciar();

export {};
/** Pêndulo DUPLO ao vivo — COMPARATIVO: um painel por algoritmo, MESMO relógio.
 *  Zero física em TS (regra webSemFisica): estados vêm da API (3 episódios
 *  paralelos no servidor) e o mouse envia O MESMO impulso para todos. */

import { obter } from '../util';

interface PainelEstado {
  politica: string;
  x: number;
  th1: number;
  th2: number;
  forca: number;
}

interface EstadoDuplo {
  t: number;
  painel: PainelEstado[];
}

const ESCALA = 130; // px por metro
const L1V = 0.8; // m, haste 1 visual
const L2V = 0.8; // m, haste 2 visual
const ALTURA_CART = 0.2; // m
const CORES: Record<string, string> = {
  LQR: '#6fc286',
  PD_EVOLUTIVO: '#b58ee8',
  SEM_CONTROLE: '#e0705e',
};
const POLITICAS = ['LQR', 'PD_EVOLUTIVO', 'SEM_CONTROLE'];

let estadoAtual: EstadoDuplo | null = null;
let arrastando = false;
let arrastoX0 = 0;
let arrastoDx = 0;

function desenharTrilho(ctx: CanvasRenderingContext2D, chao: number, px: number, pivoY: number): void {
  const w = ctx.canvas.width;
  ctx.clearRect(0, 0, w, ctx.canvas.height);
  ctx.strokeStyle = '#3a4052';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(8, chao);
  ctx.lineTo(w - 8, chao);
  ctx.stroke();
  ctx.strokeStyle = '#4a5064';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(px, pivoY);
  ctx.lineTo(px, pivoY - (L1V + L2V) * ESCALA - 14);
  ctx.stroke();
  ctx.setLineDash([]);
}

function desenharCorpo(ctx: CanvasRenderingContext2D, cor: string, px: number, pivoY: number, painel: PainelEstado): void {
  const j1x = px + Math.sin(painel.th1) * L1V * ESCALA;
  const j1y = pivoY - Math.cos(painel.th1) * L1V * ESCALA;
  const p2x = j1x + Math.sin(painel.th2) * L2V * ESCALA;
  const p2y = j1y - Math.cos(painel.th2) * L2V * ESCALA;
  ctx.lineWidth = 5;
  ctx.strokeStyle = cor;
  ctx.beginPath();
  ctx.moveTo(px, pivoY);
  ctx.lineTo(j1x, j1y);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(j1x, j1y, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = cor;
  ctx.beginPath();
  ctx.moveTo(j1x, j1y);
  ctx.lineTo(p2x, p2y);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(p2x, p2y, 7, 0, Math.PI * 2);
  ctx.fill();
}

function desenharPainel(ctx: CanvasRenderingContext2D, painel: PainelEstado | undefined, cor: string, arrastoPx: number): void {
  const h = ctx.canvas.height;
  const chao = h * 0.82;
  const ex = painel ? painel.x : 0;
  const px = ctx.canvas.width / 2 + ex * ESCALA;
  const pivoY = chao - ALTURA_CART * ESCALA;
  desenharTrilho(ctx, chao, px, pivoY);
  ctx.fillStyle = cor;
  ctx.fillRect(px - 0.22 * ESCALA, chao - ALTURA_CART * ESCALA, 0.44 * ESCALA, ALTURA_CART * ESCALA);
  if (!painel) return;
  desenharCorpo(ctx, cor, px, pivoY, painel);
}

function desenharSeta(ctx: CanvasRenderingContext2D, arrastoPx: number): void {
  if (Math.abs(arrastoPx) <= 8) return;
  const w = ctx.canvas.width;
  const by = ctx.canvas.height - 26;
  ctx.strokeStyle = '#e8b84b';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(w / 2 - arrastoPx * 0.5, by);
  ctx.lineTo(w / 2 + arrastoPx * 0.5, by);
  ctx.stroke();
  ctx.fillStyle = '#e8b84b';
  ctx.font = '12px system-ui';
  ctx.fillText('impulso X compartilhado', w / 2 - 60, by - 8);
}

function montarPaineis(paineis: Array<{ canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D; hud: HTMLElement }>): void {
  let raiz = document.getElementById('painel-grid');
  if (!raiz) {
    // Página antiga no cache do navegador (sem #painel-grid): cria o grid em vez de quebrar.
    raiz = document.createElement('div');
    raiz.id = 'painel-grid';
    raiz.className = 'painel-grid';
    document.body.appendChild(raiz);
  }
  for (const politica of POLITICAS) {
    const cartao = document.createElement('div');
    cartao.className = 'cartao';
    const titulo = document.createElement('h2');
    titulo.textContent = politica;
    const canvas = document.createElement('canvas');
    canvas.width = 560;
    canvas.height = 360;
    const hud = document.createElement('div');
    hud.className = 'hud';
    cartao.appendChild(titulo);
    cartao.appendChild(canvas);
    cartao.appendChild(hud);
    raiz.appendChild(cartao);
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error(`sem contexto 2d para ${politica}`);
    paineis.push({ canvas, ctx, hud });
  }
}

async function puxarEstado(): Promise<void> {
  const resposta = await fetch('/api/duplo/estado');
  if (!resposta.ok) throw new Error(`HTTP ${resposta.status}`);
  estadoAtual = (await resposta.json()) as EstadoDuplo;
  obter('status').textContent = 'ao vivo · 3 algoritmos · mesmo relógio e mesmas perturbações';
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
  const status = obter('status');
  const hud = obter('hud');
  const paineis: Array<{ canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D; hud: HTMLElement }> = [];
  montarPaineis(paineis);
  configurarMouse(paineis[0].canvas);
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
    for (let i = 0; i < paineis.length; i++) {
      const painel = estadoAtual ? estadoAtual.painel[i] : undefined;
      const cor = CORES[POLITICAS[i]] || '#9aa1ad';
      desenharPainel(paineis[i].ctx, painel, cor, arrastoDx);
      if (painel && estadoAtual) {
        const g1 = ((painel.th1 * 180) / Math.PI).toFixed(1);
        const g2 = ((painel.th2 * 180) / Math.PI).toFixed(1);
        paineis[i].hud.textContent = `t = ${estadoAtual.t.toFixed(1)} s · θ1 = ${g1}° · θ2 = ${g2}° · x = ${painel.x.toFixed(2)} m`;
      }
    }
    desenharSeta(paineis[0].ctx, arrastoDx);
    if (estadoAtual) {
      hud.textContent = `relógio compartilhado: t = ${estadoAtual.t.toFixed(1)} s · o mesmo impulso foi aplicado aos três`;
    }
    requestAnimationFrame(quadro);
  };
  requestAnimationFrame(quadro);
}

iniciar().catch((erro) => {
  // Falha visível (fail-visible): o dono vê O QUE quebrou, não uma página morta.
  try {
    obter('status').textContent = `erro na página: ${(erro as Error).message}`;
  } catch (erro_status) {
    console.error('erro na página do duplo:', erro, '| status:', erro_status);
  }
});

export {};
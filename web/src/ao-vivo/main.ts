/** Pêndulo invertido de DOIS eixos ao vivo: render isométrico + perturbação por mouse.
 *  Zero física em TS (regra webSemFisica): o navegador puxa estados da API
 *  (sim/servidor, proxy /api pelo Vite) e envia COMANDOS de perturbação. */

interface EstadoEixo {
  x: number;
  theta: number;
  forca: number;
}

interface EstadoAoVivo {
  t: number;
  politica: string;
  eixos: { x: EstadoEixo; y: EstadoEixo };
}

const ESCALA = 110; // px por metro
const L = 1.0; // m, comprimento visual da haste
const ALTURA_CART = 0.18; // m, altura visual do carrinho

let estadoAtual: EstadoAoVivo | null = null;
let apiOffline = false;
let arrastando = false;
let arrastoX0 = 0;
let arrastoDx = 0;

function obter(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) throw new Error(`elemento ausente: #${id}`);
  return el;
}

/** Projeção isométrica simples: (wx, wy, wz) -> pixels do canvas. */
function projetar(ctx: CanvasRenderingContext2D, wx: number, wy: number, wz: number): [number, number] {
  const sx = ctx.canvas.width / 2 + (wx - wy) * 0.866 * ESCALA;
  const sy = ctx.canvas.height * 0.62 + (wx + wy) * 0.5 * ESCALA * 0.55 - wz * ESCALA;
  return [sx, sy];
}

function desenharGrade(ctx: CanvasRenderingContext2D): void {
  ctx.strokeStyle = '#232838';
  ctx.lineWidth = 1;
  for (let g = -2.0; g <= 2.01; g += 0.5) {
    ctx.beginPath();
    const [ax, ay] = projetar(ctx, g, -1.5, 0);
    const [bx, by] = projetar(ctx, g, 1.5, 0);
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.beginPath();
    const [cx, cy] = projetar(ctx, -2.0, g, 0);
    const [dx, dy] = projetar(ctx, 2.0, g, 0);
    ctx.moveTo(cx, cy);
    ctx.lineTo(dx, dy);
    ctx.stroke();
  }
}

function desenharCarrinho(ctx: CanvasRenderingContext2D, cx: number, cy: number, cor: string): void {
  const a = 0.22;
  const pontos: Array<[number, number]> = [
    projetar(ctx, cx - a, cy - a, 0),
    projetar(ctx, cx + a, cy - a, 0),
    projetar(ctx, cx + a, cy + a, 0),
    projetar(ctx, cx - a, cy + a, 0),
  ];
  ctx.fillStyle = cor;
  ctx.beginPath();
  ctx.moveTo(pontos[0][0], pontos[0][1]);
  for (const [px, py] of pontos.slice(1)) ctx.lineTo(px, py);
  ctx.closePath();
  ctx.fill();
}

/** Ponta da haste no mundo: inclina nos dois eixos a partir da posição do carrinho. */
function pontaDaHaste(ex: EstadoEixo, ey: EstadoEixo): { wx: number; wy: number; z: number } {
  const wx = ex.x + Math.sin(ex.theta) * L;
  const wy = ey.x + Math.sin(ey.theta) * L;
  const z = ALTURA_CART + L * Math.cos(ex.theta) * Math.cos(ey.theta);
  return { wx, wy, z };
}

function desenharHaste(ctx: CanvasRenderingContext2D, ex: EstadoEixo, ey: EstadoEixo, cor: string): void {
  const [px, py] = projetar(ctx, ex.x, ey.x, ALTURA_CART);
  ctx.strokeStyle = '#4a5064';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(px, py);
  const [rx, ry] = projetar(ctx, ex.x, ey.x, ALTURA_CART + L + 0.12);
  ctx.lineTo(rx, ry);
  ctx.stroke();
  ctx.setLineDash([]);
  const ponta = pontaDaHaste(ex, ey);
  const [tx, ty] = projetar(ctx, ponta.wx, ponta.wy, ponta.z);
  ctx.strokeStyle = cor;
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(px, py);
  ctx.lineTo(tx, ty);
  ctx.stroke();
  ctx.fillStyle = '#e8eaf0';
  ctx.beginPath();
  ctx.arc(tx, ty, 8, 0, Math.PI * 2);
  ctx.fill();
}

function desenharSetaPerturbacao(ctx: CanvasRenderingContext2D, ex: number, ey: number, dxMetros: number): void {
  if (Math.abs(dxMetros) < 0.08) return;
  const [ax, ay] = projetar(ctx, ex, ey, 0.32);
  const [bx, by] = projetar(ctx, ex + dxMetros, ey, 0.32);
  ctx.strokeStyle = '#e8b84b';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.stroke();
  const sinal = Math.sign(dxMetros) * 8;
  ctx.beginPath();
  ctx.moveTo(bx, by);
  ctx.lineTo(bx - sinal, by - 5);
  ctx.lineTo(bx - sinal, by + 5);
  ctx.closePath();
  ctx.fillStyle = '#e8b84b';
  ctx.fill();
  ctx.fillStyle = '#e8b84b';
  ctx.font = '12px system-ui';
  ctx.fillText('perturbação eixo X', Math.min(bx, ax), ay - 12);
}

function desenharCena(ctx: CanvasRenderingContext2D, estado: EstadoAoVivo | null, arrastoPx: number): void {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  desenharGrade(ctx);
  if (!estado) return;
  const ex = estado.eixos.x;
  const ey = estado.eixos.y;
  desenharCarrinho(ctx, ex.x, ey.x, '#6aa9e8');
  desenharHaste(ctx, ex, ey, '#b58ee8');
  desenharSetaPerturbacao(ctx, ex.x, ey.x, arrastoPx / ESCALA);
}

async function puxarEstado(): Promise<void> {
  const resposta = await fetch('/api/estado');
  if (!resposta.ok) throw new Error(`HTTP ${resposta.status}`);
  estadoAtual = (await resposta.json()) as EstadoAoVivo;
  apiOffline = false;
  obter('status').textContent = `ao vivo · política ${estadoAtual.politica} (por eixo)`;
}

async function enviarPerturbacao(impulso: number): Promise<void> {
  const status = obter('status');
  try {
    const resposta = await fetch('/api/perturbacao', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ eixo: 'x', impulso }),
    });
    if (!resposta.ok) throw new Error(`HTTP ${resposta.status}`);
  } catch (erro) {
    status.textContent = `falha ao perturbar: ${(erro as Error).message}`;
  }
}

/** Arrasto horizontal no canvas -> impulso proporcional no eixo X (via API, nunca em TS). */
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
    const bruto = (arrastoDx / ESCALA) * 0.9;
    const impulso = Math.max(-2, Math.min(2, bruto));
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
    fetch('/api/reiniciar', { method: 'POST' }).catch(() => {
      status.textContent = 'falha ao reiniciar (API offline?)';
    });
  });

  let buscando = false;
  const quadro = (): void => {
    if (!buscando) {
      buscando = true;
      puxarEstado()
        .catch((erro) => {
          apiOffline = true;
          status.textContent = `API offline (suba com node dev.mjs): ${(erro as Error).message}`;
        })
        .finally(() => {
          buscando = false;
        });
    }
    desenharCena(ctx, estadoAtual, arrastoDx);
    if (estadoAtual) {
      const ex = estadoAtual.eixos.x;
      const ey = estadoAtual.eixos.y;
      const gx = ((ex.theta * 180) / Math.PI).toFixed(1);
      const gy = ((ey.theta * 180) / Math.PI).toFixed(1);
      hud.textContent = `t = ${estadoAtual.t.toFixed(1)} s · θx = ${gx}° · θy = ${gy}° · x = ${ex.x.toFixed(2)} m · y = ${ey.x.toFixed(2)} m`;
    }
    requestAnimationFrame(quadro);
  };
  requestAnimationFrame(quadro);
}

iniciar();

/** Painel de comparação: um pêndulo por política, MESMO relógio, zero física em TS.
 *  As trajetórias vêm do contrato (web/public/trajetorias/*.json, geradas pelo núcleo). */

import { desenharPendulo } from './render';
import { validarTrajetoria, type Trajetoria } from './contrato';

const ARQUIVOS = ['pid', 'pid_evolutivo', 'sem_controle'];

interface SidecarTreino {
  ganhos: Record<string, number>;
  custo_semente: number;
  custo_melhor: number;
  historico: number[];
}

function obter(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) throw new Error(`elemento ausente: #${id}`);
  return el;
}
const CORES: Record<string, string> = {
  PID: '#6fc286',
  PID_EVOLUTIVO: '#b58ee8',
  SEM_CONTROLE: '#e0705e',
  LQR: '#6aa9e8',
  MPC: '#c68fe0',
  REDE_NEURAL: '#e8b84b',
};

interface Painel {
  trajetoria: Trajetoria;
  canvas: HTMLCanvasElement;
  hud: HTMLElement;
}

function duracaoTotal(trajs: Trajetoria[]): number {
  let maximo = 0;
  for (const t of trajs) {
    const ultimo = t.passos[t.passos.length - 1];
    if (ultimo.t > maximo) maximo = ultimo.t;
  }
  return maximo;
}

function estadoEm(t: number, traj: Trajetoria): { x: number; theta: number } {
  const passos = traj.passos;
  const dt = traj.meta.dt;
  const bruto = Math.floor(t / dt);
  const i = Math.max(0, Math.min(passos.length - 1, bruto));
  const j = Math.min(passos.length - 1, i + 1);
  const a = passos[i];
  const b = passos[j];
  const f = Math.max(0, Math.min(1, (t - a.t) / dt));
  return { x: a.x + (b.x - a.x) * f, theta: a.theta + (b.theta - a.theta) * f };
}

function criarPainel(trajetoria: Trajetoria): Painel {
  const cartao = document.createElement('div');
  cartao.className = 'cartao';
  const titulo = document.createElement('h2');
  titulo.textContent = trajetoria.meta.politica;
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 360;
  const hud = document.createElement('div');
  hud.className = 'hud';
  cartao.appendChild(titulo);
  cartao.appendChild(canvas);
  cartao.appendChild(hud);
  obter('painel').appendChild(cartao);
  return { trajetoria, canvas, hud };
}

function atualizarPainel(painel: Painel, t: number, fim: boolean): void {
  const ctx = painel.canvas.getContext('2d');
  if (!ctx) return;
  const mundo = { largura: painel.canvas.width, altura: painel.canvas.height };
  const estado = estadoEm(t, painel.trajetoria);
  const cor = CORES[painel.trajetoria.meta.politica] || '#9aa1ad';
  desenharPendulo(ctx, mundo, estado.x, estado.theta, cor);
  const graus = (estado.theta * 180) / Math.PI;
  const x = estado.x.toFixed(2);
  const th = graus.toFixed(1);
  painel.hud.textContent = `t = ${t.toFixed(2)} s · θ = ${th}° · x = ${x} m${fim ? ' — FIM' : ''}`;
}

/** Amplitude normalizada do histórico (protege contra divisão por zero). */
function limitesDe(hist: number[]): { maximo: number; minimo: number; amplitude: number } {
  const maximo = Math.max(...hist);
  const minimo = Math.min(...hist);
  return { maximo, minimo, amplitude: Math.max(1e-9, maximo - minimo) };
}

/** Rótulo do gráfico: gerações e custo inicial -> final. */
function rotuloCusto(hist: number[]): string {
  const inicio = hist[0].toFixed(1);
  const fim = hist[hist.length - 1].toFixed(1);
  return `melhor custo por geração (${hist.length} gen) — inicial ${inicio}, final ${fim}`;
}

/** Desenha a linha de melhor custo por geração no mini-canvas. */
function desenharLinhaHistorico(ctx: CanvasRenderingContext2D, hist: number[], w: number, h: number): void {
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = '#3a4052';
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  const { minimo, amplitude } = limitesDe(hist);
  ctx.strokeStyle = '#b58ee8';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < hist.length; i++) {
    const px = 12 + (i * (w - 24)) / Math.max(1, hist.length - 1);
    const py = 10 + (h - 24) * ((hist[i] - minimo) / amplitude);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.fillStyle = '#9aa1ad';
  ctx.font = '11px system-ui';
  ctx.fillText(rotuloCusto(hist), 12, h - 6);
}

/** Gráfico do melhor custo por geração (aprendizado visível) + ganhos evoluídos no HUD. */
function desenharEvolucao(painel: Painel, treino: SidecarTreino): void {
  const ganhos = treino.ganhos;
  painel.hud.textContent +=
    ` · Kp=${ganhos.kp.toFixed(1)} Ki=${ganhos.ki.toFixed(1)} Kd=${ganhos.kd.toFixed(1)}` +
    ` (custo ${treino.custo_semente.toFixed(1)}→${treino.custo_melhor.toFixed(1)})`;
  const pai = painel.canvas.parentElement;
  if (!pai) return;
  const mini = document.createElement('canvas');
  mini.width = painel.canvas.width;
  mini.height = 90;
  mini.className = 'hud';
  pai.appendChild(mini);
  const ctx = mini.getContext('2d');
  if (!ctx) return;
  desenharLinhaHistorico(ctx, treino.historico, mini.width, mini.height);
}

async function mostrarEvolucao(painel: Painel): Promise<void> {
  try {
    const resposta = await fetch('/trajetorias/pid_evolutivo_treino.json');
    if (!resposta.ok) {
      painel.hud.title = 'sidecar de treino ausente';
      return;
    }
    desenharEvolucao(painel, (await resposta.json()) as SidecarTreino);
  } catch (erro) {
    painel.hud.title = `sem histórico de treino: ${(erro as Error).message}`;
  }
}

async function carregar(nome: string): Promise<Trajetoria> {
  const resposta = await fetch(`/trajetorias/${nome}.json`);
  if (!resposta.ok) throw new Error(`falha ao carregar ${nome}.json (HTTP ${resposta.status})`);
  return validarTrajetoria(await resposta.json());
}

async function iniciar(): Promise<void> {
  const status = obter('status');
  let trajs: Trajetoria[] = [];
  try {
    const carregadas = await Promise.all(ARQUIVOS.map(carregar));
    trajs = carregadas;
  } catch (erro) {
    status.textContent = `erro no contrato: ${(erro as Error).message}`;
    return;
  }
  status.textContent = 'trajetórias validadas ✓';

  const paineis = trajs.map(criarPainel);
  const total = duracaoTotal(trajs);
  for (const painel of paineis) {
    if (painel.trajetoria.meta.politica === 'PID_EVOLUTIVO') mostrarEvolucao(painel);
  }
  let t = 0;
  let rodando = true;
  let velocidade = 1;
  let ultimoMs = 0;

  const botaoPlay = obter('btn-play');
  const botaoRestart = obter('btn-restart');
  const selecao = obter('velocidade') as HTMLSelectElement;

  botaoPlay.addEventListener('click', () => {
    rodando = !rodando;
    botaoPlay.textContent = rodando ? '⏸ pausar' : '▶ tocar';
  });
  botaoRestart.addEventListener('click', () => {
    t = 0;
    rodando = true;
    botaoPlay.textContent = '⏸ pausar';
  });
  selecao.addEventListener('change', () => {
    velocidade = Number(selecao.value);
  });

  const quadro = (ms: number): void => {
    const delta = ultimoMs === 0 ? 0 : (ms - ultimoMs) / 1000;
    ultimoMs = ms;
    if (rodando) t = Math.min(total, t + delta * velocidade);
    for (const painel of paineis) atualizarPainel(painel, t, t >= total);
    if (t >= total) {
      rodando = false;
      botaoPlay.textContent = '▶ tocar';
    }
    requestAnimationFrame(quadro);
  };
  requestAnimationFrame(quadro);
}

iniciar();

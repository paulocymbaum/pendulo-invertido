import { useEffect, useRef, useState } from 'react';
import type { JSX } from 'react';
import { puxarJson } from '../api';
import { BadgeStatus } from '../componentes/BadgeStatus';
import { BarraControles } from '../componentes/BarraControles';
import { GraficoTreinamento } from '../componentes/GraficoTreinamento';
import { PainelGanhos } from '../componentes/PainelGanhos';
import { atualizarLeitura, criarLeituraDom } from '../componentes/Leitura';
import { validarTrajetoria, type Trajetoria } from '../../contrato';
import { desenharPendulo } from '../../render';
import { faixaTheta } from '../fmt';
import type { TreinoPayload } from '../tipos';

const CONFIG = [
  { arquivo: 'pid', nome: 'PID', cor: '#6fc286' },
  { arquivo: 'pid_evolutivo', nome: 'PID_EVOLUTIVO', cor: '#b58ee8' },
  { arquivo: 'sem_controle', nome: 'SEM_CONTROLE', cor: '#e0705e' },
  { arquivo: 'rede_neural', nome: 'REDE_NEURAL', cor: '#5bc8f5' },
];

function estadoNoTempo(traj: Trajetoria, t: number): { x: number; theta: number } {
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

interface TelaPainel {
  ctx: CanvasRenderingContext2D;
  leitura: HTMLElement;
  cor: string;
}

function montarCartoes(raiz: HTMLElement, trajetorias: Trajetoria[]): { paineis: Array<TelaPainel>; duracao: number } {
  raiz.innerHTML = '';
  const paineis: Array<TelaPainel> = [];
  const maior = Math.max(...trajetorias.map((t) => t.passos[t.passos.length - 1].t));
  CONFIG.forEach((config) => {
    const cartao = document.createElement('div');
    cartao.className = 'cartao';
    const titulo = document.createElement('h2');
    titulo.textContent = config.nome;
    const canvas = document.createElement('canvas');
    // HiDPI (mesmo esquema do useCanvasHiDPI): resolução interna = CSS × fator, desenho em px CSS.
    const fator = Math.max(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(640 * fator);
    canvas.height = Math.round(300 * fator);
    canvas.style.width = '640px';
    canvas.style.height = '300px';
    const leitura = criarLeituraDom([
      { chave: 't', rotulo: 't', unidade: 's' },
      { chave: 'theta', rotulo: 'θ', unidade: '°' },
      { chave: 'x', rotulo: 'carrinho', unidade: 'm' },
    ]);
    cartao.appendChild(titulo);
    cartao.appendChild(canvas);
    cartao.appendChild(leitura);
    raiz.appendChild(cartao);
    const ctx2d = canvas.getContext('2d');
    if (!ctx2d) throw new Error(`sem contexto 2d para ${config.nome}`);
    ctx2d.setTransform(fator, 0, 0, fator, 0, 0);
    paineis.push({ ctx: ctx2d, leitura, cor: config.cor });
  });
  return { paineis, duracao: maior };
}

function desenharQuadroGravado(
  trajetorias: Trajetoria[],
  paineis: Array<TelaPainel>,
  t: number,
): void {
  for (let i = 0; i < trajetorias.length; i++) {
    const painel = paineis[i];
    const estado = estadoNoTempo(trajetorias[i], t);
    desenharPendulo(painel.ctx, { largura: 640, altura: 300 }, estado.x, estado.theta, painel.cor);
    atualizarLeitura(painel.leitura, {
      t: { valor: t.toFixed(2) },
      theta: { valor: ((estado.theta * 180) / Math.PI).toFixed(1), faixa: faixaTheta(estado.theta) },
      x: { valor: estado.x.toFixed(2) },
    });
  }
}

/** Controles do playback: imperativos curtos; velocidade como seleção explícita. */
function ControlesPlayback(props: {
  aoPlayPause: () => void;
  aoReiniciar: () => void;
  aoVelocidade: (valor: number) => void;
}): JSX.Element {
  return (
    <>
      <button onClick={props.aoPlayPause}>⏸ pausar / ▶ tocar</button>
      <button onClick={props.aoReiniciar}>↺ desde o início</button>
      <label htmlFor="velocidade-gravada">velocidade</label>
      <select
        id="velocidade-gravada"
        defaultValue="1"
        onChange={(evento) => props.aoVelocidade(Number(evento.target.value))}
      >
        <option value="0.25">0,25×</option>
        <option value="0.5">0,5×</option>
        <option value="1">1×</option>
        <option value="2">2×</option>
        <option value="4">4×</option>
      </select>
    </>
  );
}

/** Rodapé do caso gravado: curva de treino do PID + tabela de ganhos (dados do payload). */
function SecoesTreinoGravada(props: { treino: TreinoPayload | null }): JSX.Element | null {
  if (!props.treino) return null;
  return (
    <>
      <section className="cartao ganhos">
        <h3>Treinamento do PID_EVOLUTIVO (GA sem gradiente — semente canônica)</h3>
        <GraficoTreinamento titulo="custo do melhor por geração (PID 1 eixo)" historico={props.treino.pid.historico} cor="#6fc286" />
      </section>
      <PainelGanhos treino={props.treino} mostrarPid mostrarDuplo={false} />
    </>
  );
}

/** Caso 1 eixo (gravado): 4 trajetórias do contrato, mesma seed, playback com relógio compartilhado. */
export function VisaoGravada(props: { treino: TreinoPayload | null }) {
  const [conexao, setConexao] = useState<'ok' | 'alerta' | 'erro'>('alerta');
  const [detalheErro, setDetalheErro] = useState('');
  const [trajetorias, setTrajetorias] = useState<Trajetoria[] | null>(null);
  const raizRef = useRef<HTMLDivElement>(null);
  const paineisRef = useRef<Array<TelaPainel>>([]);
  const tRef = useRef(0);
  const ultimoMsRef = useRef(0);
  const rodandoRef = useRef(true);
  const velocidadeRef = useRef(1);
  const playLabelRef = useRef<HTMLButtonElement>(null);
  const duracaoRef = useRef(5);

  useEffect(() => {
    let vivo = true;
    Promise.all(CONFIG.map((c) => puxarJson<unknown>(`/trajetorias/${c.arquivo}.json`).then(validarTrajetoria)))
      .then((trajs) => {
        if (!vivo) return;
        setTrajetorias(trajs);
        setConexao('ok');
        setDetalheErro('');
      })
      .catch((erro) => {
        if (vivo) {
          setConexao('erro');
          setDetalheErro((erro as Error).message);
        }
      });
    return () => {
      vivo = false;
    };
  }, []);

  useEffect(() => {
    if (!trajetorias) return;
    const raiz = raizRef.current;
    if (!raiz) return;
    // array NOVO a cada montagem: painéis de montagens anteriores (canvas fora do
    // DOM) nunca sobrevivem no ref — desenharQuadroGravado sempre pega os atuais.
    const { paineis, duracao } = montarCartoes(raiz, trajetorias);
    paineisRef.current = paineis;
    duracaoRef.current = duracao;
    let parado = false;
    const quadro = (ms: number): void => {
      if (parado) return;
      const delta = ultimoMsRef.current === 0 ? 0 : (ms - ultimoMsRef.current) / 1000;
      ultimoMsRef.current = ms;
      if (rodandoRef.current) {
        tRef.current = Math.min(duracaoRef.current, tRef.current + delta * velocidadeRef.current);
      }
      desenharQuadroGravado(trajetorias, paineisRef.current, tRef.current);
      if (tRef.current >= duracaoRef.current) rodandoRef.current = false;
      requestAnimationFrame(quadro);
    };
    requestAnimationFrame(quadro);
    return () => {
      parado = true;
    };
  }, [trajetorias]);

  const aoPlayPause = (): void => {
    rodandoRef.current = !rodandoRef.current;
    if (playLabelRef.current) playLabelRef.current.textContent = rodandoRef.current ? '⏸ pausar' : '▶ tocar';
  };
  const aoReiniciar = (): void => {
    tRef.current = 0;
    rodandoRef.current = true;
    if (playLabelRef.current) playLabelRef.current.textContent = '⏸ pausar';
  };
  const aoVelocidade = (valor: number): void => {
    velocidadeRef.current = valor;
  };

  return (
    <section>
      <BarraControles
        badge={
          <BadgeStatus
            estado={conexao}
            texto={conexao === 'ok' ? 'contrato validado' : conexao === 'alerta' ? 'carregando…' : 'erro no contrato'}
            title={conexao === 'erro' ? detalheErro : undefined}
          />
        }
      >
        <button ref={playLabelRef} onClick={aoPlayPause}>⏸ pausar</button>
        <button onClick={aoReiniciar}>↺ reiniciar</button>
        <label htmlFor="velocidade-gravada">velocidade</label>
        <select
          id="velocidade-gravada"
          defaultValue="1"
          onChange={(evento) => aoVelocidade(Number(evento.target.value))}
        >
          <option value="0.25">0,25×</option>
          <option value="0.5">0,5×</option>
          <option value="1">1×</option>
          <option value="2">2×</option>
          <option value="4">4×</option>
        </select>
      </BarraControles>
      <div ref={raizRef} className="painel-grid" />
      <SecoesTreinoGravada treino={props.treino} />
    </section>
  );
}

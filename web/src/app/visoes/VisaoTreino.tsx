import { useEffect, useRef, useState } from 'react';
import type { JSX } from 'react';
import { puxarJson } from '../api';
import { BadgeStatus } from '../componentes/BadgeStatus';
import { BarraControles } from '../componentes/BarraControles';
import { GraficoBarras, type BarraDado } from '../componentes/GraficoBarras';
import { Leitura, atualizarLeitura } from '../componentes/Leitura';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';
import { desenharPainelDuplo, type Camera } from '../desenho/duplo';
import { faixaDesloc, faixaTheta, fmt } from '../fmt';

const FASES = [
  {
    arquivo: 'semente',
    curto: 'antes (semente)',
    geracoes: '0',
    resultado: 'cai e gira',
    rotulo: 'geração 0 — semente do GA: PD com sinal INVERTIDO (cai e gira)',
    cor: '#e0705e',
  },
  {
    arquivo: 'estagio1',
    curto: 'estágio 1',
    geracoes: '1–10',
    resultado: 'estável, esforço alto',
    rotulo: 'estágio 1 (gerações 1–10): segura em pé, mas com esforço quase saturado',
    cor: '#e8b84b',
  },
  {
    arquivo: 'estagio2',
    curto: 'estágio 2',
    geracoes: '11–35',
    resultado: 'estável com folga',
    rotulo: 'estágio 2 (gerações 11–35): mesmo GA refinado — estável com 8× menos esforço',
    cor: '#6fc286',
  },
  {
    arquivo: 'rede_neural',
    curto: 'REDE_NEURAL (RL)',
    geracoes: 'DQN · 600 ep',
    resultado: 'estável desde a perpendicular',
    rotulo: 'rede neural — DQN por reforço partindo das hastes PERPENDICULARES (θ1=θ2=π/2)',
    cor: '#5bc8f5',
  },
];

interface PassoDuplo {
  t: number;
  x: number;
  th1: number;
  th2: number;
}

interface TrajetoriaDuplo {
  meta: { politica: string; descricao: string; dt: number; custo: number; esforco_medio: number };
  passos: PassoDuplo[];
}

function carregarTrajetorias(): Promise<TrajetoriaDuplo[]> {
  return Promise.all(
    FASES.map((fase) =>
      puxarJson<TrajetoriaDuplo>(`/trajetorias-duplo/${fase.arquivo}.json`).then((traj) => {
        if (!traj.passos || traj.passos.length < 2) throw new Error(`gravação vazia: ${fase.arquivo}`);
        return traj;
      }),
    ),
  );
}

function estadoDuploEm(traj: TrajetoriaDuplo, t: number): PassoDuplo {
  const passos = traj.passos;
  const ultimo = passos[passos.length - 1];
  if (t >= ultimo.t) return ultimo;
  const primeiro = passos[0];
  if (t <= primeiro.t) return primeiro;
  for (let i = passos.length - 1; i > 0; i--) {
    const anterior = passos[i - 1];
    const seguinte = passos[i];
    if (anterior.t <= t && t <= seguinte.t) {
      const fator = (t - anterior.t) / Math.max(1e-9, seguinte.t - anterior.t);
      return {
        t,
        x: anterior.x + (seguinte.x - anterior.x) * fator,
        th1: anterior.th1 + (seguinte.th1 - anterior.th1) * fator,
        th2: anterior.th2 + (seguinte.th2 - anterior.th2) * fator,
      };
    }
  }
  return ultimo;
}

const ITENS_LEITURA = [
  { chave: 't', rotulo: 't', unidade: 's' },
  { chave: 'th1', rotulo: 'θ1', unidade: '°' },
  { chave: 'th2', rotulo: 'θ2', unidade: '°' },
  { chave: 'x', rotulo: 'carrinho', unidade: 'm' },
];

/** Valores dos chips no instante t da fase (ângulos em graus, carrinho em m). */
function leituraDaFase(t: number, estado: PassoDuplo): Record<string, import('../componentes/Leitura').LeituraValor> {
  return {
    t: { valor: t.toFixed(1) },
    th1: { valor: ((estado.th1 * 180) / Math.PI).toFixed(1), faixa: faixaTheta(estado.th1) },
    th2: { valor: ((estado.th2 * 180) / Math.PI).toFixed(1), faixa: faixaTheta(estado.th2) },
    x: { valor: estado.x.toFixed(2), faixa: faixaDesloc(estado.x) },
  };
}

interface ContextoQuadro {
  ctx: CanvasRenderingContext2D;
  trajs: TrajetoriaDuplo[];
  idx: number;
  t: { current: number };
  tocando: { current: boolean };
  camera: { current: Camera };
  leitura: { current: HTMLDivElement | null };
  progresso: { current: HTMLDivElement | null };
}

/** Um quadro da reprodução: cena interpolada, chips de leitura e barra de progresso;
 *  ao terminar a fase, avança para a próxima (ou para no final). */
function desenharQuadroTreino(c: ContextoQuadro, delta: number): 'continua' | 'proxima-fase' | 'fim' {
  const idx = c.idx;
  const traj = c.trajs[idx];
  const duracao = traj.passos[traj.passos.length - 1].t;
  if (c.tocando.current) c.t.current = Math.min(duracao, c.t.current + delta);
  const estado = estadoDuploEm(traj, c.t.current);
  desenharPainelDuplo(c.ctx, LARGURA, ALTURA, estado, FASES[idx].cor, c.camera);
  atualizarLeitura(c.leitura.current, leituraDaFase(c.t.current, estado));
  if (c.progresso.current) {
    c.progresso.current.style.width = `${((c.t.current / duracao) * 100).toFixed(1)}%`;
  }
  if (c.t.current < duracao || !c.tocando.current) return 'continua';
  if (idx + 1 < FASES.length) return 'proxima-fase';
  c.tocando.current = false;
  return 'fim';
}

const LARGURA = 640;
const ALTURA = 300;

/** Tabela de fases: os dados do treino por linha (clicável para tocar a fase). */
function TabelaFases(props: {
  faseIdx: number;
  trajs: TrajetoriaDuplo[] | null;
  aoEscolher: (idx: number) => void;
}): JSX.Element {
  return (
    <table className="tabela fases">
      <thead>
        <tr>
          <th>fase</th>
          <th>gerações</th>
          <th>resultado</th>
          <th className="numero">custo (menor é melhor)</th>
          <th className="numero">esforço médio</th>
        </tr>
      </thead>
      <tbody>
        {FASES.map((fase, i) => {
          const traj = props.trajs ? props.trajs[i] : null;
          return (
            <tr key={fase.arquivo} className={i === props.faseIdx ? 'linha-ativa' : ''} onClick={() => props.aoEscolher(i)}>
              <td>{fase.curto}</td>
              <td>{fase.geracoes}</td>
              <td>{fase.resultado}</td>
              <td className="numero">{traj ? fmt(traj.meta.custo, 2) : '…'}</td>
              <td className="numero">{traj ? `${fmt(traj.meta.esforco_medio, 2)} N` : '…'}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

/** Barras do esforço médio por fase (o estágio final em destaque). */
function barrasEsforco(trajs: TrajetoriaDuplo[] | null): BarraDado[] {
  return FASES.map((fase, i) => ({
    rotulo: fase.curto,
    valor: trajs ? trajs[i].meta.esforco_medio : 0,
    destaque: i === FASES.length - 1,
  }));
}

/** Texto do tooltip do badge. */
function tituloBadge(conexao: 'ok' | 'alerta' | 'erro', detalheErro: string): string {
  if (conexao === 'erro') return `${detalheErro} — verifique se o dev.mjs está rodando`;
  return 'gravações determinísticas do GA';
}

/** Treino do duplo ASSISTÍVEL: reproduz as fases reais do GA (determinísticas),
 *  na ordem em que aconteceram — semente invertida → estágio 1 → estágio 2. */
export function VisaoTreino() {
  const [conexao, setConexao] = useState<'ok' | 'alerta' | 'erro'>('alerta');
  const [detalheErro, setDetalheErro] = useState('');
  const [faseIdx, setFaseIdx] = useState(0);
  const [tocando, setTocando] = useState(true);
  const [trajs, setTrajs] = useState<TrajetoriaDuplo[] | null>(null);
  const [tela, ctx] = useCanvasHiDPI(LARGURA, ALTURA);
  const trajsRef = useRef<TrajetoriaDuplo[] | null>(null);
  trajsRef.current = trajs;
  const faseRef = useRef(0);
  faseRef.current = faseIdx;
  const tRef = useRef(0);
  const ultimoMsRef = useRef(0);
  const tocandoRef = useRef(true);
  tocandoRef.current = tocando;
  const cameraRef = useRef<Camera>({ escala: 90, pivoY: 194 });
  const leituraRef = useRef<HTMLDivElement>(null);
  const progressoRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let vivo = true;
    carregarTrajetorias()
      .then((trajsCarregadas) => {
        if (!vivo) return;
        setTrajs(trajsCarregadas);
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
    if (!ctx) return;
    let parado = false;
    const quadro = (ms: number): void => {
      if (parado) return;
      const trajsLocais = trajsRef.current;
      if (trajsLocais) {
        const delta = ultimoMsRef.current === 0 ? 0 : (ms - ultimoMsRef.current) / 1000;
        ultimoMsRef.current = ms;
        const resultado = desenharQuadroTreino(
          {
            ctx,
            trajs: trajsLocais,
            idx: faseRef.current,
            t: tRef,
            tocando: tocandoRef,
            camera: cameraRef,
            leitura: leituraRef,
            progresso: progressoRef,
          },
          delta,
        );
        if (resultado === 'proxima-fase') {
          faseRef.current = Math.min(faseRef.current + 1, FASES.length - 1);
          setFaseIdx(faseRef.current);
          tRef.current = 0;
        }
        if (resultado === 'fim') setTocando(false);
      }
      requestAnimationFrame(quadro);
    };
    requestAnimationFrame(quadro);
    return () => {
      parado = true;
    };
  }, [ctx]);

  const irParaFase = (idx: number): void => {
    faseRef.current = idx;
    setFaseIdx(idx);
    tRef.current = 0;
    tocandoRef.current = true;
    setTocando(true);
  };
  const aoPlayPause = (): void => setTocando((antes) => !antes);
  const aoReiniciar = (): void => {
    tRef.current = 0;
    tocandoRef.current = true;
    setTocando(true);
  };

  const faseAtual = FASES[faseIdx];
  const trajAtual = trajs ? trajs[faseIdx] : null;

  return (
    <section>
      <BarraControles
        badge={
          <BadgeStatus
            estado={conexao}
            texto={conexao === 'ok' ? 'gravações validadas' : conexao === 'alerta' ? 'carregando…' : 'erro ao carregar'}
            title={tituloBadge(conexao, detalheErro)}
          />
        }
      >
        <button onClick={aoPlayPause}>{tocando ? '⏸ pausar' : '▶ tocar'}</button>
        <button onClick={aoReiniciar}>↺ repetir fase</button>
        <button onClick={() => irParaFase(0)}>⏮ desde a geração 0</button>
      </BarraControles>
      <div className="cartao">
        <h2>Como o GA aprendeu — 2 estágios do mesmo algoritmo</h2>
        <span className="selo" title={trajAtual ? trajAtual.meta.descricao : undefined}>
          {faseAtual.rotulo}
        </span>
        <canvas ref={tela} className="cena" />
        <div ref={leituraRef}>
          <Leitura itens={ITENS_LEITURA} />
        </div>
        <div className="progresso-fase">
          <div className="progresso-fill" ref={progressoRef} />
        </div>
        <p className="dica">Escolha a fase na tabela abaixo — o mesmo GA evolui do sinal invertido ao controle com folga.</p>
        <TabelaFases faseIdx={faseIdx} trajs={trajs} aoEscolher={irParaFase} />
      </div>
      <section className="cartao ganhos">
        <h3>Esforço médio do atuador por fase (N)</h3>
        <GraficoBarras titulo="menor esforço = controle mais eficiente" unidade="N" dados={barrasEsforco(trajs)} />
      </section>
    </section>
  );
}
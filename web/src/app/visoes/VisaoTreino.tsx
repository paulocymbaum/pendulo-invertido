import { useEffect, useRef, useState } from 'react';
import { puxarJson } from '../api';
import { BarraControles } from '../componentes/BarraControles';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';
import { desenharPainelDuplo, type Camera } from '../desenho/duplo';

const FASES = [
  {
    arquivo: 'semente',
    rotulo: 'geração 0 — semente do GA: PD com sinal INVERTIDO (cai e gira)',
    cor: '#e0705e',
  },
  {
    arquivo: 'estagio1',
    rotulo: 'estágio 1 (gerações 1–10): segura em pé, mas com esforço quase saturado',
    cor: '#e8b84b',
  },
  {
    arquivo: 'estagio2',
    rotulo: 'estágio 2 (gerações 11–35): mesmo GA refinado — estável com 8× menos esforço',
    cor: '#6fc286',
  },
];

interface PassoDuplo {
  t: number;
  x: number;
  th1: number;
  th2: number;
}

interface TrajetoriaDuplo {
  meta: { politica: string; descricao: string; dt: number; custo: number };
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

interface ContextoQuadro {
  ctx: CanvasRenderingContext2D;
  trajs: TrajetoriaDuplo[];
  idx: number;
  t: { current: number };
  tocando: { current: boolean };
  camera: { current: Camera };
  hud: { current: HTMLDivElement | null };
  progresso: { current: HTMLDivElement | null };
}

/** Um quadro da reprodução: cena interpolada, HUD e barra de progresso;
 *  ao terminar a fase, avança para a próxima (ou para no final). */
function desenharQuadroTreino(c: ContextoQuadro, delta: number): 'continua' | 'proxima-fase' | 'fim' {
  const idx = c.idx;
  const traj = c.trajs[idx];
  const duracao = traj.passos[traj.passos.length - 1].t;
  if (c.tocando.current) c.t.current = Math.min(duracao, c.t.current + delta);
  const estado = estadoDuploEm(traj, c.t.current);
  desenharPainelDuplo(c.ctx, LARGURA, ALTURA, estado, FASES[idx].cor, c.camera);
  if (c.hud.current) {
    const g1 = ((estado.th1 * 180) / Math.PI).toFixed(1);
    const g2 = ((estado.th2 * 180) / Math.PI).toFixed(1);
    c.hud.current.textContent = `t = ${c.t.current.toFixed(1)} / ${duracao.toFixed(1)} s · θ1 = ${g1}° · θ2 = ${g2}° · x = ${estado.x.toFixed(2)} m`;
  }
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

/** Treino do duplo ASSISTÍVEL: reproduz as fases reais do GA (determinísticas),
 *  na ordem em que aconteceram — semente invertida → estágio 1 → estágio 2. */
export function VisaoTreino() {
  const [status, setStatus] = useState('carregando gravações do treino…');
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
  const hudRef = useRef<HTMLDivElement>(null);
  const progressoRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let vivo = true;
    carregarTrajetorias()
      .then((trajsCarregadas) => {
        if (!vivo) return;
        setTrajs(trajsCarregadas);
        setStatus('gravações do treino validadas — assista na ordem');
      })
      .catch((erro) => {
        if (vivo) setStatus(`erro ao carregar gravações: ${(erro as Error).message}`);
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
            hud: hudRef,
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
  const custoAtual = trajs ? trajs[faseIdx].meta.custo : null;

  return (
    <section>
      <BarraControles status={status}>
        <button onClick={aoPlayPause}>{tocando ? '⏸ pausar' : '▶ tocar'}</button>
        <button onClick={aoReiniciar}>↺ repetir fase</button>
        <button onClick={() => irParaFase(0)}>⏮ desde a geração 0</button>
      </BarraControles>
      <div className="cartao">
        <h2>Como o GA aprendeu — as 3 fases reais do treino</h2>
        <span className="selo">{faseAtual.rotulo}</span>
        <canvas ref={tela} className="cena" />
        <div className="hud" ref={hudRef} />
        <div className="progresso-fase">
          <div className="progresso-fill" ref={progressoRef} />
        </div>
        <p className="dica">
          As fases NÃO são algoritmos diferentes: é o MESMO GA sem gradiente em 2 estágios — o
          estágio 1 aprende a segurar a haste; o estágio 2 parte do melhor do 1 e aprende a segurar
          com menos esforço (o custo penaliza o uso do atuador). · custo desta fase: <b>
            {custoAtual === null ? '…' : custoAtual.toFixed(2)}
          </b> · cor = política da fase · {trajs ? trajs[faseIdx].meta.descricao : ''}
        </p>
        <div className="fases-botoes">
          {FASES.map((fase, i) => (
            <button key={fase.arquivo} className={i === faseIdx ? 'ativa' : ''} onClick={() => irParaFase(i)}>
              {i === 0 ? 'geração 0' : `fase ${i}`}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
import { fmt, pctReducao } from '../fmt';
import type { TreinoPayload } from '../tipos';

interface ColunaAlg {
  nome: string;
  cor: string;
  metodo: string;
  status: string;
  custo: number;
  delta: number | null;
  linhas: Array<{ rotulo: string; valor: number }>;
}

function colunasDuplo(t: TreinoPayload): ColunaAlg[] {
  const ingenuo = t.duplo.pd_naivo_custo;
  const ganhosDe = (g: number[]): Array<{ rotulo: string; valor: number }> => [
    { rotulo: 'kx', valor: g[0] },
    { rotulo: 'kθ1', valor: g[2] },
    { rotulo: 'kθ2', valor: g[4] },
  ];
  return [
    {
      nome: 'REDE_NEURAL',
      cor: '#e0a05e',
      metodo: 'Double-DQN · replay 20k · sem rótulos nem especialista',
      status: 'aprendeu sozinho por reforço',
      custo: t.duplo.rede_neural_custo,
      delta: pctReducao(ingenuo, t.duplo.rede_neural_custo),
      linhas: [],
    },
    {
      nome: 'LQR',
      cor: '#6fc286',
      metodo: 'Riccati — solução direta',
      status: 'estabiliza · ótimo local',
      custo: t.duplo.lqr_custo,
      delta: pctReducao(ingenuo, t.duplo.lqr_custo),
      linhas: ganhosDe(t.duplo.lqr_ganhos),
    },
    {
      nome: 'PD_EVOLUTIVO',
      cor: '#b58ee8',
      metodo: 'GA 2 estágios · sem gradiente',
      status: 'estabiliza · aprendeu sozinho',
      custo: t.duplo.pd_evoluido_custo,
      delta: pctReducao(ingenuo, t.duplo.pd_evoluido_custo),
      linhas: ganhosDe(t.duplo.pd_evoluido_ganhos),
    },
    {
      nome: 'ANTES · PD ingênuo',
      cor: '#e0705e',
      metodo: 'semente do GA — sinal invertido',
      status: 'cai e gira descontroladamente',
      custo: t.duplo.pd_naivo_custo,
      delta: null,
      linhas: ganhosDe(t.duplo.pd_naivo_ganhos),
    },
  ];
}

function ColunaAlgCard(props: { coluna: ColunaAlg }) {
  const c = props.coluna;
  return (
    <div className="resumo-alg" style={{ borderLeftColor: c.cor }}>
      <div className="resumo-topo">
        <span className="chip" style={{ background: c.cor }} />
        <b>{c.nome}</b>
      </div>
      <div className="custo-grande">{fmt(c.custo)}</div>
      <div className="rotulo-mini">custo do episódio — menor é melhor</div>
      {c.delta === null ? (
        <div className="delta-neutro">referência</div>
      ) : (
        <div className="delta-bom">Δ {fmt(c.delta, 1)}% menor que o antes</div>
      )}
      <div className="badge-status">{c.status}</div>
      <TabelaMini linhas={c.linhas} />
      <div className="rotulo-mini metodo">{c.metodo}</div>
    </div>
  );
}

/** Mini-tabela de detalhes (ganhos); ausente quando o algoritmo não tem ganhos numéricos. */
function TabelaMini(props: { linhas: Array<{ rotulo: string; valor: number }> }) {
  if (props.linhas.length === 0) return null;
  return (
    <table className="tabela mini">
      <tbody>
        {props.linhas.map((linha) => (
          <tr key={linha.rotulo}>
            <td>{linha.rotulo}</td>
            <td className="numero">{fmt(linha.valor)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Faixa comparativa: UMA COLUNA POR ALGORITMO (dados lado a lado, sem procurar). */
export function ResumoAlgoritmos(props: { treino: TreinoPayload }) {
  return (
    <section className="cartao">
      <h3>Duplo — comparativo por algoritmo</h3>
      <div className="resumo-algs">
        {colunasDuplo(props.treino).map((coluna) => (
          <ColunaAlgCard key={coluna.nome} coluna={coluna} />
        ))}
      </div>
    </section>
  );
}
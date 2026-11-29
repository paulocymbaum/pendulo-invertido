import { fmt, pctReducao } from '../fmt';
import type { Caso, TreinoPayload } from '../tipos';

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
      nome: 'ANTES · PD ingênuo',
      cor: '#e0705e',
      metodo: 'semente do GA — sinal invertido',
      status: 'cai e gira descontroladamente',
      custo: t.duplo.pd_naivo_custo,
      delta: null,
      linhas: ganhosDe(t.duplo.pd_naivo_ganhos),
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
  ];
}

function colunasPid(t: TreinoPayload): ColunaAlg[] {
  const semente = t.pid.custo_semente;
  return [
    {
      nome: 'ANTES · semente',
      cor: '#e0705e',
      metodo: 'hiperparâmetros canônicos manuais',
      status: 'segura com folga pequena',
      custo: t.pid.custo_semente,
      delta: null,
      linhas: Object.entries(t.pid.ganhos_semente).map(([rotulo, valor]) => ({ rotulo: rotulo.toUpperCase(), valor })),
    },
    {
      nome: 'PID_EVOLUTIVO',
      cor: '#6fc286',
      metodo: 'GA 18 gerações · sem gradiente',
      status: 'estabiliza · ótimo evoluído',
      custo: t.pid.custo_melhor,
      delta: pctReducao(semente, t.pid.custo_melhor),
      linhas: Object.entries(t.pid.ganhos_melhor).map(([rotulo, valor]) => ({ rotulo: rotulo.toUpperCase(), valor })),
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
      <table className="tabela mini">
        <tbody>
          {c.linhas.map((linha) => (
            <tr key={linha.rotulo}>
              <td>{linha.rotulo}</td>
              <td className="numero">{fmt(linha.valor)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="rotulo-mini metodo">{c.metodo}</div>
    </div>
  );
}

/** Faixa comparativa: UMA COLUNA POR ALGORITMO (dados lado a lado, sem procurar). */
export function ResumoAlgoritmos(props: { caso: Caso; treino: TreinoPayload }) {
  const colunas = props.caso === 'duplo' ? colunasDuplo(props.treino) : colunasPid(props.treino);
  const titulo = props.caso === 'duplo' ? 'Duplo — comparativo por algoritmo' : 'PID 1 eixo — comparativo';
  return (
    <section className="cartao">
      <h3>{titulo}</h3>
      <div className="resumo-algs">
        {colunas.map((coluna) => (
          <ColunaAlgCard key={coluna.nome} coluna={coluna} />
        ))}
      </div>
    </section>
  );
}
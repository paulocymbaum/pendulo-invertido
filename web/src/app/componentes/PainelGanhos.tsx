import { fmt, pctReducao } from '../fmt';
import type { TreinoPayload } from '../tipos';

const LINHAS_DUPLO: Array<{ rotulo: string; indice: number }> = [
  { rotulo: 'kx (carrinho)', indice: 0 },
  { rotulo: 'kẋ (velocidade)', indice: 1 },
  { rotulo: 'kθ1 (haste 1)', indice: 2 },
  { rotulo: 'kθ̇1 (amortec. 1)', indice: 3 },
  { rotulo: 'kθ2 (haste 2)', indice: 4 },
  { rotulo: 'kθ̇2 (amortec. 2)', indice: 5 },
];

/** Seção de GANHOS E DIFERENÇAS do duplo: o que cada algoritmo usa e como se diferenciam. */
export function PainelGanhos(props: { treino: TreinoPayload }) {
  return (
    <section className="cartao ganhos">
      <h3>Ganhos e diferenças entre os algoritmos</h3>
      <SecaoDuplo duplo={props.treino.duplo} />
      <Diferencas treino={props.treino} />
    </section>
  );
}

function SecaoDuplo(props: { duplo: TreinoPayload['duplo'] }) {
  const linhas = LINHAS_DUPLO.map((linha) => ({
    rotulo: linha.rotulo,
    ingenuo: props.duplo.pd_naivo_ganhos[linha.indice],
    evoluido: props.duplo.pd_evoluido_ganhos[linha.indice],
    lqr: props.duplo.lqr_ganhos[linha.indice],
  }));
  return (
    <div>
      <h3>Ganhos do feedback linear do duplo</h3>
      <table className="tabela">
        <thead>
          <tr>
            <th>ganho</th>
            <th><span className="chip" style={{ background: '#e0705e' }} />PD ingênuo (antes)</th>
            <th><span className="chip" style={{ background: '#b58ee8' }} />PD_EVOLUTIVO (GA)</th>
            <th><span className="chip" style={{ background: '#6fc286' }} />LQR</th>
          </tr>
        </thead>
        <tbody>
          {linhas.map((linha) => (
            <tr key={linha.rotulo}>
              <td>{linha.rotulo}</td>
              <td className="numero">{fmt(linha.ingenuo)}</td>
              <td className="numero">{fmt(linha.evoluido)}</td>
              <td className="numero">{fmt(linha.lqr)}</td>
            </tr>
          ))}
          <tr>
            <td><b>custo do episódio — menor é melhor</b></td>
            <td className="numero">{fmt(props.duplo.pd_naivo_custo)}</td>
            <td className="numero melhor">{fmt(props.duplo.pd_evoluido_custo)}</td>
            <td className="numero">{fmt(props.duplo.lqr_custo)}</td>
          </tr>
          <tr>
            <td><b>Δ custo vs ingênuo</b></td>
            <td className="numero">—</td>
            <td className="numero delta-bom">−{fmt(pctReducao(props.duplo.pd_naivo_custo, props.duplo.pd_evoluido_custo), 1)}%</td>
            <td className="numero delta-bom">−{fmt(pctReducao(props.duplo.pd_naivo_custo, props.duplo.lqr_custo), 1)}%</td>
          </tr>
          <tr>
            <td><b>veredicto</b></td>
            <td>cai e gira</td>
            <td className="melhor">estabiliza</td>
            <td>estabiliza</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function Diferencas(props: { treino: TreinoPayload }) {
  const duplo = props.treino.duplo;
  const linhas = [
    {
      algoritmo: 'SEM_CONTROLE',
      comoTreina: 'sem atuador — referência do estudo',
      veredicto: 'cai',
      destaque: false,
      delta: null as number | null,
    },
    {
      algoritmo: 'REDE_NEURAL (Double-DQN)',
      comoTreina: 'reforço sem rótulos: aprende Q(s,a) por tentativa e erro',
      veredicto: 'queda evitada · estabilização em aberto',
      destaque: true,
      delta: null,
    },
    {
      algoritmo: 'LQR',
      comoTreina: 'Riccati — solução direta, sem treino',
      veredicto: 'estabiliza',
      destaque: false,
      delta: null,
    },
    {
      algoritmo: 'PD_EVOLUTIVO (duplo)',
      comoTreina: 'mesmo GA nos 6 ganhos — 2 estágios',
      veredicto: 'estabiliza',
      destaque: true,
      delta: pctReducao(duplo.custo_semente, duplo.custo_melhor),
    },
  ];
  return (
    <div>
      <h3>Diferenças entre os algoritmos</h3>
      <table className="tabela">
        <thead>
          <tr>
            <th>algoritmo</th>
            <th>como chega no controle</th>
            <th>veredicto</th>
            <th className="numero">Δ custo vs ponto de partida</th>
          </tr>
        </thead>
        <tbody>
          {linhas.map((linha) => (
            <tr key={linha.algoritmo}>
              <td>{linha.algoritmo}</td>
              <td>{linha.comoTreina}</td>
              <td className={linha.veredicto === 'estabiliza' ? 'melhor' : ''}>{linha.veredicto}</td>
              <td className="numero">{linha.delta === null ? '—' : `−${fmt(linha.delta, 1)}%`}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

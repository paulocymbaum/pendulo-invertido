import { fmt, pctReducao } from '../fmt';
import type { Ganhos, TreinoPayload } from '../tipos';

const LINHAS_PID: Array<{ rotulo: string; chave: string }> = [
  { rotulo: 'Kp', chave: 'kp' },
  { rotulo: 'Ki', chave: 'ki' },
  { rotulo: 'Kd', chave: 'kd' },
  { rotulo: 'kx (posição)', chave: 'kx' },
  { rotulo: 'kdx (velocidade)', chave: 'kdx' },
];

const LINHAS_DUPLO: Array<{ rotulo: string; indice: number }> = [
  { rotulo: 'kx (carrinho)', indice: 0 },
  { rotulo: 'kẋ (velocidade)', indice: 1 },
  { rotulo: 'kθ1 (haste 1)', indice: 2 },
  { rotulo: 'kθ̇1 (amortec. 1)', indice: 3 },
  { rotulo: 'kθ2 (haste 2)', indice: 4 },
  { rotulo: 'kθ̇2 (amortec. 2)', indice: 5 },
];

/** Seção de GANHOS E DIFERENÇAS: o que cada algoritmo usa e como se diferenciam. */
export function PainelGanhos(props: { treino: TreinoPayload; mostrarPid: boolean; mostrarDuplo: boolean }) {
  return (
    <section className="cartao ganhos">
      <h3>Ganhos e diferenças entre os algoritmos</h3>
      {props.mostrarPid && <SecaoPid ganhos={props.treino.pid.ganhos_semente} melhores={props.treino.pid.ganhos_melhor} custos={props.treino.pid} />}
      {props.mostrarDuplo && <SecaoDuplo duplo={props.treino.duplo} />}
      <Diferencas treino={props.treino} />
    </section>
  );
}

function SecaoPid(props: { ganhos: Ganhos; melhores: Ganhos; custos: { custo_semente: number; custo_melhor: number } }) {
  return (
    <div>
      <h3>Hiperparâmetros do PID (1 eixo)</h3>
      <table className="tabela">
        <thead>
          <tr>
            <th>ganho</th>
            <th><span className="chip" style={{ background: '#e0705e' }} />semente canônica</th>
            <th><span className="chip" style={{ background: '#6fc286' }} />melhor evoluído (GA)</th>
          </tr>
        </thead>
        <tbody>
          {LINHAS_PID.map((linha) => (
            <tr key={linha.chave}>
              <td>{linha.rotulo}</td>
              <td className="numero">{fmt(props.ganhos[linha.chave])}</td>
              <td className="numero">{fmt(props.melhores[linha.chave])}</td>
            </tr>
          ))}
          <tr>
            <td><b>custo do episódio</b></td>
            <td className="numero">{fmt(props.custos.custo_semente)}</td>
            <td className="numero melhor">{fmt(props.custos.custo_melhor)}</td>
          </tr>
          <tr>
            <td><b>Δ custo (GA)</b></td>
            <td className="numero">—</td>
            <td className="numero delta-bom">−{fmt(pctReducao(props.custos.custo_semente, props.custos.custo_melhor), 1)}%</td>
          </tr>
        </tbody>
      </table>
    </div>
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
            <td><b>custo do episódio</b></td>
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
  const pid = props.treino.pid;
  return (
    <div>
      <h3>Diferenças entre os algoritmos</h3>
      <ul>
        <li>
          <b>LQR</b>: ótimo local via Riccati (solução direta, sem iterações) — estabiliza com folga.
        </li>
        <li>
          <b>PD_EVOLUTIVO (duplo)</b>: GA <i>sem gradiente</i> partindo de PD com <b>sinal invertido</b> — aprendeu
          sinais e magnitudes (custo {duplo.custo_semente.toFixed(0)} → {duplo.custo_melhor.toFixed(2)} em 35 gerações,
          2 estágios).
        </li>
        <li>
          <b>PID_EVOLUTIVO (1 eixo)</b>: GA partindo da semente canônica (custo {pid.custo_semente.toFixed(2)} →{' '}
          {pid.custo_melhor.toFixed(2)} em 18 gerações).
        </li>
        <li>
          <b>SEM_CONTROLE</b>: baseline sem atuador — a queda que os controladores evitam.
        </li>
      </ul>
    </div>
  );
}

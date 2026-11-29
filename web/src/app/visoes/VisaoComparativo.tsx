import { ResumoAlgoritmos } from '../componentes/ResumoAlgoritmos';
import { GraficoBarras, type BarraDado } from '../componentes/GraficoBarras';
import { PainelGanhos } from '../componentes/PainelGanhos';
import type { Caso, TreinoPayload } from '../tipos';

const fmtInt = (valor: number): string => valor.toLocaleString('pt-BR', { maximumFractionDigits: 0 });

/** Dados do gráfico de barras: destaque no menor custo entre RN e LQR (a pergunta central). */
function barrasPrecisao(duplo: TreinoPayload['duplo']): BarraDado[] {
  const redeVence = duplo.rede_neural_custo <= duplo.lqr_custo;
  return [
    { rotulo: 'REDE_NEURAL (Double-DQN)', valor: duplo.rede_neural_custo, destaque: redeVence },
    { rotulo: 'LQR (Riccati)', valor: duplo.lqr_custo, destaque: !redeVence },
    { rotulo: 'PD_EVOLUTIVO (GA)', valor: duplo.pd_evoluido_custo },
    { rotulo: 'PD ingênuo (antes)', valor: duplo.pd_naivo_custo },
  ];
}

/** Comparativo de PRECISÃO no duplo: RN vs LQR vs PD_EVOLUTIVO vs SEM_CONTROLE.
 *  Mesma métrica, mesmos cenários (custo do episódio a partir das perpendiculares). */
export function VisaoComparativo(props: { treino: TreinoPayload | null; aoEscolher: (caso: Caso) => void }) {
  if (!props.treino) {
    return (
      <section className="cartao">
        <h3>Comparativo de precisão</h3>
        <p className="dica">API offline — suba a API com <code>node dev.mjs</code> para carregar os custos.</p>
      </section>
    );
  }
  return (
    <section>
      <section className="cartao">
        <h3>Precisão por algoritmo (duplo · pior caso: perpendiculares)</h3>
        <p className="dica">custo do episódio — menor é melhor · mesma métrica e cenário para todos</p>
        <GraficoBarras titulo="custo do episódio por algoritmo" unidade="custo" dados={barrasPrecisao(props.treino.duplo)} formato={fmtInt} />
        <button
          className="botao-destaque"
          onClick={() => props.aoEscolher('duplo')}
          title="Abre a animação ao vivo com o mesmo impulso para todos"
        >
          ▶ ver esses algoritmos ao vivo (com perturbação)
        </button>
      </section>
      <ResumoAlgoritmos treino={props.treino} />
      <PainelGanhos treino={props.treino} />
    </section>
  );
}
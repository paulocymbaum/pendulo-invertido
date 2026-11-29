import { ResumoAlgoritmos } from '../componentes/ResumoAlgoritmos';
import { GraficoBarras, type BarraDado } from '../componentes/GraficoBarras';
import { PainelGanhos } from '../componentes/PainelGanhos';
import type { Caso, TreinoPayload } from '../tipos';
const fmtInt = (valor: number): string => valor.toLocaleString('pt-BR', { maximumFractionDigits: 0 });

/** Verdadeiro quando o payload do /api/treino NÃO tem o custo da REDE_NEURAL
 *  (servidor antigo em execução — o usuário precisa reiniciar `node dev.mjs`). */
export function payloadAntigo(treino: TreinoPayload | null): boolean {
  const custo = treino?.duplo?.rede_neural_custo;
  return !Number.isFinite(Number(custo));
}

/** Dados do gráfico de barras: destaque no menor custo entre RN e LQR (a pergunta central).
 *  Com payload antigo (sem REDE_NEURAL), devolve só os clássicos — nunca crasha. */
export function barrasPrecisao(duplo: TreinoPayload['duplo']): BarraDado[] {
  const custoRn = Number(duplo.rede_neural_custo);
  const redeVence = Number.isFinite(custoRn) && custoRn <= duplo.lqr_custo;
  const linhas: BarraDado[] = [
    { rotulo: 'LQR (Riccati)', valor: duplo.lqr_custo, destaque: !redeVence && Number.isFinite(custoRn) },
    { rotulo: 'PD_EVOLUTIVO (GA)', valor: duplo.pd_evoluido_custo },
    { rotulo: 'PD ingênuo (antes)', valor: duplo.pd_naivo_custo },
  ];
  if (Number.isFinite(custoRn)) {
    linhas.unshift({ rotulo: 'REDE_NEURAL (Double-DQN)', valor: custoRn, destaque: redeVence });
  }
  return linhas;
}

/** Conteúdo completo (payload v2 confirmado): barras, cards, ganhos e diferenças. */
function ComparativoCheio(props: { treino: TreinoPayload; aoEscolher: (caso: Caso) => void }) {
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

/** Comparativo de PRECISÃO no duplo: RN vs LQR vs PD_EVOLUTIVO vs SEM_CONTROLE.
 *  Mesma métrica, mesmos cenários (custo do episódio a partir das perpendiculares). */
export function VisaoComparativo(props: { treino: TreinoPayload | null; aoEscolher: (caso: Caso) => void }) {
  if (!props.treino) {
    return (
      <section className="cartao">
        <h3>Comparativo de precisão</h3>
        <p className="dica">
          API offline — suba a API com <code>node dev.mjs</code> para carregar os custos.
        </p>
      </section>
    );
  }
  if (payloadAntigo(props.treino)) {
    return (
      <section className="cartao">
        <h3>Comparativo de precisão</h3>
        <p className="dica">
          ⚠️ O servidor em execução é de uma versão anterior (sem o custo da REDE_NEURAL). Encerre e
          suba de novo com <code>node dev.mjs</code> para ver a comparação completa.
        </p>
      </section>
    );
  }
  return <ComparativoCheio treino={props.treino} aoEscolher={props.aoEscolher} />;
}
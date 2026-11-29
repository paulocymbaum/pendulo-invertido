/** Regressão do bug "a terceira aba nem abre": payload ANTIGO do /api/treino (sem o
 *  custo da REDE_NEURAL) não pode quebrar o comparativo — mostra só os clássicos. */

import { describe, expect, it } from 'vitest';
import { barrasPrecisao, payloadAntigo } from './app/visoes/VisaoComparativo';
import type { TreinoPayload } from './app/tipos';

const V2 = {
  esquema: 'treino',
  versao: 2,
  duplo: {
    politica: 'PD_EVOLUTIVO',
    treino: '',
    historico: [1],
    custo_semente: 100,
    custo_melhor: 10,
    ganhos_semente: {},
    pd_naivo_ganhos: [1, 0, 1, 0, 1, 0],
    pd_evoluido_ganhos: [2, 0, 2, 0, 2, 0],
    pd_naivo_custo: 5000,
    pd_evoluido_custo: 700,
    ganhos_melhor: {},
    lqr_ganhos: [3, 0, 3, 0, 3, 0],
    lqr_custo: 600,
    rede_neural_custo: 620,
    rede_neural_treino: '',
  },
} as unknown as TreinoPayload;

const { rede_neural_custo: _removido, ...duploV1 } = V2.duplo;
const V1 = { ...V2, versao: 1, duplo: duploV1 } as unknown as TreinoPayload;

describe('payload antigo do /api/treino (servidor velho) não quebra a aba comparativo', () => {
  it('detecta payload sem o custo da REDE_NEURAL', () => {
    expect(payloadAntigo(V1)).toBe(true);
    expect(payloadAntigo(V2)).toBe(false);
    expect(payloadAntigo(null)).toBe(true);
  });

  it('com payload antigo, as barras mostram só os clássicos (sem NaN)', () => {
    const barras = barrasPrecisao(V1.duplo);
    expect(barras).toHaveLength(3);
    expect(barras.every((b) => Number.isFinite(b.valor))).toBe(true);
  });

  it('com payload v2, as barras incluem a REDE_NEURAL e destacam RN vs LQR', () => {
    const barras = barrasPrecisao(V2.duplo);
    expect(barras).toHaveLength(4);
    const rn = barras.find((b) => b.rotulo.startsWith('REDE_NEURAL'));
    expect(rn?.destaque).toBe(false); // 620 > 600 → LQR vence
    const lqr = barras.find((b) => b.rotulo.startsWith('LQR'));
    expect(lqr?.destaque).toBe(true);
  });
});
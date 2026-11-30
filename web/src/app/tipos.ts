export type Caso = 'aprender' | 'duplo' | 'comparativo';

export interface PainelEstado {
  politica: string;
  x: number;
  th1: number;
  th2: number;
  forca: number;
}

export interface EstadoDuplo {
  t: number;
  painel: PainelEstado[];
}

export interface Amostra {
  t: number;
  th1: number;
  th2: number;
  x: number;
}

export interface Ganhos {
  [nome: string]: number;
}

export interface TreinoDuplo {
  politica: string;
  treino: string;
  historico: number[];
  custo_semente: number;
  custo_melhor: number;
  ganhos_semente: Ganhos;
  pd_naivo_ganhos: number[];
  pd_evoluido_ganhos: number[];
  pd_naivo_custo: number;
  pd_evoluido_custo: number;
  ganhos_melhor: Ganhos;
  lqr_ganhos: number[];
  lqr_custo: number;
  rede_neural_custo: number;
  rede_neural_custo_semente?: number;
  rede_neural_custo_melhor?: number;
  rede_neural_treino: string;
}

export interface TreinoPayload {
  esquema: string;
  versao: number;
  duplo: TreinoDuplo;
}

export interface EstadoAprendizado {
  esquema: string;
  versao: number;
  t: number;
  politica: string;
  ganhos: Record<string, number>;
  theta: number;
  omega: number;
  torque: number;
  termos: { p: number; i: number; d: number };
}


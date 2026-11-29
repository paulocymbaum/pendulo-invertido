export type Caso = 'gravado' | 'eixos' | 'duplo' | 'treino';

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

export interface EstadoEixo {
  x: number;
  theta: number;
  forca: number;
}

export interface EstadoEixos {
  t: number;
  politica: string;
  eixos: { x: EstadoEixo; y: EstadoEixo };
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

export interface TreinoModelo {
  politica: string;
  treino: string;
  historico: number[];
  custo_semente: number;
  custo_melhor: number;
  ganhos_semente: Ganhos;
  ganhos_melhor: Ganhos;
}

export interface TreinoLqr {
  ganhos: number[];
  custo: number;
}

export interface TreinoPayload {
  pid: TreinoModelo;
  duplo: TreinoModelo & {
    pd_naivo_ganhos: number[];
    pd_evoluido_ganhos: number[];
    lqr_ganhos: number[];
    pd_naivo_custo: number;
    pd_evoluido_custo: number;
    lqr_custo: number;
  };
}


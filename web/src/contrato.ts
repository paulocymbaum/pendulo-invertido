/** Tipos e validação do contrato `contracts/trajetoria.schema.json` (versão 1).
 * O web NUNCA implementa física: só consome e valida este contrato. */

export const POLITICAS_VALIDAS = ['SEM_CONTROLE', 'PID', 'PID_EVOLUTIVO', 'LQR', 'MPC', 'REDE_NEURAL'];

export interface Passo {
  t: number;
  x: number;
  theta: number;
  forca: number;
}

export interface Meta {
  politica: string;
  seed: number;
  dt: number;
  integrador: string;
  descricao: string;
}

export interface Trajetoria {
  schema: string;
  versao: number;
  meta: Meta;
  passos: Passo[];
}

function eNumero(v: unknown): boolean {
  return typeof v === 'number' && Number.isFinite(v);
}

function passoValido(p: unknown): boolean {
  if (p === null || typeof p !== 'object') return false;
  const o = p as Record<string, unknown>;
  return eNumero(o.t) && eNumero(o.x) && eNumero(o.theta) && eNumero(o.forca) && (o.t as number) >= 0;
}

function metaValida(m: unknown): boolean {
  if (m === null || typeof m !== 'object') return false;
  const o = m as Record<string, unknown>;
  const politicaOk = POLITICAS_VALIDAS.includes(o.politica as string);
  const dtOk = eNumero(o.dt) && (o.dt as number) > 0;
  const seedOk = eNumero(o.seed) && (o.seed as number) >= 0;
  const integradorOk = o.integrador === 'euler' || o.integrador === 'rk4';
  return politicaOk && dtOk && seedOk && integradorOk;
}

/** Valida o JSON contra o contrato; erro = mensagem clara (nunca animação silenciosamente errada). */
export function validarTrajetoria(dados: unknown): Trajetoria {
  if (dados === null || typeof dados !== 'object') {
    throw new Error('contrato: JSON da trajetória não é um objeto');
  }
  const o = dados as Record<string, unknown>;
  if (o.schema !== 'trajetoria' || o.versao !== 1) {
    throw new Error('contrato: esperado { schema: "trajetoria", versao: 1 }');
  }
  if (!metaValida(o.meta)) {
    throw new Error('contrato: meta inválida (politica/seed/dt/integrador)');
  }
  if (!Array.isArray(o.passos) || o.passos.length < 2 || !o.passos.every(passoValido)) {
    throw new Error('contrato: passos inválidos (esperados campos t, x, theta, forca numéricos)');
  }
  return dados as Trajetoria;
}

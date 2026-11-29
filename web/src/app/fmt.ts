export type Faixa = 'estavel' | 'alerta' | 'caiu';

/** Faixa de segurança da haste: |theta| < 0.1 rad estável; < 1.0 alerta; a partir daí caiu
 *  (1.0 rad é o próprio critério de queda do estudo). */
export function faixaTheta(theta: number): Faixa {
  const modulo = Math.abs(theta);
  return modulo < 0.1 ? 'estavel' : modulo < 1.0 ? 'alerta' : 'caiu';
}

/** Faixa de segurança do carrinho: |x| < 1.5 m estável; < 3 m alerta (borda do trilho); a partir daí caiu. */
export function faixaDesloc(desloc: number): Faixa {
  const modulo = Math.abs(desloc);
  return modulo < 1.5 ? 'estavel' : modulo < 3.0 ? 'alerta' : 'caiu';
}

export function fmt(v: number, d = 2): string {
  if (!Number.isFinite(v)) return '—'; // NaN/∞ (ex.: API degradada) nunca vira texto quebrado
  return v.toFixed(d).replace('.', ',');
}

export function pctReducao(de: number, para: number): number {
  return de <= 0 ? 0 : (1 - para / de) * 100;
}
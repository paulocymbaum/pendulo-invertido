export function fmt(v: number, d = 2): string {
  return v.toFixed(d).replace('.', ',');
}

export function pctReducao(de: number, para: number): number {
  return de <= 0 ? 0 : (1 - para / de) * 100;
}
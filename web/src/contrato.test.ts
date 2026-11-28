/** Teste do contrato: validação aceita o correto e rejeita o quebrado (vitest). */

import { describe, expect, it } from 'vitest';
import { validarTrajetoria } from './contrato';

const BOA = {
  schema: 'trajetoria',
  versao: 1,
  meta: { politica: 'PID', seed: 42, dt: 0.02, integrador: 'rk4' },
  passos: [
    { t: 0, x: 0, theta: 0.2, forca: 0 },
    { t: 0.02, x: 0.0001, theta: 0.2001, forca: 0 },
  ],
};

describe('validarTrajetoria', () => {
  it('aceita uma trajetória conforme o contrato', () => {
    const t = validarTrajetoria(BOA);
    expect(t.meta.politica).toBe('PID');
    expect(t.passos).toHaveLength(2);
  });

  it('rejeita objeto não-objeto', () => {
    expect(() => validarTrajetoria('não')).toThrow();
    expect(() => validarTrajetoria(null)).toThrow();
  });

  it('rejeita schema ou versão errados', () => {
    const ruim = { ...BOA, versao: 2 };
    expect(() => validarTrajetoria(ruim)).toThrow(/schema/);
  });

  it('rejeita política fora do enum canônico', () => {
    const ruim = { ...BOA, meta: { ...BOA.meta, politica: 'MAGIA' } };
    expect(() => validarTrajetoria(ruim)).toThrow(/meta/);
  });

  it('aceita política evolutiva (valor aditivo do enum na v1)', () => {
    const t = validarTrajetoria({ ...BOA, meta: { ...BOA.meta, politica: 'PID_EVOLUTIVO' } });
    expect(t.meta.politica).toBe('PID_EVOLUTIVO');
  });

  it('rejeita passos com campo ausente ou não numérico', () => {
    const ruim = { ...BOA, passos: [{ t: 0, x: 0, theta: 0.2 }] };
    expect(() => validarTrajetoria(ruim)).toThrow(/passos/);
    const ruim2 = { ...BOA, passos: [{ t: 0, x: 'zero', theta: 0.2, forca: 0 }] };
    expect(() => validarTrajetoria(ruim2)).toThrow(/passos/);
  });
});

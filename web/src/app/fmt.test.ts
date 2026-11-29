import { describe, expect, it } from 'vitest';
import { faixaDesloc, faixaTheta } from './fmt';

describe('faixa de segurança da haste', () => {
  it('estável perto da upright', () => {
    expect(faixaTheta(0)).toBe('estavel');
    expect(faixaTheta(-0.09)).toBe('estavel');
    expect(faixaTheta(0.099)).toBe('estavel');
  });
  it('alerta inclinada, antes da queda', () => {
    expect(faixaTheta(0.5)).toBe('alerta');
    expect(faixaTheta(-0.99)).toBe('alerta');
  });
  it('caiu a partir de 1.0 rad (critério do estudo)', () => {
    expect(faixaTheta(1.0)).toBe('caiu');
    expect(faixaTheta(7.5)).toBe('caiu');
  });
});

describe('faixa de segurança do carrinho', () => {
  it('estável no miolo do trilho', () => {
    expect(faixaDesloc(0)).toBe('estavel');
    expect(faixaDesloc(1.49)).toBe('estavel');
  });
  it('alerta perto da borda', () => {
    expect(faixaDesloc(2.0)).toBe('alerta');
    expect(faixaDesloc(-2.99)).toBe('alerta');
  });
  it('caiu na borda/extremo', () => {
    expect(faixaDesloc(3.0)).toBe('caiu');
    expect(faixaDesloc(113)).toBe('caiu');
  });
});
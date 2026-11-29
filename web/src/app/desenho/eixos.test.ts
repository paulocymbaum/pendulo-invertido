import { describe, expect, it } from 'vitest';
import { desenharCenaEixos } from './eixos';
import type { EstadoEixos } from '../tipos';

const LARGURA = 860;
const ALTURA = 420;

interface DesenhoRegistrado {
  op: string;
  coords: number[];
}

/** ctx falso: registra as coordenadas de cada operação (mesmo padrão de duplo.test.ts). */
function criarCtx(): CanvasRenderingContext2D & { __desenhos: DesenhoRegistrado[] } {
  const desenhos: DesenhoRegistrado[] = [];
  const registrar = (op: string) => (...args: unknown[]) => {
    desenhos.push({ op, coords: args.filter((a) => typeof a === 'number') as number[] });
  };
  const ctx = new Proxy(
    {},
    {
      get: (alvo, prop) => {
        if (prop === 'canvas') return { width: LARGURA, height: ALTURA };
        if (prop === '__desenhos') return desenhos;
        const existente = (alvo as Record<PropertyKey, unknown>)[prop];
        if (existente !== undefined) return existente;
        return registrar(String(prop));
      },
    },
  );
  return ctx as unknown as CanvasRenderingContext2D & { __desenhos: DesenhoRegistrado[] };
}

const COS30 = 0.866;
const SIN30 = 0.5;
const ESCALA = 110;

/** Projeção isométrica esperada (espelho da fórmula do módulo, para conferência). */
function projetar(wx: number, wy: number, wz: number): [number, number] {
  return [LARGURA / 2 + (wx - wy) * COS30 * ESCALA, ALTURA * 0.62 + (wx + wy) * SIN30 * ESCALA * 0.55 - wz * ESCALA];
}

const CASOS: Array<{ nome: string; eixos: { x: { x: number; theta: number; forca: number }; y: { x: number; theta: number; forca: number } } }> = [
  { nome: 'em pé no centro', eixos: { x: { x: 0.5, theta: 0.1, forca: 0 }, y: { x: -0.2, theta: 0.05, forca: 0 } } },
  { nome: 'carrinho deslocado', eixos: { x: { x: 1.5, theta: 0.4, forca: 0 }, y: { x: 1.0, theta: -0.3, forca: 0 } } },
];

function estado(caso: (typeof CASOS)[number]): EstadoEixos {
  return { t: 1, politica: 'PID_EVOLUTIVO', eixos: caso.eixos };
}

describe('desenho da cena isométrica (2 eixos)', () => {
  it.each(CASOS)('haste parte da MESMA projeção do carrinho: $nome', (caso) => {
    const ctx = criarCtx();
    desenharCenaEixos(ctx, LARGURA, ALTURA, estado(caso), 0);
    const [baseX, baseY] = projetar(caso.eixos.x.x, caso.eixos.y.x, 0);
    const baseDaHaste = ctx.__desenhos.find((d) => d.op === 'moveTo' && Math.abs(d.coords[0] - baseX) < 0.5 && Math.abs(d.coords[1] - baseY) < 0.5);
    expect(baseDaHaste).toBeDefined();
  });

  it.each(CASOS)('carrinho, haste e referência dentro da caixa: $nome', (caso) => {
    const ctx = criarCtx();
    desenharCenaEixos(ctx, LARGURA, ALTURA, estado(caso), 0);
    const forma = ctx.__desenhos.filter((d) => ['moveTo', 'lineTo'].includes(d.op));
    expect(forma.length).toBeGreaterThan(4);
    const fora = forma.filter((d) => {
      const [x, y] = d.coords;
      return x < -1 || x > LARGURA + 1 || y > ALTURA + 1;
    });
    expect(fora).toEqual([]);
  });

  it('haste sobre o carrinho mesmo com o carrinho longe do centro (regressão do bug de metros-como-pixels)', () => {
    const ctx = criarCtx();
    const caso = CASOS[1];
    desenharCenaEixos(ctx, LARGURA, ALTURA, estado(caso), 0);
    const [baseX] = projetar(caso.eixos.x.x, caso.eixos.y.x, 0);
    // No bug, a base da haste ficava em x ≈ eixoX.x (metros) ≈ 1.5 px — canto esquerdo.
    const baseDaHaste = ctx.__desenhos.filter((d) => d.op === 'moveTo').map((d) => d.coords[0]);
    expect(baseDaHaste.some((x) => Math.abs(x - baseX) < 0.5)).toBe(true);
    expect(baseDaHaste.some((x) => Math.abs(x - caso.eixos.x.x) < 5)).toBe(false);
  });

  it('arrasto desenha a seta amarela a partir do carrinho', () => {
    const ctx = criarCtx();
    desenharCenaEixos(ctx, LARGURA, ALTURA, estado(CASOS[0]), 60);
    const [ax, ay] = projetar(CASOS[0].eixos.x.x, CASOS[0].eixos.y.x, 0.35);
    const deslocamento = 60 * 1.2;
    // origem da seta: moveTo na projeção com wz=0.35…
    const pares = ctx.__desenhos.filter((d) => d.op === 'moveTo').map((d) => d.coords);
    expect(pares.some(([x, y]) => Math.abs(x - ax) < 0.5 && Math.abs(y - ay) < 0.5)).toBe(true);
    // …e ponta: lineTo na mesma altura, deslocada por arrastoPx * 1.2
    const pontas = ctx.__desenhos.filter((d) => d.op === 'lineTo').map((d) => d.coords);
    expect(pontas.some(([x, y]) => Math.abs(y - ay) < 0.5 && Math.abs(x - (ax + deslocamento)) < 0.5)).toBe(true);
  });

  it('sem estado: só a grade é desenhada', () => {
    const ctx = criarCtx();
    desenharCenaEixos(ctx, LARGURA, ALTURA, undefined, 0);
    expect(ctx.__desenhos.some((d) => d.op === 'arc')).toBe(false);
    expect(ctx.__desenhos.filter((d) => d.op === 'stroke').length).toBeGreaterThan(0);
  });
});
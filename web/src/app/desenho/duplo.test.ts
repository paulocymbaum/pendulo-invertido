import { describe, expect, it } from 'vitest';
import { desenharPainelDuplo, estadoInterpolado, type Camera } from './duplo';

const LARGURA = 320;
const ALTURA = 230;

interface DesenhoRegistrado {
  op: string;
  coords: number[];
}

/** ctx falso: registra as coordenadas de cada operação de desenho. */
function criarCtx(): CanvasRenderingContext2D & { __desenhos: DesenhoRegistrado[] } {
  const desenhos: DesenhoRegistrado[] = [];
  const registrar = (op: string) => (...args: unknown[]) => {
    desenhos.push({ op, coords: args.filter((a) => typeof a === 'number') as number[] });
  };
  const ctx = new Proxy(
    {},
    {
      get: (alvo, prop) => {
        if (prop === 'canvas') return { width: 640, height: 460 };
        if (prop === '__desenhos') return desenhos;
        const existente = (alvo as Record<PropertyKey, unknown>)[prop];
        if (existente !== undefined) return existente;
        return registrar(String(prop));
      },
    },
  );
  return ctx as unknown as CanvasRenderingContext2D & { __desenhos: DesenhoRegistrado[] };
}

function dentroDaCaixa(desenho: DesenhoRegistrado, cortaEmbaixo: boolean): boolean {
  const [x, y] = desenho.coords;
  const dentroX = x === undefined || (x >= -1 && x <= LARGURA + 1);
  const dentroTopo = y === undefined || y >= -1;
  const dentroFundo = cortaEmbaixo || y === undefined || y <= ALTURA + 1;
  return dentroX && dentroTopo && dentroFundo;
}

const CASOS: Array<{ nome: string; cortaEmbaixo: boolean; estado: { x: number; th1: number; th2: number } }> = [
  { nome: 'em pé (perturbado)', cortaEmbaixo: false, estado: { x: 0, th1: 0.12, th2: -0.04 } },
  { nome: 'horizontal', cortaEmbaixo: false, estado: { x: 0.5, th1: Math.PI / 2, th2: Math.PI / 2 + 0.1 } },
  { nome: 'caído (pendurado — crop na borda)', cortaEmbaixo: true, estado: { x: -0.9, th1: Math.PI - 0.05, th2: Math.PI + 0.2 } },
  { nome: 'girando com carrinho longe', cortaEmbaixo: true, estado: { x: 2.4, th1: 7.5, th2: 9.1 } },
];

describe('desenho do painel duplo', () => {
  it.each(CASOS)('dentro da caixa: $nome', ({ cortaEmbaixo, estado }) => {
    const ctx = criarCtx();
    const cameraRef = { current: { escala: 90, pivoY: 194 } as Camera };
    const desenhosPorQuadro: DesenhoRegistrado[][] = [];
    for (let quadro = 0; quadro < 40; quadro++) {
      const antes = ctx.__desenhos.length;
      desenharPainelDuplo(ctx, LARGURA, ALTURA, estado, '#6fc286', cameraRef);
      desenhosPorQuadro.push(ctx.__desenhos.slice(antes));
    }
    // Assere nos quadros pós-assentamento da câmera (a transição pode panear).
    const desenhos = desenhosPorQuadro
      .slice(15)
      .flat()
      .filter((d) => ['fillRect', 'arc', 'moveTo', 'lineTo'].includes(d.op));
    expect(desenhos.length).toBeGreaterThan(10);
    const fora = desenhos.filter((d) => !dentroDaCaixa(d, cortaEmbaixo));
    expect(fora).toEqual([]);
  });

  it('trilho (eixo x) fica PARADO com estados variando de forma brusca', () => {
    const ctx = criarCtx();
    const cameraRef = { current: { escala: 90, pivoY: 194 } as Camera };
    const trilhoY: number[] = [];
    for (const { estado } of CASOS) {
      const antes = ctx.__desenhos.length;
      for (let i = 0; i < 12; i++) {
        desenharPainelDuplo(ctx, LARGURA, ALTURA, estado, '#6fc286', cameraRef);
      }
      const novos = ctx.__desenhos.slice(antes);
      const trilho = novos.find((d) => d.op === 'lineTo' && Math.abs(d.coords[1] - (ALTURA - 22)) < 0.5);
      expect(trilho).toBeDefined();
      if (trilho) trilhoY.push(trilho.coords[1]);
    }
    expect(trilhoY.length).toBe(CASOS.length);
    expect(new Set(trilhoY).size).toBe(1);
  });

  it('camera nunca desaba para escala microscópica', () => {
    const ctx = criarCtx();
    const cameraRef = { current: { escala: 90, pivoY: 194 } as Camera };
    for (let quadro = 0; quadro < 60; quadro++) {
      desenharPainelDuplo(ctx, LARGURA, ALTURA, { x: -0.9, th1: Math.PI, th2: Math.PI }, '#e0705e', cameraRef);
    }
    expect(cameraRef.current.escala).toBeGreaterThan(60);
  });

  it('estadoInterpolado caminha entre amostras', () => {
    const amostras = [
      { t: 0, th1: 0, th2: 0, x: 0 },
      { t: 1, th1: 1, th2: -1, x: 2 },
    ];
    const meio = estadoInterpolado(amostras, 0.5);
    expect(meio).toEqual({ x: 1, th1: 0.5, th2: -0.5 });
    expect(estadoInterpolado(amostras, 2)?.th1).toBe(1);
    expect(estadoInterpolado(amostras, -1)?.x).toBe(0);
    expect(estadoInterpolado([], 0)).toBeNull();
  });
});

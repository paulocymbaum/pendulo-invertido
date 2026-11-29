import { useEffect, useRef } from 'react';
import type { JSX } from 'react';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';

export interface BarraDado {
  rotulo: string;
  valor: number;
  /** barra em destaque (o melhor da comparação) */
  destaque?: boolean;
}

const LARGURA = 640;
const ALTURA = 120;

/** Barras horizontais comparativas (canvas, sem libs): rótulo + barra proporcional + valor. */
export function GraficoBarras(props: { titulo: string; unidade: string; dados: BarraDado[]; formato?: (v: number) => string }): JSX.Element {
  const [tela, ctx] = useCanvasHiDPI(LARGURA, ALTURA);
  const dadosRef = useRef(props.dados);
  dadosRef.current = props.dados;
  const formato = props.formato ?? ((v: number): string => v.toFixed(2).replace('.', ','));

  useEffect(() => {
    if (!ctx) return;
    const desenhar = (): void => {
      const dados = dadosRef.current;
      const maximo = Math.max(...dados.map((d) => d.valor), 1e-9);
      const alturaLinha = 30;
      ctx.clearRect(0, 0, LARGURA, ALTURA);
      ctx.font = '11px system-ui';
      dados.forEach((dado, i) => {
        const y = 12 + i * alturaLinha;
        ctx.fillStyle = '#9aa1ad';
        ctx.fillText(dado.rotulo, 8, y + 14);
        const inicio = 130;
        const larguraMax = LARGURA - 210;
        const largura = (dado.valor / maximo) * larguraMax;
        ctx.fillStyle = dado.destaque ? '#6fc286' : '#6aa9e8';
        ctx.fillRect(inicio, y + 2, largura, 16);
        ctx.fillStyle = dado.destaque ? '#6fc286' : '#b8bfcc';
        ctx.fillText(`${formato(dado.valor)} ${props.unidade}`, inicio + largura + 10, y + 14);
      });
    };
    desenhar();
  }, [ctx, props.unidade, formato]);

  return (
    <div>
      <span className="selo">{props.titulo}</span>
      <canvas ref={tela} className="grafico" />
    </div>
  );
}
import { useEffect, useRef, useState } from 'react';
import type { RefObject } from 'react';

/** Canvas nítido: resolução interna = CSS × fator (mínimo 2×), desenho em px CSS. */
export function useCanvasHiDPI(
  larguraCss: number,
  alturaCss: number,
): [RefObject<HTMLCanvasElement | null>, CanvasRenderingContext2D | null] {
  const referencia = useRef<HTMLCanvasElement>(null);
  const [contexto, setContexto] = useState<CanvasRenderingContext2D | null>(null);
  useEffect(() => {
    const tela = referencia.current;
    if (!tela) return;
    const fator = Math.max(2, window.devicePixelRatio || 1);
    tela.width = Math.round(larguraCss * fator);
    tela.height = Math.round(alturaCss * fator);
    tela.style.width = `${larguraCss}px`;
    tela.style.height = `${alturaCss}px`;
    const ctx2d = tela.getContext('2d');
    if (!ctx2d) return;
    ctx2d.setTransform(fator, 0, 0, fator, 0, 0);
    setContexto(ctx2d);
  }, [larguraCss, alturaCss]);
  return [referencia, contexto];
}

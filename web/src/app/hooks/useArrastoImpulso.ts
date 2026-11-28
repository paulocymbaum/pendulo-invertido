import { useEffect, useRef } from 'react';
import type { RefObject } from 'react';

/** Liga arrasto horizontal num canvas e converte em impulso (−2…+2 m/s) ao soltar.
 *  Implementação única usada por TODAS as visões ao vivo (gate de duplicação). */
export function useArrastoImpulso(
  telaRef: RefObject<HTMLCanvasElement | null>,
  aoSoltarComImpulso: (impulso: number) => void,
): { current: number } {
  const arrastoRef = useRef(0);
  const ativoRef = useRef(false);
  const inicioXRef = useRef(0);
  const soltoRef = useRef(aoSoltarComImpulso);
  soltoRef.current = aoSoltarComImpulso;

  useEffect(() => {
    const tela = telaRef.current;
    if (!tela) return;
    const aoPressionar = (evento: MouseEvent): void => {
      ativoRef.current = true;
      inicioXRef.current = evento.clientX;
      arrastoRef.current = 0;
    };
    const aoMover = (evento: MouseEvent): void => {
      if (ativoRef.current) arrastoRef.current = evento.clientX - inicioXRef.current;
    };
    const aoSoltar = (): void => {
      if (!ativoRef.current) return;
      ativoRef.current = false;
      const impulso = Math.max(-2, Math.min(2, (arrastoRef.current / 130) * 0.9));
      arrastoRef.current = 0;
      if (Math.abs(impulso) >= 0.05) soltoRef.current(impulso);
    };
    tela.addEventListener('mousedown', aoPressionar);
    window.addEventListener('mousemove', aoMover);
    window.addEventListener('mouseup', aoSoltar);
    return () => {
      tela.removeEventListener('mousedown', aoPressionar);
      window.removeEventListener('mousemove', aoMover);
      window.removeEventListener('mouseup', aoSoltar);
    };
  }, [telaRef]);

  return arrastoRef;
}

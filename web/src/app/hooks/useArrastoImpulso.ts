import { useEffect, useRef } from 'react';
import type { RefObject } from 'react';

/** Liga arrasto horizontal num canvas e converte em impulso (−2…+2 m/s) ao soltar.
 *  Usa POINTER events (mouse + toque em uma implementação só); touch-action none
 *  impede a página de rolar durante o arrasto no toque.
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
    tela.style.touchAction = 'none';
    const aoPressionar = (evento: PointerEvent): void => {
      ativoRef.current = true;
      inicioXRef.current = evento.clientX;
      arrastoRef.current = 0;
    };
    const aoMover = (evento: PointerEvent): void => {
      if (ativoRef.current) arrastoRef.current = evento.clientX - inicioXRef.current;
    };
    const aoSoltar = (): void => {
      if (!ativoRef.current) return;
      ativoRef.current = false;
      const impulso = Math.max(-2, Math.min(2, (arrastoRef.current / 130) * 0.9));
      arrastoRef.current = 0;
      if (Math.abs(impulso) >= 0.05) soltoRef.current(impulso);
    };
    tela.addEventListener('pointerdown', aoPressionar);
    window.addEventListener('pointermove', aoMover);
    window.addEventListener('pointerup', aoSoltar);
    return () => {
      tela.removeEventListener('pointerdown', aoPressionar);
      window.removeEventListener('pointermove', aoMover);
      window.removeEventListener('pointerup', aoSoltar);
    };
  }, [telaRef]);

  return arrastoRef;
}

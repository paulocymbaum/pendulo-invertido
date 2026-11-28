import { useEffect, useRef } from 'react';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';
import { useArrastoImpulso } from '../hooks/useArrastoImpulso';
import { desenharGraficoAvanco, desenharPainelDuplo, type Amostra } from '../desenho/duplo';
import type { PainelEstado } from '../tipos';

export interface PainelAlgoritmoProps {
  nome: string;
  cor: string;
  selo: string;
  chave: string;
  registros: { current: Record<string, Amostra[]> };
  ultimos: { current: Record<string, PainelEstado | undefined> };
  tempo: { current: number };
  aoArrastar: (impulso: number) => void;
}

const LARGURA = 320;
const ALTURA_PENDULO = 230;
const ALTURA_GRAFICO = 96;

/** Painel de UM algoritmo: pêndulo nítido (HiDPI), gráfico de avanço ao vivo e HUD. */
export function PainelAlgoritmo(props: PainelAlgoritmoProps) {
  const [telaPendulo, ctxPendulo] = useCanvasHiDPI(LARGURA, ALTURA_PENDULO);
  const [telaGrafico, ctxGrafico] = useCanvasHiDPI(LARGURA, ALTURA_GRAFICO);
  const hudRef = useRef<HTMLDivElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;
  const ativoRef = useRef(false);
  const inicioXRef = useRef(0);
  const arrastoRef = useArrastoImpulso(telaPendulo, (impulso) => propsRef.current.aoArrastar(impulso));

  useEffect(() => {
    let parado = false;
    const quadro = (): void => {
      if (parado) return;
      const atual = propsRef.current;
      const painel = atual.ultimos.current[atual.chave];
      if (ctxPendulo) desenharPainelDuplo(ctxPendulo, LARGURA, ALTURA_PENDULO, painel, atual.cor);
      const amostras = atual.registros.current[atual.chave] || [];
      if (ctxGrafico) desenharGraficoAvanco(ctxGrafico, LARGURA, ALTURA_GRAFICO, amostras);
      if (hudRef.current && painel) {
        const g1 = ((painel.th1 * 180) / Math.PI).toFixed(1);
        const g2 = ((painel.th2 * 180) / Math.PI).toFixed(1);
        hudRef.current.textContent = `t = ${atual.tempo.current.toFixed(1)} s · θ1 = ${g1}° · θ2 = ${g2}° · x = ${painel.x.toFixed(2)} m`;
      }
      requestAnimationFrame(quadro);
    };
    requestAnimationFrame(quadro);
    return () => {
      parado = true;
    };
  }, [ctxPendulo, ctxGrafico]);

  return (
    <div className="cartao">
      <h2>{props.nome}</h2>
      <span className="selo">{props.selo}</span>
      <canvas ref={telaPendulo} className="cena pendulo" />
      <canvas ref={telaGrafico} className="grafico" />
      <div className="hud" ref={hudRef} />
    </div>
  );
}

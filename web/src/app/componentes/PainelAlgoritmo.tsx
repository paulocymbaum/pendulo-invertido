import { useEffect, useRef } from 'react';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';
import { useArrastoImpulso } from '../hooks/useArrastoImpulso';
import { Leitura, atualizarLeitura } from './Leitura';
import { faixaDesloc, faixaTheta } from '../fmt';
import {
  desenharGraficoAvanco,
  desenharPainelDuplo,
  estadoInterpolado,
  type Amostra,
  type Camera,
  type EstadoDesenho,
} from '../desenho/duplo';
import type { PainelEstado } from '../tipos';

const ATRASO_RENDER = 0.15; // s — o render interpola "um poll atrás" (suave a 60 fps)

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

const ITENS_LEITURA = [
  { chave: 't', rotulo: 't', unidade: 's' },
  { chave: 'th1', rotulo: 'θ1', unidade: '°' },
  { chave: 'th2', rotulo: 'θ2', unidade: '°' },
  { chave: 'x', rotulo: 'carrinho', unidade: 'm' },
];

/** Chips de leitura do painel: ângulos em graus com faixa de segurança, carrinho em m. */
function atualizarLeituraPainel(raiz: HTMLElement | null, painel: PainelEstado, tempo: number): void {
  atualizarLeitura(raiz, {
    t: { valor: tempo.toFixed(1) },
    th1: { valor: ((painel.th1 * 180) / Math.PI).toFixed(1), faixa: faixaTheta(painel.th1) },
    th2: { valor: ((painel.th2 * 180) / Math.PI).toFixed(1), faixa: faixaTheta(painel.th2) },
    x: { valor: painel.x.toFixed(2), faixa: faixaDesloc(painel.x) },
  });
}

/** Painel de UM algoritmo: pêndulo nítido (HiDPI), gráfico de avanço ao vivo e leituras em chips. */
export function PainelAlgoritmo(props: PainelAlgoritmoProps) {
  const [telaPendulo, ctxPendulo] = useCanvasHiDPI(LARGURA, ALTURA_PENDULO);
  const [telaGrafico, ctxGrafico] = useCanvasHiDPI(LARGURA, ALTURA_GRAFICO);
  const leituraRef = useRef<HTMLDivElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;
  const arrastoRef = useArrastoImpulso(telaPendulo, (impulso) => propsRef.current.aoArrastar(impulso));
  const cameraRef = useRef<Camera>({ escala: 90, pivoY: 194 });

  useEffect(() => {
    let parado = false;
    const quadro = (): void => {
      if (parado) return;
      const atual = propsRef.current;
      const painel = atual.ultimos.current[atual.chave];
      const amostras = atual.registros.current[atual.chave] || [];
      let estado: EstadoDesenho | undefined = painel
        ? { x: painel.x, th1: painel.th1, th2: painel.th2 }
        : undefined;
      if (amostras.length >= 2) {
        const tAlvo = Math.max(0, amostras[amostras.length - 1].t - ATRASO_RENDER);
        const suave = estadoInterpolado(amostras, tAlvo);
        if (suave) estado = suave;
      }
      if (ctxPendulo) desenharPainelDuplo(ctxPendulo, LARGURA, ALTURA_PENDULO, estado, atual.cor, cameraRef);
      if (ctxGrafico) desenharGraficoAvanco(ctxGrafico, LARGURA, ALTURA_GRAFICO, amostras);
      if (painel) atualizarLeituraPainel(leituraRef.current, painel, atual.tempo.current);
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
      <div ref={leituraRef}>
        <Leitura itens={ITENS_LEITURA} />
      </div>
    </div>
  );
}

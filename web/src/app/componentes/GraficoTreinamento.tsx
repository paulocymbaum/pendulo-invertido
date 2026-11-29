import { useEffect, useRef } from 'react';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';

/** Curva de treinamento ANIMADA: revela o custo por geração e pulsa no ponto final.
 *  O desenho pausa quando o card sai da viewport (IntersectionObserver) — o rAF
 *  continua barato, mas o canvas deixa de ser redesenhado fora da tela. */
export function GraficoTreinamento(props: {
  titulo: string;
  historico: number[];
  cor: string;
  duracaoMs?: number;
}) {
  const [tela, ctx] = useCanvasHiDPI(320, 96);
  const historicoRef = useRef(props.historico);
  historicoRef.current = props.historico;
  const corRef = useRef(props.cor);
  corRef.current = props.cor;

  useEffect(() => {
    if (!ctx) return;
    let parado = false;
    let visivel = true;
    let inicio = 0;
    const duracao = props.duracaoMs ?? 1400;
    let observador: IntersectionObserver | null = null;
    if (tela.current) {
      observador = new IntersectionObserver((entradas) => {
        visivel = entradas.some((entrada) => entrada.isIntersecting);
      });
      observador.observe(tela.current);
    }
    const quadro = (ms: number): void => {
      if (parado) return;
      if (visivel) {
        if (inicio === 0) inicio = ms;
        const progresso = Math.min(1, (ms - inicio) / duracao);
        desenharCurva({ ctx, largura: 320, altura: 96, hist: historicoRef.current, cor: corRef.current, progresso });
      }
      requestAnimationFrame(quadro);
    };
    requestAnimationFrame(quadro);
    return () => {
      parado = true;
      observador?.disconnect();
    };
  }, [ctx, props.duracaoMs]);

  return (
    <div>
      <span className="selo">{props.titulo}</span>
      <canvas ref={tela} className="grafico" />
    </div>
  );
}

function limitesDe(hist: number[]): { minimo: number; maximo: number } {
  const minimo = Math.min(...hist);
  const maximo = Math.max(...hist);
  const margem = Math.max(0.5, (maximo - minimo) * 0.1);
  return { minimo: minimo - margem, maximo: maximo + margem };
}

function rotuloTreino(hist: number[]): string {
  const inicio = hist[0].toFixed(2);
  const fim = hist[hist.length - 1].toFixed(2);
  return `treino: ${hist.length} gerações — custo ${inicio} → ${fim}`;
}

interface ContextoCurva {
  ctx: CanvasRenderingContext2D;
  largura: number;
  altura: number;
  hist: number[];
  cor: string;
  progresso: number;
}

function escalaDe(hist: number[]): { base: number; amplitude: number; total: number } {
  const minimo = Math.min(...hist);
  const maximo = Math.max(...hist);
  const margem = Math.max(0.5, (maximo - minimo) * 0.1);
  return {
    base: minimo - margem,
    amplitude: Math.max(1e-9, maximo + margem - (minimo - margem)),
    total: Math.max(1, hist.length - 1),
  };
}

function desenharMoldura(ctx: CanvasRenderingContext2D, largura: number, altura: number): void {
  ctx.strokeStyle = '#2a2e3a';
  ctx.strokeRect(0.5, 0.5, largura - 1, altura - 1);
}

interface TracadoEntrada {
  ctx: CanvasRenderingContext2D;
  hist: number[];
  cor: string;
  largura: number;
  altura: number;
  base: number;
  amplitude: number;
  total: number;
  ate: number;
}

function desenharTracado(entrada: TracadoEntrada): void {
  const { ctx, hist, cor, largura, altura } = entrada;
  const { base, amplitude, total, ate } = entrada;
  const xEm = (i: number): number => 10 + (i / total) * (largura - 20);
  const yEm = (i: number): number => altura - 14 - ((hist[i] - base) / amplitude) * (altura - 30);
  ctx.strokeStyle = cor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i <= entrada.ate; i++) {
    if (i === 0) ctx.moveTo(xEm(0), yEm(0));
    else ctx.lineTo(xEm(i), yEm(i));
  }
  ctx.stroke();
  const pulso = 3 + Math.sin(performance.now() / 180) * 1.2;
  ctx.fillStyle = cor;
  ctx.beginPath();
  ctx.arc(xEm(entrada.ate), yEm(entrada.ate), pulso, 0, Math.PI * 2);
  ctx.fill();
}

function desenharCurva(dados: ContextoCurva): void {
  const { ctx, largura, altura, hist, cor, progresso } = dados;
  ctx.clearRect(0, 0, largura, altura);
  desenharMoldura(ctx, largura, altura);
  if (hist.length < 2) {
    ctx.fillStyle = '#9aa1ad';
    ctx.font = '11px system-ui';
    ctx.fillText('sem dados de treinamento', 10, altura / 2);
    return;
  }
  const escala = escalaDe(hist);
  const avancados = Math.max(1, Math.floor(progresso * escala.total));
  desenharTracado({ ctx, hist, cor, largura, altura, base: escala.base, amplitude: escala.amplitude, total: escala.total, ate: avancados });
  ctx.fillStyle = '#9aa1ad';
  ctx.font = '10px system-ui';
  ctx.fillText(rotuloTreino(hist), 10, altura - 4);
}

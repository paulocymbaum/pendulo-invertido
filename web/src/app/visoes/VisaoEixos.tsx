import { useEffect, useRef, useState } from 'react';
import { postJson, puxarJson } from '../api';
import { BarraControles, BotaoPerturbar } from '../componentes/BarraControles';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';
import { useArrastoImpulso } from '../hooks/useArrastoImpulso';
import { desenharCenaEixos } from '../desenho/eixos';
import type { EstadoEixos } from '../tipos';

const LARGURA = 860;
const ALTURA = 420;

/** Caso 2 eixos: simulação ao vivo com PID_EVOLUTIVO nos dois eixos e perturbação por arrasto. */
export function VisaoEixos() {
  const [status, setStatus] = useState('conectando na API…');
  const [estado, setEstado] = useState<EstadoEixos | null>(null);
  const estadoRef = useRef<EstadoEixos | null>(null);
  estadoRef.current = estado;
  const [tela, ctx] = useCanvasHiDPI(LARGURA, ALTURA);
  const hudRef = useRef<HTMLDivElement>(null);
  const arrastoRef = useArrastoImpulso(tela, (impulso) => {
    postJson('/api/perturbacao', { eixo: 'x', impulso }).catch((erro) => {
      setStatus(`falha ao perturbar: ${erro.message}`);
    });
  });

  useEffect(() => {
    let vivo = true;
    let emVoo = false;
    const buscar = async (): Promise<void> => {
      if (emVoo) return; // serializa o poll: resposta antiga nunca sobrescreve estado novo
      emVoo = true;
      try {
        const dados = await puxarJson<EstadoEixos>('/api/estado');
        if (!vivo) return;
        setEstado(dados);
        setStatus(`ao vivo · política ${dados.politica} nos dois eixos`);
      } finally {
        emVoo = false;
      }
    };
    const temporizador = setInterval(() => {
      buscar().catch((erro) => {
        if (vivo) setStatus(`API offline (suba com node dev.mjs): ${erro.message}`);
      });
    }, 120);
    buscar().catch((erro) => {
      if (vivo) setStatus(`API offline (suba com node dev.mjs): ${erro.message}`);
    });
    return () => {
      vivo = false;
      clearInterval(temporizador);
    };
  }, []);

  useEffect(() => {
    if (!ctx) return;
    let parado = false;
    const quadro = (): void => {
      if (parado) return;
      desenharCenaEixos(ctx, LARGURA, ALTURA, estadoRef.current || undefined, arrastoRef.current);
      const atual = estadoRef.current;
      if (atual && hudRef.current) {
        const gx = ((atual.eixos.x.theta * 180) / Math.PI).toFixed(1);
        const gy = ((atual.eixos.y.theta * 180) / Math.PI).toFixed(1);
        hudRef.current.textContent = `t = ${atual.t.toFixed(1)} s · θx = ${gx}° · θy = ${gy}° · x = ${atual.eixos.x.x.toFixed(2)} m · y = ${atual.eixos.y.x.toFixed(2)} m`;
      }
      requestAnimationFrame(quadro);
    };
    requestAnimationFrame(quadro);
    return () => {
      parado = true;
    };
  }, [ctx]);

  const aoArrastar = (impulso: number): void => {
    postJson('/api/perturbacao', { eixo: 'x', impulso }).catch((erro) => {
      setStatus(`falha ao perturbar: ${erro.message}`);
    });
  };
  const aoReiniciar = (): void => {
    postJson('/api/reiniciar', {}).catch((erro) => {
      setStatus(`falha ao reiniciar: ${erro.message}`);
    });
  };

  return (
    <section>
      <BarraControles status={status}>
        <BotaoPerturbar aoPerturbar={aoArrastar} />
        <button onClick={aoReiniciar}>↺ reiniciar</button>
      </BarraControles>
      <canvas ref={tela} className="cena" />
      <div className="hud" ref={hudRef} />
    </section>
  );
}

import { useEffect, useRef } from 'react';
import { postJson } from '../api';
import { BadgeStatus } from '../componentes/BadgeStatus';
import { BarraControles, BotaoPerturbar } from '../componentes/BarraControles';
import { Leitura, atualizarLeitura, type LeituraValor } from '../componentes/Leitura';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';
import { usePollEstado } from '../hooks/usePollEstado';
import { useArrastoImpulso } from '../hooks/useArrastoImpulso';
import { desenharCenaEixos } from '../desenho/eixos';
import { faixaDesloc, faixaTheta } from '../fmt';
import type { EstadoEixos } from '../tipos';

const LARGURA = 860;
const ALTURA = 420;

const ITENS_LEITURA = [
  { chave: 't', rotulo: 't', unidade: 's' },
  { chave: 'thetax', rotulo: 'θ eixo x', unidade: '°' },
  { chave: 'thetay', rotulo: 'θ eixo y', unidade: '°' },
  { chave: 'cx', rotulo: 'carrinho x', unidade: 'm' },
  { chave: 'cy', rotulo: 'carrinho y', unidade: 'm' },
];

/** Valores dos chips a partir do snapshot da API (ângulos em graus, posições em m). */
function valoresLeitura(estado: EstadoEixos): Record<string, LeituraValor> {
  const { x, y } = estado.eixos;
  const graus = (theta: number): string => ((theta * 180) / Math.PI).toFixed(1);
  return {
    t: { valor: estado.t.toFixed(1) },
    thetax: { valor: graus(x.theta), faixa: faixaTheta(x.theta) },
    thetay: { valor: graus(y.theta), faixa: faixaTheta(y.theta) },
    cx: { valor: x.x.toFixed(2), faixa: faixaDesloc(x.x) },
    cy: { valor: y.x.toFixed(2), faixa: faixaDesloc(y.x) },
  };
}

/** Texto do tooltip do badge: erro com ação de recuperação; normal, o que está rodando. */
function tituloBadge(conexao: 'ok' | 'alerta' | 'erro', detalheErro: string): string {
  if (conexao === 'erro') return `${detalheErro} — suba a API com: node dev.mjs`;
  return 'PID_EVOLUTIVO nos dois eixos';
}

/** Caso 2 eixos: simulação ao vivo com PID_EVOLUTIVO nos dois eixos e perturbação por arrasto. */
export function VisaoEixos() {
  const { dados: estado, conexao, detalheErro } = usePollEstado<EstadoEixos>('/api/estado');
  const estadoRef = useRef<EstadoEixos | null>(null);
  estadoRef.current = estado;
  const [tela, ctx] = useCanvasHiDPI(LARGURA, ALTURA);
  const leituraRef = useRef<HTMLDivElement>(null);
  const falhou = (erro: Error): void => console.error('falha na API ao vivo', erro);
  const arrastoRef = useArrastoImpulso(tela, (impulso) => {
    postJson('/api/perturbacao', { eixo: 'x', impulso }).catch(falhou);
  });

  useEffect(() => {
    if (!ctx) return;
    let parado = false;
    const quadro = (): void => {
      if (parado) return;
      desenharCenaEixos(ctx, LARGURA, ALTURA, estadoRef.current || undefined, arrastoRef.current);
      const atual = estadoRef.current;
      if (atual) {
        atualizarLeitura(leituraRef.current, {
          t: { valor: atual.t.toFixed(1) },
          thetax: { valor: ((atual.eixos.x.theta * 180) / Math.PI).toFixed(1), faixa: faixaTheta(atual.eixos.x.theta) },
          thetay: { valor: ((atual.eixos.y.theta * 180) / Math.PI).toFixed(1), faixa: faixaTheta(atual.eixos.y.theta) },
          cx: { valor: atual.eixos.x.x.toFixed(2), faixa: faixaDesloc(atual.eixos.x.x) },
          cy: { valor: atual.eixos.y.x.toFixed(2), faixa: faixaDesloc(atual.eixos.y.x) },
        });
      }
      requestAnimationFrame(quadro);
    };
    requestAnimationFrame(quadro);
    return () => {
      parado = true;
    };
  }, [ctx]);

  return (
    <section>
      <BarraControles
        badge={
          <BadgeStatus estado={conexao} texto={conexao === 'ok' ? 'ao vivo' : 'API offline'} title={tituloBadge(conexao, detalheErro)} />
        }
      >
        <BotaoPerturbar aoPerturbar={(impulso) => postJson('/api/perturbacao', { eixo: 'x', impulso }).catch(falhou)} />
        <button onClick={() => postJson('/api/reiniciar', {}).catch(falhou)}>↺ reiniciar</button>
      </BarraControles>
      <canvas ref={tela} className="cena" />
      <div ref={leituraRef}>
        <Leitura itens={ITENS_LEITURA} />
      </div>
    </section>
  );
}

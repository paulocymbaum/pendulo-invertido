import { useEffect, useRef } from 'react';
import { postJson } from '../api';
import { BadgeStatus } from '../componentes/BadgeStatus';
import { BarraControles, BotaoPerturbar } from '../componentes/BarraControles';
import { GraficoTreinamento } from '../componentes/GraficoTreinamento';
import { PainelAlgoritmo } from '../componentes/PainelAlgoritmo';
import { PainelGanhos } from '../componentes/PainelGanhos';
import { usePollEstado } from '../hooks/usePollEstado';
import type { Amostra, EstadoDuplo, PainelEstado, TreinoPayload } from '../tipos';

const PAINEL_CONFIG = [
  { chave: 'LQR', nome: 'LQR', cor: '#6fc286', selo: 'treino: Riccati (solução direta)' },
  { chave: 'PD_EVOLUTIVO', nome: 'PD_EVOLUTIVO', cor: '#b58ee8', selo: 'treino: GA · 2 estágios · 14548 → 7.56' },
];

export function VisaoDupla(props: { treino: TreinoPayload | null }) {
  const { dados: estado, conexao, detalheErro } = usePollEstado<EstadoDuplo>('/api/duplo/estado');
  const registros = useRef<Record<string, Amostra[]>>({ LQR: [], PD_EVOLUTIVO: [] });
  const ultimos = useRef<Record<string, PainelEstado | undefined>>({});
  const tempoRef = useRef(0);

  useEffect(() => {
    if (!estado) return;
    for (const painel of estado.painel) {
      const lista = registros.current[painel.politica] || [];
      lista.push({ t: estado.t, th1: painel.th1, th2: painel.th2, x: painel.x });
      if (lista.length > 600) lista.shift();
      registros.current[painel.politica] = lista;
      ultimos.current[painel.politica] = painel;
    }
    tempoRef.current = estado.t;
  }, [estado]);

  const aoArrastar = (impulso: number): void => {
    postJson('/api/duplo/perturbacao', { impulso }).catch((erro) => console.error('falha ao perturbar', erro));
  };
  const aoReiniciar = (): void => {
    postJson('/api/duplo/reiniciar', {}).catch((erro) => console.error('falha ao reiniciar', erro));
  };

  return (
    <section>
      <BarraControles
        badge={
          <BadgeStatus
            estado={conexao}
            texto={conexao === 'ok' ? 'ao vivo · 2 algoritmos' : 'API offline'}
            title={conexao === 'erro' ? `${detalheErro} — suba a API com: node dev.mjs` : 'o mesmo impulso para os 2'}
          />
        }
      >
        <BotaoPerturbar aoPerturbar={aoArrastar} />
        <button onClick={aoReiniciar}>↺ reiniciar</button>
      </BarraControles>
      <div className="painel-grid">
        {PAINEL_CONFIG.map((config) => (
          <PainelAlgoritmo
            key={config.chave}
            nome={config.nome}
            cor={config.cor}
            selo={config.selo}
            chave={config.chave}
            registros={registros}
            ultimos={ultimos}
            tempo={tempoRef}
            aoArrastar={aoArrastar}
          />
        ))}
      </div>
      {props.treino && (
        <section className="cartao ganhos">
          <h3>Treinamento do PD_EVOLUTIVO (GA sem gradiente — 2 estágios)</h3>
          <GraficoTreinamento titulo="custo do melhor por geração (duplo)" historico={props.treino.duplo.historico} cor="#b58ee8" />
        </section>
      )}
      {props.treino && <PainelGanhos treino={props.treino} mostrarPid={false} mostrarDuplo />}
    </section>
  );
}

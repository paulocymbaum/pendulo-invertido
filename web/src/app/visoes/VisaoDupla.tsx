import { useEffect, useRef, useState } from 'react';
import { postJson, puxarJson } from '../api';
import { BarraControles, BotaoPerturbar } from '../componentes/BarraControles';
import { GraficoTreinamento } from '../componentes/GraficoTreinamento';
import { PainelAlgoritmo } from '../componentes/PainelAlgoritmo';
import { PainelGanhos } from '../componentes/PainelGanhos';
import type { Amostra, EstadoDuplo, PainelEstado, TreinoPayload } from '../tipos';

const PAINEL_CONFIG = [
  { chave: 'LQR', nome: 'LQR', cor: '#6fc286', selo: 'treino: Riccati (solução direta)' },
  { chave: 'PD_EVOLUTIVO', nome: 'PD_EVOLUTIVO', cor: '#b58ee8', selo: 'treino: GA · 2 estágios · 14548 → 7.56' },
];

export function VisaoDupla(props: { treino: TreinoPayload | null }) {
  const [status, setStatus] = useState('conectando na API…');
  const registros = useRef<Record<string, Amostra[]>>({ LQR: [], PD_EVOLUTIVO: [] });
  const ultimos = useRef<Record<string, PainelEstado | undefined>>({});
  const tempoRef = useRef(0);

  useEffect(() => {
    let vivo = true;
    let emVoo = false;
    const buscar = async (): Promise<void> => {
      if (emVoo) return; // serializa o poll: resposta antiga nunca sobrescreve estado novo
      emVoo = true;
      try {
        const dados = await puxarJson<EstadoDuplo>('/api/duplo/estado');
        if (!vivo) return;
        for (const painel of dados.painel) {
          const lista = registros.current[painel.politica] || [];
          lista.push({ t: dados.t, th1: painel.th1, th2: painel.th2, x: painel.x });
          if (lista.length > 600) lista.shift();
          registros.current[painel.politica] = lista;
          ultimos.current[painel.politica] = painel;
        }
        tempoRef.current = dados.t;
        setStatus('ao vivo · 2 algoritmos · o mesmo impulso para ambos');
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

  const aoArrastar = (impulso: number): void => {
    postJson('/api/duplo/perturbacao', { impulso }).catch((erro) => {
      setStatus(`falha ao perturbar: ${erro.message}`);
    });
  };
  const aoReiniciar = (): void => {
    postJson('/api/duplo/reiniciar', {}).catch((erro) => {
      setStatus(`falha ao reiniciar: ${erro.message}`);
    });
  };

  return (
    <section>
      <BarraControles status={status}>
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

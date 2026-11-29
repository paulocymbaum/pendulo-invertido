import { useEffect, useRef, useState } from 'react';
import { postJson } from '../api';
import { BadgeStatus } from '../componentes/BadgeStatus';
import { BarraControles, BotaoPerturbar } from '../componentes/BarraControles';
import { GraficoTreinamento } from '../componentes/GraficoTreinamento';
import { PainelAlgoritmo } from '../componentes/PainelAlgoritmo';
import { PainelGanhos } from '../componentes/PainelGanhos';
import { usePollEstado } from '../hooks/usePollEstado';
import type { Amostra, EstadoDuplo, PainelEstado, TreinoPayload } from '../tipos';

const PAINEL_CONFIG = [
  { chave: 'REDE_NEURAL', nome: 'REDE_NEURAL', cor: '#e0a05e', selo: 'treino: Double-DQN · sem rótulos nem especialista' },
  { chave: 'LQR', nome: 'LQR', cor: '#6fc286', selo: 'treino: Riccati (solução direta)' },
  { chave: 'PD_EVOLUTIVO', nome: 'PD_EVOLUTIVO', cor: '#b58ee8', selo: 'treino: GA · 2 estágios · 14548 → 7.56' },
];

/** Chips-botão para ligar/desligar cada algoritmo ao vivo (UI real, não texto simples). */
function SelecaoPaineis(props: {
  visiveis: Record<string, boolean>;
  aoAlternar: (chave: string) => void;
}) {
  return (
    <div className="selecao-paineis" role="group" aria-label="Algoritmos exibidos ao vivo">
      <span className="rotulo-mini">exibir:</span>
      {PAINEL_CONFIG.map((config) => {
        const ligado = props.visiveis[config.chave];
        return (
          <button
            key={config.chave}
            className={`chip-toggle ${ligado ? 'ligado' : ''}`}
            style={{ borderColor: config.cor, color: ligado ? config.cor : 'inherit' }}
            onClick={() => props.aoAlternar(config.chave)}
            aria-pressed={ligado}
          >
            {ligado ? '◉' : '○'} {config.nome}
          </button>
        );
      })}
    </div>
  );
}

/** Barra de controles da visão ao vivo: perturbar, reiniciar e badge de conexão. */
function BarraAoVivo(props: {
  conexao: 'ok' | 'alerta' | 'erro';
  detalheErro: string;
  ativos: number;
  aoArrastar: (impulso: number) => void;
  aoReiniciar: () => void;
}) {
  return (
    <BarraControles
      badge={
        <BadgeStatus
          estado={props.conexao}
          texto={props.conexao === 'ok' ? `ao vivo · ${props.ativos} algoritmo(s)` : 'API offline'}
          title={
            props.conexao === 'erro'
              ? `${props.detalheErro} — suba a API com: node dev.mjs`
              : 'o mesmo impulso para todos os pêndulos (comparação justa)'
          }
        />
      }
    >
      <BotaoPerturbar aoPerturbar={props.aoArrastar} />
      <button onClick={props.aoReiniciar}>↺ reiniciar</button>
    </BarraControles>
  );
}

/** Seções gravadas abaixo da animação: curva do GA e ganhos/diferenças. */
function SecoesDeTreino(props: { treino: TreinoPayload | null }) {
  if (!props.treino) return null;
  return (
    <>
      <section className="cartao ganhos">
        <h3>Treinamento do PD_EVOLUTIVO (GA sem gradiente — 2 estágios)</h3>
        <GraficoTreinamento titulo="custo do melhor por geração (duplo)" historico={props.treino.duplo.historico} cor="#b58ee8" />
      </section>
      <PainelGanhos treino={props.treino} />
    </>
  );
}

export function VisaoDupla(props: { treino: TreinoPayload | null }) {
  const { dados: estado, conexao, detalheErro } = usePollEstado<EstadoDuplo>('/api/duplo/estado');
  const [visiveis, setVisiveis] = useState<Record<string, boolean>>({
    REDE_NEURAL: true,
    LQR: true,
    PD_EVOLUTIVO: true,
  });
  const registros = useRef<Record<string, Amostra[]>>({ REDE_NEURAL: [], LQR: [], PD_EVOLUTIVO: [] });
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
  const alternar = (chave: string): void => {
    setVisiveis((atual) => ({ ...atual, [chave]: !atual[chave] }));
  };

  const ativos = PAINEL_CONFIG.filter((config) => visiveis[config.chave]);

  return (
    <section>
      <BarraAoVivo conexao={conexao} detalheErro={detalheErro} ativos={ativos.length} aoArrastar={aoArrastar} aoReiniciar={aoReiniciar} />
      <SelecaoPaineis visiveis={visiveis} aoAlternar={alternar} />
      <div className="painel-grid">
        {ativos.map((config) => (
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
      <SecoesDeTreino treino={props.treino} />
    </section>
  );
}

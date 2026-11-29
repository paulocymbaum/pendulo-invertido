import { useEffect, useRef } from 'react';
import { postJson } from '../api';
import { BadgeStatus } from '../componentes/BadgeStatus';
import { BarraControles, BotaoPerturbar } from '../componentes/BarraControles';
import { useCanvasHiDPI } from '../hooks/useCanvasHiDPI';
import { usePollEstado } from '../hooks/usePollEstado';
import { desenharPenduloDidatico } from '../desenho/aprender';
import type { EstadoAprendizado } from '../tipos';

const COR_PADRAO = '#e0705e';
const TORQUE_ESCALA = 10; // N·m — escala fixa das barras de termos (torque satura em 8)

const MODELOS = [
  {
    id: 'P',
    cor: '#e0705e',
    olha: ['presente'],
    analogia: 'Motorista que só olha o velocímetro AGORA: acelera e freia sem antecipar nada.',
    texto: 'Reage só ao erro de AGORA. Rápido para começar, mas não tem freio: passa do ponto, volta e fica OSCILANDO.',
  },
  {
    id: 'PI',
    cor: '#e0a05e',
    olha: ['presente', 'passado'],
    analogia: 'Mesmo motorista, anotando num caderno quanto erro ficou devendo — e cobrando depois.',
    texto: 'Soma os erros do PASSADO para zerar o que sobra. Mas cuidado: com erro grande, a conta estoura o motor e a haste GIRA — dê um empurrão forte e veja!',
  },
  {
    id: 'PD',
    cor: '#b58ee8',
    olha: ['presente', 'futuro'],
    analogia: 'Motorista que olha a estrada À FRENTE: vê a tendência e freia antes de passar do ponto.',
    texto: 'Além do erro de agora, olha a VELOCIDADE do erro (a tendência). É o freio: chega rápido e sem oscilar.',
  },
  {
    id: 'PID',
    cor: '#6fc286',
    olha: ['presente', 'passado', 'futuro'],
    analogia: 'O motorista completo: olha agora, a conta pendente e a estrada à frente.',
    texto: 'Os três juntos: rápido (P), sem oscilar (D) e corrige o resíduo final (I). É o controlador mais usado da indústria.',
  },
];

const CARDS_TEMPO = [
  { id: 'presente', titulo: 'AGORA', pergunta: 'Qual é o erro neste instante?', termo: 'P — proporcional', cor: '#e0705e' },
  { id: 'passado', titulo: 'CONTA ATRASADA', pergunta: 'Quanto erro se acumulou até aqui?', termo: 'I — integral', cor: '#e0a05e' },
  { id: 'futuro', titulo: 'TENDÊNCIA', pergunta: 'O erro está subindo ou caindo? Quão rápido?', termo: 'D — derivativo', cor: '#b58ee8' },
];

/** Barra de controles da tela de ensino: chips de modelo, perturbar, reiniciar, badge. */
function BarraAprender(props: {
  politica: string;
  conexao: 'ok' | 'alerta' | 'erro';
  detalheErro: string;
  aoEscolher: (id: string) => void;
  aoPerturbar: (impulso: number) => void;
  aoReiniciar: () => void;
}) {
  return (
    <BarraControles
      badge={
        <BadgeStatus
          estado={props.conexao}
          texto={props.conexao === 'ok' ? `ao vivo · modelo ${props.politica}` : 'API offline'}
          title={
            props.conexao === 'erro'
              ? `${props.detalheErro} — suba a API com: node dev.mjs`
              : 'pêndulo único com torque na base'
          }
        />
      }
    >
      {MODELOS.map((m) => (
        <ChipModelo key={m.id} id={m.id} cor={m.cor} ativo={props.politica === m.id} aoEscolher={props.aoEscolher} />
      ))}
      <BotaoPerturbar aoPerturbar={props.aoPerturbar} />
      <button onClick={props.aoReiniciar}>↺ reiniciar</button>
    </BarraControles>
  );
}

/** Indicador de uso do termo pela política atual. */
function UsoTermo(props: { ativo: boolean; modeloId: string }) {
  if (!props.ativo) return <span className="delta-neutro">○ o modelo {props.modeloId} não usa</span>;
  return <span className="delta-bom">● o modelo {props.modeloId} usa</span>;
}

/** Card "o que o controlador olha": presente · passado · tendência. */
function CardTempo(props: { card: (typeof CARDS_TEMPO)[number]; ativo: boolean; modeloId: string }) {
  return (
    <div className={`cartao tempo-card ${props.ativo ? 'ativo' : ''}`} style={{ borderLeftColor: props.card.cor }}>
      <h3 style={{ color: props.card.cor }}>{props.card.titulo}</h3>
      <p>{props.card.pergunta}</p>
      <span className="badge-status">{props.card.termo}</span>
      <UsoTermo ativo={props.ativo} modeloId={props.modeloId} />
    </div>
  );
}

/** Estado ao vivo + comandos da simulação didática (poll único + POSTs). */
function useAprender() {
  const { dados: estado, conexao, detalheErro } = usePollEstado<EstadoAprendizado>('/api/aprender/estado');
  const enviar = (rota: string, corpo: Record<string, unknown>, log: string): void => {
    postJson(rota, corpo).catch((erro) => console.error(log, erro));
  };
  const modelo = MODELOS.find((m) => m.id === estado?.politica) ?? MODELOS[MODELOS.length - 1];
  return {
    estado,
    conexao,
    detalheErro,
    modelo,
    ativos: new Set(modelo.olha),
    aoEscolher: (id: string) => enviar('/api/aprender/politica', { politica: id }, 'falha ao trocar política'),
    aoPerturbar: (impulso: number) => enviar('/api/aprender/perturbar', { impulso }, 'falha ao perturbar'),
    aoReiniciar: () => enviar('/api/aprender/reiniciar', {}, 'falha ao reiniciar'),
  };
}

/** Painel ao vivo: contribuição de cada termo no torque (agora · passado · futuro). */
function TermosVivos(props: { termos: { p: number; i: number; d: number } }) {
  return (
    <div className="termos-vivos">
      <BarraTermo rotulo="P · agora" valor={props.termos.p} cor="#e0705e" />
      <BarraTermo rotulo="I · passado" valor={props.termos.i} cor="#e0a05e" />
      <BarraTermo rotulo="D · futuro" valor={props.termos.d} cor="#b58ee8" />
    </div>
  );
}

/** Os três cards de tempo (presente · passado · futuro) com uso marcado pela política. */
function CardsTempo(props: { ativos: Set<string>; modeloId: string }) {
  return (
    <div className="aprender-cards">
      {CARDS_TEMPO.map((card) => (
        <CardTempo key={card.id} card={card} ativo={props.ativos.has(card.id)} modeloId={props.modeloId} />
      ))}
    </div>
  );
}

/** Canvas da animação didática: desenha a cada quadro com o último θ recebido. */
function CenaPendulo(props: { theta: number }) {
  const [tela, ctx] = useCanvasHiDPI(480, 300);
  const thetaRef = useRef(props.theta);
  thetaRef.current = props.theta;

  useEffect(() => {
    if (!ctx) return;
    let parado = false;
    const quadro = (): void => {
      if (parado) return;
      desenharPenduloDidatico(ctx, 480, 300, thetaRef.current, COR_PADRAO);
      requestAnimationFrame(quadro);
    };
    requestAnimationFrame(quadro);
    return () => {
      parado = true;
    };
  }, [ctx]);

  return <canvas ref={tela} className="cena pendulo aprender-cena" />;
}

/** Cartão principal da tela de ensino: cena + decomposição de termos + leitura. */
function CartaoPendulo(props: {
  modelo: (typeof MODELOS)[number];
  theta: number;
  termos: { p: number; i: number; d: number };
}) {
  return (
    <div className="cartao">
      <h2>Pêndulo único · modelo {props.modelo.id}</h2>
      <span className="selo">{props.modelo.analogia}</span>
      <CenaPendulo theta={props.theta} />
      <TermosVivos termos={props.termos} />
      <p className="dica">{props.modelo.texto}</p>
    </div>
  );
}

/** Tela de ENSINO: um pêndulo único alternando P, PI, PD e PID, com a decomposição
 *  dos termos ao vivo (presente · passado · tendência) para quem não é da área. */
export function VisaoAprender() {
  const { estado, conexao, detalheErro, modelo, ativos, aoEscolher, aoPerturbar, aoReiniciar } = useAprender();

  return (
    <section>
      <BarraAprender
        politica={estado?.politica ?? modelo.id}
        conexao={conexao}
        detalheErro={detalheErro}
        aoEscolher={aoEscolher}
        aoPerturbar={aoPerturbar}
        aoReiniciar={aoReiniciar}
      />

      <div className="aprender-grid">
        <CartaoPendulo modelo={modelo} theta={estado?.theta ?? 0} termos={estado?.termos ?? { p: 0, i: 0, d: 0 }} />
        <CardsTempo ativos={ativos} modeloId={modelo.id} />
      </div>
    </section>
  );
}

/** Um modelo de controle (P/PI/PD/PID) como botão selecionável. */
function ChipModelo(props: { id: string; cor: string; ativo: boolean; aoEscolher: (id: string) => void }) {
  return (
    <button
      className={`chip-toggle ${props.ativo ? 'ligado' : ''}`}
      style={{ borderColor: props.cor, color: props.ativo ? props.cor : 'inherit', fontSize: '1rem', padding: '6px 18px' }}
      onClick={() => props.aoEscolher(props.id)}
      aria-pressed={props.ativo}
    >
      {props.ativo ? '◉' : '○'} {props.id}
    </button>
  );
}

/** Barra horizontal de um termo do controlador (contribuição no torque). */
function BarraTermo(props: { rotulo: string; valor: number; cor: string }) {
  const proporcao = Math.min(Math.abs(props.valor) / TORQUE_ESCALA, 1);
  return (
    <div className="termo-linha">
      <span className="rotulo-mini" style={{ color: props.cor }}>
        {props.rotulo}
      </span>
      <div className="termo-trilha">
        <div className="termo-barra" style={{ width: `${proporcao * 100}%`, background: props.cor }} />
      </div>
      <span className="numero termo-valor">
        {props.valor >= 0 ? '+' : ''}
        {props.valor.toFixed(2)}
      </span>
    </div>
  );
}
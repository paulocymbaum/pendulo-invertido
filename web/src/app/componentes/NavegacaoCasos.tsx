import type { Caso } from '../tipos';

const CASOS: Array<{ id: Caso; rotulo: string }> = [
  { id: 'aprender', rotulo: 'Aprenda os controles — P · PI · PD · PID' },
  { id: 'duplo', rotulo: 'Duplo ao vivo — RN · LQR · PD' },
  { id: 'comparativo', rotulo: 'Comparativo de precisão' },
];

/** Abas dos casos de pêndulo — o ponto de entrada claro da navegação. */
export function NavegacaoCasos(props: { caso: Caso; aoEscolher: (caso: Caso) => void }) {
  return (
    <nav className="navegacao">
      {CASOS.map((item) => (
        <a
          key={item.id}
          href={`#${item.id}`}
          className={props.caso === item.id ? 'ativa' : ''}
          onClick={(evento) => {
            evento.preventDefault();
            props.aoEscolher(item.id);
          }}
        >
          {item.rotulo}
        </a>
      ))}
    </nav>
  );
}

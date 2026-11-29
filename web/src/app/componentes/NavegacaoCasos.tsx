import type { Caso } from '../tipos';

const CASOS: Array<{ id: Caso; rotulo: string }> = [
  { id: 'gravado', rotulo: '1 eixo (gravado)' },
  { id: 'eixos', rotulo: '2 eixos (isométrico)' },
  { id: 'duplo', rotulo: 'duplo (2 hastes — ao vivo)' },
  { id: 'treino', rotulo: 'treino duplo (gravado)' },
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

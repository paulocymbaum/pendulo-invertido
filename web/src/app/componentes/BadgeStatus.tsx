import type { JSX } from 'react';

/** Badge de conexão/estado: bolinha semântica + texto curto (≤ 4 palavras); detalhe no tooltip. */
export function BadgeStatus(props: { estado: 'ok' | 'alerta' | 'erro'; texto: string; title?: string }): JSX.Element {
  return (
    <span className={`badge-conexao ${props.estado}`} title={props.title}>
      <span className="bolinha" />
      {props.texto}
    </span>
  );
}
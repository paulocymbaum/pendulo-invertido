import { useState } from 'react';
import type { ReactNode } from 'react';

/** Barra de controles padrão: ações à esquerda, badge/status à direita. */
export function BarraControles(props: { badge?: ReactNode; status?: string; children?: ReactNode }) {
  return (
    <div className="controles">
      {props.children}
      {props.badge}
      {props.status && <span className="status">{props.status}</span>}
    </div>
  );
}

/** Impulso no eixo X: slider com valor visível + botão explícito (clareza de clique). */
export function BotaoPerturbar(props: { aoPerturbar: (impulso: number) => void }) {
  const [valor, setValor] = useState(1.0);
  return (
    <>
      <label htmlFor="impulso-x">impulso X</label>
      <input
        id="impulso-x"
        type="range"
        min={-2}
        max={2}
        step={0.1}
        value={valor}
        onChange={(evento) => setValor(Number(evento.target.value))}
      />
      <button onClick={() => props.aoPerturbar(valor)}>⚡ perturbar ({valor.toFixed(1)} m/s)</button>
    </>
  );
}

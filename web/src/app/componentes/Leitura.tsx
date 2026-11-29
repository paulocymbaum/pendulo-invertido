import type { JSX } from 'react';
import type { Faixa } from '../fmt';

/** Item de leitura ao vivo: rótulo fixo + valor atualizado por ref (sem re-render a 60 fps). */
export interface LeituraItem {
  chave: string;
  rotulo: string;
  unidade?: string;
}

export interface LeituraValor {
  valor: string;
  faixa?: Faixa;
}

/** Cria a mesma estrutura do Leitura em DOM imperativo (visões que montam cartões na mão). */
export function criarLeituraDom(itens: LeituraItem[]): HTMLElement {
  const raiz = document.createElement('div');
  raiz.className = 'leitura';
  for (const item of itens) {
    const caixa = document.createElement('div');
    caixa.className = 'l-item';
    const rotulo = document.createElement('span');
    rotulo.className = 'l-rotulo';
    rotulo.textContent = item.rotulo;
    const valor = document.createElement('span');
    valor.className = 'l-valor';
    valor.dataset.chave = item.chave;
    valor.textContent = '—';
    caixa.append(rotulo, valor);
    if (item.unidade) {
      const unidade = document.createElement('span');
      unidade.className = 'l-unidade';
      unidade.textContent = item.unidade;
      caixa.append(unidade);
    }
    raiz.append(caixa);
  }
  return raiz;
}

/** Atualiza os spans do Leitura a partir do loop de quadros existente (DOM por data-chave). */
export function atualizarLeitura(raiz: HTMLElement | null, valores: Record<string, LeituraValor>): void {
  if (!raiz) return;
  for (const [chave, leitura] of Object.entries(valores)) {
    const alvo = raiz.querySelector(`[data-chave="${chave}"]`);
    if (!alvo) continue;
    alvo.textContent = leitura.valor;
    if (leitura.faixa) alvo.setAttribute('data-faixa', leitura.faixa);
  }
}

/** Linha de leituras ao vivo (chips): rótulo em cima, valor tabular embaixo, cor = faixa de segurança. */
export function Leitura(props: { itens: LeituraItem[] }): JSX.Element {
  return (
    <div className="leitura">
      {props.itens.map((item) => (
        <div className="l-item" key={item.chave}>
          <span className="l-rotulo">{item.rotulo}</span>
          <span className="l-valor" data-chave={item.chave}>
            —
          </span>
          {item.unidade && <span className="l-unidade">{item.unidade}</span>}
        </div>
      ))}
    </div>
  );
}
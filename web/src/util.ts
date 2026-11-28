/** Utilitários compartilhados entre as páginas (sem física — só DOM/HTTP). */

export function obter(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) throw new Error(`elemento ausente: #${id}`);
  return el;
}

/** Clientes JSON da API local (mesma origem via proxy do Vite). */

export async function puxarJson<T>(rota: string): Promise<T> {
  const resposta = await fetch(rota);
  if (!resposta.ok) throw new Error(`HTTP ${resposta.status} em ${rota}`);
  return (await resposta.json()) as T;
}

export async function postJson(rota: string, corpo: unknown): Promise<void> {
  const resposta = await fetch(rota, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(corpo),
  });
  if (!resposta.ok) throw new Error(`HTTP ${resposta.status} em ${rota}`);
}

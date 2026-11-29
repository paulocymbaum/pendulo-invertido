import { useEffect, useState } from 'react';
import { puxarJson } from '../api';

/** Estado do poll das visões ao vivo: dados + conexão para o badge. */
export interface PollEstado<T> {
  dados: T | null;
  conexao: 'ok' | 'alerta' | 'erro';
  detalheErro: string;
}

/** Poll serializado: se a resposta anterior não chegou, não dispara outra —
 *  resposta antiga nunca sobrescreve estado novo. Único poll do app (gate de duplicação). */
export function usePollEstado<T>(rota: string, intervaloMs = 120): PollEstado<T> {
  const [dados, setDados] = useState<T | null>(null);
  const [conexao, setConexao] = useState<'ok' | 'alerta' | 'erro'>('alerta');
  const [detalheErro, setDetalheErro] = useState('');
  useEffect(() => {
    let vivo = true;
    let emVoo = false;
    const marcarFalha = (erro: unknown): void => {
      if (vivo) {
        setConexao('erro');
        setDetalheErro(erro instanceof Error ? erro.message : String(erro));
      }
    };
    const buscar = async (): Promise<void> => {
      if (emVoo) return;
      emVoo = true;
      try {
        const dadosBusca = await puxarJson<T>(rota);
        if (!vivo) return;
        setDados(dadosBusca);
        setConexao('ok');
        setDetalheErro('');
      } finally {
        emVoo = false;
      }
    };
    const temporizador = setInterval(() => void buscar().catch(marcarFalha), intervaloMs);
    void buscar().catch(marcarFalha);
    return () => {
      vivo = false;
      clearInterval(temporizador);
    };
  }, [rota, intervaloMs]);
  return { dados, conexao, detalheErro };
}
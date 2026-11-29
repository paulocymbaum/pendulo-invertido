import { useEffect, useState } from 'react';
import { puxarJson } from './api';
import { NavegacaoCasos } from './componentes/NavegacaoCasos';
import { VisaoComparativo } from './visoes/VisaoComparativo';
import { VisaoDupla } from './visoes/VisaoDupla';
import type { Caso, TreinoPayload } from './tipos';

/** Laboratório do DUPLO: animação ao vivo (RN · LQR · PD · SEM_CONTROLE) e
 * comparativo de precisão entre os sistemas de controle. */
export function Laboratorio() {
  const [caso, setCaso] = useState<Caso>('duplo');
  const [treino, setTreino] = useState<TreinoPayload | null>(null);

  useEffect(() => {
    puxarJson<TreinoPayload>('/api/treino')
      .then(setTreino)
      .catch(() => setTreino(null));
  }, []);

  return (
    <>
      <NavegacaoCasos caso={caso} aoEscolher={setCaso} />
      {caso === 'duplo' && <VisaoDupla treino={treino} />}
      {caso === 'comparativo' && <VisaoComparativo treino={treino} aoEscolher={setCaso} />}
    </>
  );
}
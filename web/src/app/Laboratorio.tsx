import { useEffect, useState } from 'react';
import { ErrorBoundary } from './componentes/ErrorBoundary';
import { puxarJson } from './api';
import { NavegacaoCasos } from './componentes/NavegacaoCasos';
import { VisaoAprender } from './visoes/VisaoAprender';
import { VisaoComparativo } from './visoes/VisaoComparativo';
import { VisaoDupla } from './visoes/VisaoDupla';
import type { Caso, TreinoPayload } from './tipos';

/** Laboratório do DUPLO: aprender P·PI·PD·PID (didático), animação ao vivo
 *  (REDE_NEURAL · LQR · PD · SEM_CONTROLE) e comparativo de precisão. */
export function Laboratorio() {
  const [caso, setCaso] = useState<Caso>('aprender');
  const [treino, setTreino] = useState<TreinoPayload | null>(null);

  useEffect(() => {
    puxarJson<TreinoPayload>('/api/treino')
      .then(setTreino)
      .catch(() => setTreino(null));
  }, []);

  return (
    <ErrorBoundary>
      <NavegacaoCasos caso={caso} aoEscolher={setCaso} />
      {caso === 'aprender' && <VisaoAprender />}
      {caso === 'duplo' && <VisaoDupla treino={treino} />}
      {caso === 'comparativo' && <VisaoComparativo treino={treino} aoEscolher={setCaso} />}
    </ErrorBoundary>
  );
}
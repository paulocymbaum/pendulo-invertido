import { useEffect, useState } from 'react';
import { puxarJson } from './api';
import { ResumoAlgoritmos } from './componentes/ResumoAlgoritmos';
import { NavegacaoCasos } from './componentes/NavegacaoCasos';
import { PainelGanhos } from './componentes/PainelGanhos';
import { VisaoDupla } from './visoes/VisaoDupla';
import { VisaoEixos } from './visoes/VisaoEixos';
import { VisaoGravada } from './visoes/VisaoGravada';
import { VisaoTreino } from './visoes/VisaoTreino';
import type { Caso, TreinoPayload } from './tipos';

function SecoesDeTreino(props: { caso: Caso; treino: TreinoPayload | null }) {
  if (props.caso === 'eixos' || !props.treino) return null;
  const texto =
    props.caso === 'treino'
      ? 'As fases animadas acima são simulações REAIS do MESMO treino determinístico (GA sem gradiente em 2 estágios): a semente com sinal invertido, o melhor do estágio 1 (segura com esforço quase saturado) e o melhor do estágio 2 (o mesmo GA refinado — estável com 8× menos esforço).'
      : props.caso === 'duplo'
        ? 'PD_EVOLUTIVO: GA sem gradiente recalculando os 6 ganhos do feedback linear (2 estágios, semente com sinal invertido).'
        : 'PID_EVOLUTIVO: GA sem gradiente recalculando os 5 hiperparâmetros do PID (semente canônica).';
  return (
    <>
      <ResumoAlgoritmos caso={props.caso} treino={props.treino} />
      <section className="cartao ganhos">
        <h3>Treinamento — avanço do GA por modelo</h3>
        <p className="dica">{texto}</p>
      </section>
      <PainelGanhos
        treino={props.treino}
        mostrarPid={props.caso === 'gravado'}
        mostrarDuplo={props.caso === 'duplo' || props.caso === 'treino'}
      />
    </>
  );
}

/** Laboratório único: três casos de pêndulo, visões comparativas consistentes. */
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
      {caso === 'eixos' && <VisaoEixos />}
      {caso === 'gravado' && <VisaoGravada treino={treino} />}
      {caso === 'treino' && <VisaoTreino />}
      <SecoesDeTreino caso={caso} treino={treino} />
    </>
  );
}
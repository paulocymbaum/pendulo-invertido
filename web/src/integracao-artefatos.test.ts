// @vitest-environment node
/**
 * Integração front ↔ artefatos reais exportados pelo Python: a fase REDE_NEURAL publicada
 * passa na validação do contrato consumida pelo frontend, e o checkpoint/sidecar registram
 * a parada por estabilidade (pipeline de treino → publicação → consumo).
 */

import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { validarTrajetoria } from './contrato';

const raiz = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const pastaFase = resolve(raiz, 'web/public/trajetorias');
const pastaFaseDuplo = resolve(raiz, 'web/public/trajetorias-duplo');

describe('integração: artefatos publicados pelo treino da REDE_NEURAL', () => {
  it('a fase REDE_NEURAL (1 eixo) publicada passa na validação do contrato do front', () => {
    const dados = JSON.parse(readFileSync(resolve(pastaFase, 'rede_neural.json'), 'utf-8'));
    const trajetoria = validarTrajetoria(dados);
    expect(trajetoria.meta.politica).toBe('REDE_NEURAL');
    expect(trajetoria.passos.length).toBeGreaterThan(1);
  });

  it('a fase REDE_NEURAL do duplo publicada cumpre o esquema próprio das fases gravadas', () => {
    const dados = JSON.parse(readFileSync(resolve(pastaFaseDuplo, 'rede_neural.json'), 'utf-8'));
    expect(dados.esquema).toBe('trajetoria_duplo_gravada');
    expect(dados.versao).toBe(1);
    expect(dados.meta.politica).toBe('REDE_NEURAL');
    expect(dados.passos.length).toBeGreaterThan(1);
    expect(Object.keys(dados.passos[0])).toEqual(expect.arrayContaining(['t', 'x', 'th1', 'th2']));
  });

  it('o sidecar do treino (1 eixo) traz histórico cujo MELHOR é muito menor que o início', () => {
    const sidecar = JSON.parse(readFileSync(resolve(pastaFase, 'rede_neural_treino.json'), 'utf-8'));
    const historico = sidecar.historico as number[];
    expect(Array.isArray(historico)).toBe(true);
    expect(historico.length).toBeGreaterThan(10);
    expect(sidecar.custo_final).toBe(Math.min(...historico)); // publicado = checkpoint do melhor
    expect(Math.min(...historico)).toBeLessThan(historico[0] * 0.1); // ≥10× de melhora
    expect(sidecar.estado0).toHaveLength(4);
  });

  it('o checkpoint canônico registra a PARADA POR ESTABILIDADE antes do teto de episódios', () => {
    const checkpoint = JSON.parse(
      readFileSync(resolve(raiz, 'sim/treino/pesos_rede_canonica.json'), 'utf-8'),
    );
    expect(checkpoint.parou_por_estabilidade).toBe(true);
    expect(checkpoint.algoritmo).toBe('Double-DQN');
    expect(checkpoint.historico.length).toBeLessThan(700); // parou ANTES do teto
  });

  it('o checkpoint do duplo registra honestamente que não estabilizou', () => {
    const checkpoint = JSON.parse(
      readFileSync(resolve(raiz, 'sim/treino/pesos_rede_duplo_canonica.json'), 'utf-8'),
    );
    expect(checkpoint.parou_por_estabilidade).toBe(false);
    expect(checkpoint.historico.length).toBeGreaterThan(0);
  });
});
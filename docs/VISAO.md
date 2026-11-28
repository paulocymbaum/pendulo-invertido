# VISÃO — pendulo-invertido

> `[RASCUNHO — validar com o dono]` Gerado pelo onboarding do Omni Harness (2026-11-28).

## Problema

Estudar **controle de pêndulo invertido** comparando, de forma justa e reproduzível,
**redes neurais** contra **modelos clássicos** (PID, LQR, MPC) — mesma planta, mesmas
condições iniciais, mesmo horizonte, mesmas métricas.

## Produto

Um repositório de estudos com dois produtos observáveis:

1. **Núcleo de simulação (Python, `sim/`)** — física determinística do cart-pole, políticas
   de controle intercambiáveis (`ControlPolicy`), treino de redes (PyTorch) e experimentos
   comparativos que exportam **trajetórias JSON** validadas por schema.
2. **Frontend de animação (TypeScript, `web/`)** — página local que anima os pêndulos
   **lado a lado** (um por política, mesmo relógio), com playback/scrub, para comparação
   visual imediata do comportamento de cada controlador.

## Usuários

O dono do projeto e estudantes/pesquisadores que clonarem o repo. Sem usuários externos,
sem produção, sem dados de terceiros — **nenhum PII, nenhum segredo em código ou commit**.

## Critério de sucesso

- Um comando roda um experimento comparando N políticas sob a mesma seed e exporta as
  trajetórias + métricas ( tempo de assentamento, overshoot, esforço de controle, RMS de θ ).
- O frontend carrega essas trajetórias e mostra os pêndulos sincronizados, deixando óbvio
  qual política estabiliza melhor e com quanto esforço.
- Cada afirmação numérica do estudo é reproduzível (seed + versão do contrato registradas
  nos metadados da trajetória).

## Não-objetivos

- Aplicação em hardware real (sem planta física); deploy em cloud; multiusuário;
  telemetria/analytics; qualquer serviço com custo contínuo.

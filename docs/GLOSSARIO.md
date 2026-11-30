# GLOSSÁRIO — pendulo-invertido

> `[RASCUNHO — validar com o dono]` Termos canônicos do domínio. O agente **nunca renomeia**
> estes termos em código, docs ou contrato; sinônimos só na prosa, nunca em identificadores.

## Planta e física

| Termo | Definição canônica |
|---|---|
| **cart-pole** | A planta: carrinho no trilho + haste articulada com bob na ponta |
| **carrinho (cart)** | Massa `M` que desliza no trilho horizontal; posição `x` em m |
| **haste (pole)** | Haste de massa `m`, comprimento `l`; ângulo `θ` em rad |
| **θ (theta)** | Ângulo da haste; **0 = upright** (em pé); positivo = caindo para a direita |
| **upright** | Equilíbrio instável com a haste em pé (θ=0); alvo do controle |
| **swing-up** | Fase que energiza o pêndulo de θ=π até perto de 0 antes de estabilizar |
| **força (força de controle)** | Empuxo horizontal no carrinho, em N; positiva → direita; limitada a `f_max` |
| **dt** | Passo de integração; padrão 0,02 s (50 Hz) |
| **RK4** | Runge-Kutta de 4ª ordem; integrador padrão dos experimentos |

## Controle

| Termo | Definição canônica |
|---|---|
| **ControlPolicy** | Interface comum de toda política: `reset(...)`, `acao(observacao) → força` |
| **politica (policy)** | Qualquer controlador intercambiável: `PID`, `LQR`, `MPC`, `REDE_NEURAL` |
| **TipoPolitica** | Enum canônico no contrato — valores EXATOS, nunca renomear |
| **seed** | Semente determinística registrada nos metadados; mesma seed → mesma trajetória |
| **horizonte** | Duração fixa da simulação de um experimento (mesma para todas as políticas) |
| **neuroevolução (ES 1+λ)** | Treino de pesos de rede por estratégia de evolução: λ mutantes do melhor por geração, σ decaindo, sem cruzamento (`genetico.evoluir_es`) — modo para genes de alta dimensão |
| **warm start** | Semente de treino que já carrega uma solução válida (ex.: PD embutido na MLP no regime linear da tanh); é inicialização documentada, não especialista em runtime |
| **régua honesta** | Avaliador de treino idêntico ao cenário da comparação (padrão + impulso 2 m/s no duplo) — otimizar régua diferente vicia o comparativo (regressões registradas de 2026-11-29) |

## Experimento e contrato

| Termo | Definição canônica |
|---|---|
| **trajetória** | Série temporal `[x, θ, força]` (+ t) de um episódio; objeto JSON do contrato |
| **episódio** | Uma execução completa (uma política, uma seed, um horizonte) |
| **contrato** | `contracts/trajetoria.schema.json` — única fronteira núcleo ↔ web |
| **quebra aditiva/breaking** | Evolução de schema: campo opcional novo = minor; remover/mudar unidade = breaking |
| **tempo de assentamento** | Métrica: tempo até |θ| ficar abaixo do tol e permanecer |
| **overshoot** | Métrica: pico além do alvo na resposta |
| **esforço de controle** | Métrica: energia/|força| acumulada aplicada |
| **RMS de θ** | Métrica: raiz do erro angular médio na janela de avaliação |

## Frontend

| Termo | Definição canônica |
|---|---|
| **painel de pêndulos** | Grid lado a lado: um painel por política, mesma escala |
| **relógio único** | Timeline compartilhada — todos os pêndulos no mesmo t |
| **scrubbing** | Navegar na timeline arrastando; pausa o playback |
| **time-scaling** | Fator de velocidade do playback (0,25×–4×) sobre o t da simulação |

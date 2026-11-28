---
name: dominio-pendulo
description: >-
  Domínio físico e de controle do projeto: modelo cart-pole, convenções de unidades e sinais,
  integradores numéricos, interface ControlPolicy e o que NUNCA mudar sem aprovação do dono.
  Use SEMPRE antes de editar qualquer arquivo em sim/** (fisica, controle, treino, experimentos).
---

# Domínio — pêndulo invertido (cart-pole)

## Modelo

- **Cart-pole**: carrinho de massa `M` sobre trilho (posição `x`), haste de massa `m` e
  comprimento `l` articulada no topo do carrinho, ângulo `θ` medido a partir da **vertical
  para cima**; bob na ponta. Estado: `[x, ẋ, θ, θ̇]`.
- **Objetivo de controle**: estabilizar `θ → 0` (equilíbrio upright) a partir de perturbação,
  mantendo `x` dentro dos limites do trilho; swing-up é opcional (energizar de θ=π até perto
  de 0 antes de estabilizar).
- **Unidades SI** em todo o núcleo: m, s, kg, N, rad (NUNCA graus no código; graus só na UI,
  convertendo na borda). `g = 9.81 m/s²` positivo para baixo.

## Convenções de sinais (NÃO mudar sem aprovação)

- `θ = 0` → upright; `θ > 0` → haste caindo para a direita; torque/força positiva empurra o
  carrinho para a direita.
- Equações de dinâmica no padrão cart-pole clássico (Barto/Sutton ou derivadas de Lagrange);
  qualquer simplificação declarada em constante nomeada com comentário.

## Integradores (sim/fisica/)

- Euler explícito (didático, `dt` pequeno) e **RK4** (padrão dos experimentos).
- `dt` padrão de simulação: `0.02 s` (50 Hz) — mesmo valor no export de trajetória.
- A física é determinística: mesma entrada + mesma seed → mesma trajetória, sempre.

## Interface ControlPolicy (sim/controle/)

- Contrato conceitual: `reset(estado_inicial, seed)` e `acao(observacao) → força` (N,
  limitada a `f_max`); políticas clássicas (PID, LQR, MPC) e aprendidas (rede neural) são
  intercambiáveis — o experimento não sabe qual está usando.
- Políticas são PURAS: sem I/O, sem estado global mutável; parâmetros carregados pelo chamador.
- Lista canônica para comparação (enum do contrato): `SEM_CONTROLE`, `PID`, `PID_EVOLUTIVO`
  (ganhos afinados por GA sem gradiente em `sim/treino/`), `LQR`, `MPC`, `REDE_NEURAL`.

## Treino (sim/treino/)

- Dataset = trajetórias rotuladas por política/ambiente; split por seed registrada.
- Checkpoints e artefatos pesados (`*.pt`, `*.ckpt`) ficam em `sim/treino/artefatos/` ou
  `checkpoints/` — fora do git (`.gitignore` cobre); no repo vai só metadata/seed/métricas.

## NUNCA sem aprovação do dono

- `sim/fisica/**` (equações, sinais, unidades) e `contracts/**` — risco ALTO na matriz.
- Mudar `dt` padrão, convenção de θ, ou nomes do enum `TipoPolitica`.
- Introduzir `torch` (ou qualquer ML) dentro de `sim/fisica/**`.

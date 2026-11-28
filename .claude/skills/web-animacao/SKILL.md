---
name: web-animacao
description: >-
  Frontend de animação (web/**): loop Canvas 2D, layout multi-pêndulo comparando políticas,
  playback de trajetórias do contrato JSON. Use SEMPRE antes de editar web/**.
---

# Frontend de animação — pêndulos lado a lado

## Princípios

1. **Zero física em TypeScript** (gate `rule.webSemFisica`): o web desenha trajetórias do
   contrato (`contracts/trajetoria.schema.json`); nenhum integrador, equação ou controle aqui.
2. **Fonte única**: cada pêndulo animado = uma trajetória de uma política; NUNCA interpolar
   dinâmica nova — só interpolação visual entre amostras (`passos[i]` ↔ `passos[i+1]`).
3. Falha de validação do JSON = mensagem clara na UI; nunca animação silenciosamente errada.

## Render (Canvas 2D, alvo 60 fps)

- Loop com `requestAnimationFrame`; mapeamento `tempo_da_simulação → frame` por time-scaling
  (fator de velocidade 0.25×–4×); simulação não acelera o relógio do playback sem aviso.
- Desenho por amostra: interpolar `x` e `θ` linearmente entre passos vizinhos do contrato
  (dt=0.02 s amostrado é suficiente para suavidade visual).
- Layout padrão: pêndulos lado a lado, mesmo escala/escala de tempo, cor fixa por política
  (PID/LQR/MPC/REDE_NEURAL com legenda); trilho e limites de `x` visíveis; θ=0 marcado
  (linha vertical tracejada no pivô).

## Playback

- Estados: `carregado | rodando | pausado | fim`; scrubbing na timeline; botão reiniciar
  mantendo as trajetórias carregadas.
- Todos os pêndulos compartilham o relógio (comparação honesta, mesmo t para todos).
- HUD mínimo por pêndulo: política, t atual, θ atual em graus (conversão na borda da UI —
  o núcleo entrega rad).

## Estrutura (quando do scaffolding)

- `web/src/` com módulos pequenos: `carregador.ts` (fetch+validação do contrato),
  `timeline.ts` (relógio/scrub), `render.ts` (desenho de um pêndulo), `layout.ts` (grid).
- Testes com `vitest`: validação do contrato, interpolação de amostras, escalas — sem
  testar pixels.

## Acessibilidade mínima

- Controles com labels; contraste legível; animação pausa por padrão se
  `prefers-reduced-motion` estiver ativo (mostra frames estáticos navegáveis).

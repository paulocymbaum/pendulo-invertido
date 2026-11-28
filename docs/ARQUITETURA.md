# ARQUITETURA — pendulo-invertido

> `[RASCUNHO — validar com o dono]` Gerado pelo onboarding do Omni Harness (2026-11-28).
> Fontes: perfil (`quality/profile/pendulo-invertido.json`), regra de domínio
> (`.claude/rules/arquitetura-sim.md`), skills de domínio (`.claude/skills/`).

## Visão geral

```
sim/ (Python, uv)                        contracts/                  web/ (TS, Vite)
┌─────────────────────────────┐          ┌──────────────────┐        ┌──────────────────┐
│ fisica/     dinâmica, RK4   │          │ trajetoria.      │  JSON  │ src/carregador   │
│ controle/   ControlPolicy   │  exporta │  schema.json     │ ─────▶ │ src/timeline     │
│ treino/     PyTorch, seeds  │ ───────▶ │ (versão, meta,   │ valida │ src/render       │
│ experimentos/ runs, métricas│          │  passos SI)      │        │ src/layout       │
└─────────────────────────────┘          └──────────────────┘        └──────────────────┘
        │ determinística (seed)                  ▲                           │ Canvas 2D
        └── NUNCA importar ML ───────────────────┘            NUNCA implementar física
```

## Camadas (perfil)

| Camada | Pasta | Regra essencial |
|---|---|---|
| `fisica` | `sim/fisica/**` | NumPy apenas; determinística; θ=0 upright; SI; risco ALTO |
| `controle` | `sim/controle/**` | políticas puras sobre `ControlPolicy`; sem I/O |
| `treino` | `sim/treino/**` | PyTorch; artefatos pesados fora do git; seeds registradas |
| `experimentos` | `sim/experimentos/**` | comparação sob mesma seed/horizonte; export validado |
| `contratos` | `contracts/**` | JSON Schema versionado; aditivo=minor; breaking reprova; risco ALTO |
| `web` | `web/**` | Canvas 2D; zero física em TS (gate `rule.webSemFisica`) |
| `qualidade` | `quality/**` etc. | motor do harness, gates, skills |
| `docs` | `docs/**`, `**/*.md` | documentação viva |

## Fluxo de dados (o caminho de uma comparação)

1. Experimento (`sim/experimentos/`) monta o cenário: planta + N políticas + seed + horizonte.
2. Para cada política: integra a física passo a passo (`dt = 0.02 s`, RK4), a política escolhe
   a força; o passo é registrado.
3. O resultado vira **uma trajetória JSON por política**, validada contra
   `contracts/trajetoria.schema.json` (`schema`, `versao`, `meta{politica, seed, dt,
   integrador}`, `passos[{t, x, theta, forca}]` — unidades SI, θ em rad).
4. O web (`web/src/carregador.ts`) carrega e valida os JSONs; `layout.ts` põe um pêndulo por
   política lado a lado; `timeline.ts` mantém um relógio único; `render.ts` desenha cada
   pêndulo interpolando amostras vizinhas.

## Fronteiras (o que o agente nunca faz sem aprovação)

- `web/src/**` → `sim/**`: **proibido** (gate ativo no TS; físicas duplicadas mentem a comparação).
- `sim/fisica/**` → ML (`torch`): **proibido** (regra `fisicaSemML`).
- `sim/controle/**` com I/O: **proibido** (regra `politicasPuras`).
- Mudanças em `sim/fisica/**` e `contracts/**`: risco ALTO — aprovação do dono.

## Reprodutibilidade

- Tudo que gera número registra: seed, versão do contrato, `dt`, integrador, versões de
  dependências (`uv.lock` / lockfile do web) nos metadados.
- Métricas do estudo (assentamento, overshoot, esforço, RMS de θ) calculadas no núcleo,
  junto da trajetória — a UI só exibe, nunca recalcula física.

## Qualidade (harness)

- `node quality/run.mjs --tier rapido` a cada edição; `--tier rotina` ao concluir; ratchet
  global só desce (`quality/baseline.mjs`).
- Runners: Python via `uv run --directory sim pytest -q`; web via pnpm/vitest (inertes até o
  scaffolding; falha aberta com aviso).

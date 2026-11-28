# RESUMO-RECON — pendulo-invertido

- Data: 2026-11-28 · Método: skill `onboarding-assessment` (Fase 0 e Fase 1)
- Contrato: evidência objetiva do repositório ANTES de qualquer pergunta ao dono.

## Fase 0 — Onde estamos

| Item | Resultado | Evidência |
|---|---|---|
| Motor do harness | Instalado e semeados 250 arquivos | `git ls-files | wc -l` = 250 |
| `omni-harness doctor` | Tudo ✓ | node 22.23.2, git, rtk, graphify, pnpm, dotnet, flutter, uv, biome (`quality/tools` npm ci feito) |
| Host de agente | Cline ativo | `.clinerules/hooks/{PreToolUse,PostToolUse,TaskStart,TaskResume,TaskComplete}` |
| Perfil ativo | Stub pós-init (genérico) | `quality/profile/pendulo-invertido.json`: `packs:['pii-br']`, `tracker:none`, sem `layers` |
| Onboarding já feito? | Não (primeira sessão) | Não existe `quality/onboarding/PLANO-ADAPTACAO.md` |

## Fase 1 — Recon do repositório

### 1. Stacks e toolchains (manifesto por pasta)

| Pasta | Manifesto encontrado | Conclusão |
|---|---|---|
| `quality/` | `quality/tools/package.json` (+lock) — Node 22, **zero dependências** no motor; Biome no `tools` | Stack do próprio harness: `node --test` + Biome |
| raiz e demais | **Nenhum** `pyproject.toml`/`uv.lock`, `package.json` de produto, `pubspec.yaml`, `*.csproj`, `go.mod`, `Cargo.toml`, `CMakeLists.txt`, `Makefile`, `firebase.json` | **Projeto greenfield — zero código de produto** |

Contagem por pasta (`git ls-files | awk -F/ '{print $1}' | sort | uniq -c`): `quality` 172 · `.claude` 30 · `scripts` 19 · `docs` 14 · `.clinerules` 13 · raiz 3 (`.gitignore`, `AGENTS.md`).

### 2. Monorepo ou não
Não aplicável ainda — não há produto. A estrutura alvo (núcleo de estudos Python + frontend de animação) é decisão da entrevista.

### 3. Qualidade existente
- Testes do motor: `node --test quality/test/*.test.mjs` (`node:test`, sem deps).
- Lint/autofix: Biome via `quality/tools` (config `quality/tools/biome.json`).
- CI: inexistente (projeto local; bateria local é a validação — padrão do harness).

### 4. Arquitetura observável
Somente o núcleo do harness (`quality/{lib,hooks,agents,delivery,gates…}`). Nenhum domínio de produto ainda. Contexto do produto fornecido pelo dono (fora do repo): **estudos de controle de pêndulo invertido com redes neurais e outros modelos para comparação; arquitetura robusta; animações no frontend mostrando a simulação dos pêndulos.**

### 5. Sinais de risco
- Nenhum segredo/PII/binário trackado (repo recém-semeado; `.gitignore` do núcleo já cobre `.env*`, `node_modules`, `quality/.state`, `quality/reports`).
- ⚠️ `.gitignore` herdado do núcleo contém paths de produto do Exemplo SaaS (`functions/`, `ofluxo_site/`, `OCR_webscraper_crawler/`…) — legado inofensivo, mas deve ser limpo/adaptado no plano.
- ⚠️ `quality/test/profile.test.mjs`: **2 falhas no hospedeiro** (5 pass / 2 fail / 5 skip) — o teste assume o mundo do repo-núcleo upstream (perfil genérico `default` + exemplo presente). Upstream: 12/12 pass. É bug de adaptação (testes escritos para o repo-núcleo), não de instalação. Correção proposta no plano (Etapa P0), sujeita à aprovação do dono.
- ⚠️ `quality/run.mjs --tier rapido` sem commit inicial: 53 reprovados (gates diff-vs-HEAD tratam todo o núcleo como "novo"). Resolvido com commit inicial `a4289e0` — tier rápido **verde** (exit 0).

### 6. Sanidade de execução (comandos detectados)

| Verificação | Comando | Resultado |
|---|---|---|
| Perfil valida no schema v1 | `node --test quality/test/profile.test.mjs` | 5 pass / **2 fail** / 5 skip (ver §5) |
| Motor de gates | `node quality/run.mjs --tier rapido` | ✅ APROVADO (exit 0, worktree limpo vs HEAD `a4289e0`) |
| Regras espelhadas | `node quality/agents/sync-clinerules.mjs` | ✅ em sincronia |
| Tools do autofix | `cd quality/tools && npm ci` | ✅ 0 vulnerabilidades |

### Ferramentas do hospedeiro (para os runners futuros)
Presentes: `python3` (linuxbrew), `uv`, `pip3`, `node 22`, `pnpm`, `dart`/`flutter`, `dotnet`, `cargo`, `biome`, `rtk`, `graphify`. Ausente: `go`.

## Perguntas que o recon RESPONDEU sozinho
1. Há stacks de produto para detectar? **Não** — greenfield; tudo (camadas, runners, fronteiras) nasce da entrevista.
2. Há CI legado para respeitar? **Não** — bateria local do harness é a fonte.
3. Há segredos/PII hoje? **Não** (repo vazio de produto; pack `pii-br` segue como rede de segurança).
4. O motor está saudável? **Sim** — doctor ✓, tier rápido ✓, sync ✓; 2 falhas de self-test documentadas acima.

## O que a entrevista precisa decidir (greenfield)
Stack(s) oficiais (Python via uv? TS/Vite para animações?), layout de pastas → camadas do perfil, fronteiras que viram gates (ex.: contrato JSON física↔frontend), thresholds reprovadores, tracker (`none` recomendado) e gitflow (trunk simples recomendado para projeto de estudo solo), skills de domínio, e os documentos mínimos (visão, arquitetura, glossário).

# Plano de adaptação do harness — pendulo-invertido

- Status: **CONCLUÍDO** (2026-11-28) — aprovado pelo dono com autonomia delegada ("work autonomously, behave like a Software Architect"); ajustes do arquiteto: defaults do plano mantidos (sim/+web/+contracts/, Python/uv+TS/Vite, tracker none, trunk).
- Data: 2026-11-28
- Fontes: `quality/onboarding/RESUMO-RECON.md` + entrevista (Bloco 1 confirmado pelo dono em 2026-11-28: "add this to my repo, just keep all secrets or important values out of it"; Bloco 2 resolvido com defaults do harness, marcados `a definir` onde couber) + documentos mínimos rascunhados nas etapas.
- Regra transversal do dono: **nenhum segredo, credencial ou valor sensível em arquivo ou commit** (`.env*` já bloqueado pelo `.gitignore`; pack `pii-br` ativo; comandos canônicos registram apenas NOMES de variáveis, nunca valores).
- Execução: E1–E13 concluídas em `feat/onboarding-harness`, 1 commit por etapa, `--tier rapido` verde entre todas.

## 1. Retrato atual

Repo greenfield semeadO apenas com o núcleo do Omni Harness (250 arquivos; host Cline ativo; doctor ✓; tier rápido ✓ após commit inicial `a4289e0`). Zero código de produto. Produto alvo (dono): **estudos de controle de pêndulo invertido comparando redes neurais e outros modelos (PID/LQR/MPC…), com arquitetura robusta e animações no frontend mostrando a simulação**. Máquina tem `python3`+`uv`+`node 22`+`pnpm` (`go` ausente). 2 self-tests de perfil falham no hospedeiro por assumirem o mundo do repo-núcleo upstream (bug de adaptação, não de instalação).

## 2. Perfil alvo (DIFF do stub `quality/profile/pendulo-invertido.json`)

### 2.1 Camadas (`layers`)

| id | nome | globs | stack declarada |
|---|---|---|---|
| `fisica` | Física do pêndulo | `sim/fisica/**` | Python 3.12 (uv), NumPy — dinâmica, integradores (RK4), sem ML |
| `controle` | Políticas de controle | `sim/controle/**` | Python — interface comum `ControlPolicy`; PID, LQR, MPC, redes neurais/RL |
| `treino` | Treino de redes | `sim/treino/**` | Python + PyTorch — datasets, checkpoints, seeds |
| `experimentos` | Experimentos comparativos | `sim/experimentos/**` | Python — runs, métricas, export de trajetórias JSON |
| `contratos` | Contratos núcleo↔web | `contracts/**` | JSON Schema versionado (ex.: `trajetoria.schema.json`) |
| `web` | Frontend de animação | `web/**` | TypeScript + Vite + Canvas 2D, vitest |
| `qualidade` | Harness e agentes | `quality/**`, `.claude/**`, `.clinerules/**`, `scripts/**`, `AGENTS.md` | Node 22 sem deps |
| `docs` | Documentação | `docs/**`, `**/*.md` | Markdown |

Layout em `sim/` (núcleo Python) e `web/` (frontend) conforme confirmado no Bloco 1; `contratos` é refinamento do plano para dar dono ao contrato compartilhado.

### 2.2 Runners por stack

- `runnerTs.workspaces`:
  - `{ label: "web", root: "web", vitestHint: "pnpm --dir web test" }` — lint/tsc + testes relacionados via pnpm quando a stack existir.
  - `{ label: "sim", root: "sim", python: { tool: "uv", args: ["run", "--directory", "sim", "pytest", "-q"], label: "pytest (sim)" } }` — testes Python via uv (padrão do schema v1: python via `runnerTs.workspaces[].python`).
- Runners Dart/dotnet/Go/Rust/C++/Java: **inertes** (sem camadas correspondentes — repo não paga nada; falha aberta se um dia aparecerem).
- Inércia é esperada até o scaffolding (`sim/pyproject.toml`, `web/package.json`) nascer no primeiro ciclo de entrega — runner ausente = aviso, nunca crash.

### 2.3 Fronteiras que viram GATE (ativas hoje)

```json
{ "rule": "rule.webSemFisica", "dart": false, "applies": "^web/src/",
  "bad": ["(^|/)sim/", "^\\.\\./sim/"] }
```
`web/src/**` não importa nada de `sim/**` — o frontend consome apenas o contrato JSON (`contracts/trajetoria.schema.json`). Física em TypeScript reprova.

### 2.4 Fronteiras de Python — regras de domínio (limitação honesta)

O gate de fronteiras do núcleo mede imports só de **Dart/TS/JS** (evidência: `quality/lib/gates/fast.mjs` + filtro em `countBoundaryViolations`). Portanto, HOJE, como **regras de domínio** (`.claude/rules/arquitetura-sim.md`, Etapa E5) e não como gates:
- `politicasPuras` — `sim/controle/**` sem I/O de disco/rede/UI (políticas puras sobre `ControlPolicy`).
- `fisicaSemML` — `sim/fisica/**` não importa `torch` (só NumPy), mantendo física determinística e barata de testar.
Ficam registradas na seção 7 como pendência upstream (gate de imports Python).

### 2.5 `riskMatrix` (nível de quebra)

- `levels`: `["baixo","medio","alto","critico"]`.
- `breakage`:
  - **alto** — `sim/fisica/**` (corretude física/determinismo: convenção de sinais, unidades SI, seed);
  - **alto** — `contracts/**` (mudança de contrato quebra núcleo E animação);
  - **médio** — `sim/controle/**`, `sim/treino/**`, `sim/experimentos/**`, `web/**`.
- `cost`: **vazio** — projeto local de estudo, sem recurso de custo contínuo (treino é local; sem cloud paga). `a definir` se surgir treino remoto.
- `ignoreGlobs`: `quality/**`, `.claude/**`, `.clinerules/**`, `docs/**`, `**/*.md`, `**/node_modules/**`, `**/dist/**`, `**/__pycache__/**`, `**/.venv/**`, `sim/treino/artefatos/**`, `build/**`.

### 2.6 Thresholds, enums, tracker, gitflow

- **Thresholds**: manter os defaults do núcleo já ativos (arquivo novo ≤400 linhas; CC nova >20 reprova, >15 em Python; função nova >120 linhas reprova; Halstead como alerta). `a definir`: cobertura mínima (sem infra de cobertura ainda).
- **Enums**: `{}` por ora; `TipoPolitica` (`PID|LQR|MPC|REDE_NEURAL`) nasce com o contrato (a definir).
- **Tracker**: `{"provider":"none"}` — backlog local versionado (sem credenciais Jira).
- **Gitflow** (trunk simples, projeto de estudo solo): `permanent: ["main"]`; `parentOf: {feat:"main", fix:"main", chore:"main", hotfix:"main"}`; `mergeOk: {feat:["main"], fix:["main"], chore:["main"], hotfix:["main"]}`.
- **`generatedGlobs`**: defaults do núcleo + `**/__pycache__/**`, `**/.venv/**`, `web/dist/**`, `sim/treino/artefatos/**`.
- **`prompt`**: `overlay: ".claude/PROJETO.md"`, `domainSkills: ["dominio-pendulo","contrato-trajetoria","web-animacao"]`, `domainRules: ["arquitetura-sim.md"]`.

## 3. Gates: o que reprova, o que avisa, o que fica para depois

| Comportamento | Gate | Motivo |
|---|---|---|
| **Reprova** | `rule.webSemFisica` (novo, via perfil) | física implementada no frontend quebra a fonte da verdade |
| **Reprova** | segredos/supressões (núcleo) | regra do dono: zero segredo/PII em arquivo ou commit |
| **Reprova** | tamanho (≤400 linhas), complexidade (CC>20; >15 Python), tamanho-função (>120) — código novo | defaults do núcleo já ativos; ratchet: piora reprova |
| **Avisa** | Halstead volume/dificuldade, lizard timeout (falha aberta), imports especulativos | sinal, não parede |
| **Não medido (aviso aberto)** | fronteiras de imports **Python** | gate do núcleo cobre Dart/TS/JS — mitigado por regra de domínio + skill (seção 7) |
| **Não medido** | runners de `web`/`sim` antes do scaffolding | stack ausente = runner inerte, aviso com impacto |
| **Para depois** | cobertura mínima, audit de supply chain do `web`, tier completo em treino pesado | sem infra ainda; decidir no primeiro ciclo de entrega |

## 4. Skills de domínio a criar

1. **`dominio-pendulo`** — gatilho: edição em `sim/**`. Conteúdo rascunhado: modelo cart-pole (variáveis de estado, convenção de sinais, θ=0=equilíbrio upright), unidades SI, integradores disponíveis, interface `ControlPolicy` (assinatura, estado observável, horizonte), invariáveis físicas que testes devem respeitar, o que NUNCA mudar sem aprovação (`sim/fisica/**`, `contracts/**`).
2. **`contrato-trajetoria`** — gatilho: edição em `contracts/**` ou no export de trajetórias. Conteúdo: schema versionado da trajetória (campos, unidades, taxa de amostragem, metadados de cada política), regras de evolução de versão (aditivo = minor; breaking reprova), onde o núcleo grava e onde o web lê.
3. **`web-animacao`** — gatilho: edição em `web/**`. Conteúdo: loop de render Canvas 2D (60 fps, time-scaling), layout multi-pêndulo lado a lado comparando políticas, nada de física em TS (lê contrato), estados de playback, acessibilidade mínima.

Cada skill = 1 etapa própria, com conteúdo revisado pelo dono (Regra de ouro 4).

## 5. Overlay PROJETO.md (rascunho completo → Etapa E4)

```markdown
# PROJETO — pendulo-invertido

## Missão
Estudos de controle de pêndulo invertido comparando redes neurais e modelos clássicos
(PID/LQR/MPC) sob a mesma interface (`ControlPolicy`), com experimentos reprodutíveis
e frontend web com animação da simulação dos pêndulos.

## Restrições
- NUNCA secrets/PII/valores sensíveis em código, docs ou commit (`.env*` fora do git).
- `web/**` não implementa física: consome apenas `contracts/trajetoria.schema.json`.
- `sim/fisica/**` sem ML (só NumPy); `sim/controle/**` sem I/O.
- Mudanças em `sim/fisica/**` e `contracts/**` exigem aprovação do dono.
- Locale pt-BR; commits Conventional Commits; trunk em `main` (branches `feat/*`).

## Comandos canônicos (nomes de env apenas, nunca valores)
- Testes Python: `uv run --directory sim pytest -q`
- Frontend: `pnpm --dir web test` / `pnpm --dir web build` (quando existir)
- Gates: `node quality/run.mjs --tier rapido` (edição) · `--tier rotina` (conclusão)

## Domínios
física · controle (políticas) · treino (NN) · experimentos · contratos · web/animação
```

## 6. Etapas executáveis (ordem; 1 artefato por etapa; rapido verde entre elas)

| # | Artefato (1 mudança) | Gate que valida |
|---|---|---|
| E1 | `quality/test/profile.test.mjs` host-aware: teste 1 aceita perfil semeado do hospedeiro (nome/PROFILE_FILE dinâmicos + `PROFILE_ERRORS` vazio); teste 7 ganha `{ skip: SEM_EXEMPLO }` como os irmãos 4/5/6/8 | `node --test quality/test/profile.test.mjs` verde + `rapido` |
| E2 | `.gitignore`: remover paths legados do Exemplo SaaS (`functions/`, `ofluxo_site/`, `OCR_webscraper_crawler/`, `backend/`, `admin-web/`…) mantendo bloqueio de segredos (`.env*`) e artefatos; adicionar `__pycache__`, `.venv`, `web/dist` | `rapido` (guarda de segredos) |
| E3 | `quality/profile/pendulo-invertido.json` → perfil alvo da seção 2 (layers, runnerTs, boundaries, riskMatrix, gitflow, generatedGlobs, prompt) | `node --test quality/test/profile.test.mjs` + `sync-clinerules` + `rapido` |
| E4 | `.claude/PROJETO.md` com o rascunho da seção 5 | `sync-clinerules` (espelha 85) + `rapido` |
| E5 | `.claude/rules/arquitetura-sim.md` (politicasPuras + fisicaSemML como regras de domínio) | `sync-clinerules` + `rapido` |
| E6 | Skill `dominio-pendulo` (`.claude/skills/dominio-pendulo/SKILL.md`) | `rapido` + revisão do dono |
| E7 | Skill `contrato-trajetoria` | `rapido` + revisão do dono |
| E8 | Skill `web-animacao` | `rapido` + revisão do dono |
| E9 | `docs/VISAO.md` `[RASCUNHO — validar com o dono]` | `rapido` |
| E10 | `docs/ARQUITETURA.md` `[RASCUNHO]` (camadas, fluxo sim→contrato→web, reprodutibilidade) | `rapido` |
| E11 | `docs/GLOSSARIO.md` `[RASCUNHO]` (cart-pole, upright, ControlPolicy, trajetória, episódio…) | `rapido` |
| E12 | (opcional) `node quality/agents/graphify-build.mjs` — grafo offline p/ busca de código (só código, sem API) | `rapido` (graphify-out é ignorado pelo git) |
| E13 | Fechamento: status do plano → `CONCLUÍDO (data)` + `node quality/run.mjs --tier rotina` + `--relatorio` como foto final | `rotina` verde |

Cada etapa: editar → gate da linha → commit (`feat/onboarding: E<n> …`) na branch de trabalho `feat/onboarding-harness` (gitflow trunk). Nada fora da tabela sem perguntar o dono.

## 7. Pendências e bloqueios

| Pendência | Quem resolve | Impacto |
|---|---|---|
| Gate de fronteiras não mede imports Python (upstream) | upstream/núcleo (patch futuro, com aprovação) | regras Python ficam como skill/regra de domínio; aviso aberto |
| `risk.mjs` crasha se `riskMatrix.modifiers` ausente no perfil (violates fail-open; descoberto no 1º ciclo com diff real) — mitigado no hospedeiro com `modifiers` no perfil | upstream/núcleo (patch futuro, com aprovação) | `--risk`/tier com diff real crashava; agora com modifiers ok |
| `sync-clinerules` não espelha regras de domínio do hospedeiro (MIRRORS é lista fixa do núcleo; R2 cobre só overlay 85) — descoberto em E5 | upstream/núcleo (patch futuro, com aprovação) | `.claude/rules/arquitetura-sim.md` não chega ao Cline como arquivo; mitigado pelo overlay `85-projeto.md` + índice `80` (skills marcadas *(overlay)*) |
| `osv-scanner` ausente no hospedeiro | dono (opcional) | gate de supply chain fica "não medido" (falha aberta, aviso) |
| Scaffolding de produto (`sim/pyproject.toml`, `web/package.json`, deps `numpy`/`torch`) | primeiro ciclo de entrega (fora deste plano) | runners ficam inertes até lá |
| Backlog local (`quality/delivery/`) | primeiro ciclo de entrega | tracker `none` não exige credenciais |
| Cobertura mínima / treino remoto / custo | dono, quando surgir | registrados `a definir` |

## 8. Documentos pendentes (gerados como `[RASCUNHO]`)

1. Visão do produto → E9. 2. Arquitetura atual → E10 (nasce com o projeto). 3. Glossário → E11. 4. Política de dados → **N/A** (sem PII; pack `pii-br` como rede). 5. Contratos de API → nasce em `contracts/` no primeiro ciclo. 6. Definição de pronto → rascunho na seção 3 (gates rotina); formalizar no primeiro ciclo. 7. Inventário de infra/custos → N/A (local).


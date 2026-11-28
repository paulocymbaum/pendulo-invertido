<!-- GERADO por quality/agents/sync-clinerules.mjs a partir de .claude/PROJETO.md. Não edite aqui. -->

# PROJETO — pendulo-invertido

> Overlay do projeto (fonte viva). Espelhado para `.clinerules/85-projeto.md` pelo sync-clinerules.

## Missão

Estudos de **controle de pêndulo invertido** comparando **redes neurais e modelos clássicos**
(PID, LQR, MPC) sob a mesma interface (`ControlPolicy`), com experimentos reprodutíveis e
**frontend web com animação da simulação** dos pêndulos lado a lado. Arquitetura robusta:
física determinística, políticas puras, contrato JSON versionado entre núcleo e web.

## Restrições

- **NUNCA** secrets, credenciais, PII ou valores sensíveis em código, docs ou commit —
  `.env*` fica fora do git (`.env.example` é permitido); docs registram só NOMES de variáveis.
- `web/**` **não implementa física**: consome apenas `contracts/trajetoria.schema.json`
  (gate `rule.webSemFisica` reprova imports de `sim/`).
- `sim/fisica/**` **sem ML** (só NumPy); `sim/controle/**` **sem I/O** de disco/rede/UI.
- Mudanças em `sim/fisica/**` e `contracts/**` exigem aprovação do dono (risco ALTO na matriz).
- Locale pt-BR; Conventional Commits; trunk em `main` com branches `feat/*` (perfil gitflow).

## Comandos canônicos (nomes, nunca valores)

- **Bootstrap local único**: `node dev.mjs` (setup + gates + testes + sobe instâncias; `--setup-only` / `--stop`)
- Testes Python: `uv run --directory sim pytest -q`
- Frontend (quando existir): `pnpm --dir web test` · `pnpm --dir web build`
- Gates: `node quality/run.mjs --tier rapido` (a cada edição) · `--tier rotina` (ao concluir)
- Risco antes de tocar arquivo crítico: `node quality/run.mjs --risk`

## Domínios

`fisica` (dinâmica/integradores) · `controle` (políticas) · `treino` (NN/datasets) ·
`experimentos` (comparativos/métricas) · `contratos` (schema da trajetória) · `web` (animação)

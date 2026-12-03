# pendulo-invertido

Estudo de **controle de pêndulo invertido** comparando controladores sob a mesma planta, as mesmas
condições iniciais e as mesmas métricas — com física determinística, experimentos reprodutíveis e um
frontend que anima os pêndulos lado a lado para comparação visual imediata.

> **Pergunta frequente: onde estão as redes neurais?**
> **A REDE_NEURAL entrou no estudo** (ramo `feat/rede-neural-rl`): uma MLP `4→32→9` em NumPy
> puro, treinada por **aprendizado por reforço (DQN — sem rótulos, sem especialista)** para
> recuperar o pêndulo **a partir do pior caso do treino: a haste PERPENDICULAR (θ = π/2)** —
> regime onde o PID canônico diverge (θ final +5.95 rad). O aprendizado sem gradiente (GA)
> continua nos competidores `PID_EVOLUTIVO` e `PD_EVOLUTIVO`, e `MPC` segue planejado. No
> **DUPLO**, a REDE_NEURAL virou **neuroevolutiva** (MLP de força contínua, ES sobre os pesos):
> estável sob o impulso da visão e custo 2.25 na régua honesta — abaixo do PD (22.09). O DQN
> de degraus segue como achado do estudo (limitação registrada em `xfail`).
> Detalhes nas seções [ML](#aprendizado-de-máquina-ml) e [Próximos passos](#próximos-passos).

## Sumário

1. [Estado atual do estudo](#estado-atual-do-estudo)
2. [Como rodar](#como-rodar)
3. [Engenharia de Controle](#engenharia-de-controle)
4. [Aprendizado de Máquina (ML)](#aprendizado-de-máquina-ml)
5. [Engenharia de Dados](#engenharia-de-dados)
6. [Métricas e critérios do estudo](#métricas-e-critérios-do-estudo)
7. [Conceitos técnicos em destaque](#conceitos-técnicos-em-destaque)
8. [Resultados atuais](#resultados-atuais)
9. [Mapa do repositório](#mapa-do-repositório)
10. [Qualidade e gates](#qualidade-e-gates)
11. [Próximos passos](#próximos-passos)

## Estado atual do estudo

| Competidor | Tipo | Como chega no controle | Status |
|---|---|---|---|
| `SEM_CONTROLE` | referência | sem atuador — o comportamento que os outros evitam | ✅ implementado |
| `PID` | controle clássico | ganhos canônicos manuais (Kp=60, Ki=3, Kd=14, kx=0.2, kdx=0.4) | ✅ implementado |
| `PID_EVOLUTIVO` | ML (GA sem gradiente) | os **mesmos 5 ganhos do PID** evoluídos por algoritmo genético | ✅ implementado |
| `LQR` | controle ótimo clássico | ganho K da equação de Riccati (scipy `solve_continuous_are`), linearização numérica na upright | ✅ implementado (duplo) |
| `PD_EVOLUTIVO` | ML (GA sem gradiente) | 6 ganhos de feedback linear do pêndulo **duplo** evoluídos por GA, em 2 estágios | ✅ implementado |
| `REDE_NEURAL` | ML (rede + aprendizado por reforço) | MLP `4→32→9` (NumPy puro) treinada por **DQN** para recuperar da haste **perpendicular** (θ=π/2) | ✅ implementado (1 eixo) |
| `MPC` | controle preditivo | otimização com horizonte rolante | ⏳ planejado (enum do contrato já reserva o nome) |
| `REDE_NEURAL` | ML (rede neuroevolutiva) | MLP `6→32→1` de força **contínua** (NumPy puro); pesos evoluídos por **ES (1+λ)** na régua honesta do duplo, semente = PD embutido no regime linear | ✅ implementado (duplo) |

**Resumo honesto:** hoje o estudo compara **controle clássico vs. clássico + evolução de ganhos**.
O GA é a parte de ML (aprendizado sem gradiente, área de computação evolutiva). A comparação
**clássico vs. rede neural** — a meta declarada do projeto — é a próxima grande etapa.

## Como rodar

Requisitos: Node 22+, [uv](https://docs.astral.sh/uv/) (Python 3.12), pnpm.

```bash
# Bootstrap único: setup + gates + testes + sobe API (:8765) e frontend (:5173)
node dev.mjs

# Parar as instâncias subidas pelo dev.mjs
node dev.mjs --stop

# Testes por stack
uv run --directory sim pytest -q        # núcleo Python (29 testes)
pnpm --dir web test                     # frontend (26 testes vitest)

# Experimentos que (re)geram os artefatos publicados em web/public/
uv run --directory sim python -m experimentos.comparativo   # trajetórias PID/PID_EVOLUTIVO/SEM_CONTROLE
uv run --directory sim python -m treino.evolucao            # treino do PID + export da trajetória evoluída
uv run --directory sim python -m treino.evolucao_duplo      # treino GA do duplo (imprime as constantes)
uv run --directory sim python -m gravar_treino_duplo        # fases do treino do duplo para a animação
```

A porta `8765` já ocupada? `node dev.mjs --stop` encerra as instâncias gerenciadas.

## Engenharia de Controle

Tudo que sustenta a física e os controladores vive em `sim/fisica/` e `sim/controle/`, sem I/O de
disco, rede ou UI — política é função pura: `acao(observacao) → força`.

### A planta: cart-pole e cart-pole duplo

- **Cart-pole simples** (`fisica/dinamica.py`): carrinho de massa `M = 1.0 kg` no trilho + haste de
  massa `m = 0.1 kg`, comprimento `l = 0.5 m` (centro de massa no meio). Estado
  `[x, ẋ, θ, θ̇]`, com **θ = 0 na upright** (em pé) — o equilíbrio de interesse é **instável**:
  solto, a haste cai (`test_derivada_tem_estrutura_fisica` prova o sinal da dinâmica).
- **Cart-pole duplo** (`fisica/duplo.py`): duas hastes em série, a junta do carrinho **atuada** e a
  junta intermediária **passiva** (subatuado clássico de Underactuated Robotics). Estado de 6
  posições `[x, ẋ, θ1, θ̇1, θ2, θ̇2]`; atuador limitado a `F_MAX = 20 N`.
- **Atuador saturado** (poka-yoke físico): `limitar_forca` garante que nenhuma política — clássica
  ou evoluída — peça mais força do que o "motor" entrega (`±10 N` no simples, `±20 N` no duplo).
- **Validação por energia**: o duplo é validado pela **conservação de energia mecânica** sem força
  (`test_energia_conservada_sem_forca`): se `M(q)`, Coriolis `c(q, q̇)` e gravidade `g(q)` tivessem
  qualquer termo errado, a energia derivaria. A matriz de massa sai **exata** do caráter quadrático
  de `T(q, u)` e Coriolis por diferenças finitas — elimina erros de derivação manual.

### Integração determinística

- **Runge-Kutta 4** com `dt = 0.02 s` (50 Hz). Determinismo é requisito do estudo: mesma entrada →
  mesma trajetória bit a bit (`test_determinismo_*` nas duas dinâmicas). Reprodutibilidade começa
  no integrador, não no export.

### Os controladores

| Política | Arquivo | Como funciona |
|---|---|---|
| `SemControlePolicy` / `SemControleDuplo` | `controle/politicas.py`, `controle/lqr_duplo.py` | força sempre 0 — baseline da queda |
| `PidPolicy` | `controle/politicas.py` | **PID em cascata**: malha externa de posição gera referência de inclinação `θ_ref` (saturada em ±0.35 rad); malha interna de PID rastreia a referência |
| `LqrDuploPolicy` | `controle/lqr_duplo.py` | **LQR**: `u = −K·estado`; `A` e `B` saem do **jacobiano numérico** da própria EOM não-linear na upright (consistência por construção com a física) e `K` da equação algébrica de Riccati contínua |
| `PD_EVOLUTIVO` | `treino/evolucao_duplo.py` | mesma forma fechada `u = −K·estado`, com `K` **evoluído por GA** (ver seção ML) |

**Anti-windup do PID** (`politicas.py`): em queda longa o erro é grande por muito tempo e o termo
integral acumularia sem limite (windup), contaminando a recuperação e o custo do treino. O integral
é **saturado em ±F_MAX/Ki** — a contribuição `Ki·I` nunca excede o próprio atuador. Alternativas
(clamping condicional e back-calculation de Åström) foram implementadas e descartadas por sondagem:
o clamping deixava residual fora do critério do estudo e o back-calculation guardava o integral na
fronteira e desestabilizava a recuperação pós-queda. O mecanismo escolhido é guardado por teste
(`test_pid_antwindup_integral_limitado_ao_atuador`).

### Interface única: `ControlPolicy`

```python
class ControlPolicy(ABC):
    nome = "BASE"
    @abstractmethod
    def reset(self): ...                 # zera estado interno (início de episódio)
    @abstractmethod
    def acao(self, estado): ...          # observação → força (N)
```

Todo competidor — do PID manual a uma futura `REDE_NEURAL` — implementa esta interface e roda no
mesmo `rodar_episodio`. A troca de política não muda uma linha de física ou de experimento.

## Aprendizado de Máquina (ML)

### O que há hoje: aprendizado evolutivo sem gradiente

O GA (`treino/genetico.py`, implementação **única** — exigida por gate de duplicação) é uma busca
de caixa-preta: não existe gradiente, derivada, rede ou backprop. O **custo do episódio é a função
fitness** (menor é melhor) e cada indivíduo é um **vetor de ganhos de controlador**.

Operadores clássicos, todos determinísticos por seed:

| Operador | Implementação | Conceito |
|---|---|---|
| população inicial | semente de referência + indivíduos `uniform(lo, hi)` | o ponto de partida do estudo entra na população |
| seleção | **torneio** de 3 sem reposição | pressão seletiva sem elitismo global |
| cruzamento | **uniforme** (50% por gene) | mistura de pais |
| mutação | **gaussiana** por gene, σ proporcional à faixa | exploração local proporcional à escala de cada gene |
| sobrevivência | **elitismo** (2 melhores copiados) | o melhor custo por geração nunca piora — monótono |

Dois guard-rails de ML honesto vieram do code review e viraram lei do treino:

1. **Limites honestos de genes** (`LIMITES_DUPLO`): o treino original tinha 3 dos 6 genes
   saturados nos limites da caixa de busca (kθ1=−400, kθ2=500, kθ2d=120) — o ótimo real estava
   fora da caixa e o comparativo GA×LQR ficava **viciado contra o GA**. Os tetos foram
   recalibrados usando o ganho do LQR como régua (±1000/±2500/±600) e o teste
   `test_pd_evoluido_nao_satura_nos_limites` garante que nenhum gene volta a colar na borda.
2. **Custo multi-episódio** (`treino/evolucao.py`): otimizar só a perturbação estática (0.2 rad)
   evolui ganhos "frouxos" que não recuperam o impulso de 1.5 m/s que a visão ao vivo aplica —
   regressão observada e corrigida. O fitness é a **média de dois episódios**: estática + impulso
   (a condição real de uso). Distribuição de condições iniciais no fitness = robustez.

### Os dois treinos canônicos

**PID (1 eixo)** — `treino/evolucao.py`: semente = ganhos canônicos manuais; genes = os 5 ganhos;
`pop 14, 18 gerações, seed 42`. Resultado registrado como constante `MELHOR_EVOLUIDO` com
**guard-rail**: o teste re-executa o GA e exige os mesmos ganhos (`test_melhor_evoluido_…`). Custo
**26.08 → 1.47**.

**Duplo (2 estágios)** — `treino/evolucao_duplo.py`: semente = PD **com sinal de kθ1 invertido**
(deliberadamente ruim: o GA precisa aprender sinais e magnitudes, custo 14547.92).
Estágio 1 (pop 10, 10 gerações, seed 42) → melhor com custo 23.85; **o melhor do estágio 1 semeia o
estágio 2** (pop 12, 25 gerações, seed 7, σ=0.088 escolhido por sondagem — melhor custo sem gene
saturado) → custo final **7.56**. O `gravar_treino_duplo.py` re-simula os 3 marcos (semente,
estágio 1, estágio 2) para a animação "como o GA aprendeu".

### Aprendizado por reforço com rede neural (Double-DQN) — o pior caso do estudo

O pior caso pedido: a haste partindo **PERPENDICULAR** (θ = π/2, horizontal, parada). Nesse regime
o PID canônico **diverge** (θ final +5.95 rad, carrinho a 113 m), o `SEM_CONTROLE` cai e o LQR não
vale (só lineariza perto da upright) — é exatamente onde a rede neural entra.

- **Política** (`controle/rede.py`): MLP `4→32→9` que pontua **9 degraus de força** (−10…+10 N);
  a ação é o degrau de maior valor Q. Observação normalizada; pesos chegam por parâmetro.
- **Algoritmo** (`treino/reforco.py`): **Double-DQN** — replay buffer (20k), rede-alvo sincronizada,
  ε-greedy com decaimento 1.0→0.05, backprop do MSE **derivado à mão** (sem autograd/framework).
  No alvo, a ação é **escolhida pela rede online e avaliada pela rede-alvo** — a correção de
  superestimação do Double-DQN foi o que tirou a oscilação da política gulosa.
- **Recompensa densa**: distância da upright em forma de cosseno `(1 − cos θ)/2` + esforço +
  velocidade + **bônus de permanência** (+2 por passo com |θ| < 0.15 — ensina a CHEGAR **e**
  PERMANECER).
- **Curriculum**: θ inicial cresce de 0.2 rad até π/2 nos primeiros 70% dos episódios (aprender
  swing-up direto de π/2 divergiu: REINFORCE explodiu e o DQN ingênuo oscilou ~2000).
- **Checkpoint do melhor = ROBUSTO por construção**: o custo avaliado é a **média em 5 cenários**
  (θ ∈ π/2 ± {0, 0.1, 0.2} rad), não só o estado exato — otimizar só π/2 exato produzia checkpoint
  frágil (a política oscilava ~400–4600 para estados vizinhos). O estudo publica o checkpoint de
  menor custo robusto (`treino/pesos_rede_canonica.json`, JSON v2 com seed e histórico), não o último.
- **Treina até a estabilidade**: o treino termina quando o checkpoint do melhor **estagna**
  (25 iterações sem melhora de custo) **e** a política publicada cumpre o critério de estabilidade:
  segura **todos os 9 cenários de avaliação** (perpendicular ± perturbações de θ e velocidade
  angular) terminando em pé (|θ| < 0.25 rad) sem tornado (|θ| nunca passa de 2π) —
  `treino/dqn_base.py` (`_convergiu`, `estavel_em_cenarios`), guardado por teste. O orçamento
  (700 episódios) é só o teto.
- **Resultado**: custo médio robusto **1801 → 62** (29×); **parou por estabilidade em 381
  episódios** do teto de 700 — a política segurou os 9 cenários de avaliação, não só o estado
  exato. Guard-rails: recuperação da perpendicular testada + determinismo do treino.
- **Honestidade comparativa**: a REDE_NEURAL resolve um regime que os clássicos do estudo não
  resolvem (perpendicular); nos regimes que os clássicos resolvem (estática 0.2 rad), o PID/LQR
  continuam melhores e mais simples. É exatamente o tipo de conclusão que o estudo existe para
  produzir — não para inflar a rede.

### REDE_NEURAL no DUPLO: neuroevolução com força CONTÍNUA

O mesmo DQN no pêndulo **duplo** não alcançou os clássicos: com 9 degraus de 2,5 N o controle
fino perto da upright é impossível (o menor degrau já é um chute) e o argmax de Q oscila entre
episódios — 5+ treinos/~7 mil episódios, zero políticas estáveis (limitação registrada como
`xfail strict` em `testes/test_reforco_duplo.py`; o checkpoint DQN segue no repo como **achado
do estudo**, com o checkpoint JSON honestamente marcando `parou_por_estabilidade: false`).

A correção troca a CLASSE do algoritmo, não o conceito (a REDE_NEURAL do comparativo ao vivo
continua sendo uma rede neural):

- **Política** (`controle/rede.py`): MLP `6→32→1` de força **contínua** — a saída única já é
  newtons (`F_MAX·tanh(·)`), sem degraus: o gargalo nº 1 do DQN desaparece.
- **Treino** (`treino/evolucao_rede_duplo.py`): **ES (1+λ)** com σ decaindo 8×
  (`genetico.evoluir_es` — mesma implementação única do GA do estudo, sem gradiente) sobre os
  **257 pesos**, na régua honesta do estudo (`avaliar_politica_duplo`: perturbação padrão +
  **impulso da visão NO MEIO da corrida**, passo 100 — o fluxo real do usuário) + penalidade de
  margem contra gene colado. Duas iterações registradas: o GA vanilla com cruzamento uniforme
  estagnou em custo 238 (cruzamento destrói estrutura em alta dimensão) e, na régua que só
  chutava na PARTIDA, o ES publicou política saturada (~20 N) que explodia com o chute no
  meio do episódio (θ2 = 23.7 rad, carrinho a 250 m) — a régua agora avalia o cenário REAL e
  a caixa de w2 foi aberta (±24) depois do gate pegar gene colado em 12.0.
- **Semente honesta (warm start)**: a rede parte com o `PD_EVOLUIDO_DUPLO` **embutido nos
  pesos** — no regime linear da tanh, `w1[i,j]·w2[j]` distribuídos em 32 unidades reproduzem
  `u = −K·s` (custo de régua 22.06 ≈ o PD 22.09, com o erro O(z³) da tanh). O ES aprende
  correções não-lineares a partir dela; o elitismo garante nunca piorar. Warm start é
  inicialização (como o curriculum do DQN), não especialista em runtime — o comparativo segue
  maçã com maçã.
- **Resultado**: custo na régua honesta **22.06 (semente) → 2.25** — a REDE_NEURAL **superou
  o PD_EVOLUTIVO (22.09)** na MESMA régua: as correções não-lineares da rede caem abaixo de
  qualquer controlador linear. Estável na partida E com o chute do usuário no meio da corrida
  (prova via HTTP real no servidor: termina θ = 0.000, carrinho parado) — guardado por gates
  (`testes/test_evolucao_rede_duplo.py`: estabilização, impulsos na partida E no meio, genes
  com margem, custo canônico batendo a régua, reprodução bit a bit do treino curto).
- **Visual** — diagrama da MLP publicada com os pesos reais:
  [docs/imagens/rede_neural_duplo.png](docs/imagens/rede_neural_duplo.png).
- **Vídeo de divulgação** (P·PI·PD·PID + os 3 modelos do estudo, voice-over pt-BR,
  1920×1080): doc e instruções de regeneração em
  [docs/divulgacao/video-pid-duplo.md](docs/divulgacao/video-pid-duplo.md).

### O que NÃO é ML aqui (para não inflar o estudo)

- **LQR** é controle ótimo **analítico**: a equação de Riccati tem solução direta — não há treino.
- **Anti-windup, saturações e poka-yokes** são engenharia de controle, não aprendizado.
- **Sem frameworks de deep learning**: a REDE_NEURAL e o DQN rodam em **NumPy puro** (backprop à
  mão, ~50 linhas); PyTorch segue fora das dependências de propósito — o estudo mede o conceito,
  não a biblioteca.

### Treinos canônicos e reprodução

```bash
uv run --directory sim python -m treino.reforco   # DQN da REDE_NEURAL (imprime o checkpoint)
```

O checkpoint canônico é `sim/treino/pesos_rede_canonica.json`; os testes garantem que a política
publicada recupera da perpendicular e que o treino é determinístico por seed.

## Engenharia de Dados

O produto de dados deste estudo é o **pipeline determinístico núcleo → JSON → frontend**:

### Contrato versionado núcleo ↔ web

- `contracts/trajetoria.schema.json` (JSON Schema draft-07, **versão 1**): `schema`, `versao`,
  `meta {politica, seed, dt, integrador, descricao}` e `passos[{t, x, theta, forca}]` — com enum
  fechado de políticas (`SEM_CONTROLE`, `PID`, `PID_EVOLUTIVO`, `LQR`, `MPC`, `REDE_NEURAL`) e
  `additionalProperties: false`. Evolução **aditiva** (campo novo = minor); remover campo ou mudar
  unidade é breaking e exige nova versão.
- O frontend **valida cada JSON antes de animar** (`web/src/contrato.ts`): dado fora do contrato
  gera mensagem clara na barra de status — "nunca animação silenciosamente errada". A regra
  `webSemFisica` (gate) proíbe o frontend de implementar física: ele consome e valida o contrato.
- Os formatos dos experimentos ao vivo (`estado_ao_vivo`, `estado_duplo_comparativo`,
  `trajetoria_duplo_gravada`, `treino`) são informais por enquanto — padronizá-los com schemas é
  pendência documentada.

### Reprodutibilidade como dado

- Cada trajetória exportada carrega no `meta`: **seed, dt, integrador e versão do contrato**.
  As políticas atuais são determinísticas (a seed é metadado de reprodutibilidade e compatibilidade
  com métodos estocásticos futuros).
- Os números publicados no estudo são **constantes com guard-rail**: `MELHOR_EVOLUIDO`,
  `PD_EVOLUIDO_DUPLO`, `ESTAGIO1_EVOLUIDO_DUPLO`, `HISTORICO_CANONICO_PID`, `TREINO_HISTORICO_DUPLO`
  e os custos de referência são re-executados pelos testes — se alguém mudar física, integrador ou
  fitness sem re-treinar, o teste quebra.
- Re-gravar os artefatos é um comando por script (seção Como rodar); `web/public/` é servido como
  estático pelo Vite — **sem backend para o modo gravado**.

### API ao vivo (streaming de estado)

- `sim/servidor/ao_vivo.py` (stdlib only, `ThreadingHTTPServer` na porta 8765): dois relógios de
  parede independentes (2 eixos desacoplados + comparativo do duplo), **mesmo esquema de deadline
  com catch-up limitado** para o `t` acompanhar o tempo real, e `try/except` por passo — uma
  exceção numérica registra e segue, nunca congela a simulação em silêncio.
- Estado compartilhado sob `threading.Lock`; snapshots arredondados (4 casas) para payload leve;
  `/api/treino` em **cache por processo** (payload determinístico — não recomputa 400 passos de
  RK4 com diferenças finitas a cada GET).
- Endpoints: `GET /api/estado`, `GET /api/duplo/estado`, `GET /api/treino`;
  `POST /api/perturbacao`, `/api/reiniciar`, `/api/duplo/perturbacao`, `/api/duplo/reiniciar`.
- No frontend, o polling é **serializado** (`usePollEstado`): se a resposta anterior não chegou,
  a próxima não dispara — resposta antiga nunca sobrescreve estado novo.

### Precisão e formatação

- Export arredonda para 4–6 casas (payload compacto, erro de arredondamento ≪ erro de integração);
  formatação pt-BR no cliente (`fmt` com vírgula decimal, guard para NaN/∞).
- Frontend nítido em telas HiDPI (resolução interna = CSS × fator do `devicePixelRatio`).

## Métricas e critérios do estudo

O **custo do episódio** (menor é melhor) agrega quatro termos:

| Termo | Peso | O que mede |
|---|---|---|
| `100 × \|θ\|` final | alto | erro angular no fim do horizonte |
| `10 × \|θ\|` médio | médio | erro angular acumulado |
| `\|força\|` médio | médio | **esforço de controle** (energia do atuador) |
| `5 × \|x\|` final | baixo | deslocamento residual do carrinho |
| `+50` se queda | penalidade | `\|θ\| > 1 rad` em qualquer instante |

Critérios de aceitação usados nos testes: no comparativo gravado, `|θ| < 0.05 rad` em 5 s; na visão
ao vivo, recuperação de impulso de 1.5 m/s com `|θ| < 0.15 rad` e carrinho contido.

## Conceitos técnicos em destaque

Leitura de **data science**: os conceitos que este projeto demonstra na prática, cada um ancorado
na implementação que o comprova. Funciona como índice de estudo — o fio condutor do repositório é
**conceito → código → teste → número canônico**: nenhum conceito fica só na teoria, cada um tem
implementação, guard-rail em teste e resultado publicado na régua do estudo.

### Desenho do experimento e dados

| Conceito | Onde está | O que o projeto demonstra |
|---|---|---|
| Experimento controlado | `ESTADO0` e `rodar_episodio` (`experimentos/comparativo.py`) | mesma planta, mesma condição inicial, mesmo horizonte e mesmas métricas para toda política — a comparação isola o efeito do controlador, não o do ambiente |
| Interface única de política | `ControlPolicy` (`controle/politicas.py`) | todo competidor — do PID manual à MLP — implementa `acao(estado) → força`; trocar o modelo não muda uma linha de física nem de métrica (padrão de benchmark de ML) |
| Baseline de ablação | `SemControlePolicy` | o grupo "sem tratamento": sem ele, não há referência do que cada política de fato evita |
| Proveniência no dado | `meta {seed, dt, integrador, versão}` do contrato | cada artefato carrega a receita de reprodução de si mesmo; JSON Schema fechado (`additionalProperties: false`) com evolução aditiva versionada |
| Número canônico como regressão | `MELHOR_EVOLUIDO` e guard-rails em testes | resultado publicado sem teste de re-execução apodrece: mudar física ou fitness sem re-treinar quebra o teste |

### Treino: aprendizado por reforço e otimização evolutiva

| Conceito | Onde está | O que o projeto demonstra |
|---|---|---|
| Experience replay (DQN) | `treinar_replay` (`treino/dqn_base.py`) | buffer FIFO que quebra a correlação temporal do episódio e reaproveita transições em batches |
| Rede-alvo + Double-DQN | `treinar_replay` | alvo estável para o bootstrap de Bellman; a rede **online escolhe** a ação e a **alvo avalia** — a correção da superestimação de Q que tirava a oscilação da política gulosa |
| ε-greedy com decaimento | `iteracao_dqn` (1.0 → 0.05 nos primeiros 60% dos episódios) | agenda exploração → exploitação explícita e determinística pela seed |
| Backprop derivado à mão | `gradiente_q` (`controle/rede.py`) | gradiente do MSE em NumPy puro, sem autograd — transparência total da matemática do treino |
| Normalização de observação | `ESCALAS_1_EIXO` / `ESCALAS_DUPLO` | cada grandeza na sua escala típica (rad, m/s…) — condicionamento do SGD por componente |
| Recompensa densa com shaping | `(1 − cos θ)/2` + esforço + velocidade + bônus de permanência (`treino/reforco.py`) | sinal denso onde o sucesso esparso não ensina; o bônus ensina a chegar **e** permanecer na upright |
| Curriculum learning | `estado0_fn` (θ inicial: 0.2 rad → π/2 nos primeiros 70% dos episódios) | dificuldade progressiva: aprender direto de π/2 divergiu (REINFORCE explodiu, DQN ingênuo oscilou ~2000) |
| GA clássico completo | `evoluir` (`treino/genetico.py`) | torneio de 3, cruzamento uniforme, mutação gaussiana σ ∝ faixa do gene, elitismo monótono (o melhor custo nunca piora entre gerações) |
| Fitness multi-episódio | `treino/evolucao.py` (estática + impulso) | otimizar a média de uma distribuição de condições iniciais = robustez, não memorização de um cenário |
| Limites honestos de busca | `LIMITES_DUPLO` + `test_pd_evoluido_nao_satura_nos_limites` | gene colado na borda da caixa de busca = ótimo real fora dela; recalibragem usando o ganho do LQR como régua (patologia clássica de otimização com restrição de caixa) |
| ES(1+λ) para alta dimensão | `evoluir_es` (σ decai 8×: `σ·2^(−3g/G)`) | em 257 pesos, o cruzamento uniforme destrói estrutura aprendida; a estratégia de evolução refina por passos gaussianos que encolhem ao longo do treino |
| Warm start por codificação de função | PD embutido nos pesos (`treino/evolucao_rede_duplo.py`) | no regime linear da tanh, `w1[i,j]·w2[j]` em 32 unidades reproduz `u = −K·s` — inicialização que codifica um controlador conhecido; o ES aprende só as correções não-lineares (inicialização ≠ especialista em runtime) |
| Ação discreta vs. contínua | 9 degraus (`ACOES_DISCRETAS`) → `f_max·tanh(·)` | a resolução da ação como limitação estrutural do DQN (degrau de 2,5 N já é um chute no controle fino) e a correção pela saída contínua |

### Avaliação, física e honestidade científica

| Conceito | Onde está | O que o projeto demonstra |
|---|---|---|
| Seleção robusta de checkpoint | `custo_medio_cenarios` (média em 5 cenários θ ± perturbação) | validar sobre uma **distribuição** de estados, não sobre o ponto exato de treino — checkpoint "robusto por construção", contra overfitting ao cenário único |
| Early stopping com critério de negócio | `_convergiu` (paciência + estabilidade em TODOS os cenários de avaliação) | o orçamento (700 episódios) é teto, não meta: o treino termina quando o melhor estagna **e** a política publicada cumpre o critério físico do estudo |
| Custo multi-termo do episódio | `custo_episodio` (`treino/dqn_base.py`) | erro final (peso alto) + erro médio + esforço do atuador + deslocamento + penalidade de queda (+50): desempenho × energia × segurança num escalar único |
| Integrador determinístico | Runge-Kutta 4 (`fisica/dinamica.py`) | reprodutibilidade bit a bit começa no integrador, não no export |
| Invariante físico como oráculo de teste | `test_energia_conservada_sem_forca` | a conservação de energia mecânica valida a EOM inteira (M, Coriolis, gravidade) sem precisar de referência externa |
| Linearização numérica consistente | jacobiano da própria EOM (`controle/lqr_duplo.py`) | o LQR lineariza a física não-linear de verdade, na upright — sem modelo linear "paralelo" que dessincroniza da planta |
| Honestidade de resultado | `xfail strict` (`testes/test_reforco_duplo.py`), `parou_por_estabilidade: false` no checkpoint | limitação conhecida fica registrada em teste; achado ≠ produto; conclusão que não infla a rede ("nos regimes que os clássicos resolvem, o PID/LQR continuam melhores") |

## Resultados atuais

Condições: física determinística, mesmos episódios para todos, horizonte 5 s (1 eixo) e 8 s (duplo).

**PID (1 eixo)** — treino multi-episódio com anti-windup, 18 gerações:

| Controlador | Custo do episódio (menor é melhor) |
|---|---|
| semente canônica (manual) | 26.08 |
| **PID_EVOLUTIVO (GA)** | **1.47** |

Critérios do melhor evoluído: θ final estático 0.002 rad · θ após queda longa sem reset 0.014 rad ·
θ após impulso de 1.5 m/s 0.003 rad.

**Duplo (2 hastes)** — GA em 2 estágios partindo de PD com sinal invertido:

| Fase | Gerações | Custo | Esforço médio |
|---|---|---|---|
| antes (semente invertida) | 0 | 14547.92 | 19.66 N |
| estágio 1 | 1–10 | 23.85 | 17.73 N (quase saturado) |
| **estágio 2 (final)** | 11–35 | **7.56** | **2.11 N** |

O estágio 2 parte do melhor do estágio 1 e o refinamento aparece claramente no **esforço**: mesma
haste em pé, **8× menos atuador**. Nenhum gene do resultado final está colado no limite da caixa de
busca (testado) e o LQR do duplo — que não treina — continua disponível como régua analítica no
painel comparativo.

**REDE_NEURAL no DUPLO (aprendizado por reforço)** — Double-DQN com entrada de 6 posições, curriculum até
θ1 = θ2 = π/2, checkpoint do melhor: custo ROBUSTO (média nos cenários θ1 = π/2 ± desvios) **619.97** contra
**5170.28** do SEM_CONTROLE nos mesmos cenários (~8× melhor, queda evitada, sem tornado). A **estabilização
completa do duplo por RL segue aberta** — nos regimes padrão, o GA (PD_EVOLUTIVO) e o LQR continuam os
melhores.

**REDE_NEURAL (aprendizado por reforço)** — DQN a partir da haste **perpendicular** (θ=π/2),
700 episódios, curriculum, checkpoint do melhor:

| Controlador | Custo na perpendicular (menor é melhor) | θ final |
|---|---|---|
| PID canônico | diverge | **+5.95 rad** (carrinho a 113 m) |
| **REDE_NEURAL (Double-DQN)** | **61.57** (inicial: 1801.14, média robusta) | **0.04 rad** |

A rede resolve um regime que nenhum controlador clássico do estudo resolve.

**REDE_NEURAL no DUPLO** — mesmo Double-DQN com entrada de 6 posições e curriculum até
θ1 = θ2 = π/2 (600 episódios): o melhor checkpoint fica em **619.97** de custo robusto —
queda evitada, sem tornado, e **~8× melhor que o SEM_CONTROLE nos mesmos cenários** (5170.28
medidos) — mas **não estabiliza em pé** ainda (`parou_por_estabilidade: false`; estabilização
completa do duplo por RL segue como experimento aberto; o GA do estudo segura o duplo na
perturbação padrão).

## Mapa do repositório

```text
sim/                          Núcleo Python (NumPy + SciPy), imports absolutos por pacote
  fisica/dinamica.py          EOM do cart-pole + RK4 + saturação do atuador
  fisica/duplo.py             EOM do duplo (M/c/g por construção) + energia (validação)
  controle/politicas.py       ControlPolicy + PID cascata com anti-windup + SEM_CONTROLE
  controle/lqr_duplo.py       Linearização numérica + Riccati + políticas do duplo
  treino/genetico.py          GA genérico único (torneio/uniforme/gaussiana/elitismo)
  treino/evolucao.py          GA do PID + constantes canônicas com guard-rail
  treino/evolucao_duplo.py    GA do duplo (2 estágios) + limites calibrados
  experimentos/comparativo.py Episódio padrão + export do contrato
  servidor/ao_vivo.py         API local (threads, deadline, cache do /api/treino)
  gravar_treino_duplo.py      Fases reais do treino para a animação
  testes/                     pytest: física (energia/determinismo), políticas, GA, servidor
contracts/
  trajetoria.schema.json      Contrato v1 núcleo → web (JSON Schema draft-07)
web/                          Frontend React 19 + Vite + Canvas 2D (sem libs de gráfico)
  src/contrato.ts             Validação do contrato no cliente (mensagem clara no erro)
  src/app/visoes/             4 visões: gravado · 2 eixos · duplo ao vivo · treino
  src/app/componentes/        Resumo (colunas), PainelGanhos (tabelas), Leitura (chips),
                              BadgeStatus, GraficoBarras, GraficoTreinamento
  src/app/hooks/              usePollEstado (poll serializado), useCanvasHiDPI, useArrastoImpulso
  src/contrato.test.ts        Testes do contrato (aceita o correto, rejeita o quebrado)
  public/trajetorias/         Artefatos do contrato consumidos pela visão gravada
  public/trajetorias-duplo/   Fases do treino do duplo (animação)
quality/                      Motor de gates determinístico (tamanho, complexidade, duplicação…)
dev.mjs                       Bootstrap único (setup + gates + testes + instâncias)
docs/                         ARQUITETURA · GLOSSARIO · VISAO · harness
```

## Qualidade e gates

Motor determinístico (`node quality/run.mjs`) com níveis **rápido** (a cada edição, via hook),
**rotina** (ao concluir) e **completo** (risco alto). Gates medem tamanho de arquivo/função,
complexidade ciclomática e Halstead, duplicação estrutural, fronteiras de arquitetura (o frontend
não implementa física; `sim/fisica` sem ML; `sim/controle` sem I/O), supressões de lint e mais.
Mensagem do motor, dos hooks e dos testes em pt-BR. Nunca contorne um gate com supressão —
conserte a causa.

## Próximos passos

1. **REDE_NEURAL no DUPLO**: o DQN provou o conceito no 1 eixo (perpendicular); o mesmo treino com
   curriculum para o duplo é o próximo experimento (aqui o GA já garante o estágio final).
2. **MPC**: controlador preditivo com horizonte rolante sobre a EOM não-linear.
3. **Schemas para os formatos informais** (estado ao vivo, duplo, treino) — hoje só `trajetoria`
   tem JSON Schema.
4. **Métricas do glossário ainda não instrumentadas**: tempo de assentamento, overshoot e RMS de θ
   como colunas próprias do comparativo.
5. **Swing-up completo**: energizar o pêndulo de θ=π até a upright (a REDE_NEURAL já cobre até a
   perpendicular; o pendurado é o próximo regime).

---

Licença e uso: repositório de estudo pessoal, sem produção, sem PII e sem segredos (regra do
projeto). Convenções de termos em `docs/GLOSSARIO.md`; visão completa em `docs/VISAO.md`;
arquitetura em `docs/ARQUITETURA.md`.





# Pêndulo invertido como bancada de IA: algoritmos genéticos, DQN e neuroevolução na mesma planta

*Na FEI, no fim da Engenharia de Automação e Controle, a atividade clássica era estabilizar um pêndulo invertido com um PID sintonizado na mão — e a régua era o olho do professor. Este post é sobre o que aquela atividade vira quando ganha aprendizado de máquina: os mesmos carrinho e haste, agora como bancada para **treinamento evolutivo de modelos** e **redes neurais por aprendizado por reforço**, com testes e números canônicos guardando cada claim. Detalhes completos no [README](../README.md).*

## A bancada: mesma planta, mesma régua, interface única

Todo estudo de IA sério começa por um desenho de experimento. Aqui: física determinística em Runge-Kutta 4 (mesma entrada → mesma trajetória bit a bit), custo do episódio com pesos definidos (erro final + erro médio + esforço do atuador + deslocamento + penalidade de queda), e uma interface única — `acao(estado) → força` — que todo competidor implementa, do PID manual à rede neural. A comparação isola o efeito do modelo: muda a política, não muda uma linha de física nem de métrica.

## Treinamento evolutivo: GA sem gradiente nos ganhos do controlador

A primeira pergunta de IA do estudo: **dá para substituir a sintonia manual por otimização?** A resposta usa um algoritmo genético clássico completo, sem gradiente — seleção por torneio de 3, cruzamento uniforme, mutação gaussiana, elitismo monótono (o melhor custo nunca piora entre gerações). O gene é o vetor de ganhos do controlador; a fitness é o custo do episódio.

No pêndulo simples, partindo dos ganhos manuais canônicos como semente: custo **26,08 → 1,47** em 18 gerações.

Duas lições de aprendizado por otimização viraram guard-rail de teste:

- **Busca com caixa honesta** — na primeira versão do treino do duplo, 3 dos 6 genes saturaram nos limites da caixa: o ótimo real estava fora dela e o comparativo ficava viciado. Os tetos foram recalibrados usando o ganho do LQR como régua, com teste garantindo que nenhum gene volta a colar na borda.
- **Fitness multi-episódio** — otimizar só a perturbação estática evoluiu ganhos "frouxos", que não recuperavam o impulso de 1,5 m/s da visão ao vivo. A fitness virou a média de dois episódios (estática + impulso): otimizar a média de uma distribuição de condições iniciais é robustez, não memorização.

No pêndulo **duplo**, o GA partiu de uma semente deliberadamente ruim — PD com o sinal de kθ1 invertido, custo 14.547,92 — para aprender **sinais e magnitudes do zero**. Em dois estágios de treino: 23,85 → **7,56**, com o esforço médio do atuador caindo de 19,66 N (quase saturado) para 2,11 N — a mesma haste em pé com 8× menos motor.

## Redes neurais por aprendizado por reforço: DQN no pior caso do estudo

Tem um regime onde o PID do estudo diverge: a haste partindo **perpendicular** (θ = π/2) — θ final +5,95 rad, carrinho a 113 metros. O LQR não se aplica lá (só lineariza perto da upright). É o pior caso que define o problema de RL.

A política é uma **MLP 4→32→9 em NumPy puro** que pontua 9 degraus de força; a ação é o degrau de maior valor Q. O treino é **Double-DQN** implementado do zero:

- **Experience replay** (buffer FIFO de 20 mil transições) para quebrar a correlação temporal do episódio;
- **Rede-alvo** com a correção de superestimação do Double-DQN — a rede online escolhe a ação, a alvo avalia; foi isso que tirou a oscilação da política gulosa;
- **Backprop do MSE derivado à mão**, sem autograd — transparência total da matemática do treino;
- **Recompensa densa com shaping**: (1 − cos θ)/2 + esforço + velocidade + bônus de permanência — ensina a *chegar* e a *permanecer*;
- **Curriculum learning**: θ inicial cresce de 0,2 rad até π/2 nos primeiros 70% dos episódios (aprender direto de π/2 divergiu).

O checkpoint publicado não é o último: é o de menor **custo robusto**, médio sobre 5 cenários (π/2 ± perturbações) — validação sobre uma distribuição de estados, não sobre o ponto exato de treino. Resultado: custo **1.801 → 62** (29×), θ final 0,04 rad, com o treino parado por critério de estabilidade (381 episódios de um teto de 700). A rede resolve um regime que nenhum controlador clássico do estudo resolve.

## Neuroevolução: a mesma rede, ação contínua, no pêndulo duplo

No **duplo**, o mesmo DQN falhou: com 9 degraus de 2,5 N, o menor degrau já é um chute perto da upright, e o argmax de Q oscila entre episódios — 5+ treinos, ~7 mil episódios, zero políticas estáveis. A limitação ficou registrada como **xfail strict**: achado de pesquisa ≠ produto.

A correção trocou a classe do algoritmo mantendo o conceito: MLP **6→32→1 de força contínua** (a saída já é newtons: F_MAX·tanh(·)) treinada por **neuroevolução** — ES(1+λ) com σ decaindo 8× sobre os 257 pesos, sem gradiente, avaliado na régua honesta com o impulso da visão **no meio da corrida**. Por que ES e não cruzamento? Porque em 257 pesos o cruzamento uniforme destrói estrutura aprendida — a estratégia de evolução refina por passos gaussianos que encolhem ao longo do treino.

O detalhe de engenharia que mais gosto: o **warm start por codificação de função**. A rede parte com o PD_EVOLUTIVO embutido nos pesos — no regime linear da tanh, os produtos w1[i,j]·w2[j] reproduzem u = −K·s exatamente (custo 22,06 ≈ o PD, 22,09). O ES aprende só as correções não-lineares a partir dela; o elitismo garante nunca piorar. Resultado: **2,25** — abaixo de qualquer controlador linear do estudo, estável na partida e com o chute do usuário no meio da corrida (prova via HTTP real no servidor: termina em θ = 0,000, carrinho parado).

E a régua também aprendeu com uma regressão registrada: sob o critério antigo (impulso só na partida), uma política saturada (~20 N) foi publicada e **explodia** com o chute no meio do episódio — θ2 = 23,7 rad, carrinho a 250 metros. A régua agora avalia o cenário real, com penalidade de margem contra genes colados no limite da caixa.

## O segundo experimento: o Omni-Harness

Este projeto também foi o **caso de teste** do [Omni-Harness](https://github.com/paulocymbaum/omni-harness): um **agentic SDLC framework completamente agnóstico de stack e IDE**, com validações determinísticas — nascido dentro de um monorepo SaaS real e extraído como infraestrutura neutra (Node 22, zero dependências).

A tese é **poka-yoke para código gerado por IA** (conceito do Sistema Toyota de Produção): gates determinísticos bloqueiam o defeito na etapa em que ele nasce — veredito é placa de pare, nunca aviso para ignorar — e o erro volta ao modelo como contexto de correção da próxima iteração. Determinístico, não vibes: o mesmo defeito, a mesma detecção, toda vez.

O pêndulo exerceu o agnosticismo de verdade: uma stack **Python (uv) no núcleo** e outra **TypeScript (pnpm) no frontend**, dois **hosts de agente** (Claude Code e Cline — a mesma política entregue por dois transportes diferentes), e os mesmos gates medindo a cada edição tamanho e complexidade (ciclomática + Halstead), duplicação estrutural e **fronteiras de arquitetura como validação** — o frontend não implementa física, `fisica` não importa ML, `controle` não faz I/O. Três tiers de execução (rápido a cada edição, rotina na entrega, completo em risco alto); ferramenta ausente no host = aviso aberto com impacto e ação, nunca falha silenciosa.

## Honestidade comparativa

O estudo não infla a rede: **LQR é controle ótimo analítico** (Riccati tem solução direta — não é ML); anti-windup e poka-yokes são engenharia de controle; nos regimes que os clássicos resolvem, **PID e LQR continuam melhores e mais simples** — a rede vale no regime que eles não resolvem. A limitação do DQN no duplo fica registrada em **xfail strict**, com o checkpoint marcando honestamente `parou_por_estabilidade: false`. E zero frameworks de deep learning: rede, DQN e ES rodam em NumPy puro — PyTorch está fora de propósito, o estudo mede o conceito, não a biblioteca.

## Fechando

A atividade da FEI pedia um PID sintonizado na mão e aceitava o olho como régua. A mesma planta hoje roda **GA clássico, Double-DQN e neuroevolução ES(1+λ)** sob a interface de política única, com física validada por energia, contrato versionado entre núcleo e frontend, gates determinísticos e números canônicos re-executados pelos testes. O conceito → código → teste → número é o fio condutor: nenhum resultado fica só na promessa. E, de quebra, o estudo validou o **Omni-Harness** num segundo domínio: o mesmo harness que sustentou este projeto instala em qualquer stack e qualquer IDE com `omni-harness init`.

Quer reproduzir? `node dev.mjs` sobe física, API, testes e frontend num comando; os treinos canônicos são um comando por script (`treino.evolucao`, `treino.reforco`, `treino.evolucao_duplo`, `treino.evolucao_rede_duplo`).

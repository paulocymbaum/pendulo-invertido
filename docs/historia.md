# Uma volta pela memória: da primeira turma de Automação e Controle da FEI ao pêndulo com GenAI

*Ensaio pessoal — a história por trás deste repositório. Detalhes técnicos do estudo estão no
[README](../README.md) e na [VISÃO](VISAO.md); este texto é sobre o caminho que levou até aqui.*

## A primeira turma

Formei-me na FEI, em São Bernardo do Campo, na **primeira turma de Engenharia de Automação e
Controle**. Estar numa turma pioneira tinha um sabor que só quem viveu algo assim conhece: o
curso era novo, a grade era experimento, e a sensação era de inaugurar algo junto com a
faculdade — não apenas estudar automação, mas ser parte da fundação dela. Do outro lado do muro,
o ABC paulista pulsava indústria: fábricas, linhas de montagem, servos de verdade. Automatizar
não era abstração de sala de aula; era a paisagem da cidade.

## A IA daquela época

"Inteligência artificial", nos anos em que estudei, significava outra coisa do que significa
hoje — e eu aprendi muito dela. Aprendemos **lógica fuzzy**: conjuntos nebulosos, variáveis
linguísticas, o controle fuzzy como promessa de máquinas que raciocinam em graus de verdade.
Aprendemos **algoritmos genéticos**: populações, seleção por torneio, cruzamento, mutação,
elitismo — a metáfora evolutiva virando máquina de otimização. E aprendemos **redes neurais
rasas**: MLPs com backprop derivado no caderno, treinadas por épocas em PCs de laboratório que
roncavam a noite inteira. Tudo isso sobre o alicerce clássico que nenhuma grade nos deixa
esquecer: resposta ao degrau, lugar das raízes, espaço de estados, PID sintonizado na mão, LQR
e a equação de Riccati.

Meu projeto favorito era também o mais clássico deles: **construir sistemas de controle para
atuadores** — comandar um motor que move um carrinho e manter uma haste instável em pé. O
pêndulo invertido. O urso de laboratório de toda disciplina de controle: instável por natureza,
implacável com ganho mal sintonizado, generoso com quem entende a malha.

## A vida deu voltas

Depois de formado, passei temporadas fora do mercado — por razões que são minhas: ciclos duros
da economia, recolocação difícil, prioridades de família, caminhos que o currículo não previa.
Quem já ficou fora sabe a sensação: o mundo técnico anda depressa e assombra a dúvida se o que
você um dia soube ainda vale algo. Os livros ficaram. A certeza, não.

## A volta — com novos poderes

Anos depois, as duas pontas da minha história se encontraram: a **IA generativa** virou minha
dup de programação, e eu decidi refazer — direito, desta vez — o projeto favorito da faculdade.
Reconstruí o pêndulo invertido com tudo que a GenAI me ajuda a construir: física determinística,
contratos versionados entre núcleo e frontend, gates de qualidade que medem complexidade e
duplicação a cada edição, testes que guardam cada número publicado.

E a descoberta que me emocionou: **os conceitos não venceram**. O algoritmo genético que treina
os ganhos do PID neste repositório usa os mesmos operadores que estudei na FEI — torneio de 3,
cruzamento uniforme, mutação gaussiana, elitismo. A rede neural do estudo é uma MLP `4→32→9`
em NumPy puro, com backprop derivado à mão — do tamanho exato das redes que desenhei no caderno.
O pêndulo é o mesmo: carrinho, haste, atuador saturado (nenhuma política pede mais força do que
o motor entrega — poka-yoke de engenharia de controle, não de software).

O que mudou foi o treino da rede e a ferramenta. O treino: **aprendizado por reforço**
(Double-DQN, replay buffer, rede-alvo, curriculum até a haste perpendicular) — a IA de hoje,
que a daquela época só apontava. A ferramenta: parear com um LLM, que escreve comigo os testes,
propondo o experimento e revisando o gate antes de eu rodar. Um projeto que na faculdade tomava
um semestre de um grupo inteiro agora toma semanas de uma pessoa com uma dup incansável.

## O pêndulo como metáfora

Este estudo tem um detalhe que virou o meu favorito: o pior caso é a haste **perpendicular**
(θ = π/2, completamente deitada). Nesse regime o PID canônico diverge — a haste cai, o carrinho
foge, o controle clássico desiste. A vida, às vezes, deita a gente exatamente assim.

A rede neural treinada por reforço recupera de lá: parte da horizontal e termina em pé, com
custo **62** onde antes era **1801** — um regime que nenhum controlador clássico do estudo
resolve. Há curriculum suficiente para aprender por etapas, recompensa suficiente para chegar
**e** permanecer, e checkpoint suficiente para publicar só o que é robusto.

Fui a haste deitada por alguns anos. Voltei em pé. E este repositório é o episódio do
checkpoint: o melhor que encontrei, validado em cenários, publicado com a seed.

---

*De volta ao trilho. — o autor*

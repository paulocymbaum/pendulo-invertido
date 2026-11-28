# Regra de domínio — arquitetura de simulação (sim/ ↔ web/)

> Aplicada em edições de `sim/**`, `web/**` e `contracts/**`. Fronteiras de imports Python
> ainda não são medidas pelo gate do núcleo (só Dart/TS/JS): estas regras são obrigação do
> agente e da revisão — violação aqui é defeito de arquitetura, não estilo.

## Regras

1. **`politicasPuras`** — código em `sim/controle/**` é PURA computação sobre a interface
   `ControlPolicy`: sem I/O de disco/rede, sem `input()/print()` de fluxo, sem UI, sem
   relógio de parede (`datetime.now()`) como fonte de dinâmica. Dados entram por parâmetro;
   seed é explícita. Persistência e orquestração vivem em `sim/experimentos/**`.
2. **`fisicaSemML`** — `sim/fisica/**` importa apenas bibliotecas numéricas (NumPy/std lib).
   Nada de `torch`/sklearn na física: ela precisa ser determinística, diferenciável por
   análise e barata de testar. Redes neurais moram em `sim/treino/**` e entram no controle
   como qualquer outra `ControlPolicy`.
3. **`webSemFisica`** (também gate ativo para TS) — `web/src/**` não importa `sim/**` e não
   implementa dinâmica em TypeScript. O frontend toca a trajetória gerada pelo núcleo,
   validada contra `contracts/trajetoria.schema.json`.
4. **`contratoEstavel`** — `contracts/**` evolui de forma aditiva (nova campo opcional = ok);
   remover/renomear campo ou mudar semântica de unidades é breaking e exige nova versão do
   schema + aprovação do dono (risco ALTO).
5. **Unidades e sinais** — SI em todo o núcleo (m, s, N, rad); θ=0 é equilíbrio upright;
   gravidade positiva para baixo. Qualquer exceção fica documentada no local do desvio.

## Por quê

Física determinística + políticas puras tornam cada modelo comparável sob o mesmo horizonte
e a mesma seed; o contrato JSON é a única fronteira entre núcleo e animação — é o que mantém
a comparação honesta e o frontend simples.

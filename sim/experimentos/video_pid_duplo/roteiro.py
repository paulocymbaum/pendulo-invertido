"""Roteiro do vídeo (pt-BR, formato horizontal 16:9): cenas com layout e políticas.

Cada cena diz: `layout` ("estudo" = 3 modelos do estudo em linha; "classicos" =
grade 2×2 da família P·PI·PD·PID) e `politicas` (quais painéis aparecem). As
durações NÃO são fixas — saem da duração real do áudio por cena (`gerar.py`).
O texto é o que a física REAL da simulação mostra (P e PI caem; PD e PID seguem;
LQR/PD_EVOLUTIVO/REDE_NEURAL aguentam o chute do usuário).
"""

CORES = {
    "P": "#e74c3c",
    "PI": "#e67e22",
    "PD": "#3b82f6",
    "PID": "#8b5cf6",
    "LQR · Riccati": "#38bdf8",
    "PD_EVOLUTIVO · GA": "#f59e0b",
    "REDE_NEURAL · MLP": "#2ecc71",
}

CENAS = [
    {
        "layout": "estudo",
        "politicas": ["LQR · Riccati", "PD_EVOLUTIVO · GA", "REDE_NEURAL · MLP"],
        "voz": (
            "Este é o pêndulo duplo: duas hastes invertidas acopladas — o benchmark que "
            "quebra controladores. Três abordagens de engenharia e ciência de dados, na mesma física."
        ),
        "legenda": "Pêndulo duplo · mesmo chute para todos",
    },
    {
        "layout": "classicos",
        "politicas": ["P", "PI", "PD", "PID"],
        "voz": (
            "Antes, o clássico em trinta segundos. P reage ao erro agora: sem freio, cai. "
            "PI soma o erro acumulado: chega atrasado, cai. PD antecipa pela velocidade do "
            "erro: freia e segura. PID junta os três: presente, passado e futuro."
        ),
        "legenda": "Sem o termo derivativo, o duplo cai — régua de queda ±1 rad",
    },
    {
        "layout": "estudo",
        "politicas": ["LQR · Riccati", "PD_EVOLUTIVO · GA", "REDE_NEURAL · MLP"],
        "voz": (
            "Agora, o desafio real. Primeiro, o modelo com transformadas: o LQR lineariza "
            "a física e resolve a equação de Riccati — álgebra de matrizes que minimiza erro "
            "e energia de uma vez. Sem treino: a resposta é analítica."
        ),
        "legenda": "LQR — equação de Riccati: solução analítica, zero treino",
    },
    {
        "layout": "estudo",
        "politicas": ["LQR · Riccati", "PD_EVOLUTIVO · GA", "REDE_NEURAL · MLP"],
        "voz": (
            "Segundo, o modelo evolutivo: nada de fórmula fechada. Um algoritmo genético "
            "evolui populações de ganhos por gerações — busca estocástica de ciência de "
            "dados, com elitismo e penalidade para genes colados nos limites."
        ),
        "legenda": "PD_EVOLUTIVO — algoritmo genético na régua honesta",
    },
    {
        "layout": "estudo",
        "politicas": ["LQR · Riccati", "PD_EVOLUTIVO · GA", "REDE_NEURAL · MLP"],
        "voz": (
            "Terceiro, a rede neural: MLP de força contínua com 257 pesos, evoluída na mesma "
            "régua. Onde o linear para, a rede aprende as correções não-lineares — custo 2.25 contra 22."
        ),
        "legenda": "REDE_NEURAL — 257 pesos, força contínua",
    },
    {
        "layout": "estudo",
        "politicas": ["LQR · Riccati", "PD_EVOLUTIVO · GA", "REDE_NEURAL · MLP"],
        "voz": (
            "Chute de dois metros por segundo no meio da corrida: os três reerguem o duplo. "
            "Curva em pé é controle de verdade. Física, treinos e gates no repositório."
        ),
        "legenda": "⚡ impulso 2 m/s — recuperação ao vivo",
    },
    {
        "layout": "resumo",
        "politicas": ["LQR · Riccati", "PD_EVOLUTIVO · GA", "REDE_NEURAL · MLP"],
        "voz": (
            "E os números do treino? Na régua honesta, com o chute no meio da corrida: "
            "o PD evolutivo fez 22.09. A rede neural partiu dele, embutido nos pesos, em "
            "22.06 — e o ES fechou em 2.25: quase dez vezes menos esforço que a própria "
            "semente, quase alcançando o LQR analítico. Segue a parte dois!"
        ),
        "legenda": "Régua honesta · menor é melhor · chute de 2 m/s no meio da corrida",
    },
]


"""Roteiro do vídeo (pt-BR): cada cena tem o texto do voice-over e a cor do painel.

As durações NÃO são fixas aqui — saem da duração real do áudio gerado por cena
(`gerar.py`), para o vídeo casar com a narração. O texto é o que a física REAL da
simulação mostra (P e PI caem; PD segura; PID zera o erro final).
"""

CORES = {
    "P": "#e74c3c",
    "PI": "#e67e22",
    "PD": "#3498db",
    "PID": "#2ecc71",
}

CENAS = [
    {
        "voz": (
            "Um pêndulo duplo. Quatro controladores clássicos rodando ao mesmo tempo. "
            "E um chutão no meio da corrida. Quem sobrevive?"
        ),
        "legenda": "P · PI · PD · PID no pêndulo duplo",
    },
    {
        "voz": (
            "O P é só proporcional: empurra na força do erro agora. Sem freio, "
            "a haste oscila cada vez mais... e o P perde o pêndulo."
        ),
        "legenda": "P — reage ao erro agora, sem freio",
    },
    {
        "voz": (
            "O PI soma o erro acumulado no tempo. Ótimo para zerar o erro final, "
            "mas o integrador atrasa a resposta: no duplo, também cai."
        ),
        "legenda": "PI — com memória do erro",
    },
    {
        "voz": (
            "O PD antecipa: olha a velocidade do erro e freia na hora certa. "
            "Esse amortecedor é o que faltava — o duplo fica em pé."
        ),
        "legenda": "PD — antecipa pela velocidade do erro",
    },
    {
        "voz": (
            "O PID junta os três: presente, passado e futuro. O erro final vai a "
            "praticamente zero. É o controlador mais usado da indústria."
        ),
        "legenda": "PID — presente + passado + futuro",
    },
    {
        "voz": (
            "E o chutão no meio? O PID reergue o duplo e segura o carrinho. "
            "Na parte dois: LQR e rede neural no mesmo desafio. Segue o canal!"
        ),
        "legenda": "Chute no meio da corrida — quem reergue?",
    },
]

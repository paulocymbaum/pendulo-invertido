"""Descarte: estagio 2 do treino do duplo (continua do melhor com sigma maior)."""

import numpy as np

from treino.evolucao_duplo import avaliar_duplo, evoluir_duplo

MELHOR_ESTAGIO1 = [13.45, 3.06, 206.43, 31.43, -255.45, 120.0]
config = {
    "pop": 12,
    "geracoes": 25,
    "seed": 7,
    "sigma": 0.22,
    "elite": 2,
    "semente": MELHOR_ESTAGIO1,
}
melhor, historico = evoluir_duplo(config, verboso=True)
print("melhor estagio2 :", np.round(melhor, 2).tolist())
print("custo estagio2  :", round(avaliar_duplo(melhor), 2))
print("historico       :", np.round(historico, 2).tolist())
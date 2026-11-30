"""Mecânica comum do DQN (replay + SGD + rede-alvo) compartilhada pelos treinos.

O aprendizado por reforço com rede neural do estudo usa a mesma mecânica nos
dois pêndulos (1 eixo e duplo): o que muda por planta é a física, a recompensa,
a condição inicial do curriculum e o ∇Q (escalas de normalização) — injetados
por `gradiente_fn` e pelos parâmetros abaixo. Sem autograd: backprop do MSE à mão
em `controle.rede.gradiente_q`.
"""

import json
from pathlib import Path

import numpy as np

from controle.rede import ACOES_DISCRETAS, gradiente_q, init_pesos, q_valores


def _atualizar_melhor(custo, historico, q_online, melhor, melhor_custo, estavel_ok=True):
    """Registra o custo no histórico; devolve (melhor_custo, melhorou). Atualiza o
    checkpoint do melhor em `melhor` — com `exigir_estavel`, SÓ quando a política
    cumpre estavel_fn (nunca publicar "melhor" que sacrifica um cenário)."""
    historico.append(round(custo, 4))
    if not estavel_ok or (melhor_custo is not None and custo >= melhor_custo):
        return melhor_custo, False
    copiar_para_alvo(q_online, melhor)
    return custo, True


def carregar_checkpoint(caminho):
    """Lê o checkpoint JSON do melhor e devolve (pesos, custo_inicial, custo_melhor)."""
    checkpoint = json.loads(Path(caminho).read_text(encoding="utf-8"))
    pesos = {chave: np.array(valor, dtype=float) for chave, valor in checkpoint["pesos"].items()}
    return pesos, checkpoint["custo_inicial"], checkpoint["custo_melhor"]


def custo_episodio(thetas_finais, soma_theta, soma_forca, total, desloc_final):
    """Custo do episódio no formato do estudo (menor é melhor).

    100·|θ| por haste + 10·θ médio + esforço do atuador + 5·|x|final.
    `thetas_finais` aceita 1 haste (cart-pole) ou mais (duplo) — mesmo peso.
    A penalidade de queda (+50) fica por conta do chamador (sabem o critério).
    """
    custo = sum(100.0 * abs(float(t)) for t in thetas_finais)
    custo += 10.0 * (soma_theta / total)
    custo += soma_forca / total
    custo += 5.0 * abs(float(desloc_final))
    return custo


def rodar_metricas_perpendicular(acao_fn, estado0, total, passo_fn, thetas_fn, queda_fn):
    """Roda um episódio determinístico da perpendicular e devolve as métricas de custo.

    (estado_final, soma_theta, soma_forca, caiu) — `acao_fn`/`passo_fn`/`thetas_fn`/
    `queda_fn` são injetados por planta (1 eixo × duplo diferem em física e ângulos).
    """
    estado = np.array(estado0)
    soma_theta = 0.0
    soma_forca = 0.0
    caiu = False
    for _ in range(total):
        forca = acao_fn(estado)
        soma_theta += sum(thetas_fn(estado))
        soma_forca += abs(forca)
        estado = passo_fn(estado, forca)
        if queda_fn(estado):
            caiu = True
    return estado, soma_theta, soma_forca, caiu


def custo_na_perpendicular(politica, estado0, total, passo_fn, thetas_fn, queda_fn):
    """Custo guloso de uma política REDE_NEURAL na perpendicular (+50 de queda).

    `thetas_fn(estado)` devolve a LISTA de ângulos que entram no custo (1 no
    cart-pole, 2 no duplo); `queda_fn(estado)` define a queda por planta.
    """
    estado, soma_theta, soma_forca, caiu = rodar_metricas_perpendicular(
        politica.acao,
        estado0,
        total,
        passo_fn,
        thetas_fn,
        queda_fn,
    )
    custo = custo_episodio(thetas_fn(estado), soma_theta, soma_forca, total, estado[0])
    if caiu:
        custo += 50.0
    return custo


def custo_medio_cenarios(politica, plano):
    """Custo guloso MÉDIO da política sobre os cenários do plano (robustez, menor é melhor).

    Otimizar só o estado exato da perpendicular produz checkpoint frágil (a
    política oscila para estados vizinhos); a média sobre perturbações torna o
    "melhor" robusto por construção. `plano` = (cenarios, total, passo_fn,
    thetas_fn, queda_fn).
    """
    cenarios, total, passo_fn, thetas_fn, queda_fn = plano
    custos = [custo_na_perpendicular(politica, cenario, total, passo_fn, thetas_fn, queda_fn) for cenario in cenarios]
    return sum(custos) / len(custos)


def estavel_em_cenarios(politica, plano, ok_fn):
    """Estabilidade REAL: True somente se a política segura TODOS os cenários do
    plano (sem disparar queda_fn e ok_fn(estado_final) em cada um).

    `thetas_fn` do plano não entra no critério (só no custo).
    """
    cenarios, total, passo_fn, _, queda_fn = plano
    return all(
        sem_queda_e_em_pe(politica.acao, (cenario, total, passo_fn), queda_fn, ok_fn)
        for cenario in cenarios
    )


def aplicar_gradiente(pesos, gradiente, taxa):
    """SGD simples: pesos ← pesos − taxa × gradiente (por chave)."""
    for chave in pesos:
        pesos[chave] = pesos[chave] - taxa * gradiente[chave]


def copiar_para_alvo(q_online, q_alvo):
    """Copia os pesos da rede online para a rede-alvo (estabilidade do DQN)."""
    for chave in q_alvo:
        q_alvo[chave] = q_online[chave].copy()


def treinar_replay(q_online, q_alvo, buffer, config, gradiente_fn):
    """Um batch de replay: minimiza (Q(s,a) − alvo)² por backprop à mão.

    `config` = {taxa, gamma, tam_batch, rng, escalas}; `gradiente_fn(estado,
    acao_idx)` devolve ∂Q_a/∂pesos (com as MESMAS escalas). O buffer guarda
    transições (s, a_idx, r, s1, terminal); o alvo é r + γ·max Q_alvo(s')
    (só r quando terminal).
    """
    rng = config["rng"]
    escalas = config["escalas"]
    indices = rng.integers(0, len(buffer), size=config["tam_batch"])
    for i in indices:
        estado, a_idx, recompensa_passo, seguinte, terminal = buffer[int(i)]
        if terminal:
            futuro = 0.0
        else:
            # Double-DQN: a ONLINE escolhe a ação, a ALVO avalia — reduz a
            # superestimação que deixa a política gulosa oscilando entre episódios.
            melhor_a = int(np.argmax(q_valores(seguinte, q_online, escalas)))
            futuro = config["gamma"] * float(q_valores(seguinte, q_alvo, escalas)[melhor_a])
        erro = float(q_valores(estado, q_online, escalas)[a_idx]) - (recompensa_passo + futuro)
        aplicar_gradiente(q_online, gradiente_fn(estado, a_idx), config["taxa"] * erro)


def episodio_epsilon_greedy(q_online, rng, epsilon, passos_total, estado0, passo_fn, escalas, recompensa_fn, corte_fn):
    """Coleta um episódio ε-greedy com corte por planta (terminal).

    ORDEM do RNG preservada (contrato dos checkpoints canônicos): ε-sorteio,
    escolha da ação e recompensa seguem a mesma sequência dos treinos originais.
    """
    estado = np.array(estado0, dtype=float)
    transicoes = []
    for _ in range(passos_total):
        if rng.random() < epsilon:
            a_idx = int(rng.integers(len(ACOES_DISCRETAS)))
        else:
            a_idx = int(np.argmax(q_valores(estado, q_online, escalas)))
        forca = float(ACOES_DISCRETAS[a_idx])
        seguinte = passo_fn(estado, forca)
        terminal = corte_fn(seguinte)
        transicoes.append((estado.copy(), a_idx, recompensa_fn(estado, forca), seguinte, terminal))
        estado = seguinte
        if terminal:
            break
    return transicoes


def iteracao_dqn(fase, q_online, q_alvo, buffer, rng, config):
    """Um episódio do DQN: ε-greedy decaindo + FIFO do replay + batches de replay.

    `config` injeta por planta: {epsilon_inicial, epsilon_final, estado0_fn,
    passos_episodio, passo_fn, escalas, recompensa_fn, corte_fn, tam_replay,
    min_replay, gamma, taxa, tam_batch, passos_replay_por_episodio}.
    Trabalha por MUTAÇÃO no buffer (o FIFO é do chamador).
    """
    episodio, episodios = fase
    razao = min(1.0, episodio / (0.6 * episodios))
    epsilon = config["epsilon_inicial"] + (config["epsilon_final"] - config["epsilon_inicial"]) * razao
    estado0 = config["estado0_fn"](episodio, episodios, rng)
    transicoes = episodio_epsilon_greedy(
        q_online,
        rng,
        epsilon,
        config["passos_episodio"],
        estado0,
        config["passo_fn"],
        config["escalas"],
        config["recompensa_fn"],
        config["corte_fn"],
    )
    buffer.extend(transicoes)
    if len(buffer) > config["tam_replay"]:
        del buffer[: len(buffer) - config["tam_replay"]]
    if len(buffer) >= config["min_replay"]:
        config_replay = {**config, "tam_batch": config["tam_batch"], "rng": rng}

        def gradiente_fn(estado, a_idx):
            return gradiente_q(estado, pesos=q_online, acao_idx=a_idx, escalas=config["escalas"])

        for _ in range(config["passos_replay_por_episodio"]):
            treinar_replay(q_online, q_alvo, buffer, config_replay, gradiente_fn)
    return len(transicoes)


def _convergiu(estavel_fn, paciencia, melhor, estaveis_consecutivos):
    """True quando o melhor estagna por `paciencia` iterações E a política publicada cumpre estavel_fn."""
    if estavel_fn is None or estaveis_consecutivos < paciencia:
        return False
    return bool(estavel_fn(melhor))


def _iniciar_redes(rng, config):
    """(q_online, q_alvo, melhor): fine-tune parte de config['pesos_iniciais'] (se dado);
    senão inicializa pela seed. q_alvo/melhor começam como cópia de q_online."""
    if config.get("pesos_iniciais") is not None:
        q_online = {chave: np.array(valor, dtype=float) for chave, valor in config["pesos_iniciais"].items()}
    else:
        q_online = init_pesos(rng, tam_entrada=config["tam_entrada"])
    q_alvo = init_pesos(rng, tam_entrada=config["tam_entrada"])
    copiar_para_alvo(q_online, q_alvo)
    melhor = init_pesos(rng, tam_entrada=config["tam_entrada"])
    copiar_para_alvo(q_online, melhor)
    return q_online, q_alvo, melhor


def sem_queda_e_em_pe(acao_fn, episodio, queda_fn, ok_fn):
    """Avalia estabilidade no formato do estudo: True se a política (acao_fn) segura o
    episódio SEM disparar queda_fn e ok_fn(estado_final) no fim.

    `episodio` = (estado0, passos, passo_fn) — o cenário de avaliação.
    """
    estado0, passos, passo_fn = episodio
    estado, _, _, caiu = rodar_metricas_perpendicular(acao_fn, estado0, passos, passo_fn, lambda e: [0.0], queda_fn)
    return (not caiu) and ok_fn(estado)


def treinar_dqn(config, seed, episodios, custo_fn, verboso=False):
    """Loop completo do DQN: devolve (melhor_pesos, historico, custo_do_melhor, custo_inicial, parou_por_estabilidade).

    A política gulosa OSCILA entre episódios; o estudo publica o CHECKPOINT DO
    MELHOR custo (`custo_fn(q_online)` — menor é melhor), não o último — cópia
    completa, determinística pela seed. ORDEM do RNG = contrato dos checkpoints.

    TREINA ATÉ A ESTABILIDADE: com config["estavel_fn"] injetada (critério do
    estudo — ex.: termina em pé sem tornado), o treino TERMINA quando o
    CHECKPOINT DO MELHOR estagna por config["paciencia_estabilidade"] iterações
    (sem melhora de custo) E a política publicada cumpre estavel_fn — o modelo
    está estável: mais treino não melhora e o checkpoint é seguro. O orçamento
    `episodios` é o teto; sem estavel_fn, roda o orçamento cheio.
    """
    rng = np.random.default_rng(seed)
    q_online, q_alvo, melhor = _iniciar_redes(rng, config)
    estavel_fn = config.get("estavel_fn")
    paciencia_estabilidade = config.get("paciencia_estabilidade", 10)
    melhor_custo = None
    buffer = []
    historico = []
    custo_inicial = None
    passos_totais = 0
    estaveis_consecutivos = 0
    parou_por_estabilidade = False
    for episodio in range(episodios):
        fase = (episodio, episodios)
        passos_totais += iteracao_dqn(fase, q_online, q_alvo, buffer, rng, config)
        if passos_totais % config["sync_alvo"] < config["passos_episodio"]:
            copiar_para_alvo(q_online, q_alvo)
        custo = custo_fn(q_online)
        if custo_inicial is None:
            custo_inicial = custo
        estavel_ok = True
        if config.get("exigir_estavel") and estavel_fn is not None:
            estavel_ok = bool(estavel_fn(q_online))
        melhor_custo, melhorou = _atualizar_melhor(custo, historico, q_online, melhor, melhor_custo, estavel_ok)
        estaveis_consecutivos = 0 if melhorou else estaveis_consecutivos + 1
        if _convergiu(estavel_fn, paciencia_estabilidade, melhor, estaveis_consecutivos):
            parou_por_estabilidade = True
            break
        if verboso and (episodio % 25 == 0 or episodio == episodios - 1):
            custo_exib = "     —" if melhor_custo is None else f"{melhor_custo:9.2f}"
            print(f"  episodio {episodio + 1:03d}/{episodios} · melhor {custo_exib} · estaveis {estaveis_consecutivos}")
    return melhor, historico, melhor_custo, custo_inicial, parou_por_estabilidade
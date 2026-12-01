"""NEUROEVOLUÇÃO do DUPLO: GA sobre os pesos da MLP de força contínua.

A REDE_NEURAL do comparativo ao vivo. Por que não o Double-DQN (treino/
reforco_duplo.py): os 9 degraus de 2,5 N tornam o controle fino impossível perto
da upright (o menor degrau já é um chute) e o argmax de Q oscila entre episódios
— 5+ treinos/~7 mil episódios, zero políticas estáveis (xfail em
test_reforco_duplo registra a limitação; o DQN segue no repo como ACHADO).

Aqui a MESMA arquitetura (MLP 6→32→1 em NumPy) vira política DIRETA: a saída
única é a força já em newtons (tanh × f_max) e o TREINO é estratégia de evolução
ES (1+λ) com σ decaindo (`genetico.evoluir_es` — implementação única, sem
gradiente) na RÉGUA HONESTA do estudo (`evolucao_duplo.avaliar_politica_duplo`:
perturbação padrão + impulso 2 m/s — o teto que a visão aplica) + penalidade de
margem contra gene colado no limite.

SEMENTE HONESTA (warm start documentado): a rede parte com o PD_EVOLUIDO_DUPLO
embutido nos pesos — no regime linear da tanh, `w1[i,j]·w2[j]` distribuídos em
32 unidades reproduzem u = −K·s EXATAMENTE (custo de régua ~20, igual ao PD).
O ES aprende correções NÃO lineares a partir dela e o elitismo garante nunca
piorar. O comparativo segue maçã com maçã: mesma interface, mesma régua; o
warm start é inicialização (como o curriculum do DQN), não especialista em
runtime. Determinístico por seed. Física intocada (fronteira: física sem ML);
sem I/O no treino além do print do `main`.
"""

import numpy as np

from controle.rede import (
    ESCALAS_DUPLO,
    RedeNeuralContiguaDuploPolicy,
    achatar_pesos,
    restaurar_pesos,
)
from fisica.duplo import DT, F_MAX, HORIZONTE, limitar_forca, passo_rk4
from treino import genetico
from treino.evolucao_duplo import (
    ESTADO_INICIAL_DUPLO,
    PD_EVOLUIDO_DUPLO,
    avaliar_politica_duplo,
    estado_impulso_duplo,
)

TAM_ENTRADA_REDE = 6
TAM_OCULTA_REDE = 32
# Limites POR BLOCO de pesos: w1 pequeno (regime linear da tanh), w2 maior para o
# feedback efetivo Σ_j w1[i,j]·w2[j] alcançar as magnitudes dos ganhos do PD.
LIMITES_BLOCOS_REDE = {
    "w1": (-1.5, 1.5),
    "b1": (-0.3, 0.3),
    # w2 com folga REAL: na caixa ±12 o ES colou um gene em 12.0 exato (a política
    # quer amplitude de feedback) — caixa apertada vicia o comparativo (gate pega).
    "w2": (-24.0, 24.0),
    "b2": (-3.0, 3.0),
}
# Amplitude de w2 na semente PD-embed (ver semente_rede): margem (24−10)/48 = 29%.
C_SEMENTE = 10.0


def tamanho_vetor_rede():
    """Nº de genes = nº de pesos da MLP contínua (6→32→1: 192+32+32+1)."""
    pesos = {
        "w1": np.zeros((TAM_ENTRADA_REDE, TAM_OCULTA_REDE)),
        "b1": np.zeros(TAM_OCULTA_REDE),
        "w2": np.zeros((TAM_OCULTA_REDE, 1)),
        "b2": np.zeros(1),
    }
    return int(achatar_pesos(pesos).size)


def limites_rede():
    """Faixa por gene, de acordo com o BLOCO do peso (w1/b1/w2/b2)."""
    faixas = LIMITES_BLOCOS_REDE
    return (
        [faixas["w1"]] * (TAM_ENTRADA_REDE * TAM_OCULTA_REDE)
        + [faixas["b1"]] * TAM_OCULTA_REDE
        + [faixas["w2"]] * TAM_OCULTA_REDE
        + [faixas["b2"]] * 1
    )


def semente_rede():
    """PD_EVOLUIDO embutido na MLP — o regime linear da tanh (z pequeno ⇒ tanh≈id)
    reproduz u = −K·s EXATAMENTE: u = F_MAX·Σ_j w2[j]·(Σ_i w1[i,j]·s_i/esc_i), então
    com w2[j] = C_SEMENTE e w1[i,j] = −k_i·esc_i/(F_MAX·J·C_SEMENTE) o feedback
    efetivo é −K para qualquer s. A rede COMEÇA controlando como o PD_EVOLUTIVO
    (custo de régua ~20) e o ES aprende correções NÃO lineares — elitismo garante
    nunca piorar da semente. Determinística (sem RNG)."""
    n_w1 = TAM_ENTRADA_REDE * TAM_OCULTA_REDE
    w1 = np.zeros((TAM_ENTRADA_REDE, TAM_OCULTA_REDE))
    b1 = np.zeros(TAM_OCULTA_REDE)
    w2 = np.full((TAM_OCULTA_REDE, 1), C_SEMENTE)
    b2 = np.zeros(1)
    alvo = [
        -k * esc / (F_MAX * TAM_OCULTA_REDE * C_SEMENTE)
        for k, esc in zip(PD_EVOLUIDO_DUPLO, ESCALAS_DUPLO)
    ]
    for i in range(TAM_ENTRADA_REDE):
        w1[i, :] = alvo[i]
    return [float(g) for g in achatar_pesos({"w1": w1, "b1": b1, "w2": w2, "b2": b2})]


def para_politica_rede(vetor):
    """Vetor-gene -> política contínua do duplo (mesma ergonomia de evolucao_duplo)."""
    return RedeNeuralContiguaDuploPolicy(restaurar_pesos(vetor, TAM_ENTRADA_REDE))


def _penalidade_de_margem_rede(vetor):
    """Empurra pesos para LONGE da borda: gene a menos de 2% da faixa soma
    penalidade proporcional (gene COLADO no limite vicia o comparativo)."""
    penalidade = 0.0
    for gene, (minimo, maximo) in zip(vetor, limites_rede()):
        faixa = maximo - minimo
        margem = min(gene - minimo, maximo - gene) / faixa
        if margem < 0.02:
            penalidade += 50.0 * (0.02 - margem)
    return penalidade


def avaliar_treino_rede(vetor):
    """Avaliador do GA: régua honesta (padrão + impulso) + penalidade de margem."""
    return avaliar_politica_duplo(para_politica_rede(vetor)) + _penalidade_de_margem_rede(vetor)


def evoluir_rede_duplo(config=None, verboso=False):
    """ES da rede do duplo: delega ao genético genérico (modo alta dimensão —
    evoluir_es) e devolve (melhor, historico). O custo REPORTADO
    (`avaliar_politica_duplo`) fica puro, sem a penalidade."""
    c = genetico.padrao_config(config)
    c["semente"] = semente_rede()
    return genetico.evoluir_es(limites_rede(), avaliar_treino_rede, c, verboso)


def treinar_canonico():
    """Treino canônico em 2 estágios de ES (1+λ), σ decaindo 8× por estágio.

    Estágio 1: pop 32, 40 ger, seed 42, sigma 0.15 — exploração ampla em torno
    da semente PD-embed (que já controla como o PD).
    Estágio 2: pop 32, 40 ger, seed 7, sigma 0.04 — refinamento fino do melhor.
    Imprime as constantes canônicas para colar no módulo.
    """
    custo_semente = avaliar_politica_duplo(para_politica_rede(semente_rede()))
    print(f"semente PD-embed (regua com impulso): {custo_semente:.2f}")
    estagio1, hist1 = evoluir_rede_estagio1(verboso=True)
    custo1 = avaliar_politica_duplo(para_politica_rede(estagio1))
    print(f"estagio 1: custo {custo1:.2f} | genes {np.round(estagio1, 3)}")
    print("HIST1_REDE =", hist1)
    config2 = {
        "pop": 32,
        "geracoes": 40,
        "seed": 7,
        "sigma": 0.04,
        "semente": [float(g) for g in estagio1],
    }
    estagio2, hist2 = genetico.evoluir_es(
        limites_rede(), avaliar_treino_rede, genetico.padrao_config(config2), True
    )
    custo2 = avaliar_politica_duplo(para_politica_rede(estagio2))
    print(f"estagio 2: custo {custo2:.2f} | genes {np.round(estagio2, 3)}")
    print("ESTAGIO1_EVOLUIDO_REDE_DUPLO =", list(estagio1))
    print("REDE_EVOLUIDA_DUPLO =", list(estagio2))
    print("CUSTO_SEMENTE_REDE_DUPLO =", custo_semente)
    print("CUSTO_MELHOR_REDE_DUPLO =", custo2)
    print("HIST2_REDE =", hist2)
    _medir_cenarios()


def evoluir_rede_estagio1(verboso=False):
    """Estágio 1 do treino canônico (ES: pop 32, 40 ger, seed 42, sigma 0.15)."""
    config = {"pop": 32, "geracoes": 40, "seed": 42, "sigma": 0.15}
    return evoluir_rede_duplo(config, verboso)


def politica_publicada():
    """Política REDE_NEURAL do comparativo ao vivo: contínua, pesos canônicos.

    Consumidor: servidor/ao_vivo.py (ComparativoDuplo + custo da régua)."""
    return para_politica_rede(REDE_EVOLUIDA_DUPLO)


def _medir_cenarios():
    """Custos/queda do melhor publicado nos 4 cenários medidos do comparativo.

    Só roda com as constantes canônicas já coladas (o treino as imprime antes)."""
    if "REDE_EVOLUIDA_DUPLO" not in globals():
        print("  (constantes canônicas ainda não coladas — medição pulada)")
        return
    passos_total = int(round(HORIZONTE / DT))
    politica = para_politica_rede(REDE_EVOLUIDA_DUPLO)
    cenarios = {
        "padrao": ESTADO_INICIAL_DUPLO,
        "impulso_1.5": [0.0, 1.5] + ESTADO_INICIAL_DUPLO[2:],
        "impulso_2.0": estado_impulso_duplo(),
        "impulso_3.0": [0.0, 3.0] + ESTADO_INICIAL_DUPLO[2:],
    }
    for nome, estado0 in cenarios.items():
        estado = np.array(estado0)
        caiu = False
        for _ in range(passos_total):
            forca = limitar_forca(politica.acao(estado))
            estado = passo_rk4(estado, forca, DT)
            if abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0:
                caiu = True
        print(
            f"  {nome:12s} caiu={caiu} th1_f={float(estado[2]):.3f} "
            f"th2_f={float(estado[4]):.3f} x_f={float(estado[0]):.3f}"
        )


def _simular_fase(politica, passos_total):
    """Passos (t/x/th1/th2) + esforço médio do episódio padrão, para a fase gravada."""
    estado = np.array(ESTADO_INICIAL_DUPLO)
    passos = []
    soma_forca = 0.0
    for k in range(passos_total):
        forca = politica.acao(estado)
        soma_forca += abs(forca)
        passos.append(
            {
                "t": round(k * DT, 3),
                "x": round(float(estado[0]), 4),
                "th1": round(float(estado[2]), 4),
                "th2": round(float(estado[4]), 4),
            }
        )
        estado = passo_rk4(estado, forca, DT)
    return passos, soma_forca / passos_total


def _payload_fase(politica, passos_total):
    """Payload no esquema `trajetoria_duplo_gravada` (mesmo formato das fases do GA)."""
    passos, esforco_medio = _simular_fase(politica, passos_total)
    return {
        "esquema": "trajetoria_duplo_gravada",
        "versao": 1,
        "meta": {
            "politica": "REDE_NEURAL",
            "descricao": politica.descricao,
            "dt": DT,
            "custo": round(avaliar_politica_duplo(politica), 2),
            "esforco_medio": round(esforco_medio, 2),
            "pesos": {chave: np.asarray(valor).tolist() for chave, valor in politica.pesos.items()},
        },
        "passos": passos,
    }


def exportar_fase():
    """Regrava `web/public/trajetorias-duplo/rede_neural.json` com a política
    neuroevolutiva (mesmo esquema `trajetoria_duplo_gravada` das fases do GA —
    entra na mesma animação/tabela; pesos via `meta.pesos`)."""
    import json
    from pathlib import Path

    payload = _payload_fase(politica_publicada(), int(round(HORIZONTE / DT)))
    destino = Path(__file__).resolve().parents[2] / "web" / "public" / "trajetorias-duplo" / "rede_neural.json"
    destino.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return destino


def main():
    print(f"Neuroevolução do DUPLO — ES sobre os {tamanho_vetor_rede()} pesos da MLP contínua")
    print(f"limites por bloco {LIMITES_BLOCOS_REDE} | régua: padrão + impulso 2 m/s + margem 2%")
    treinar_canonico()


if __name__ == "__main__":
    main()

# MELHOR DO ESTÁGIO 1 (ES 1+lambda: pop 32, 40 ger, seed 42, sigma 0.15 decaindo 8x,
# semente PD-embed — o PD_EVOLUIDO da régua com meio-impulso). Guard-rail:
# test_evolucao_rede_duplo garante que evoluir_rede_estagio1() reproduz estes genes.
ESTAGIO1_EVOLUIDO_REDE_DUPLO = [
    -0.3821303810283784, 0.20332980201602976, 0.5467202398476895, 0.22508330868283186, -0.17822869385244394, 0.20142624911209817,
    0.3350855345894734, 0.04565826498110957, -0.6800925391923685, -0.13765706229847555, 0.4429025648632326, 0.5251956866196148,
    -0.01012760347674993, 0.4428445951135887, 0.09658483440124167, -0.07047133380194255, -0.5614130040378852, 0.4392833673093526,
    0.36739315818843904, -0.18275289987530388, 0.11754228012692367, -0.14025292135385123, -0.3146222986116049, -0.15970710163152324,
    -0.1567888148719656, 0.008464697188103443, 0.1505889723538898, -0.3091461172993264, -0.4703494692181416, -0.14018158259085056,
    0.5622353367364176, -0.425982575561751, 0.4267723650384756, 0.13115557684970858, -0.2759832550316762, -0.17290239245999361,
    -0.015831580151236577, -0.18881106189238556, -0.12657776408775914, 0.33066183683052985, 0.3163899803969523, 0.4268745079368481,
    -0.04332720052842595, -1.2191240717357597, -0.24412747540066432, -0.33338548174030314, -0.33152198883757994, 0.004952297099049249,
    -0.16916670069291795, 0.6858575230993664, -0.05175524114470544, -0.3022586710690037, 0.48910706959964634, -0.5579559742495364,
    -0.2520478187300896, -0.3674042558371384, -0.02690211251200711, 0.002786768888823017, 0.5601768844841521, -0.45005652779228356,
    0.10934658650503701, -0.34806830714491366, -0.27041520687816706, -0.6234246134684007, 0.4495042026693927, 0.562800624911096,
    0.39524787186321014, -0.22947425993919934, 0.12157730273612098, 0.32077152300078826, 0.250672873368408, 0.24098496293961766,
    0.9817737686878951, 0.44193956106702076, -0.03362839915150596, 0.23757906076645038, 0.9021544008564623, 0.30648431172926216,
    -0.11090409923104286, 0.8112634066833582, 0.4678854973944466, 0.27889546277219923, -0.03424075464165782, 0.4703852796011252,
    -0.16656548482325612, 0.014190643204442632, 0.6047406490989198, 0.464703848612033, 0.18976917227739407, 0.6614254651685796,
    0.5833833490574919, 0.6036459120782411, 0.7551313315172099, 0.154215791096729, 0.1837511853388433, 0.9929180185943807,
    0.05819740098799255, -0.31443887858763075, 0.22155311820753879, -0.007424960101838379, -0.2771673735124091, -0.40207052433441004,
    -0.0618542446340649, -0.1142445223185628, -0.5305321024731016, -0.020444294063475872, 0.09085365481328068, 0.5561322848984188,
    -0.1185765745295731, 0.42168821708538373, 0.24931556999157498, 0.302569701004026, 0.45613702247116855, -0.005224472367584235,
    -0.10325939013521701, 0.04412891262340198, 0.08543518465363595, -0.18216356520146612, 0.5042337008167056, 0.2880761883829532,
    -0.25978023533000305, -0.9013825660904744, 0.1475038616499036, -0.16590151576334577, -0.106390160094582, -0.01706863336104925,
    0.664428348863668, -0.023021868454030942, -0.7738204392604393, -0.8625851746988146, -0.30300790552951606, -0.037478327735628134,
    -0.7972497741468867, -0.6481533872432681, -0.23436997416425492, -0.18420703232958965, -0.2097863038058307, -0.5413813513324005,
    -1.179331832809454, -0.3393232262040597, -0.6509869017785084, -0.7023694555153676, -1.0191076475365628, -0.4114470774491815,
    -0.42401956618704295, -0.9251206259097542, -0.39193133879172287, -0.21029376396616564, -0.16850242678878735, -0.5838596339056877,
    -0.485576692673421, -0.9211945977221021, -0.15539048910083308, -0.26835658073663265, -0.6900315019544487, -0.5053422872756856,
    -0.48405286579775636, -1.020035436219408, -0.1297202046912051, -0.48453507895417025, 0.018404859802214447, -0.2669440692637627,
    0.18744677310400015, -0.7671390804021246, -0.5065757349323419, 0.2006080484779644, -0.2803951680298883, 0.6587176188559051,
    -0.5361577349035128, -0.40676729327104677, -0.2758520563275186, 0.3926322244582431, 0.407484167078656, -0.23127105166389034,
    -0.06713580041437285, 0.0016819935124652297, 0.4226027755589324, 0.5451154991820385, -0.2406362191452658, 0.045054881674861984,
    0.35449056032591464, 0.39079584050804067, -0.19169864090611877, -0.14483162179569326, -0.039653866727931614, 0.20701461270928756,
    -0.6045763679232404, -0.21291243971778867, -0.39175108951706467, -0.7381364742443439, -0.25973330737698747, 0.11837188962820575,
    0.003283953670677334, 0.12232912078545141, -0.031620161012447696, -0.10249871208038921, 0.029921577380889946, -0.009688903638511754,
    -0.0282185958269324, -0.12392430874021088, 0.08236718399489937, -0.20727100557763178, 0.11090138685716946, 0.029765077958266273,
    -0.00591395566462268, -0.05144303044047307, -0.1276364324588172, -0.08159504233356842, -0.09516984984502833, 0.1340514544364873,
    0.07436478824166515, 0.027700041269208775, -0.06424302961553639, 0.009592034507532899, 0.05086852698784937, 0.07948813411189368,
    -0.0871940762273386, 0.0911992850019692, -0.013152646624813004, -0.020533658384423465, -0.04573974487259143, 0.05509063650452338,
    0.02963197960854793, 0.01605001722508986, 19.15207594780496, 11.135159226024879, 5.26278114593332, 4.997021606897819,
    9.857197000940412, 15.348746651143916, 9.246665905082063, 6.074453166528178, 22.038811037117448, 2.032326463332552,
    3.32688066613391, 4.890230364452693, 12.48170169196056, 3.3928928111811487, 23.224476675643277, 11.029360154305675,
    5.265017872838331, 8.929840854582604, 11.280056155859137, 16.36399233256444, 17.0127063497634, 1.2091328341681093,
    10.541896744288575, 11.52908141875666, 1.3690039580489695, 4.598220993944983, 8.329479362349048, -3.209417686695833,
    6.772997509964564, 9.78010938519816, 4.1785378277472205, 5.569954894004092, -0.20965393082368056,
]

# MELHOR FINAL DO TREINO CANÔNICO EM 2 ESTÁGIOS DE ES na RÉGUA HONESTA REAL
# (padrão + impulso da visão NO MEIO da corrida — passo 100 — + penalidade de margem):
# estágio 2 pop 32, 40 ger, seed 7, sigma 0.04 decaindo, semente = melhor do estágio 1.
# Custo 22.06 (semente PD-embed) → 3.99 — contra 22.09 do PD na MESMA régua. A RN
# neuroevolutiva aprendeu correções não-lineares que caem ABAIXO de qualquer
# controlador linear, AGUENTANDO o chute do usuário no meio do episódio.
# REGRESSÃO 2026-11-30: a publicada anterior (régua de impulso-na-partida) estava
# saturada (~20 N) e explodia com o meio-impulso (θ2 = 23.7, carrinho a 250 m).
# Consumidor: ComparativoDuplo no servidor ao vivo (painel REDE_NEURAL).
# Guard-rail: test_evolucao_rede_duplo — estabilização padrão, impulsos na partida E
# no meio da corrida, genes com margem >= 2%, custo canônico batendo a régua.
REDE_EVOLUIDA_DUPLO = [
    -0.34137336644945404, 0.11561110658451772, 0.3798815217148856, 0.31958234070475217, -0.355308472442184, 0.23718040900663392,
    0.18476008528752155, -0.1937771715618677, -0.647393616861703, -0.19446987810424998, 0.5159120467703325, 0.5751270099057957,
    0.0015426171278631988, 0.46764102094486837, -0.12777897560133503, -0.2758172106393884, -0.6197997122206823, 0.534006303461969,
    0.42264224908597103, -0.36621518048462465, 0.19446158477485379, -0.3409409773173556, -0.0908178805510497, -0.1372149607747927,
    0.06252196337972121, -0.0006857441240008528, 0.03164754887513453, -0.19326569905001592, -0.5378868005209443, -0.09657709960425027,
    0.7218142346584849, 0.016199855285083293, 0.28401860163683856, 0.003661571479748712, -0.46999160281293684, -0.11330662209671491,
    -0.0586749097326865, -0.11766308781615913, 0.16313152448925633, -0.04183656692328989, 0.5734493837308643, 0.44418042171491384,
    -0.03577855094949501, -1.362846953247004, -0.39303645874185766, -0.5474242534573515, -0.20095327097028653, 0.17582639986523138,
    -0.20763520229367086, 0.7074133997887818, -0.3715752386287799, -0.30855463990844517, 0.33716202900826275, -0.5886751063334461,
    -0.25725242773472157, -0.28543087246324617, -0.11697738683711494, 0.03524912113179945, 1.0827338857889803, -0.3615863556917499,
    -0.06378052479919445, -0.4284797022255758, -0.3816227191536704, -0.4407752334404285, 0.3887471659058518, 0.7030410761041829,
    0.42369336934792473, -0.050020477884617984, 0.20873151357417458, 0.23579567870569856, 0.2368032890100793, 0.3200445355361087,
    0.7422078843473775, 0.24711944303780015, 0.043615726684492526, -0.049132348372766, 0.8543931613946543, 0.13441077703644233,
    -0.10443978866218165, 0.6395767195007313, 0.2535386803022154, 0.2645342543442353, -0.015342679207358309, 0.4547534762891486,
    -0.20462414844033106, 0.18544705184282478, 0.4699005583129489, 0.1611384750001156, 0.1934327518340468, 0.637181792164448,
    0.6848287389359043, 0.48918200626816316, 0.42465365681777734, 0.10796677782382325, 0.38659291890271874, 0.7971204620051252,
    0.06065625337089767, -0.38866064166168823, 0.1610039978438244, -0.05429032247369328, -0.2513901858159176, -0.506019353894215,
    -0.23949108178003492, -0.16820264111618113, -0.5087996393215969, -0.21385100249557365, -0.09978803277595118, 0.1254492479305073,
    -0.2211733667948002, 0.27073802212110293, 0.12713000762221033, 0.1133543032292986, 0.44304852511797166, 0.2019188220903041,
    -0.14549231722619316, 0.04253676063976478, 0.24013590636832935, -0.1311585489750707, 0.6383267556458281, 0.40392196772473976,
    -0.48381391051028755, -1.0153728059490477, 0.05270855755760815, -0.2696212796148242, -0.09749253502354527, -0.06359817880472883,
    0.4891795089734313, 0.07718256130778837, -0.7300438103723799, -0.8151939509364675, -0.33901901519247685, 0.25328559468493006,
    -0.6653716808032939, -0.8198580006553794, -0.006713540220935078, -0.29659546228191763, 0.11056896666379959, -0.5716957757127051,
    -1.2693488898659278, -0.4482592507944429, -0.6846965437385405, -0.7683533879498735, -0.885927260208994, -0.3573717981899212,
    -0.36744897380188374, -0.879669993357268, -0.33246558549723865, -0.337532998856452, -0.20493279107946408, -0.9051581560232875,
    -0.40522243530762136, -0.7198013276955854, -0.37439656459039083, -0.08603245758721591, -0.9669731381426082, -0.2590429035712508,
    -0.31092369773782086, -0.8144521116202582, -0.13476922534087826, -0.35771041274909304, 0.023277569007730054, -0.3386221093736949,
    0.26711532758167544, -0.565070971889928, -0.2868436539234548, -0.2023099234769327, -0.25611746692456505, 0.6328732330978982,
    -0.38531048263006784, -0.39353057651536383, 0.023129515180840443, 0.4660245500991099, 0.1577497898617726, 0.020727170089305476,
    0.045162052087117585, 0.1856714005969513, 0.46807422019755973, 0.44303689051750644, -0.6633936167099901, 0.025953217780994957,
    0.47687887926731476, 0.2611608323919253, -0.21003079121051552, -0.3697096932988659, -0.42202170397883915, 0.0642707162880564,
    -0.652763233937669, -0.3068272069204226, -0.3635816485164106, -0.8542559248172891, -0.1589622528855002, 0.08539844654790454,
    0.018927199906079946, 0.07800748264759466, -0.07419177913779162, -0.09306147750655107, -0.019193004300984917, -0.06897849388527302,
    -0.016765846826890404, -0.09728585188503235, 0.08448444680912474, -0.21049449877589255, 0.08166585714954695, 0.061341187001116765,
    -0.022412472371000317, -0.08576320980896339, -0.18452319871990358, -0.1042441926012299, -0.1414610766578938, 0.14776443976062006,
    0.09169507666305167, 0.049941035241067994, -0.04139303022204182, -0.05111506274796883, 0.014929888029030744, 0.09585958103043168,
    -0.0893659180224672, 0.11732007183964661, -0.05771838643934747, -0.05866675703138044, -0.023759499386971087, 0.041649764124881125,
    0.06901160820873774, 0.004345779583877742, 21.917961085598094, 14.225475319022106, 8.478295762483443, 8.304003143841992,
    8.444010249434557, 15.551347461753323, 9.90270163802192, -2.3700363134969926, 20.14852004994462, 1.5225984998104214,
    6.073466528468022, 5.216459787399052, 16.190410629043107, 7.757438505821719, 20.348201181113733, 12.048083655770622,
    6.403833032407246, 11.831112442117398, 9.404138940052322, 19.077342540638135, 14.482330521065228, -0.30830000583504524,
    12.423824345376309, 12.662172225189765, 1.0565080105475702, 7.380557248024906, 10.157700998574429, -2.031006910537163,
    4.454880384566503, 9.516932927542861, 7.169306062502926, 4.303223942244587, 0.2917446128201232,
]

# Histórico do melhor custo por geração do ESTÁGIO 1 (ES pop 32, 40 ger, seed 42,
# sigma 0.15). Consumidor: /api/treino. Determinístico.
TREINO_HISTORICO_REDE_DUPLO_ESTAGIO1 = [
    22.05844014399566, 22.05844014399566, 22.05844014399566, 22.05844014399566, 22.05844014399566, 22.05844014399566,
    22.05844014399566, 22.05844014399566, 22.05844014399566, 22.05844014399566, 16.090372399237673, 16.090372399237673,
    16.090372399237673, 16.090372399237673, 16.090372399237673, 16.090372399237673, 16.090372399237673, 16.090372399237673,
    16.090372399237673, 16.090372399237673, 16.090372399237673, 5.218193080296718, 5.218193080296718, 5.218193080296718,
    5.218193080296718, 5.218193080296718, 5.218193080296718, 5.218193080296718, 5.218193080296718, 5.218193080296718,
    5.218193080296718, 5.218193080296718, 5.218193080296718, 5.218193080296718, 5.218193080296718, 5.218193080296718,
    5.218193080296718, 5.218193080296718, 5.218193080296718, 4.445500829298265,
]

# Histórico do melhor custo por geração do ESTÁGIO 2 (ES pop 32, 40 ger, seed 7,
# sigma 0.04, continuando do estágio 1). Consumidor: /api/treino (visão comparativa).
TREINO_HISTORICO_REDE_DUPLO = [
    4.445500829298265, 4.050891196371295, 4.050891196371295, 4.050891196371295, 4.050891196371295, 4.050891196371295,
    4.050891196371295, 4.050891196371295, 4.050891196371295, 4.050891196371295, 4.050891196371295, 4.050891196371295,
    4.050891196371295, 4.050891196371295, 3.464208737531438, 3.464208737531438, 3.464208737531438, 3.464208737531438,
    3.464208737531438, 3.464208737531438, 3.464208737531438, 3.464208737531438, 3.464208737531438, 3.464208737531438,
    3.0402371199843605, 2.8991924360370325, 2.6232478687491385, 2.538371340966549, 2.538371340966549, 2.538371340966549,
    2.538371340966549, 2.538371340966549, 2.538371340966549, 2.4846109721846825, 2.4846109721846825, 2.4846109721846825,
    2.398200393609625, 2.3190066719832743, 2.3190066719832743, 2.3190066719832743,
]

# Custos canônicos na régua honesta (sem penalidade de margem).
CUSTO_SEMENTE_REDE_DUPLO = 22.05844014399566
CUSTO_MELHOR_REDE_DUPLO = 2.252618492908423

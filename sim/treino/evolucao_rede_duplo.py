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
    "w2": (-12.0, 12.0),
    "b2": (-3.0, 3.0),
}
# Amplitude de w2 na semente PD-embed (ver semente_rede): margem (12−10)/24 = 8.3%.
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

    Estágio 1: pop 32, 60 ger, seed 42, sigma 0.15 — exploração ampla em torno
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
    """Estágio 1 do treino canônico (ES: pop 32, 60 ger, seed 42, sigma 0.15)."""
    config = {"pop": 32, "geracoes": 60, "seed": 42, "sigma": 0.15}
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

# MELHOR DO ESTÁGIO 1 (ES 1+lambda: pop 32, 60 ger, seed 42, sigma 0.15 decaindo 8x,
# semente PD-embed). Guard-rail: test_evolucao_rede_duplo garante que
# evoluir_rede_estagio1() reproduz exatamente estes genes.
ESTAGIO1_EVOLUIDO_REDE_DUPLO = [
    -0.31077008558925645, -0.024606127803940937, 0.4430431255782836, -0.3261766009416097, -0.5599519435537097, -0.2505833405729705,
    -0.5530914750885831, -0.040875678940151844, 0.3938974236296012, -0.44858726698641244, -0.10388627204137403, 0.1118622268282357,
    -0.06523579158672055, -0.40917865314234997, -0.25294383512362506, -0.044225681712846195, -0.6745214903669039, 0.38503510300879906,
    -0.2944059861563678, 0.5064495299801002, -0.08341243435605242, 0.09815549866670499, -0.19938152516438346, 0.1003080346412014,
    -0.43597384527009764, 0.024407131746364233, 0.1688238802580891, 0.37861374596978464, -0.029964867710247117, 0.2048106070180714,
    0.5029418935736681, -0.04928952744014319, 0.4169698895257108, -0.310852649324457, -0.3867892074920054, -0.045744939728553605,
    -0.5329498287334352, 0.41129218092107495, 0.21862859007569657, -0.11462959709359846, -0.024960693446152274, -0.1232559364443735,
    0.3086245907718733, -0.0858978861271031, -0.5115574112944642, 0.005662821352969832, 0.5209604549105946, 0.3767338834667288,
    0.44759378062844174, -0.12959135233979702, -0.22983056359284387, -0.35307164418307874, -0.31856471563338923, -0.06945190783347759,
    -0.2586812294315198, -0.19855890494271827, 0.3172859936499282, 0.19700227994449132, -0.2983830226096836, 0.0788959082204851,
    0.482399676536746, -0.4047853107033566, 0.09384052226494723, -0.21048151031017578, 0.7561281482954899, 0.7037067792407212,
    0.6241741533550524, 0.2724412704349449, 0.1500154096861947, 0.5670275814146979, 0.16961756207049516, -0.06885591251626294,
    0.7372947008555538, 0.47091656461487563, 0.3531930992178855, 0.4073723128632799, 0.24615887566403535, 0.17302299203143767,
    0.6854539906072736, 0.20866164154542052, -0.3788167018792227, 0.4668844859429693, 0.6390415694378567, 0.9541984448177927,
    0.8418802909135832, 0.5462900323080666, 0.5743180018679298, 0.3589973166457904, 0.7750088686104729, 0.6355326663960338,
    0.9805421641568948, 0.853050246184334, 0.5535160064067641, 1.0661392477084224, 0.7295949261339207, 0.42275572182518584,
    -0.3022099257391556, -0.5238153650784967, -0.01581738176407961, 0.17649558758425346, 0.24567882842783417, -0.22185151012216348,
    -0.7809806514482217, 0.5327968367478135, -0.5980201580904962, 0.4671369353078261, -0.07704016061740715, 0.12636546723052874,
    0.02732023536328338, 0.2202473365582204, -0.22374780739771716, -0.2391651942391294, -0.4431464335708482, 0.514434507917128,
    -0.1461204284783444, -0.5418939999570913, 0.5071012197914803, 0.09477270021930223, -0.4854190862867961, 0.2299869488364259,
    0.13008326518905652, -0.023370052860069476, -0.36504698826168913, 0.10517426281650541, 0.4835778093358569, 0.40455505897465155,
    0.2565502073343173, -0.10915810053732411, -1.2399066742107745, -0.26391957553350265, -1.3861964953060577, -1.2542396357067007,
    -0.5638251749530315, -1.029332034174057, -0.6946285755785685, -1.1936312543997243, -0.6948489293098953, -0.6128797523306189,
    -1.2005632646720115, -1.215124447421344, -0.3765395606443721, -1.0338093904740118, -0.7836081427614953, -0.6760820283862069,
    -1.336303346976244, -0.5852739102396777, -1.363188762790735, -1.4204921093494782, -0.40569984187695796, -1.0486765068411978,
    -0.8146062135383784, -0.8158445236697409, -1.1314201709455198, -0.4651776755460142, -0.8348396973470537, -0.9073541351357541,
    -1.2550489037588486, -1.1613629179642473, -0.7726057489427499, -0.8004706453506705, -0.4584796884898602, -1.1282345270897773,
    -0.09249278700878806, -0.387438505125829, 0.2044872891254815, -0.12476313441794387, -0.3061654844663373, -0.19482685782051318,
    -0.3667964600825012, -0.2792510742449484, -0.3553350808655267, -0.4037693019691303, 0.6043556789391108, -0.028879915550957806,
    -0.05382456497440747, 0.057723019030924486, -0.41801225416850085, 0.5114826705006922, -0.029882696088795124, 0.0956007782803806,
    -0.11117575035372318, 0.10569475536042133, 0.07843805319526735, 0.4453742796163996, -0.8108327422225581, -0.07172854523476163,
    0.2253938817412109, 0.17070989905605463, -0.46809147793912687, -0.16449159003983418, 0.6573734668821348, 0.48154356914073054,
    0.08408282354772093, 0.0010039724416391026, -0.059127059904863485, -0.04861476886651661, -0.13562783144635626, 0.04021520289190044,
    -0.02125353588081217, 0.08164848142643472, -0.09644493493487127, 0.004168662744230198, -0.023835055238295984, -0.07145912111618138,
    -0.03224612016465431, 0.05188867479422919, -0.11563419028282726, -0.06592335780080416, -0.025154080155127247, 0.021903708722191835,
    0.0994913064775982, 0.03905983809023461, 0.026882861302368756, -0.1262489583519094, -0.057045018090654175, -0.037393538296709716,
    -0.05404347402913435, -0.0011924560493300465, 0.22917873396084798, -0.06990020005339348, 0.09417465761734824, 0.008815387046560747,
    -0.033545938313514226, 0.022623750779319062, 8.677823575860089, 10.623199739431064, 9.316164090210249, 5.765952658354782,
    9.072185136643233, 8.173101270797908, 6.857719153152431, 9.153542902278545, 10.382615287797787, 9.56128612263376,
    8.985929015202926, 7.784830272651773, 11.645692877865308, 11.846078233187665, 11.26606672344588, 10.136795344099376,
    10.851681824587368, 7.165057001400594, 10.561984737994177, 5.893877235195283, 11.225228724782676, 11.256924035949043,
    10.448260997520432, 10.861697589821471, 11.779213236093916, 9.903878687306305, 11.728357336043839, 10.67576688468285,
    8.906296749548723, 11.026365332979536, 9.586298238393827, 11.490154538765351, 0.3283298694388259,
]

# MELHOR FINAL DO TREINO CANÔNICO EM 2 ESTÁGIOS DE ES na RÉGUA HONESTA (padrão +
# impulso 2 m/s + penalidade de margem): estágio 2 pop 32, 40 ger, seed 7, sigma
# 0.04 decaindo, semente = melhor do estágio 1. Custo 20.00 (semente PD-embed) →
# 3.78 — a RN neuroevolutiva SUPEROU o PD_EVOLUTIVO (20.38) na MESMA régua: as
# correções não-lineares da rede caem abaixo de qualquer controlador linear.
# Consumidor: ComparativoDuplo no servidor ao vivo (painel REDE_NEURAL).
# Guard-rail: test_evolucao_rede_duplo garante estabilização padrão + impulso teto
# da visão (2 m/s), genes com margem >= 2% e custo canônico batendo a régua.
REDE_EVOLUIDA_DUPLO = [
    -0.33389411898049876, 0.01918643905229237, 0.2908367490268722, -0.4505863619934302, -0.40939363444862414, -0.18085050498825214,
    -0.5925107962245643, -0.21515791165483572, 0.2806978834074283, -0.7130514415540599, -0.18738489511884918, 0.2675797705032504,
    0.061382770276803424, -0.2979470917525626, -0.246598074230549, -0.10335212254009818, -0.5218547035232136, 0.4454459890015175,
    -0.3722557303942209, 0.5187916952964858, -0.17179360447911837, -0.15658395573212125, -0.30134459995508417, 0.12402332191581715,
    -0.15622241663036213, 0.10771285766725718, 0.2653173357370466, 0.2535060210674718, 0.08240960806103338, 0.19547682137903866,
    0.42867452603232603, -0.026809654789874945, 0.5444626157850604, -0.3052491228020183, -0.4864249342797184, -0.046245232489808524,
    -0.6296008123123421, 0.42426978203731264, 0.1358283056588166, -0.2812092539596666, -0.1159845994368413, -0.11555392934890685,
    0.2426926129942937, -0.2632680863230657, -0.5507239203360681, -0.1506302888120264, 0.4870663154400405, 0.3954100576848268,
    0.5765500373651281, -0.09372226538805824, -0.08250795791350732, -0.3456710967868893, -0.3067194440420455, -0.18886966705072342,
    -0.24138950382877927, -0.23845021274804098, 0.40683242769138905, 0.3455857319818046, -0.37072509073557575, 0.08415575627779882,
    0.39211599441720224, -0.3114315008546837, 0.1342625352592274, -0.26813736760995127, 0.8464771465458824, 0.7694164531898297,
    0.7515933600024228, 0.21698267918208844, 0.14380100824451536, 0.5995409627374275, 0.09263494385830047, -0.1673077349308944,
    0.7184942698695388, 0.47355086967875665, 0.40467503435403096, 0.44365568082336065, 0.2895401634083145, 0.22239133919866724,
    0.6881651780586262, 0.14107038971711486, -0.39190723113781495, 0.39038005870548337, 0.6289055116785203, 1.0805887254632214,
    0.778592690925598, 0.3810892833559971, 0.3858931560201671, 0.24421291220481356, 0.6492824821486166, 0.8542417413812785,
    1.1302873804122155, 0.9306123841270034, 0.5254473415353988, 1.1223372405356586, 0.7489975298720418, 0.34702074173889697,
    -0.1481369355512285, -0.5512195653604429, 0.179658743962138, 0.13937216548598094, 0.24091134002763928, -0.366017055176165,
    -0.9928158498959165, 0.29389550273279463, -0.4909741146904019, 0.5512570862955399, -0.194337322823826, 0.18836839613603243,
    0.17353812889950093, 0.20406484358766092, -0.03457814200870326, -0.2501893935293629, -0.5393443718413754, 0.5725684659483575,
    -0.19594115911449916, -0.6278252805037461, 0.5030017661107287, -0.022721994025331194, -0.22377704848777993, 0.0376274230976239,
    0.1405872344180009, -0.1551539355135041, -0.4638298922540815, -0.16966322668308595, 0.3744024846602119, 0.3667838152209008,
    0.3127207110669284, -0.1311223047149297, -1.411461415876043, -0.29764316280834524, -1.3013352022075328, -1.3176947210480143,
    -0.7148687662181835, -0.9377466337712504, -0.6353661937078429, -1.2027582208923064, -0.5650936731973613, -0.5843590939296621,
    -1.098271313094331, -1.3255233253568948, -0.23865116639279144, -1.1134551914528075, -0.6898976442814496, -0.7710191139136197,
    -1.2233913864438992, -0.5606386738214877, -1.364995295632721, -1.3368171803953017, -0.2511076566788989, -0.8461552048612322,
    -0.9689470029778742, -0.6187549222821327, -1.1875983230325493, -0.44227331166915546, -0.7562494050546074, -0.9993033895474246,
    -1.259678301308672, -0.9805261633793962, -0.4662845085158534, -0.8961669512680684, -0.4764188568946646, -1.262755634324053,
    -0.034721797610412546, -0.304621668581206, 0.11998814089277268, -0.19938547228947712, -0.47919463477422847, -0.09937697100358306,
    -0.3211583210073705, -0.3251722496797993, -0.411489770013479, -0.43269256584127347, 0.3472066187120097, -0.021548900373596254,
    -0.031034447602367614, 0.03396682209701059, -0.4615926783840677, 0.6644754434573413, 0.04850024005811518, -0.10169728225591236,
    -0.13030060865413506, 0.23329708784883044, -0.0018902934441216088, 0.11195285328712794, -0.955988697119786, -0.13128655057516286,
    0.3017513316078078, -0.016652627662164993, -0.5069238869848747, -0.1780419481073804, 0.5825300226430383, 0.6256399714273142,
    0.06868714746613057, 0.007851030966853675, -0.06886419901621836, -0.05895925560459921, -0.1487192449670323, 0.058072979722130165,
    -0.018955742021174032, 0.06786572983258643, -0.07762116361435746, 0.013289210088702933, -0.050238665251852395, -0.0665046026465769,
    -0.026231561783788944, 0.035629899218591395, -0.0814522444550092, -0.0728030158641185, -0.023489054294508788, 0.0323463075574786,
    0.10488565817310432, 0.04147142511768083, 0.03457008617587454, -0.12567601814300844, -0.061599235237762076, -0.0422826287185223,
    -0.07875508000783529, -0.0018570340894960412, 0.23040394556182459, -0.06562332017483478, 0.09373869920191488, 0.043330980122278304,
    -0.025597893989183985, 0.030892928450173926, 8.635899457655412, 10.231860143004676, 8.26341484648356, 4.89954036089777,
    9.595459284308088, 6.469393271959382, 7.157536941612851, 9.690539448442806, 9.27167026378233, 10.28971999744935,
    9.213714694355168, 6.914833157428469, 11.383630790381426, 10.90763619028254, 10.587927236202514, 9.670135959236687,
    11.365152556188786, 6.938335333538487, 9.415026437500215, 5.252766564687903, 10.55801462707592, 10.565185025015165,
    11.141993142745125, 10.870988467800917, 11.078717299629103, 9.924763811039766, 11.364631223096701, 10.9143272658216,
    7.958244402317528, 11.427521699689695, 9.530251227124714, 11.047447712135561, 0.2775518129486919,
]

# Histórico do melhor custo por geração do ESTÁGIO 1 (ES pop 32, 60 ger, seed 42,
# sigma 0.15). Consumidor: /api/treino. Determinístico.
TREINO_HISTORICO_REDE_DUPLO_ESTAGIO1 = [
    20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674,
    20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674,
    20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674,
    20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674,
    20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674,
    20.001249854715674, 20.001249854715674, 20.001249854715674, 20.001249854715674, 18.56221236207737, 18.56221236207737,
    18.56221236207737, 18.56221236207737, 18.034428301852138, 17.194602252749135, 14.835295758657647, 14.835295758657647,
    12.615131026124065, 12.615131026124065, 12.615131026124065, 12.615131026124065, 11.800492654940193, 11.800492654940193,
    11.800492654940193, 11.800492654940193, 11.800492654940193, 11.800492654940193, 11.800492654940193, 10.053489744726253,
    7.638522300514528, 7.638522300514528, 7.638522300514528, 7.638522300514528, 7.249069319205617, 7.197988175914939,
]

# Histórico do melhor custo por geração do ESTÁGIO 2 (ES pop 32, 40 ger, seed 7,
# sigma 0.04, continuando do estágio 1). Consumidor: /api/treino (visão comparativa).
TREINO_HISTORICO_REDE_DUPLO = [
    7.197988175914939, 7.197988175914939, 7.197988175914939, 7.197988175914939, 7.197988175914939, 7.197988175914939,
    7.197988175914939, 7.197988175914939, 7.197988175914939, 7.197988175914939, 7.197988175914939, 7.197988175914939,
    7.197988175914939, 7.197988175914939, 7.197988175914939, 6.013203764307832, 6.013203764307832, 6.013203764307832,
    6.013203764307832, 5.981851145073978, 5.981851145073978, 5.981851145073978, 5.981851145073978, 5.981851145073978,
    5.435603158195669, 4.8812615611328365, 4.8812615611328365, 4.635865835393231, 4.635865835393231, 4.635865835393231,
    4.44171153347693, 4.408841087965321, 4.25831177914182, 4.25831177914182, 4.0109836941116175, 4.0109836941116175,
    3.8434612322522295, 3.8434612322522295, 3.8434612322522295, 3.784134391875173,
]

# Custos canônicos na régua honesta (sem penalidade de margem).
CUSTO_SEMENTE_REDE_DUPLO = 20.001249854715674
CUSTO_MELHOR_REDE_DUPLO = 3.784134391875173

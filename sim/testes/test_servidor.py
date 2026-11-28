"""Testes da simulacao ao vivo: perturbacao por eixo, integracao e recuperacao do PID."""

import pytest

from servidor.ao_vivo import PERTURB_MAX, SimulacaoAoVivo


def test_perturbacao_somente_no_eixo_pedido():
    """Impulso no eixo x muda v_x e NAO toca o eixo y (eixos desacoplados)."""
    sim = SimulacaoAoVivo()
    vy0 = float(sim.eixos["y"][1])
    sim.perturbar("x", 1.5)
    assert float(sim.eixos["x"][1]) == pytest.approx(1.5)
    assert float(sim.eixos["y"][1]) == vy0


def test_perturbacao_e_saturada():
    """Poka-yoke: impulso acima de PERTURB_MAX e limitado (nunca derruba o modelo)."""
    sim = SimulacaoAoVivo()
    sim.perturbar("x", 99.0)
    assert float(sim.eixos["x"][1]) == PERTURB_MAX


def test_perturbar_eixo_invalido_reprova():
    """Falha aberta: eixo inexistente gera erro claro (HTTP 400 na API)."""
    sim = SimulacaoAoVivo()
    with pytest.raises(ValueError):
        sim.perturbar("z", 1.0)


def test_passo_integra_e_avanca_o_tempo():
    """Um passo avança t em DT e mantém as forças registradas para o HUD."""
    sim = SimulacaoAoVivo()
    t0 = sim.t
    sim.passo()
    assert sim.t == pytest.approx(t0 + 0.02)
    assert "x" in sim.forcas and "y" in sim.forcas


def test_pid_recupera_os_dois_eixos_apos_perturbacao():
    """Chute forte em x: em 5 s o PID trouxe |theta_x| de volta para perto de 0."""
    sim = SimulacaoAoVivo()
    sim.perturbar("x", 1.5)
    for _ in range(250):
        sim.passo()
    assert abs(float(sim.eixos["x"][2])) < 0.15
    assert abs(float(sim.eixos["x"][0])) < 2.5
    assert abs(float(sim.eixos["y"][2])) < 0.15


def test_reiniciar_volta_ao_inicial():
    """reiniciar() zera t e restaura o estado inicial perturbado."""
    sim = SimulacaoAoVivo()
    for _ in range(50):
        sim.passo()
    sim.reiniciar()
    assert sim.t == 0.0
    assert float(sim.eixos["x"][2]) == 0.15

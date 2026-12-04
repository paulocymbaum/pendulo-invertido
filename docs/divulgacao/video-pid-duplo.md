# Vídeo de divulgação: P·PI·PD·PID e os 3 modelos do estudo no pêndulo duplo

Vídeo horizontal 1920×1080 (16:9, tela de computador), voice-over em pt-BR (voz
neural `pt-BR-AntonioNeural` via `edge-tts` — serviço público, **sem credencial**),
~80 s. Tudo que aparece é simulação REAL do estudo (`fisica.duplo` + as políticas
publicadas) — nada é animado à mão.

## O que o vídeo mostra (em ordem)

1. **Gancho** — os 3 modelos do estudo lado a lado no duplo.
2. **Clássicos em uma cena breve** (grade 2×2): P cai · PI cai · PD freia · PID completo.
   Sem o termo derivativo o duplo é incontrolável — comportamento REAL da simulação
   (verificado na régua: P → θ 86 rad; PD → max θ 0.18).
3. **Modelo com transformadas** — LQR: lineariza a física e resolve a equação de
   Riccati (álgebra de matrizes; solução analítica, sem treino).
4. **Modelo evolutivo** — PD_EVOLUTIVO: algoritmo genético evolui populações de
   ganhos na régua honesta (busca estocástica de ciência de dados, elitismo +
   penalidade de margem).
5. **Rede neural** — REDE_NEURAL: MLP 6→32→1 de força contínua, 257 pesos evoluídos
   na mesma régua (custo 2.25 vs 22.09 do evolutivo). Diagrama dos pesos reais:
   [docs/imagens/rede_neural_duplo.png](../imagens/rede_neural_duplo.png).
6. **Chute de 2 m/s** — DUAS perturbações no meio da corrida (frações 48% e 82%);
   curvas θ1(t) com régua de queda ±1 e marcas amarelas nos impulsos.
7. **Resumo (tabela final)** — a curva θ1(t) dá ZOOM no chute e na recuperação e,
   ao lado, surge a tabela de custos na régua honesta, ordenada: LQR analítico
   (1.93), REDE_NEURAL final (2.25, em destaque), REDE_NEURAL semente (22.06) e
   PD evolutivo (22.09). Os custos de LQR/PD são calculados AO VIVO pelo gerador
   (`avaliar_politica_duplo`, determinístico); os da rede vêm das constantes
   canônicas com guard-rail de teste — a tabela não envelhece em silêncio.

## Como regenerar

O gerador precisa de matplotlib + edge-tts (não estão nas dependências do projeto
de propósito — ferramenta de divulgação, não núcleo):

```bash
uv venv /tmp/venv_video
uv pip install --python /tmp/venv_video/bin/python matplotlib edge-tts numpy scipy
cd sim && MPLBACKEND=Agg /tmp/venv_video/bin/python \
  -m experimentos.video_pid_duplo.gerar --saida /tmp/video_pid
```

Saída: `/tmp/video_pid/video_pid_duplo.mp4` (h264+aac, ~2 MB). O mp4 **não vai
para o git** (binário de mídia); o gerador sim.

## Personalização rápida

| O quê | Onde |
|---|---|
| Narração de cada cena | `roteiro.py` (`CENAS[*].voz`) |
| Legenda de rodapé por cena | `roteiro.py` (`CENAS[*].legenda`) |
| Velocidade da fala | `gerar.py` (`VOZ_RATE`, ex. `"+22%"`) |
| Voz | `gerar.py` (`VOZ`, ex. `"pt-BR-FranciscaNeural"`) |
| Momentos dos chutes | `gerar.py` (`FRACOES_IMPULSO`, frações do vídeo) |
| Teste rápido sem áudio | `--sem-voz` (4 s por cena) |

## Integridade do conteúdo

- A régua avaliada nos painéis é a MESMA do estudo (`avaliar_politica_duplo`:
  perturbação padrão + impulso da visão no meio da corrida) — o comparativo é
  maçã com maçã, incluindo o chute que o usuário dá.
- Os ganhos/ pesos exibidos são os canônicos publicados (`PD_EVOLUIDO_DUPLO`,
  `REDE_EVOLUIDA_DUPLO`) — determinísticos, reproduzíveis pelos gates
  (`testes/test_evolucao_rede_duplo.py`, `testes/test_duplo.py`).
- O DQN de degraus NÃO aparece como competidor: é um achado do estudo (limitação
  registrada em `test_reforco_duplo.py`, xfail) — a REDE_NEURAL do comparativo é
  a neuroevolutiva de força contínua.

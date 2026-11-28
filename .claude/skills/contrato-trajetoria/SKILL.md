---
name: contrato-trajetoria
description: >-
  Contrato JSON núcleo↔web (contracts/trajetoria.schema.json): estrutura da trajetória,
  unidades, versionamento aditivo e onde cada lado lê/grava. Use ao editar contracts/**,
  o export em sim/experimentos/** ou o consumo em web/**.
---

# Contrato — trajetória de simulação (contracts/)

## Papel

Única fronteira entre o núcleo Python e o frontend de animação. O núcleo produz, o web
consome; nada de física ou lógica de controle atravessa essa linha em código — só o schema.

## Estrutura canônica (rascunho v1 — validar com o dono ao criar o schema)

```json
{
  "schema": "trajetoria",
  "versao": 1,
  "meta": {
    "politica": "PID|LQR|MPC|REDE_NEURAL",
    "seed": 42,
    "dt": 0.02,
    "integrador": "rk4"
  },
  "passos": [
    { "t": 0.0, "x": 0.0, "theta": 0.15, "forca": 0.0 }
  ]
}
```

- Unidades SI: `t` em s, `x` em m, `theta` em **rad** (θ=0 upright), `forca` em N.
- Amostragem uniforme com `dt` do `meta`; `passos[i].t === i * dt` (validável sem estado).

## Versionamento (regra `contratoEstavel`)

- **Aditivo** (campo novo opcional, novo valor de enum): bump de `versao` minor — compatível.
- **Breaking** (remover/renomear campo, mudar unidade ou semântica de sinal): exige nova
  versão maior do schema + aprovação do dono — quebra núcleo E animação (risco ALTO).
- O enum `TipoPolitica` vive no contrato; o agente NUNCA renomeia seus valores.

## Onde cada lado toca

- Núcleo grava: `sim/experimentos/**` exporta arquivos validados contra o schema.
- Web lê: `web/src/**` carrega o JSON e valida antes de animar; erro de validação é
  mensagem clara, nunca animação silenciosamente errada.

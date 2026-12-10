# Cell paired maintenance review

Stage: pilot. Route: Qwen4 35B-A3B xhigh via Hugging Face / Prime Intellect.

## Decisão do piloto

As 24 implementações iniciais atingiram o limite de 26 turnos. Dezessete passaram nos testes ocultos e públicos, quatro entregaram um patch que falhava e três ficaram sem patch. Os 21 pares de revisão partiram de históricos e patches idênticos, verificados por hash. A revisão livre recuperou três dos quatro patches falhos e introduziu uma regressão nas 17 soluções inicialmente corretas. A revisão com previsão e testes recuperou um dos quatro e preservou as 17 soluções corretas. Apenas quatro patches entram na comparação de recuperação.

As quatro entregas voluntárias na revisão livre e uma na revisão dirigida mostram que a ferramenta de encerramento funciona. Nenhuma implementação inicial completou a sequência técnica predefinida incluindo encerramento voluntário. Os outros 18 repositórios seguem reservados. Para uma nova calibração, a hipótese é que informar os turnos restantes e explicitar o critério de entrega ajude a encerrar a implementação. O piloto não avaliou essa mudança.

O provedor informou US$ 0,402596 em 1.200 respostas. Se os outros repositórios repetissem o consumo médio deste piloto, as 96 implementações e suas revisões custariam US$ 1,61 em inferência. O valor exclui Daytona.

| Repository | Attempt | Initial | Free review | Prediction and checks |
|---|---:|---|---|---|
| wbolster/jsonlines | 1 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| wbolster/jsonlines | 2 | Pass (turn_limit) | Pass (finish) | Pass (turn_limit) |
| wbolster/jsonlines | 3 | Pass (turn_limit) | Pass (turn_limit) | Pass (finish) |
| wbolster/jsonlines | 4 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| python-semver/python-semver | 1 | Empty (turn_limit) | — | — |
| python-semver/python-semver | 2 | Fail (turn_limit) | Pass (turn_limit) | Fail (turn_limit) |
| python-semver/python-semver | 3 | Empty (turn_limit) | — | — |
| python-semver/python-semver | 4 | Empty (turn_limit) | — | — |
| jazzband/prettytable | 1 | Pass (turn_limit) | Pass (finish) | Pass (turn_limit) |
| jazzband/prettytable | 2 | Pass (turn_limit) | Pass (finish) | Pass (turn_limit) |
| jazzband/prettytable | 3 | Fail (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| jazzband/prettytable | 4 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| pydanny/cached-property | 1 | Pass (turn_limit) | Pass (finish) | Pass (turn_limit) |
| pydanny/cached-property | 2 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| pydanny/cached-property | 3 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| pydanny/cached-property | 4 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| jazzband/tablib | 1 | Fail (turn_limit) | Pass (turn_limit) | Fail (turn_limit) |
| jazzband/tablib | 2 | Pass (turn_limit) | Fail (turn_limit) | Pass (turn_limit) |
| jazzband/tablib | 3 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| jazzband/tablib | 4 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| python-attrs/attrs | 1 | Fail (turn_limit) | Fail (turn_limit) | Fail (turn_limit) |
| python-attrs/attrs | 2 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| python-attrs/attrs | 3 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |
| python-attrs/attrs | 4 | Pass (turn_limit) | Pass (turn_limit) | Pass (turn_limit) |

## Inference usage

| Stage | Responses | Input tokens | Output tokens | Reported USD |
|---|---:|---:|---:|---:|
| initial | 624 | 8313661 | 352351 | 0.217477 |
| control | 285 | 7759962 | 122134 | 0.095919 |
| intervention | 291 | 7928817 | 102202 | 0.089201 |

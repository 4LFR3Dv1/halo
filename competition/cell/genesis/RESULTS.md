# Cell Genesis

O pacote privado combina o ancestral fixado, D, os oito filhos especializados, o roteador condicional e o decoder adicional. Ele contém duas configurações reprodutíveis que compartilham os pesos ancestrais. A configuração recomendada usa os experts e o roteador e conserva os mesmos seis acertos executáveis de D. A configuração de 35,87B nominais conserva cinco desses acertos com os pesos iniciais. Os identificadores dos componentes, seus hashes e a revisão do pacote estão fixados no manifesto. [Manifesto](manifest.json) · [Revisão privada](package-receipt.json) · [Carregador](network.py)

## Primeiro ciclo de treino auxiliar

Cada um dos três braços atualizou pesos sobre as mesmas 512 sequências e 151.276 tokens supervisionados em 64 passos. O banco completo contém 896.188 posições que admitem supervisão causal a partir do segundo token de cada sequência. O primeiro ciclo usou 16,9% delas. A perda nas 64 janelas de código e as 12 edições foram medidas de novo depois do treino.

| Braço | NLL antes → depois | Edições antigas aprovadas antes → depois | Acertos de D conservados depois |
| --- | ---: | ---: | ---: |
| Parametric, 9,7M | 0,95905 → 0,95916 | 4 → 5 | 5/6 |
| Hereditary, 25,2M FFN | 0,96223 → 0,95693 | 6 → 6 | 5/6 |
| Deep, 846M | 0,93794 → 0,94100 | 5 → 6 | 6/6 |

O Deep recuperou os seis casos de D depois do treino auxiliar. Ao remontar o Genesis com seus pesos e os pesos de Hereditary depois desse ciclo, a NLL caiu para 0,92823 e o total de edições corretas subiu para sete. Foram cinco acertos conservados, dois novos e uma perda no caso `transfer/3/0`. O perfil recomendado no manifesto continua sendo a variante de experts anterior ao treino auxiliar, que preserva os seis. O placar acima usa a geração curta de retenção e as duas baterias executáveis do ensaio original. [Checkpoints auxiliares](auxiliary-checkpoints.json) · [Resultados pareados](auxiliary-results.json) · [Reintegração](reintegrate-results.json)

## Manutenções e referência hospedada

Congelei Ramda para treino e simple-statistics para avaliação. Depois de isolar regiões de edição, os controles de referência e versão anterior confirmaram 19 dos 24 reparos de treino. Nas mesmas 19 solicitações, o ancestral acertou 18/38 propostas neutras e 19/19 propostas privilegiadas. Cinco grupos tiveram recompensas diferentes e sustentam comparação dentro do mesmo prompt. As propostas que receberam a referência ficaram como possíveis fontes do professor. [Divisão por repositório](seal.json) · [Pontuação de treino](train-results.json)

Em simple-statistics, 17 das 24 regiões passaram nos controles. Duas pertenciam ao painel inicial. Acrescentei outras quatro por sorteio entre as elegíveis usando apenas os controles. Em seis tarefas externas, Qwen4 xHigh e DeepSeek 1017 Max obtiveram 20/24 aprovações cada. O painel mede substituição de um trecho indicado com o restante da revisão preparado. A fonte de avaliação das capacidades agênticas completas continua sendo o trabalho em repositórios, com localização e edição autônomas. [Seleção ampliada](extended-panel.json) · [Resultados hospedados](extended-attempts-results.json)

O desenho do primeiro Growth I usa os tamanhos medidos para estimar 39,998B nominais, com quatro blocos novos e 236 filhos adicionais. A projeção parte do Genesis integrado e supõe seleção de um membro por família. Uso de memória, custo ativo e preservação após treino precisam ser medidos em hardware. [Projeção de 40B](growth-i.json)
## Atualização sobre reparos executáveis

Os três braços realizaram 17 atualizações de PSD sobre 3.397 tokens de propostas neutras e quatro atualizações de recompensa relativa sobre 430 tokens. O limite de 512 tokens de resposta da receita de treino excluiu duas solicitações e um grupo que tinha recompensas diferentes antes da tokenização. O manifesto da comparação pareada aponta para um checkpoint Hereditary reexecutado a partir dos pesos auxiliares sob a mesma receita, publicado antes da geração xHigh. O hash desse checkpoint fixa o modelo efetivamente comparado. [Recibo das atualizações de Hereditary](published-training.json) · [Manifesto da coleta pareada](matched-protocol.json)

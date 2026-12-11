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

O desenho do primeiro Growth I usa os tamanhos medidos para estimar 39,998B nominais, com quatro blocos novos e 236 filhos adicionais. A projeção parte do Genesis integrado e supõe seleção de um membro por família. Os pesos em BF16 somariam cerca de 80 GB. Atualizar todos os novos pesos juntos com a cópia FP32, gradientes FP32 e os estados atuais do AdamW acrescentaria cerca de 66 GB antes das ativações. Esse orçamento indica fragmentar os estados do otimizador entre GPUs ou treinar os blocos em etapas. A memória, o custo ativo e a retenção deverão ser medidos em hardware. [Projeção de 40B](growth-i.json)

## Atualização sobre reparos executáveis

Os três braços realizaram 17 atualizações de PSD sobre 3.397 tokens de propostas neutras e quatro atualizações de recompensa relativa sobre 430 tokens. O limite de 512 tokens de resposta da receita de treino excluiu duas solicitações e um grupo que tinha recompensas diferentes antes da tokenização. O manifesto da comparação pareada aponta para um checkpoint Hereditary reexecutado a partir dos pesos auxiliares sob a mesma receita, publicado antes da geração xHigh. O hash desse checkpoint fixa o modelo efetivamente comparado. [Recibo das atualizações de Hereditary](published-training.json) · [Manifesto da coleta pareada](matched-protocol.json)

## Produção de experiências pelo Cell

Concluímos os 19 reparos de Ramda, com quatro propostas neutras por tarefa e por modelo. O Qwen4 fixado e o Cell Hereditary após PSD e GRPO usaram o template xHigh, as mesmas sementes por tarefa, temperatura 0,7 e a mesma regra de orçamento. O raciocínio foi encerrado aos 2.048 tokens quando permanecia aberto, com teto total de 3.072. As 152 propostas passaram pelo mesmo avaliador. [Resultados por tarefa](bounded-all-comparison.json) · [Recibo das trajetórias](bounded-all-rollout-receipt.json)

| Medida | Qwen4 | Cell Hereditary |
| --- | ---: | ---: |
| Aprovações completas | 28/76 | 32/76 |
| Reparos resolvidos em pelo menos uma tentativa | 10/19 | 12/19 |
| Média da melhor fração de testes aprovados por tarefa | 82,6% | 84,0% |
| Grupos com recompensas diferentes, de duas para quatro propostas | 6 → 11 | 6 → 9 |
| Grupos com recompensas diferentes entre propostas que executaram a suíte inteira | 8/19 | 7/19 |
| Média de padrões diferentes de testes aprovados por tarefa | 1,37 | 1,37 |
| Tarefas com mais de uma estrutura de patch após normalizar o JavaScript | 14/19 | 17/19 |
| Primeira tentativa falhou e uma posterior resolveu o reparo | 3/12 | 4/11 |

A amostra completa mudou a leitura dos quatro primeiros casos. O Cell teve mais aprovações e mais variedade estrutural. O número médio de padrões de comportamento na suíte foi igual, com um grupo executável informativo a menos. A repetição mede se uma nova proposta encontra outra solução. As tentativas foram independentes e não receberam o diagnóstico da falha anterior. O inventário de entropia está preparado em 144 contextos fixos para comparar os estágios salvos. Essa medição em GPU ficou pendente. As trajetórias graduadas de cada modelo foram materializadas em grupos de mesmo prompt para a próxima geração. [Diversidade estrutural](bounded-all-patch-diversity.json) · [Manifesto das experiências](bounded-all-experience-receipt.json)

## Custo e infraestrutura

A Hugging Face registrou US$ 82,75 em 16,55 horas de H200 no período de faturamento. Os recibos dos jobs desta etapa atribuem cerca de US$ 57 à GPU do Genesis usando US$ 5/h. Cerca de US$ 39 vieram dos jobs da avaliação xHigh nativa de orçamento amplo que encerramos. Em aproximadamente 38 minutos por job na coleta ampla, houve no máximo dois dos cinco a sete grupos planejados. O resultado dos 19 reparos usa o orçamento operacional comum. A escolha de paralelizar a avaliação ampla antecedeu a medição de vazão da decodificação. Todos os jobs dessa etapa de GPU e CPU estão encerrados. [Recibos de execução](compute-receipt.json) · [Avaliação ampla encerrada](native-wide-receipt.json)

A execução das suítes voltou para a Daytona. Autenticamos com a chave temporária do projeto e repetimos três condições em um mesmo reparo de simple-statistics. A referência e o patch passaram em 8/8. O código anterior passou em 6/8. As contagens coincidem com as da execução arquivada. O sandbox de verificação foi descartado. A conta lista um snapshot H100. A disponibilidade para carregar o Genesis inteiro em GPU na Daytona segue por medir. A Modal mostra US$ 200 de crédito promocional disponível. O diagnóstico de entropia ficou preparado localmente. [Paridade na Daytona](daytona-parity.json) · [Faturamento Hugging Face](https://huggingface.co/settings/billing)

# Primeiro descendente estrutural do Qwen4

Treinamos e salvamos dois módulos sobre o mesmo Qwen4-35B-A3B congelado. O escritor residual e os adaptadores Q/V somam **303.200 parâmetros**. O controle LoRA convencional soma **302.080**. São pesos novos, carregáveis sobre a revisão ancestral c93e56b88723044caa5fb44d752795e41f7a0cc8. O piloto qualificou a instalação, o treino e a reversibilidade da interface. O descendente conservou o desempenho agregado do ancestral nos dois ensaios. Mantemos o checkpoint como artefato experimental. [Recibo do treino](receipt.json) · [Job na H200](https://huggingface.co/jobs/4lFREDv3/6b1b25567e960a4a6334e493)

## O que o escritor aprendeu

O piloto retomou a manipulação de sinais usada no Gemma. Dois campos representam os resultados observados de dois testes de software. O texto recebido pelos dois modelos já contém essa mesma informação. A tarefa de qualificação pergunta se os resultados concordam ou divergem. O escritor opera no último token válido após o bloco de índice 27, com os mesmos pesos nos quatro fluxos residuais. Os adaptadores Q/V atuam nos índices 31 e 35. A escolha dessas camadas foi provisória.

Ambos os braços fizeram 29 atualizações sobre 116 exemplos de quatro repositórios, com uma semente. A avaliação tem 56 perguntas em dois outros repositórios, com pares de perguntas opostas sobre a mesma observação. O treino usou perda supervisionada entre os tokens Yes e No; esta execução qualifica a investigação arquitetural paralela. [Método](METHOD.md) · [Implementação](interface.py)

| Condição | Escolha entre Yes e No | Primeiro token correto entre todo o vocabulário |
| --- | ---: | ---: |
| Ancestral congelado | 53/56 | 47/56 |
| Escritor, mensagem correta | 53/56 | 47/56 |
| Escritor, mensagem zerada | 52/56 | 46/56 |
| Escritor, mensagem embaralhada | 52/56 | 46/56 |
| LoRA convencional | 52/56 | 46/56 |

Na escolha binária, a mensagem correta recuperou um caso do ancestral e prejudicou outro. Em relação ao embaralhamento, houve uma decisão binária diferente nos 56 exemplos. A instalação com saída inicial zero reproduziu os dois logits avaliados e o token de maior probabilidade para todos os exemplos. Remover o módulo recuperou esses valores ancestrais. Recarregar os pesos treinados reproduziu os valores do respectivo descendente. Uma pontuação inicial de 53/56 deixa pouca margem para medir aquisição. [Resultados e hashes](receipt.json)

## Transferência para revisão real de código

Congelamos os módulos e os aplicamos à seleção entre aprovar e devolver um patch, em dois repositórios ausentes do treino e da avaliação anterior. O conjunto tem oito implementações aprovadas no verificador e oito com regressão deliberada, construídas em pares sobre patches gerados pelo Qwen. Cada decisão recebe o contrato, o código e dois resultados de testes públicos. Outros testes determinam a classificação. Em 14/16 implementações os dois testes públicos passam, inclusive em seis implementações incorretas.

O ancestral, o escritor nas três condições e o LoRA fizeram **as mesmas 16 escolhas binárias**. Aprovaram 4/8 implementações válidas e identificaram 6/8 defeituosas, total de **10/16**. Em avaliação sem restringir o vocabulário, o primeiro token já era o Yes ou No correto em apenas 1/16 exemplos no ancestral, no escritor com sinal correto e no LoRA; com o sinal zerado, 0/16. Essa métrica conta só o primeiro token e não avalia uma resposta extensa. A transferência de competência para revisão autônoma continua sem demonstração. [Recibo de transferência](review-receipt.json) · [Job sem treino](https://huggingface.co/jobs/4lFREDv3/6b1b26ed1d2c2e31c0b2e769)

## Produção de experiências

Quatro implementações independentes por tarefa, modelo hospedado em xhigh, limite de 12.288 tokens e verificador isolado em QuickJS/WebAssembly. Em d3-array, a paginação de ticks precisava preservar a aritmética em domínios invertidos e fracionários sem materializar uma grade grande. Em quickselect, a seleção de vários ranks precisava respeitar atomicidade, duplicatas, comparadores e subintervalos. Em cada repositório, três implementações passaram e uma atingiu o limite de geração. Os seis aprovados também passaram em uma segunda bateria exploratória. Eles são candidatos à preservação. As duas falhas truncadas permaneceram no denominador e foram excluídas da seleção de reparos para PSD. A coleta custou US$ 0,04220040 de inferência. A sequência PSD → GRPO continua sendo a linha de aquisição autônoma. [Tarefas e resultados por tentativa](harder-results.json)

## Expansão paramétrica

Materializamos uma cópia dos dois tensores de FFN do expert 0 e da sua linha de roteador no bloco de índice 27, com ID proposto 256. O arquivo incremental contém **3.147.776 parâmetros BF16** copiados do ancestral. A recarga confirmou igualdade byte a byte com os pedaços correspondentes do checkpoint. O artefato é uma expansão local de um bloco; a integração no carregador, a execução como um MoE ampliado completo e o treino continuado permanecem em aberto. [Recibo dos tensores](expert-receipt.json)

No ensaio de roteamento, usamos as matrizes reais de três blocos e 1.024 vetores gaussianos sintéticos por bloco. Duplicar linhas idênticas e manter o top-8 pode dar a duas cópias do mesmo expert lugares que antes pertenciam a experts distintos. Com mais uma linha por bloco houve perda de pelo menos um expert ancestral selecionado em 27/3.072 entradas; com mais 16, em 1.020/3.072; com mais 128, em 3.029/3.072. O desempate estável favorece as linhas originais. Essas frequências dependem das ativações simuladas e da seleção dos experts. Medir o roteamento em ativações reais do ancestral é o passo anterior ao treino de uma expansão distribuída. [Diagnóstico](router-results.json)

Os dois jobs consumiram 355,35 segundos de H200 entre início e fim, aproximadamente **US$ 0,49** pela referência de US$ 5/h. O valor é estimado. As implementações de engenharia custaram US$ 0,0422 adicionais segundo o provedor. Os checkpoints e os recibos completos estão no laboratório privado e ambos os jobs chegaram a COMPLETED.

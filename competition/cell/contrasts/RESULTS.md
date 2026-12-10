# Cell — primeiros descendentes e transferência para edições de código

O braço D preservou os cinco acertos livres do Qwen4 e acrescentou um sexto no ensaio de 80 tokens. B, C e E ficaram nos mesmos cinco acertos do ancestral. O novo acerto ocorreu em um repositório. O critério de promoção definido antes do treino exigia ganhos em pelo menos dois, com preservação dos estados aprovados pelo ancestral. Os quatro adaptadores de pesquisa estão salvos. [Protocolo](METHOD.md) · [Resultados pareados](scores.json)

| Braço | Edições escritas e aprovadas / 12 | Escolha correta nas duas ordens / 12 | Apresentações corretas / 24 | Atualizações acumuladas |
| --- | ---: | ---: | ---: | ---: |
| A · ancestral | 5 | 9 | 21 | 0 |
| B · SFT | 5 | 10 | 22 | 33 |
| C · PSD | 5 | 10 | 22 | 33 |
| D · PSD → GRPO | 6 | 11 | 23 | 66 |
| E · GRPO → GRPO | 5 | 11 | 23 | 66 |

Os quatro repositórios ficaram fora do treino deste piloto. Cada um contribuiu com três estados da mesma tarefa. Dois nomes de repositório, array-uniq e strip-final-newline, também aparecem em outros estudos anteriores do Cell. As issues e os estados desta avaliação foram construídos para este ensaio. Os braços partiram do Qwen4 original, sem carregar adaptadores anteriores. As avaliações de engenharia usaram geração gulosa com esforço off e a mesma janela de código para cada braço. Cada edição proposta foi aplicada ao módulo fixado por commit e executada em QuickJS. A bateria adicional de entradas deu os mesmos totais da checagem primária no ensaio de 80 tokens. [Módulos e contratos](transfer-cases.json) · [Verificação adicional](verification-grid.json)

## O que mudou nos pesos e no comportamento

O Qwen4 foi fixado na revisão c93e56b88723044caa5fb44d752795e41f7a0cc8. Os quatro descendentes usam o mesmo LoRA de 302.080 parâmetros. O treino da segunda fase de D começou carregando o arquivo salvo de C, confirmado pelo SHA-256. As decisões e pontuações com opções foram reproduzidas após recarregar cada adaptador. O professor congelado de C recebeu o resultado da verificação e a identidade da ação aprovada. Acertou 65 das 66 apresentações de treino. A política do aluno foi normalizada sobre duas ações de código. O experimento de PSD calcula exatamente a divergência reversa nessa distribuição. O GRPO amostra grupos de oito ações no mesmo contexto e utiliza o resultado executável previamente medido de cada opção. [Treinamento](pilot.py) · [Revisões e hashes](receipt.json)

Na tarefa literalAlternatives de escape-string-regexp, o ancestral tentou fazer mais do que ordenar as alternativas por comprimento. Sua resposta terminou antes de completar o código. B e C terminaram, mas removeram alternativas curtas que eram necessárias. D entregou uma edição que passou na comparação de prefixos sobrepostos, caracteres especiais e alternativa vazia, e na bateria adicional. E também atingiu o limite de geração nesse estado. O controle de orçamento adicional investiga quanto essa diferença depende da interrupção. [Resultados por estado](scores.json)

Na comparação entre C e B, ambos acertaram os mesmos estados livres e os mesmos estados apresentados nas duas ordens. D e E tiveram o mesmo número de atualizações, o mesmo número de apresentações neutras por fase e o mesmo calendário de lotes. O tempo medido das duas fases de D somou 14,27 s após o aquecimento do job, e o de E somou 14,50 s. O cache do professor e da referência foi calculado uma vez para o experimento. D fez 528 sorteios de GRPO e E fez 1.056. Apenas 6/66 grupos da fase de GRPO de D e 13/66 e 8/66 nas fases de E continham ambos os resultados. A escassez de grupos informativos limita o contraste. [Custos e grupos por braço](scores.json)

## Dados de treino

As 21 respostas autônomas candidatas à preservação e dez revisões aprovadas sem pista passaram novamente nas baterias originais e em casos adicionais. Estes cobriram janelas sobre iteradores, propriedade de índices em arrays esparsos, alteração da fila entre chamadas ou dentro do predicado e offsets UTF-16 em combinações de quebras de linha. Para cada uma das 31 respostas, produzi um contraste entre a linha verificada e uma alteração que preservava o teste legado e parte da funcionalidade, mas falhava em outra condição. O treino usou essas decisões locais derivadas do código. As 31 respostas representam cinco tarefas em quatro repositórios. [Qualificação individual](qualification.json)

As outras duas decisões vieram de trajetórias reais de manutenção. Em addict, um novo trecho de ancoragem permitiu completar uma substituição antes rejeitada. Em sortedcontainers, corrigir a expectativa de ordem do teste fez os nove testes passarem. Nos dois casos, o patch final passou também na avaliação independente. As 33 decisões deram 66 apresentações após a troca de ordem das ações. Reconstruir os dados dos recibos e commits originais reproduziu o hash do conjunto enviado à GPU. [Manifesto do conjunto](seal.json)

O primeiro job usou 342 segundos de H200, estimados em US$ 0,475 a US$ 5/h. Os pesos e as respostas detalhadas estão no dataset privado e no laboratório local. A comprovação de linhagem é o vínculo entre os checkpoints C e D. A alegação de evolução de capacidade depende dos resultados em tarefas autônomas, da preservação e de replicação. O piloto treinou a decisão entre duas ações e avaliou também a escrita livre de uma linha. Não mediu manutenção autônoma de um repositório inteiro. [Recibo do job](receipt.json)

## Sensibilidade ao orçamento e repetição em outras tarefas

Com 240 tokens e os mesmos pesos, as 90 respostas terminaram dentro do orçamento. Nas 12 edições originais, os resultados por estado se repetiram. A e E entregaram o mesmo código completo no caso de prefixos sobrepostos e ele falhou nos testes. D manteve a aprovação nas duas baterias. O ganho desse estado sobreviveu à remoção da interrupção observada a 80 tokens.

Nos seis estados adicionais em arrify e strip-bom, os cinco braços passaram nos mesmos quatro. A tarefa de strip-bom também exigia selecionar o prefixo mais longo. O ancestral já acertava seus três estados, limitando o que esse teste podia revelar sobre aquisição. A tarefa de arrify deixou dois estados abertos, e nenhum descendente os recuperou. Os seis estados foram escolhidos depois do primeiro resultado, avaliados sem treino adicional e mantidos fora do placar primário.

O segundo job consumiu 242 segundos de H200. Os dois somaram 584 segundos e US$ 0,81 estimados. A evidência sustenta um ganho executável localizado no descendente D, com preservação dos acertos observados. Uma semente de treino, uma única edição diferencial e duas tarefas adicionais empatadas são insuficientes para atribuir superioridade geral a PSD → GRPO. D permanece um checkpoint de pesquisa, sem promoção a Cell 1.0. [Resultados da reavaliação](confirmation-scores.json)

# Cell — crescimento da arquitetura a partir do checkpoint D

Oito cópias de experts já podem participar da inferência de D preservando a escolha das famílias ancestrais. O experimento rodou no Qwen4 completo na H200, com o adaptador de D verificado por SHA-256. Em uma intervenção separada, também acrescentamos um bloco decoder completo e executamos geração com seu próprio cache. Nenhuma destas intervenções teve atualização de pesos neste ensaio. [Medições pareadas e recibo](measurements.json) · [Implementação](live.py)

## Crescimento da largura e roteamento hereditário

Expandimos o banco nativo de 256 para 257 experts nos blocos de índices 3, 8, 13, 18, 23, 27, 32 e 37. Em cada bloco, copiamos os dois tensores FFN e uma linha de roteador do expert mais frequentemente selecionado nas entradas de calibração. O incremento total foi **25.182.208 parâmetros**. Os blocos restantes mantiveram o banco original e a largura ativa continuou em oito escolhas por token nos blocos expandidos. O arquivo dos novos pesos foi salvo, recarregado e verificado. O mapa de pais e o limiar de cada bloco também estão registrados.

| Modo | Encaminhamentos para filhos | Famílias ancestrais deslocadas | Logits finais nas três entradas | Textos idênticos a D / 12 | Edições aprovadas / 12 |
| --- | ---: | ---: | --- | ---: | ---: |
| Cópias dormentes | 0 | 0 | Idênticos | 12 | 6 |
| Seleção dentro da família | 926 | 0 | Idênticos | 12 | 6 |
| Competição plana no top-8 | 2.154 | 2.154 | Desvio relativo de 14,55% | 2 | 6 |

A contagem cobre 4.488 posições token-bloco de três entradas de avaliação. Na seleção por família, o roteador ancestral escolhe as oito famílias e determina seus pesos. Quando a família que ganhou uma cópia está presente, o escore do roteador filho decide se ela ou o pai executa aquela contribuição. O limiar foi fixado com as entradas de calibração. Em 926 das 2.220 posições em que os pais selecionados receberam uma vaga, um filho assumiu essa vaga. Zerar as projeções de saída dos filhos alterou os logits finais em até 2,578125. Esse controle verifica que as cópias estavam no caminho efetivo de cálculo.

Na competição plana, o filho entrou diretamente na seleção global. O total de aprovações também foi seis, mas o modelo perdeu uma edição anteriormente correta em array-differ e ganhou outra em escape-string-regexp. A seleção por família conservou os mesmos seis acertos e as mesmas 12 respostas textuais. As cópias começaram com pesos idênticos aos dos pais. A estabilidade após especialização é uma hipótese para o próximo treino.

## Crescimento de profundidade

Acrescentamos à pilha de 40 blocos uma cópia independente do bloco de atenção completo 39, instalada no índice 40. O novo bloco e sua porta escalar acrescentaram **846.023.425 parâmetros totais**. A porta controla quanto da diferença entre a transformação do novo bloco e a entrada entra no residual.

Com a porta a zero, o bloco foi chamado 164 vezes entre as medições e a geração com cache. Os três vetores de logits e os 12 textos coincidiram com D. A porta a 0,01 produziu desvio relativo de 0,55% nos logits. A pilha voltou aos logits originais depois da remoção da cópia. Trata-se de um ensaio de inserção terminal de um bloco de atenção. A réplica da camada é reconstruída a partir do ancestral pela receita; este resultado não cobre inserções arbitrárias no meio de blocos recorrentes, treino da camada ou serving distribuído.

## Escala de LoRA e destino do programa

Em controles distintos, conservamos o LoRA original de D e instalamos ramos de saída inicialmente zero nas quatro projeções que ele já modificava. **2.990.080 e 10.004.480 parâmetros totais** preservaram os três vetores de logits e os 12 textos do modelo completo. A equivalência foi medida nestas entradas e em geração gulosa com cache a 240 tokens. Ela qualifica duas origens de treino com capacidades distintas. A referência proporcional aos 71.776 parâmetros de 270M no Gemma equivale a cerca de 9,30M em 35B nominais.

A meta de 120B é uma meta de arquitetura. A rota de expert upcycling já tem um mecanismo testável para transmitir vagas de roteamento aos descendentes. O próximo contraste estrutural deve treinar as cópias a partir desta inicialização com um corpus mais amplo, medir especialização, transferência e regressões, e acompanhar a distribuição de carga por família. O crescimento de largura, a inserção de blocos e a adição de escritores residuais respondem a perguntas distintas. A qualidade geral de um foundation model também exige avaliação de linguagem e capacidades fora das tarefas de engenharia do Cell.

O job estrutural terminou em 224 segundos de H200, aproximadamente US$ 0,31 a US$ 5/h. Os oito experts estão em um artefato incremental privado que depende do ancestral, de D e da regra de roteamento. O checkpoint integral de 120B permanece uma meta futura.

## Próximo teste de especialização

Manter as oito famílias e os pais congelados no primeiro treino. Atribuir exemplos novos às cópias, usando o roteamento por família já verificado. Comparar o treino apenas dos filhos com o treino dos filhos mais um roteador condicional. A decisão dura por limiar usada neste ensaio não fornece por si só um gradiente para aprender o encaminhamento. Uma alternativa a testar é medir no corpus de treino a diferença de perda entre usar o pai ou o filho na mesma posição e supervisionar o roteador condicional com esse resultado. Reservar problemas e repositórios inteiros para avaliação. Medir carga por expert, uso efetivo dos filhos, aquisição, regressões e custo por token. Manter o top-8 e reportar separadamente o custo de calcular os dois caminhos durante a formação dos alvos.

Usar o controle LoRA de 10.004.480 parâmetros em uma comparação de escala com o de 2.990.080 e D, mantendo o mesmo corpus e a mesma política de avaliação. Os 25.182.208 parâmetros dos oito experts e os 846.023.425 do bloco completo são outros mecanismos, com custos ativos distintos. Antes de extrapolar para 120B, comparar curvas de qualidade e retenção em função dos tokens de treino e das horas de GPU, com medidas gerais de modelagem de linguagem em paralelo às tarefas de engenharia.

## Restauração independente

Um segundo processo em H200 remontou D e as oito famílias a partir dos pesos incrementais e dos metadados congelados. Reproduziu os logits, as 12 edições e as 926 admissões de filhos da execução original. Essa verificação de inicialização consumiu 172 segundos, estimados em US$ 0,24. [Recibo](restore-receipt.json)

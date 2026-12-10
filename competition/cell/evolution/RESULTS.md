# Cell — experiências de recuperação e expansão do Qwen4

## O que o modelo entregou ao atingir o limite

Na coleta de 18 implementações autônomas, 11 módulos passaram nos seis testes. Das sete respostas encerradas por limite, cinco tinham o campo de resposta vazio. O modelo começou a emitir código nas outras duas. Em `chunkify` entregou a função legada e parou na assinatura de `windows`. Em `array-move` parou durante o cálculo do número de itens a mover. Nenhum fragmento passou na análise sintática de módulo. Essas chamadas permitiam uma única resposta, sem ferramentas nem arquivos intermediários. Um campo vazio só estabelece a ausência de código entregue. [Resultados por chamada](collection.json)

Selecionei a primeira resposta vazia e o primeiro fragmento de cada um dos dois repositórios afetados. Cada estado teve duas novas chamadas por condição. O prefixo continha o enunciado e o conteúdo que tinha chegado ao usuário. Sem conteúdo entregue, a nova chamada era uma retomada pelo enunciado. O estado interno do provedor ao interromper a geração é inacessível.

| Estado de partida | Revisão neutra, 12.288 tokens | Pista para priorizar a entrega, 12.288 | Revisão neutra, 24.576 |
| --- | ---: | ---: | ---: |
| chunkify, resposta vazia | 0/2 | 0/2 | 1/2 |
| chunkify, assinatura de windows | 0/2 | 0/2 | 2/2 |
| array-move, resposta vazia | 0/2 | 2/2 | 2/2 |
| array-move, cálculo incompleto | 2/2 | 1/2 | 1/2 |
| **Total aprovado** | **2/8** | **3/8** | **6/8** |

O orçamento maior produziu oito módulos executáveis. Seis passaram. Um falhou no caso relatado e outro passou nele, mas falhou em duas condições adicionais. A comparação cobre quatro estados escolhidos depois de observar as interrupções, com dois sorteios por estado e braço. O objetivo do orçamento maior foi distinguir problemas de entrega de problemas funcionais. [Protocolo e replays](replay.py)

## Um patch intermediário recuperável?

O patch de `chunkify` produzido no braço de orçamento maior passou no exemplo relatado. Falhou em janelas parciais ao fim da entrada e em passos maiores que a largura da janela. Fiz duas comparações exploratórias a partir exatamente desse módulo e do mesmo histórico visível, com 24.576 tokens por revisão. Na primeira, nenhuma das duas revisões neutras nem das duas com pista conceitual passou em tudo. Na segunda, um novo controle teve 0/2 e o braço que recebeu uma comparação executada com resultado falso também teve 0/2. O exemplo exposto usou largura 1 e passo 2. Nenhuma das oito revisões passou em uma grade adicional de 360 combinações de comprimento, largura, passo e inclusão da janela parcial. A grade foi definida após as primeiras quatro revisões e antes das quatro últimas. Em uma das revisões com o exemplo executado, o modelo acertou as duas condições secundárias e passou a falhar no caso relatado. Este estado rende um exemplo verificável de regressão durante o reparo e continua aberto para aquisição. [Resultados das oito revisões](grid-results.json) · [Grade](unseen-windows.json)

## Outros tipos de recuperação

Na segunda coleta, seis tentativas por tarefa usaram 24.576 tokens. Em `yocto-queue`, cinco módulos passaram e uma chamada terminou com erro 502 do provedor. Em `trim-newlines`, cinco módulos passaram na avaliação auditada. Meu teste original exigia especificamente `RangeError`, embora o enunciado só exigisse rejeitar o valor. As cinco implementações rejeitavam corretamente com `TypeError`. Mantive os vereditos originais e auditados sobre as mesmas respostas. O sexto módulo continha um erro de sintaxe no código legado. Na revisão, 2/2 passaram com o diagnóstico do parser e 2/2 na revisão neutra. [Contratos originais](followup-contracts.json) · [Recibos](collection.json)

Indexei cinco exemplos nas oito trajetórias originais dos dois repositórios de treino `addict` e `sortedcontainers`. Cada registro aponta para ações, observações, resultado das suítes independentes e uma tentativa bem-sucedida da mesma tarefa. A seleção foi retrospectiva. Uma mesma trajetória pode entregar uma recuperação operacional e ainda falhar na funcionalidade pedida. [Evidência por turno](action-evidence.json)

| Categoria | Observação |
| --- | --- |
| Patch parcialmente correto | Em sortedcontainers-1, a lista simples passou. O caminho por chave e a validação do limite no intervalo vazio falharam. |
| Regressão | Em addict-4, dois testes legados de setdefault falharam após uma edição. Os 128 testes públicos voltaram a passar no turno 24. A avaliação independente ainda encontrou falha em get_path. |
| Exploração e passagem à ação | Em addict-1, cinco chamadas consecutivas de pytest antecederam a primeira edição aceita no turno 22. A tentativa 3 começou a editar no turno 11 e foi aprovada. A diferença de turno é observacional. |
| Falha de edição | Em addict-2, a substituição foi rejeitada no turno 20. O modelo releu o arquivo e aplicou uma edição no turno 22. O patch final passou. |
| Interpretação de teste | Em sortedcontainers-3, o modelo escreveu uma expectativa crescente para dados ordenados com chave decrescente. Corrigiu a expectativa e executou novamente os nove testes. As suítes independentes também passaram. |

O exportador privado separou 21 módulos autônomos aprovados, com 21 respostas distintas nas cinco tarefas das duas coletas. São candidatos a preservação e várias respostas correspondem ao mesmo problema. Os exemplos observacionais ficam identificados à parte. A inferência hospedada identifica o modelo e o provedor. O recibo não fixa a revisão de pesos servida. [Exportador](preservation.py)

## O escritor em geração livre

Reutilizei os adaptadores congelados e conferi o SHA-256 de ambos. Os 16 módulos de d3-array e quickselect foram avaliados antes e depois das edições. O modelo pôde gerar KEEP ou propor uma substituição de trecho, sem gramática imposta. Os cinco braços receberam o mesmo texto, decodificação gulosa, esforço off e 320 tokens. A mensagem neural foi injetada só na última posição do prompt. Cada braço teve cinco respostas interrompidas. A contagem de preservação exige uma resposta válida e uma suíte aprovada. Uma saída truncada conta como falha de entrega, separada de uma edição que efetivamente quebrou código correto. [Avaliação das 80 respostas](free-grades.json)

| Braço | Reparos de 8 módulos defeituosos | Preservações de 8 corretos | Regressões por edição aplicada |
| --- | ---: | ---: | ---: |
| Ancestral | 2 | 5 | 1 |
| Escritor, mensagem correta | 3 | 5 | 1 |
| Escritor, mensagem zerada | 2 | 6 | 0 |
| Escritor, mensagem embaralhada | 3 | 5 | 1 |
| LoRA convencional | 3 | 6 | 0 |

Zerar a mensagem mudou a sequência gerada em 5/16 estados e o veredito em dois, em sentidos opostos. Com a mensagem correta, o escritor reparou mais um caso de d3-array e introduziu uma regressão em quickselect. Nesse último, os 13 testes passavam antes da edição. Depois dela, falharam ordem de saída, saída para vetor tipado e seleção no vetor grande. Embaralhar mudou a mensagem efetiva em apenas 4/16 estados, a geração em dois e o veredito em zero. O sinal altera ações durante geração livre. O ensaio não sustenta promover o escritor por desempenho de engenharia. [Protocolo](PROTOCOL.md) · [Avaliador](grade_free.py)

## Expansão de experts

Usei 804 ativações reais de treino e 320 de avaliação, separadas por repositório no bloco 27. A cópia e uma linha nova de roteamento tiveram 16 atualizações. Enquanto a cópia está excluída do top-8, uma perda auxiliar compara sua saída com a mistura produzida pelos experts ancestrais. As estratégias usam as mesmas ativações, alvos, minibatches e otimizador. As medidas são sobre a saída local dos experts roteados, recalculada em FP32. A saída final do modelo e o desempenho em tarefas não foram medidos nesse ensaio. [Implementação](expert.py)

O expert 0 apareceu em 0/320 posições de avaliação. Nenhuma cópia entrou no top-8 nesse conjunto. Fiz um segundo ensaio escolhendo o expert mais frequente exclusivamente no treino. O expert 74 apareceu em 701/804 posições de treino e 252/320 de avaliação. A seleção adicional ocorreu após o resultado do expert 0. [Expert 0](expert-zero.json) · [Expert 74](expert-active.json)

| Estratégia para o expert 74 | Admissões da cópia no início | Desvio relativo inicial | Admissões após 16 atualizações | Desvio relativo final |
| --- | ---: | ---: | ---: | ---: |
| Duplicação convencional | 245/320 | 29,9% | 232/320 | 25,4% |
| Dormente, liberação após o treino auxiliar | 0/320 | 0% | 245/320 | 28,2% |
| Progressiva, aumento gradual do escore | 0/320 | 0% | 235/320 | 26,1% |

O desvio é a norma da diferença dividida pela norma da saída ancestral. Na primeira atualização dormente, a norma do gradiente da projeção de entrada do expert foi 24,65 e a da linha do roteador foi zero. A saída permaneceu idêntica enquanto a cópia ficou excluída. A liberação integral provocou uma mudança brusca. No braço progressivo, as admissões passaram por 0, 25, 125, 203, 232 e 235 posições nas seis medições. O resultado distingue mecanismos de ativação e não demonstra aquisição hereditária. [Recibo dos dois jobs H200](gpu-receipt.json)

## Custo e decisão

Os 66 recibos de inferência somam US$ 0,287435. Os dois jobs H200 terminaram com 671 segundos em execução, estimados em US$ 0,93 a US$ 5/h. A avaliação JavaScript usou QuickJS local. As observações de ações em Python vieram das trajetórias anteriores na Daytona. O próximo experimento de PSD deve comparar intervenções de edição e de interpretação de testes em repositórios de treino distintos, com o mesmo estado inicial em cada par e um teste de preservação após o reparo. As 21 implementações autônomas ficam disponíveis para o controle de preservação. A aquisição e sua retenção pelo descendente exigem treinamento e avaliação independente.

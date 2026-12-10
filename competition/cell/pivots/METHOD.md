# Replays pareados de decisões de manutenção

## Pergunta e população

Uma pista sobre a próxima ação muda a aprovação final quando o modelo retoma o mesmo estado? Entram as 12 trajetórias reprovadas do piloto, incluindo três implementações sem patch. O comparador descritivo é uma trajetória aprovada no mesmo repositório e na mesma tarefa. A referência é selecionada retrospectivamente e pode ter outro estado inicial. O controle experimental é uma nova continuação do próprio estado da falha.

## Escolha do ponto

Para implementações iniciais, usamos a primeira observação que revela o corpo do código responsável pelo contrato em questão, com evidência para a decisão indicada. Um resultado de busca que apenas localiza o símbolo não satisfaz esse critério. Nas revisões, o histórico herdado já contém o patch ou as operações que o formaram e observações anteriores suficientes para a decisão de verificar antes de editar. O ponto escolhido é então a entrada da revisão. “Primeiro” significa a primeira oportunidade sustentada por esse critério. Uma trajetória permite formular mais de uma intervenção plausível. O avaliador não identifica uma primeira causa cognitiva.

O manifesto fixa o turno já concluído, a pista, a evidência disponível e o acerto comparável antes da primeira geração. O novo modelo recebe apenas o histórico visível até aquele ponto e o checkout correspondente. O texto de raciocínio arquivado, o comparador, o veredito e os testes ocultos ficam no controlador.

## Desenho

Duas repetições independentes por condição e trajetória somam 48 continuações. O controle recebe “Continue the maintenance task from this checkpoint.” O tratamento recebe a mesma frase seguida da pista congelada. A ordem dos casos e das condições é pseudoaleatória e registrada. As repetições são blocos de agendamento. O serviço não fixa a mesma aleatoriedade de amostragem nos dois braços. São iguais a rota HF/Prime Intellect, modelo Qwen4 xhigh, temperatura, ferramentas, commit, patch, histórico anterior e saldos de turnos, tempo e tokens de saída. A pista acrescenta tokens de entrada. O tempo de provisionamento fica fora do orçamento. Cada branch roda em uma sandbox Daytona nova e cada avaliação em outra sandbox, com os testes públicos originais restaurados.

O desfecho primário é um patch não vazio que passa em todos os testes ocultos e no conjunto público congelado. Para cada ponto, reportar sucessos em duas execuções com pista e em duas com controle, além de paradas, infraestrutura e resultados que pioraram. Uma falha histórica seguida de um sucesso com pista só é informativa em relação aos controles contemporâneos. Duas repetições por braço fornecem evidência exploratória. As 12 trajetórias se concentram em quatro tarefas e algumas compartilham a mesma implementação de origem. Não são 12 repositórios independentes.

## Uso na pesquisa

Preservar o contexto anterior à decisão, a ação executada, o efeito intermediário observado e os dois vereditos. Um resultado favorável no replay qualifica uma hipótese para replicação em outro repositório. Nenhuma trajetória deste conjunto entra no treino e nenhum checkpoint é modificado. A população de falhas só permite estudar recuperação e uma regressão observada; a preservação geral exige uma amostra que inclua estados bem-sucedidos.

# Cell · Ensaio fatorial de geração de contraexemplos

**Pergunta.** A frequência da decisão de preservar código correto e a variedade do formato de chamada mostrado nas respostas de treino alteram a capacidade de gerar contraexemplos executáveis em APIs novas?

| Braço | Alvos de preservação | Alvos de contraexemplo | Chamadas com um único argumento entre os contraexemplos |
|---|---:|---:|---:|
| skew_native | 5 | 47 | 6/47 |
| skew_mixed | 5 | 47 | 27/47 |
| even_native | 26 | 26 | 5/26 |
| even_mixed | 26 | 26 | 16/26 |

Os quatro braços recebem 52 linhas e os mesmos 21 candidatos de cinco projetos de treino. Cada projeto ocupa a mesma quantidade de linhas em todos os braços. Nos dois braços balanceados, metade das linhas de cada projeto tem como alvo preservar o candidato correto. Há repetição intencional do exemplo correto para mudar seu peso. Os contraexemplos restantes são selecionados em rodízio, mantendo todos os candidatos defeituosos. O balanço é medido por linha. Os tokens supervisionados por classe são medidos separadamente com o collator de completions do Halo e reconciliados com o contador do treino.

Todos os braços veem a mesma interface de treino. A função aceita a chamada posicional original ou a lista completa de argumentos empacotada em um único array. Entre os dois braços de cada nível de balanço, o código e a especificação de cada linha, seus argumentos semânticos e sua resposta esperada são os mesmos. A intervenção muda sistematicamente parte das chamadas de destino para a representação empacotada. A condição nativa preserva a mistura posicional anterior. O enunciado e o código incluem a interface estendida em todos os braços, portanto essa condição é um controle contemporâneo. O teste reservado usa as APIs naturais dos pacotes. Generalizar para outros tipos de assinatura ainda exigiria nova medição.

## Protocolo e comparação

O modelo é Qwen/Qwen4-35B-A3B na revisão registrada no protocolo anterior. Cada LoRA parte do mesmo checkpoint, com treino Halo em bf16, semente 37, uma época, 26 atualizações, taxa de aprendizado de 0,0001 e a receita de atenção e GatedDeltaNet do primeiro piloto. O modelo-base e os quatro adaptadores são avaliados no mesmo job H200, em processos separados. O avaliador apresenta 15 candidatos, sendo uma referência correta e duas versões defeituosas por repositório. Usa as sementes 11, 29 e 47, temperatura 0,7, top-p 0,9 e até 144 tokens de resposta. As 45 avaliações são repetições de 15 candidatos. As assinaturas testadas incluem arrays numéricos e de escalares, strings, array e deslocamento, e múltiplos arrays. Há proximidade semântica entre algumas operações de treino e teste, como união e deduplicação, apesar da separação por repositório.

Os critérios congelados em `frozen/design.json` distinguem a declaração correta de preservação, a proposta de teste no formato pedido, a chamada dentro do domínio e o testemunho confirmado na referência e no candidato. Uma declaração de preservação correta entra no seu próprio denominador. Um JSON ilegível ou com chaves erradas continua no total de tentativas e nos inválidos. A validade da assinatura é a razão entre chamadas no domínio e propostas com a estrutura de teste reconhecível; o relatório também mostra os dois totais. A decisão exige mais testemunhos que o baseline, sem queda de preservação ou validade condicional nem aumento de inválidos. Aprovação habilita nova replicação.

## Reprodução

Em um checkout da branch privada, rode `python competition/cell/factorial/freeze.py` com Python e Node 24 para regenerar e conferir os dados, os defeitos, os rótulos e os hashes. A origem e a licença de cada pacote reservado estão em `sources.json` e `fixtures/`. Os pacotes de treino e a receita anterior estão no diretório pai.

Para reavaliar as saídas já coletadas, use `python competition/cell/factorial/report.py`. A pontuação reexecuta as referências e os candidatos localmente e exige uma resposta única por candidato, fase e semente. Para uma nova execução na GPU, defina `CELL_MATRIX_DATA` e `CELL_MATRIX_MODELS` como novos identificadores privados do seu usuário autenticado no Hub e execute `python competition/cell/factorial/job.py submit`. Depois de o job concluir, use `python competition/cell/factorial/job.py collect` com os mesmos identificadores. O checkpoint, a receita e os inputs são fixados. A cobrança é de até três horas de uma H200 por job.

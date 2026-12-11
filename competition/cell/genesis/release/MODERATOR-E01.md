# Cell Genesis Moderator

O treino parte de Cell Hereditary `halo-grpo` e usa os 64 exemplos E01 do commit `1ee5c5b7bdd818f1067d57b9653788fb15e67f47` no contrato do SNE Moderator. A reprodução em CPU na Daytona validou os hashes, renderizou o template Qwen4 com reasoning desligado e mascarou todo o enunciado. Os alvos ficaram com 5.181 tokens supervisionados, incluindo fim de mensagem. A maior sequência completa tem 583 tokens. [Qualificador e avaliador](moderator_cpu.py)

O painel independente usa oito casos em quatro pares, fundamentados em ensaios executados contra revisões fixadas de `sindresorhus/escape-goat` e `sindresorhus/p-limit`. A auditoria cobriu 216 arquivos JSON e JSONL dos registros do Cell e do dataset da release. Ela encontrou menções a Packaging, HTTPX e JSON Schema, sem correspondência literal com as onze revisões indexadas do E01 e do GIBench. Um painel preliminar foi rejeitado por incluir a revisão de Yocto Queue que já aparece no ensaio estrutural do Cell. O fixture de p-limit ainda usa essa biblioteca como dependência fixada. Avaliamos alegações sobre p-limit. A auditoria cobre registros locais e coincidências literais de repositório e revisão. A proximidade semântica e a exposição no pré-treino do ancestral permanecem incertas.

O protocolo utiliza Qwen4 ancestral, Cell Hereditary `halo-grpo` e Cell Moderator E01. Os três usam amostragem a temperatura 0,3, top-p 0,95, top-k desabilitado, reasoning off, máximo de 112 tokens e sementes 11, 29 e 47. O maior alvo de desenvolvimento mede 110 tokens. Os alvos do painel vão de 31 a 39. O avaliador aplica o contrato JSON original, calcula veredito fundamentado, aceitação indevida, recall de alegações sustentadas, respostas inválidas e consistência dos pares. Respostas fora do contrato contam como inválidas. Infraestrutura incompleta impede fechar a matriz. O critério principal é o descendente superar ambos os controles em veredito fundamentado. O teste em CPU com 72 respostas sintéticas verificou o avaliador e a matriz.

## Projeção para uma H200

A avaliação anterior gerou 10,35 tokens/s. A comparação dos horários dos commits privados com a duração das chamadas de geração detalhou os 23,98 minutos de sobrecarga. Os intervalos entre respostas incluem chamadas ao Hub e outras atividades entre gerações.

| Fase medida no GRPO anterior | Tempo |
| --- | ---: |
| Início do worker até congelar o candidato, incluindo 114,4 s no laço de treino | 8 min 21 s |
| Intervalos entre respostas do mesmo braço após descontar a geração | 14 min 06 s |
| Transição para o ancestral, descontada sua primeira geração | 42 s |
| Inicialização, encerramento e diferenças de relógio | 49 s |

O job independente de Halo SFT sobre 21 reparos usou 8 min 17 s do início ao fim, incluindo a recarga e a verificação do delta. O laço de treino registrou 85 s para 12.828 tokens de entrada e 1.366 supervisionados. O E01 tem 64 exemplos e 5.181 tokens supervisionados. O histórico de SFT é uma referência operacional, com escala e dados diferentes. [Recibo do Halo SFT](halo-repair-sft-results.json)

A 8 tokens/s, os 8.064 tokens do teto das 72 respostas ocupam 16,8 minutos. Restam 19,2 minutos para as demais operações com US$ 3,00 e 16,2 minutos com uma reserva de US$ 0,25. A projeção de US$ 3,40 aplicava a sobrecarga do job anterior integralmente, inclusive o tempo entre 36 gravações individuais.

Para medir o ancestral com o Qwen4 residente, a geração desse braço ocorre antes de instalar os hooks e expandir os bancos dos experts. Após instalar o Cell, o worker precisa comparar os logits da sonda do pai antes do treino e após restaurar os pesos originais. O delta do descendente deve passar por recarga estrita e reproduzir os logits do estado pós-treino. A checagem dos 1.003 tensores congelados continua aplicável. As gravações podem ser agrupadas ao fim de cada braço, mantendo os resultados já persistidos se uma fase posterior falhar.

O template Qwen4 encerra `<think></think>` no próprio prompt no modo off. O limite contabiliza todos os tokens gerados, inclusive o fim de mensagem. No novo protocolo, a parte visível concentra esse orçamento. Os comprimentos dos alvos medidos em CPU qualificam o formato e deixam em aberto a taxa de respostas completas dos modelos. Uma verificação com dados de desenvolvimento é necessária para medir essa taxa sem consultar o painel congelado.

## Persistência e qualificação de lotes

O primeiro job encerrou no gate do ancestral. Seu worker passava somente `248046` (`<|im_end|>`) como token de encerramento, embora a configuração oficial também liste `248044` (`<|endoftext|>`). A correção usa os dois. O log anterior não contém os tokens gerados. O novo worker grava JSONL local com sincronização em disco antes do gate. Cada linha guarda texto bruto, IDs de tokens, motivo de fim, token de parada e forma do JSON. O Hub recebe um commit por braço, inclusive se um gate do braço falhar. Um encerramento forçado do contêiner antes do envio ainda pode perder o diário local. Uma resposta sem encerramento válido continua inválida no placar. [Worker](moderator_job.py)

A Daytona executou um Qwen4MoE reduzido em FP32, com Transformers 5.26.0, e os hooks reais de roteamento do Cell instalados em um bloco de 256 experts com um descendente adicional. Em sete contrastes por linha, lotes de duas ou quatro entradas reproduziram as decisões de roteamento e os tokens de geração gulosa. A maior diferença absoluta de logits foi 8,94 × 10⁻⁸. A sonda verificou as dimensões por linha dos caches convolucional, recorrente, de chaves e valores e dos estados de compressão. O teste usa os kernels de referência em CPU e os pesos sintéticos do modelo reduzido. [Sonda reproduzível](moderator_batch_probe.py) · [Recibo Daytona](moderator-batch-qualification.json)

O worker de avaliação segue sequencial. Para ativar lotes na H200, a qualificação precisa cobrir o checkpoint 35B com os patches Halo, o adaptador D e as oito famílias, além de medir vazão e memória. A comparação amostrada exige geradores aleatórios por caso e semente, para que reorganizar o lote não mude a sequência de sorteios atribuída a cada caso. O cenário de custo continua usando a vazão sequencial.

### Retomada com os dois tokens de encerramento

A H200 foi limitada a 1.872 segundos e US$ 2,60, incluindo as seis gerações de desenvolvimento. O gate interrompeu a execução após o primeiro caso de desenvolvimento do ancestral. O diário privado confirmou 112 tokens, sem nenhum dos dois tokens de encerramento oficiais. O Qwen4 abriu uma cerca Markdown em torno do JSON e a saída terminou antes de fechar o objeto. A resposta também ficou fora do contrato de JSON puro desde o início. Essa única geração levou 44,078 segundos a frio e não basta para estimar a vazão sustentada.

O job consumiu 134,582 segundos de H200 e US$ 0,1869 estimados. O teste reservado, o SFT e a avaliação em lotes no 35B permanecem pendentes. [Recibo do job](https://huggingface.co/jobs/4lFREDv3/6b1c288ccc12545d656171af)

### Protocolo compacto v2

Os três braços recebem um contrato de duas chaves, `veredito` e `evidencias`, com reasoning off e teto de 48 tokens. A restrição permite qualquer veredito previsto pelo contrato e qualquer conjunto válido de IDs oferecidos no enunciado. A ordenação canônica dos IDs evita representações duplicadas. O conjunto vazio é permitido para evidência insuficiente, conforme o contrato original. Cada trajetória válida termina no EOS. Os dados de referência ficam no avaliador. O worker usa a mesma gramática nos três braços.

A Daytona qualificou 224 caminhos em 16 esquemas de evidências no tokenizer fixado do Qwen4. O maior caminho usa 25 tokens incluindo EOS. Nove gerações amostradas num modelo sintético com Transformers 5.26.0 exercitaram a mesma interface de restrição. Um controle de 72 respostas verificou que a métrica principal continua exigindo veredito correto e o conjunto correto de evidências. Os mesmos 64 exemplos E01 foram renderizados com os alvos compactos e totalizam 1.209 tokens supervisionados. O painel reservado original mantém o mesmo SHA-256.

Em desenvolvimento, o Qwen4 via DeepInfra em BF16 sob OpenRouter produziu dois JSON válidos, usando 24 e 20 tokens. O custo informado foi US$ 0,0000585. A API usou seu próprio suporte a JSON Schema. Esses resultados verificam o formato no provedor e deixam a equivalência com o worker residente em aberto.

O plano compacto foi congelado com 72 gerações de teste, seis de desenvolvimento e limite de 1.735 s na H200, equivalente a US$ 2,4097 à tarifa de US$ 5/h. A projeção reservou 7 min 48 s para geração com 48 tokens por resposta e 8 tokens/s.

### Resultado do v2 no painel independente

A Daytona pontuou as 72 respostas. Cada um dos três braços obteve 8/8 em veredito e 6/8 em veredito com fundamentação, em cada semente. Os três produziram as mesmas escolhas nos 24 contrastes por caso e semente. No par sobre a profundidade de decodificação de entidades HTML, todos citaram os dois registros onde o padrão de referência exige um registro diferente em cada caso. Os três tiveram zero respostas inválidas, zero aceitações indevidas e recall integral das alegações sustentadas. O maior comprimento observado nos três braços foi 21 tokens. O resultado ficou abaixo do critério de promoção, que exigia ganho frente ao pai e ao ancestral. A retenção em manutenção permanece pendente.

O Halo SFT completou 64 atualizações e 1.209 tokens supervisionados. A comparação independente dos arquivos confirmou mudanças em 14 dos 16 tensores descendentes. O worker verificou os 1.003 tensores congelados e reproduziu bit a bit os logits da sonda após restaurar o pai e recarregar o delta do Moderator. O SHA-256 do delta foi conferido após download privado.

A primeira execução misturou o tempo de uma geração a frio com o da segunda, a quente, e seu gate interrompeu o job antes do painel. A recuperação estimou a vazão pelos tempos a quente e manteve todos os braços e dados. O treino e a avaliação concluíram juntos numa única H200 residente em 687,564 s. Somados aos 167,781 s iniciais, o total foi de 855,345 s e US$ 1,1880 estimados. [Job de recuperação](https://huggingface.co/jobs/4lFREDv3/6b1c2c2e83f78225c49d21b6)

A decisão de lançar fica condicionada a uma projeção conservadora com o mesmo Qwen4 residente, a troca verificada dos tensores dos experts entre os dois perfis Cell e a gravação agrupada das trajetórias. Essa janela de GPU cobre somente aquisição. A retenção em manutenção exigirá uma avaliação pareada adicional com o pai e o descendente.

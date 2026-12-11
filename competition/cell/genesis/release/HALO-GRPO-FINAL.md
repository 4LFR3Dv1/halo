# Ensaio do Cell Hereditary com Halo Offline GRPO

O treinador oficial parte do checkpoint Hereditary `post-psd` e atualiza somente os 16 tensores FP32 dos oito experts descendentes. Os exemplos de Ramda são grupos de quatro propostas xHigh arquivadas com recompensas de execução. O plano completo contém 19 grupos e 157.813 tokens gerados antes da reconstrução das sequências. O plano reduzido contém os seis grupos informativos mais curtos de reparos distintos e 45.267 tokens arquivados. A seleção foi fixada antes do job e o plano completo começa pelos mesmos seis grupos. [Prova e proveniência](HALO-GRPO.md)

O treinador usa um grupo por atualização, quatro passos de acumulação, AdamW novo com taxa de aprendizado de 0,00001, REINFORCE com normalização z-score e KL zero. O carregador valida a identidade do pai e a tokenização do treinador antes do primeiro passo. O retorno à versão reduzida, se necessário, usa somente o estado dos filhos no sexto passo. A projeção após o aquecimento usa o pior tempo por token observado nos passos quentes, já considerando os tokens do enunciado juntamente com os da resposta, com margem de 30%. Os pesos congelados são verificados por SHA-256. A recarga do delta em uma instância fresca compara os pesos dos filhos e os logits da sonda com o estado antes da gravação.

A avaliação usa seis reparos de `angus-c/just` em versões públicas fixadas e inéditas nos experimentos do projeto. As seis suítes de referência passaram nas 155 asserções. As versões anteriores falharam em cada tarefa. A simulação em CPU verificou o formato e a pontuação das 36 gerações. A GPU recebe apenas os enunciados e hashes do painel. A Daytona conserva as referências e executa as suítes após a geração.

| Reparo | Revisão | Asserções da referência |
| --- | --- | ---: |
| Objetos com propriedades do tipo Symbol | `06e0e7d5` | 30 |
| Clonagem de Set e Map | `1392dd77` | 38 |
| Variáveis aninhadas em templates | `e028611f` | 6 |
| Comparação de primitivas e wrappers | `c366d391` | 49 |
| Argumentos excedentes em aplicação parcial | `a0f79db5` | 15 |
| Detecção de quadrados na primalidade | `6c782d90` | 17 |

A comparação usa modo Low, teto de 3.072 tokens, três sementes pareadas, a mesma configuração de geração e o mesmo extrator. Após o Cell, o job descarrega o modelo e carrega o Qwen4 original do cache de shards fixado. Cada resposta recebe identidade, semente, digest do enunciado e recibo privado. O teto da execução é de 79 minutos e uma tentativa a US$ 5 por hora. A fase de treinamento e congelamento tem 24 minutos. Uma tentativa que esgota os tokens é uma observação válida do protocolo. Uma geração interrompida pela infraestrutura fica ausente do placar.

O primeiro agendamento terminou antes da GPU com HTTP 429 ao baixar a imagem. Na recuperação pelo digest oficial, o pacote chegou à H200 e falhou na importação de um utilitário do lançador antes do treino. Esses 41,808 segundos reduziram a janela do job corrigido para 78 minutos, dos quais 23 para treino e 55 reservados para geração. A validação em CPU importou o worker empacotado a partir de um diretório temporário.

O job corrigido treinou os 19 grupos e supervisionou 157.874 tokens. O primeiro passo consumiu 77,5 segundos e os demais, juntos, 36,9 segundos. A atualização modificou os 16 tensores dos filhos. Os 1.003 tensores congelados conservaram seus hashes e o delta restaurado reproduziu os logits da sonda. Conferimos o SHA-256 da gravação privada após um download independente. [Recibo privado do checkpoint](https://huggingface.co/datasets/4lFREDv3/cell-structural-probe-dev01/blob/60a9d59f410b6fcf184d537e7263ae99cbeb13b2/halo-grpo-final/53a2326caa14-8b93f7/candidate.json)

### Reprodução privada

Preparar o painel com um clone de `angus-c/just` que contenha as seis revisões. O pacote de grupos `ramda.zip` é o mesmo da prova de integração. `BUNDLE` aponta para a release Cell Genesis verificada. O congelamento exige tanto os controles na Daytona quanto a simulação completa do juiz com as implementações de controle.

```sh
python halo_grpo_panel.py prepare PAINEL REPO_JUST
python halo_grpo_panel.py qualify PAINEL
python halo_grpo_panel.py dry-run PAINEL
python halo_grpo_final.py freeze BUNDLE ramda.zip PAINEL plano.json
python halo_grpo_final.py launch BUNDLE ramda.zip PAINEL plano.json SAIDA
python halo_grpo_final.py collect SAIDA
python halo_grpo_panel.py grade PAINEL SAIDA/private/generations.json SAIDA/scores.json
python halo_grpo_final.py materialize BUNDLE SAIDA BUNDLE_HALO_GRPO
```

O arquivo `PAINEL/cpu-dry-run.json` da simulação contém as respostas de controle da mesma matriz de tarefas e sementes.

O bundle materializado acrescenta o perfil `halo-grpo` ao carregador do Cell Hereditary. A montagem valida o SHA-256 do delta e o fingerprint do perfil. Cada manifesto aponta para o novo hash da linhagem, que inclui a relação com `experts-psd`.

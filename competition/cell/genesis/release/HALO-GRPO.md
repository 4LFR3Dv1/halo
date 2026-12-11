# Prova de uma atualização de Halo Offline GRPO

Os dois braços partem do Hereditary `post-psd` de fingerprint `00122bf23b8049e88e91e5cbcf717be8c3f7f249a2e6f7f0d53f52b8387216f8`. O objetivo é verificar uma atualização reproduzível dos experts com recompensas de execução. A comparação histórica com `post-grpo` mistura o algoritmo, os dados e o estado do otimizador. O controle desta prova reaplica a fórmula personalizada ao mesmo grupo usado pelo treinador oficial. [Treinamento histórico](../maintenance_train.py) · [Implementação da prova](halo_grpo_probe.py)

### Dados

A conversão na Daytona reuniu as 152 propostas de Ramda por tarefa, braço e repetição com os resultados dos testes e os 18 arquivos privados de geração fixados por revisão e SHA-256. Os dois braços geradores foram Qwen4 e Hereditary `post-grpo`. Portanto, o treinamento de `post-psd` usa experiências coletadas por outras políticas. A coleta xHigh teve teto de 3.072 tokens e inseriu o fechamento do raciocínio em 2.048 tokens quando ainda estava aberto. Os arquivos preservam o texto decodificado do raciocínio e da resposta final. Os IDs originais individuais não constam do arquivo. O tokenizador reconstrói as sequências dos dois braços de treinamento a partir do mesmo texto.

| Seleção | Grupos | Propostas |
|---|---:|---:|
| Recompensas variadas, quatro respostas concluídas | 19 | 76 |
| Recompensa constante, quatro respostas concluídas | 17 | 68 |
| Grupo com pelo menos uma geração incompleta | 2 | 8 |

O dataset privado contém as 36 linhas completas em formato conversacional da Halo. Um arquivo de proveniência indexa os 38 grupos, inclusive as três gerações interrompidas nos dois grupos excluídos. Fazer a seleção por grupo conserva o conjunto sobre o qual a vantagem é normalizada. A soma das asserções aprovadas dividida pelo número esperado de testes reproduz a recompensa quando a suíte tem o tamanho previsto. O avaliador original atribui zero a execuções fora desse contrato. Os 19 prompts de Ramda são distintos dos IDs de avaliação de simple-statistics. [Conversor](offline_ramda.py) · [Recibos da coleta](../bounded-all-rollout-receipt.json)

### Contraste controlado

A regra de orçamento escolhe o grupo informativo mais curto por soma de tokens arquivados entre grupos com quatro suítes completas. A tarefa da prova é `04fa9ef9ee976644d952ff6bc0d53b2ac66573ec`, braço gerador Hereditary, com 5.387 tokens gerados e recompensas `[0.95, 1.0, 1.0, 1.0]`. O treinador recebe a continuação com raciocínio, fechamento, resposta visível e EOS. O código verifica os quatro vetores de tokens após o pré-processamento da Halo antes de atualizar os pesos.

| Propriedade | Halo Offline GRPO | Controle personalizado |
|---|---|---|
| Pai, grupos e recompensa | Mesmo `post-psd`, quatro propostas | Idênticos |
| Parâmetros | Up e down de oito experts, 16 tensores FP32, 25.165.824 parâmetros | Idênticos |
| Otimizador | AdamW novo, LR 0,00001, decaimento zero, norma máxima 1 | Mesmos valores e momentos inicialmente zerados |
| Objetivo | REINFORCE, média por resposta, KL zero, sem piso para log-probabilidade negativa | Razão com referência congelada no início e clipping [0,8; 1,2], média por resposta |
| Vantagem | z-score com desvio amostral e epsilon 0,0001 | z-score com desvio populacional |

No início do primeiro passo a razão do controle vale um. O gradiente de ambos então tem a mesma forma no ponto inicial, com diferença de escala pela normalização. As losses escalares e as formulações para passos posteriores diferem. O controle histórico herdava o estado de AdamW do PSD e usava trechos de código em modo off. Os deltas da prova usam os novos momentos e as trajetórias xHigh em ambos os braços.

O carregador verifica os hashes de todos os componentes do pai. A prova verifica os 1.003 hashes congelados, incluindo o prefixo ancestral dos bancos de experts, a sincronização das linhas filhas e a recarga do delta Halo em outra instância do modelo. Os logits do próximo token após um prefixo de 32 tokens devem coincidir bit a bit. A gravação privada do delta Halo ocorre após essa recarga. Só então o mesmo pai é restabelecido para o braço personalizado.

### Resultado da prova

O job completou os dois braços. Cada atualização alterou os 16 tensores dos oito experts descendentes e preservou todos os 1.003 hashes congelados. A recarga do delta oficial sobre uma segunda instância do pai reproduziu os pesos dos filhos, as linhas correspondentes no banco de experts e os logits do próximo token da sonda, bit a bit. Os dois deltas foram salvos em privado e seus SHA-256 foram verificados após download independente em CPU. [Resultado e hashes](halo-grpo-one-update.json)

Comparando os pesos FP32 de cada braço aos do pai, a norma L2 da atualização foi 0,049131 para Halo e 0,049236 para o controle. A similaridade de cosseno foi 0,804861. Os dois passos concretos, portanto, produziram atualizações distintas apesar do mesmo grupo, pai e otimizador. A prova mede integração e integridade. O desempenho após a atualização em reparos independentes permanece em aberto.

A H200 executou uma única vez por 587,269 segundos. À tarifa de US$ 5 por hora, o custo estimado da GPU foi US$ 0,8157. O teto por timeout era US$ 0,9167. A preparação na Daytona usou CPU em sandbox efêmero. O recibo da Hugging Face cobre apenas o tempo de GPU. [Job na Hugging Face](https://huggingface.co/jobs/4lFREDv3/6b1c04f27e960a4a6339b2de)

### Reprodução

O primeiro comando usa CPU na Daytona. O segundo solicita o único job de GPU. Um diretório de saída existente impede repetir a submissão por engano. A opção `--collect` acompanha um job existente. O launcher verifica o preço da H200, limita o job a 11 minutos a US$ 5/h e desativa tentativas adicionais. A prova usa o repositório privado do projeto para dados e deltas.

```sh
python offline_ramda.py prepare LAB LAB/qualification/Halo-GRPO/ramda.zip
python halo_grpo_job.py LAB/releases/Cell-Genesis LAB/qualification/Halo-GRPO/ramda.zip LAB/qualification/Halo-GRPO/one-update
```

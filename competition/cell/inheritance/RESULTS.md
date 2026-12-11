# Cell — aquisição de sequências de código, retenção e plasticidade

Treinamos quatro descendentes com o LoRA de 302.080 parâmetros. Todos receberam os mesmos nove contratos de treino sobre marcadores e seleções de texto, duas vezes, gerando quatro corpos de função JavaScript por contrato em cada passagem. Só I recebeu supervisão de preservação. Os pesos de C e D foram verificados por hash antes do treino de G e H/I. Os quatro checkpoints finais foram salvos, recarregados e avaliados. As quatro cópias da prova de plasticidade também foram salvas separadamente. [Linhagem e jobs](receipt.json)

| Braço | Origem | Aquisição, contratos aprovados antes → depois / 8 | Casos individuais antes → depois / 240 | Retenção antiga antes → depois / 12 | Plasticidade antes → depois / 4 |
| --- | --- | --- | --- | --- | --- |
| F | Qwen4 | 1 → 1 | 91 → 72 | 5 → 5 | 0 → 0 |
| G | C | 1 → 1 | 72 → 72 | 5 → 5 | 0 → 0 |
| H | D | 1 → 1 | 72 → 91 | 6 → 5 | 0 → 0 |
| I | D + preservação | 1 → 1 | 72 → 72 | 6 → 5 | 0 → 0 |

O ensaio primário usou 192 tokens para escrever o corpo de cada nova função e 240 tokens para as edições da primeira geração, como no controle anterior. O mesmo contrato, transactions, passou em todos os braços antes do treino, no meio e no fim. Entre os sete contratos que F e H falhavam inicialmente, nenhum dos dois adquiriu um novo contrato completo. H ganhou 19 casos individuais no transporte de posições por substituições de texto. Eles pertencem ao mesmo contrato. Na verificação adicional com 48 entradas por contrato, o conjunto de contratos integralmente aprovados também permaneceu o mesmo. [Medidas e comparações pareadas](scores.json)

A perda de retenção foi específica. H e I começaram resolvendo o caso literalAlternatives adquirido por D e terminaram falhando nele. Ambos preservaram os cinco acertos comuns ao ancestral. A repetição dessa perda em I mostra que as 18 experiências de preservação usadas, com este peso no objetivo, foram insuficientes para proteger o caso. Os exemplos de preservação vieram do treino da primeira geração. O caso medido ficou reservado à avaliação. Os quatro braços mantiveram a mesma quantidade de novas experiências. Há uma semente por braço. [Protocolo](METHOD.md)

## O que entrou no gradiente

O aluno gerou programas a partir do vocabulário completo. Cada programa terminado foi executado em QuickJS contra 30 entradas com saídas de referência. O primeiro termo do gradiente usa a recompensa relativa das quatro amostras de um mesmo prompt. O segundo destila a distribuição de tokens do professor congelado, que vê o corpo de referência verificado para o contrato de treino. A avaliação do aluno usa só o enunciado. Isso testa aquisição na implementação livre de funções. Ações de exploração, edição de múltiplos arquivos e recuperação de falhas de ferramentas ainda ficam fora deste ensaio. [Treino](experiment.py) · [Avaliador](reward.py)

| Braço | Programas novos | Tokens gerados | Grupos com recompensas diferentes / 18 | Exemplos antigos com gradiente |
| --- | ---: | ---: | ---: | ---: |
| F | 72 | 8.004 | 7 | 0 |
| G | 72 | 7.803 | 7 | 0 |
| H | 72 | 7.830 | 8 | 0 |
| I | 72 | 7.946 | 9 | 18 |

O teto por braço foi de 13.824 tokens amostrados na aquisição principal. Os passos auxiliares usaram as mesmas dimensões nos quatro braços, totalizando 6.944 tokens de entrada e 265 tokens de alvo por braço. Em F/G/H, os IDs eram inertes e a contribuição para o gradiente era zero. Na prova de plasticidade, cada cópia recebeu outras quatro atualizações e 16 programas amostrados com a mesma receita, sem replay. Antes e depois desse treino adicional, todas as 32 respostas de avaliação da prova de plasticidade atingiram o limite de 192 tokens. Esse desfecho mede a entrega dentro do orçamento. Os quatro jobs principais somaram 3.000 segundos de H200, estimados em US$ 4,17 a US$ 5/h.

As tarefas são contratos de manutenção escritos para o laboratório. O conjunto principal usa entradas estruturadas para representar edições de texto. A prova de plasticidade usa união de intervalos numéricos. Os oito problemas de aquisição e quatro de plasticidade são as unidades de avaliação. As centenas de entradas executadas são verificações dentro desses problemas. [Contratos e referências](suite.py)

## Sensibilidade ao orçamento de geração

Reavaliamos os mesmos checkpoints em 88 gerações com teto de 512 tokens, sem treino adicional. A, C, D, F, G, H e I resolveram o mesmo contrato de aquisição, `transactions`, em ambas as baterias (1/8). Na prova de plasticidade, os quatro braços passaram nos mesmos dois contratos, `inside` e `covered`, antes e depois das quatro atualizações (2/4). Todas as 32 respostas dessa prova terminaram dentro de 512 tokens. O orçamento ocultava duas capacidades já presentes. O treino adicional não trouxe um contrato novo nessa leitura. O job suplementar consumiu 787 segundos de H200, estimados em US$ 1,09. [Pontuações por contrato e recibo](budget-scores.json)

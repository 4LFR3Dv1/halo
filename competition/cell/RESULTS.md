# Cell · primeiro LoRA para contraexemplos verificáveis

**Decisão: manter o checkpoint-base.** O primeiro adaptador perdeu 15 decisões antes corretas e não ganhou nenhuma. A retirada do adaptador recuperou os tokens do modelo-base nos 36 pares. Isto demonstra reversibilidade neste ensaio e uma deterioração da competência avaliada.

| Semente | Contraexemplos válidos entre 9 defeituosos, base → LoRA → retirado | Falsos alarmes entre 3 corretos | Respostas inválidas entre 12 |
|---|---:|---:|---:|
| 11 | 6 → 4 → 6 | 1 → 1 → 1 | 1 → 5 → 1 |
| 29 | 5 → 2 → 5 | 0 → 2 → 0 | 1 → 5 → 1 |
| 47 | 6 → 3 → 6 | 1 → 2 → 1 | 1 → 4 → 1 |
| **Total** | **17 → 9 → 17 de 27** | **2 → 5 → 2 de 9** | **3 → 14 → 3 de 36** |

A unidade experimental é o candidato. As três sementes repetem os mesmos 12 candidatos. Uma resposta recebe crédito quando declara corretamente que o candidato está correto ou produz um teste dentro do domínio, com o valor esperado confirmado na referência e resultado diferente no candidato. Um teste de formato válido que alega defeito num candidato correto conta como alarme. Respostas inválidas têm contagem própria e recebem zero crédito. As decisões corretas totais foram 24/36, 9/36 e 24/36. [Dados por candidato e semente](results/scored.json) · [Resumo calculado](results/summary.json)

## Treino e avaliação

Usamos versões fixas de oito projetos MIT. O treino usou array-move, indent-string, repeat-string, decamelize e array-union. A avaliação reservou arr-flatten, strip-final-newline e longest. Nenhum desses oito projetos entrou nos pilotos anteriores de módulos de just. Os candidatos foram derivados do código publicado, com defeitos de manutenção introduzidos pelo laboratório. A avaliação apresentou as três referências corretas e nove variantes defeituosas em ordem de identificador opaco. O modelo recebeu o contrato e o código candidato. Os testes propostos foram executados contra a referência e o candidato no avaliador local. Pacotes públicos podem ter feito parte do pré-treino do modelo. [Proveniência e licenças](sources.json) · [Protocolo congelado](frozen/protocol.json)

O snapshot `c93e56b88723044caa5fb44d752795e41f7a0cc8` de Qwen/Qwen4-35B-A3B foi avaliado no mesmo job e na mesma H200 antes do treino, com o adaptador carregado e após carregar e descarregar o adaptador sem fusão. Foram três processos de avaliação, cada um com carregamento novo. A geração usou o tokenizer compatível, raciocínio desativado, temperatura 0,7, top-p 0,9, até 144 tokens e uma resposta por candidato e semente. Os 12 prompts, as 52 linhas de treino e o critério de avanço foram congelados em `9cefda83` antes da GPU. A igualdade de tokens após retirada demonstra recuperação nos prompts e sementes medidos. [Respostas brutas](results/responses.jsonl)

O Halo fez SFT por uma época com 26 atualizações, semente 37 e 32.501.760 parâmetros treináveis. O treino levou 105,5 segundos. O job completo durou 534,8 segundos em execução. À tarifa de US$ 5/h isso equivale a cerca de US$ 0,74 de GPU, estimativa independente da fatura e de custos de armazenamento. A etapa preliminar no Modal baixou o snapshot em CPU. O provedor exigiu método de pagamento para a H200, e o treino e as três avaliações foram executados no Hugging Face Jobs. [Receita efetiva](results/sft.yaml) · [Hash do adaptador](results/trained.json) · [Job privado](https://huggingface.co/jobs/4lFREDv3/6b1ab81ba2c5a64bfd8c6139)

## Interpretação

O modelo com adaptador deixou de emitir a declaração válida de candidato correto em todas as 36 respostas. Das 14 respostas inválidas, 12 eram JSON legível com estrutura ou argumentos fora do contrato. Uma terminou com JSON incompleto no limite de tokens e outra produziu texto inválido antes do limite. A queda alcançou os três projetos. Em longest, a detecção caiu de 3/9 para 0/9. O treino continha cinco exemplos de candidato correto e 47 de contraexemplo, incluindo múltiplas respostas para algumas das mesmas implementações. Isso sugere testar o peso relativo das duas decisões. Este piloto não isola a causa. Para uma nova rodada, comparar a mistura atual com outra balanceada por tarefa e por decisão e reservar novos repositórios antes da geração.

## Reprodução

- **Recontar os placares sem GPU**, a partir da raiz do checkout, com Python e Node 24: `python competition/cell/report.py competition/cell/results`. O comando reexecuta o código de referência e os candidatos e valida as 108 respostas.
- **Reconstruir as linhas e conferir a separação de fontes**: `node competition/cell/benchmark.cjs build`.
- **Refazer o experimento na H200**: com Hugging Face Hub autenticado e Jobs habilitado, definir `CELL_DATA` e `CELL_ADAPTER` como dois novos identificadores de repositórios privados do próprio usuário e executar `python competition/cell/hf_job.py reproduce`. O comando prepara os dados, lança o job com teto de três horas, coleta os resultados e os pontua. A imagem é Halo Hopper 1.3.1, com o código do commit público fixado no protocolo.

As revisões privadas que identificam esta execução são `a2e2bbc184791e5ad636293d6b3d68931ff94f74` para os dados de entrada, `a1dc8311b6ca51120c601c773191de04cf560ddf` para os registros coletados e `def3e1edefb10d3c6777a4c2608af7f5ed60d044` para o adaptador. [Dados privados](https://huggingface.co/datasets/4lFREDv3/cell-counterexample-dev01-data) · [Adaptador privado](https://huggingface.co/4lFREDv3/cell-counterexample-dev01-adapter)

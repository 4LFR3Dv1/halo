# Cell · Resultado do ensaio fatorial com Qwen4

**Decisão de 10 de dezembro de 2026.** Manter o Qwen4-base como referência do Cell. Nenhum dos quatro adaptadores cumpriu os critérios de avanço fixados antes da geração. A combinação balanceada com chamadas mistas encontrou um contraexemplo a mais que a base. Em contrapartida, preservou um candidato correto a menos, produziu duas respostas inválidas a mais e acertou os mesmos 22 de 45 pares. [Desenho congelado](frozen/design.json) · [Método](METHOD.md)

## Resultados nos cinco repositórios reservados

| Condição | Contraexemplos confirmados / 30 | Códigos corretos preservados / 15 | Chamadas no domínio / testes propostos | Respostas inválidas / 45 | Alarmes em código correto / 15 | Acertos / 45 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-base | 12 | 10 | 26/26 | 5 | 3 | 22 |
| 5 exemplos corretos, chamada nativa | 6 | 6 | 23/37 | 15 | 4 | 12 |
| 5 exemplos corretos, chamadas mistas | 8 | 3 | 34/36 | 8 | 10 | 11 |
| 26 exemplos corretos, chamada nativa | 8 | 13 | 20/24 | 6 | 2 | 21 |
| 26 exemplos corretos, chamadas mistas | 13 | 9 | 25/29 | 7 | 6 | 22 |

Cada condição respondeu pelos mesmos 15 candidatos, com três sementes. São dez implementações com defeitos introduzidos pelo laboratório e cinco implementações corretas. O denominador da validade inclui os objetos reconhecidos como proposta de teste. Os inválidos incluem tanto objetos com argumentos fora do domínio quanto respostas ilegíveis ou de formato inesperado. Um alarme é um teste no domínio proposto contra uma implementação correta. A resposta de preservação vale um acerto quando o candidato é correto. [225 decisões reexecutáveis](results/scored.json) · [Métricas por repositório e por semente](results/summary.json)

O balanço por linha melhorou a preservação nos dois formatos. Com chamada nativa, passou de 6 para 13 de 15. Com chamadas mistas, passou de 3 para 9. Mostrar exemplos empacotados aumentou os contraexemplos de 6 para 8 no treino desbalanceado e de 8 para 13 no balanceado. Nos mesmos contrastes, a preservação caiu de 6 para 3 e de 13 para 9. O efeito adicional combinado sobre a detecção foi de 10 pontos percentuais nesta amostra.

A variante balanceada mista e a base trocaram quatro acertos por quatro perdas nos pares individuais. Por semente (11, 29, 47), a base encontrou 5, 3 e 4 contraexemplos, e a variante encontrou 5, 4 e 4. A base alcançou cinco dos dez defeitos pelo menos uma vez e a variante alcançou seis. Em `array-uniq`, a variante passou de 2 para 4 contraexemplos em seis tentativas, mas as três respostas para a implementação correta viraram falsos alarmes. Em `strip-bom`, a detecção foi de 6/6 na base e 5/6 nessa variante. [Contrastes e mudanças pareadas](results/summary.json)

## O que faltou aos testes gerados

Em 10 das 30 apresentações de código defeituoso à base, o Qwen escolheu argumentos válidos e previu corretamente o resultado. O código defeituoso também devolveu esse resultado, então o teste passaria mesmo com o defeito. Em outras quatro, o Qwen declarou correto um candidato defeituoso. As 16 restantes foram 12 contraexemplos confirmados, três respostas inválidas e uma previsão errada.

Uma das variantes de `arr-diff` compara valores convertendo-os em strings. Na semente 11, a base propôs remover tanto o número `1` quanto a string `"1"` de uma lista que continha ambos. A referência e a variante devolvem `[2,3]` nesse caso. Remover somente o número de `[1,"1"]` separa os comportamentos, pois a referência preserva a string. Na outra variante, o código ignora o terceiro array. A base e o adaptador balanceado misto declararam essa implementação correta nas três sementes. Nenhuma das cinco condições produziu um contraexemplo confirmado para `arr-diff`. [Respostas da base](results/base.jsonl) · [Respostas da variante mista](results/even_mixed.jsonl) · [Contratos e casos de controle](holdout.cjs)

## Supervisão, custo e reprodutibilidade

| Mistura | Linhas de preservação / contraexemplo | Tokens supervisionados de preservação | Tokens supervisionados de contraexemplo | Total conciliado com o treino |
|---|---:|---:|---:|---:|
| 5 corretos, nativa | 5 / 47 | 55 | 1.356 | 1.411 |
| 5 corretos, mista | 5 / 47 | 55 | 1.397 | 1.452 |
| 26 corretos, nativa | 26 / 26 | 286 | 734 | 1.020 |
| 26 corretos, mista | 26 / 26 | 286 | 756 | 1.042 |

A resposta de preservação é curta. Mesmo com metade das linhas dedicada a essa decisão, ela recebeu 27,4% a 28,0% dos tokens supervisionados. As quatro condições usaram 52 linhas dos mesmos 21 candidatos, semente de treino 37 e 26 atualizações. O balanço envolve repetir as cinco implementações corretas e reduzir exemplos de teste por implementação defeituosa. A variação da chamada ensinou duas representações dos mesmos argumentos. O efeito medido está condicionado a essas escolhas. Os pacotes são públicos e o histórico de pré-treino é desconhecido. As três sementes de geração repetem cada candidato e a replicação com outro treino permanece em aberto. [Contagens conciliadas](results/summary.json)

Uma H200 no Hugging Face Jobs executou a base e os quatro treinos e avaliações em 1.209,835 segundos, cerca de 20 min 10 s. O custo estimado de GPU é US$ 1,68 à tarifa de US$ 5/h, excluído armazenamento. O recibo identifica o intervalo de execução do provedor, as revisões imutáveis de entrada e saída, o checkpoint Qwen4 e os quatro hashes de pesos conferidos no Hub privado. [Recibo da execução](results/run.json) · [Job privado](https://huggingface.co/jobs/4lFREDv3/6b1abe6386bd7fc235429154)

Para recontar em um checkout com Python e Node 24, rode os comandos abaixo a partir da raiz. O primeiro regenera as linhas e confere o congelamento. O segundo reexecuta os testes gerados contra as referências e os candidatos e confere os pares. Os logs integrais de treino estão no snapshot privado de saídas identificado pelo recibo. [Receita de reprodução na GPU](METHOD.md)

```sh
python competition/cell/factorial/freeze.py
python competition/cell/factorial/report.py
```

## Próximo experimento

Manter o Qwen4-base fixo e medir se uma revisão ajuda a escolher entradas que separam dois comportamentos. Em novos projetos, partir da mesma primeira proposta do modelo e comparar uma revisão que vê o teste escrito com outra que também vê sua execução contra o candidato. Manter o contrato, o orçamento e a oportunidade de revisão iguais. A referência e os testes reservados ficam com o avaliador. Contar quantos testes inicialmente incapazes de expor o defeito viram contraexemplos confirmados e quantas implementações corretas recebem novos alarmes. Essa comparação indicará se vale produzir trajetórias de revisão para o próximo treino.

# Cell — especialização de oito famílias de experts

O roteador condicional preservou os seis acertos executáveis de D depois do treino dos filhos. O encaminhamento por limiar preservou quatro. Os dois utilizaram **o mesmo checkpoint de oito filhos**, com D, os pais e a regra ancestral de seleção e ponderação das oito famílias congelados. Ao forçar exclusivamente os pais depois do treino, recuperamos a perda de D exatamente nas 64 janelas reservadas e os mesmos seis acertos antigos. Assim podemos atribuir a diferença entre as duas políticas à escolha intrafamiliar. [Medições e recibos](results.json) · [Genealogia dos oito filhos](lineage.json)

| Descendente | Pesos herdados de D | Pesos ajustados nesta rodada | NLL nas 64 janelas ↓ | Edições antigas corretas / 12 |
| --- | ---: | ---: | ---: | ---: |
| D antes do treino | 302.080 | 0 | 0,97310 | 6 |
| Continuação de D | 302.080 | 302.080 herdados | 0,97282 | 5 |
| Ramo LoRA de 2,99M no total | 302.080 | 2.688.000 novos | 0,97035 | 5 |
| Ramo LoRA de 10M no total | 302.080 | 9.702.400 novos | 0,95905 | 4 |
| Oito filhos com limiar | 302.080 | 25.165.824 novos pesos FFN | 0,96112 | 4 |
| Mesmos filhos com roteador aprendido | 302.080 | 25.165.824 FFN + 16.392 no roteador | 0,96223 | 6 |
| Bloco decoder adicional | 302.080 | 846.023.425 novos | 0,93794 | 5 |

Os cinco treinos processaram 332 janelas e 5.228 tokens de alvo em 83 atualizações. As oito linhas copiadas do roteador do protótipo acrescentam 16.384 parâmetros congelados. O bloco de profundidade obteve a menor NLL. Suas cinco edições corretas incluem quatro das seis anteriores e uma nova. A porta treinada terminou em −0,04688. O ganho médio de modelagem de código e a retenção de uma decisão antiga medem propriedades diferentes. A NLL do roteador aprendido caiu em três dos quatro repositórios e subiu em d3-brush em relação a D. As quatro coleções de teste são todas D3. Os cinco jobs somaram 1.636 segundos de H200, cerca de US$ 2,27 à tarifa estimada de US$ 5/h. [Protocolo](METHOD.md) · [Repositórios e divisões](corpus-receipt.json)

## Pai, filho e interação entre vagas

Antes do treino, a troca de uma vaga nos controles de inicialização produziu diferença zero. Durante o treino controlado os filhos ocuparam 54.696 vagas. Todos os oito tiveram alterações efetivas de pesos BF16. O manifesto identifica cada pai pela camada, pelo índice e pelo hash dos tensores FFN. Registra os hashes do filho, do roteador e do corpus. [Manifesto](lineage.json)

Treinamos os oito roteadores em 353 trocas contrafactuais de vaga, provenientes de 48 janelas de calibração. Nas 64 janelas de teste houve 504 trocas elegíveis. Em 235 a substituição pelo filho reduziu a NLL da sequência e em 269 o pai teve vantagem. O roteador previu o sinal correto em 265/504 (52,6%). Escolher sempre a classe majoritária **da calibração de cada família** acertou 242/504 (48,0%). Os efeitos dependem da camada e as 504 medidas compartilham 64 sequências. O resultado demonstra variação de utilidade por contexto. A amostra e a precisão ainda limitam uma conclusão de especialização generalizável. [Contrafactuais e efeitos conjuntos](results.json)

Em 63 das 64 comparações de duas vagas, as duas famílias continuaram elegíveis após ambas as intervenções. Em 16 dessas 63 janelas, escolher cada vaga pelo ganho marginal isolado deixou de obter a melhor das quatro combinações executadas. A diferença máxima para a melhor combinação foi 0,02606 de NLL por token. Em 35 dos 63 pares, os especialistas em camadas diferentes agiram sobre o mesmo índice de token. O teste cobriu um par predeterminado por janela. [Implementação](counterfactual.py)

O braço com roteamento aprendido merece replicação em tarefas executáveis novas. A principal referência de capacidade passa a ser o ancestral em xHigh com orçamento para concluir a tarefa. Os ensaios curtos permanecem no histórico de retenção. O horizonte de 120B exige medir se os descendentes mantêm a aquisição ao longo de mais de uma geração. [Referência xHigh](CEILING.md)

## Restauração após o aprendizado

Em um processo novo na H200, reinstalamos o ancestral, D, os oito filhos especializados e os coeficientes do roteador pelos seus hashes. O modelo restaurado reproduziu exatamente as 64 perdas por janela em cada uma das três condições de roteamento, totalizando 192/192 comparações. Essa verificação levou 154 segundos adicionais de H200, estimados em US$ 0,21. [Recibo](restore-receipt.json) · [Carregamento dos descendentes](restore.py)

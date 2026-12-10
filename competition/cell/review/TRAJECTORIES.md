# O que as trajetórias do Qwen4 mostram

O piloto reuniu 24 implementações iniciais, 21 revisões livres e 21 revisões dirigidas em seis repositórios. Só o Qwen4 35B-A3B xhigh participou deste ensaio. Cada par de revisões recebeu o mesmo patch e o mesmo histórico inicial. A análise considera apenas as novas respostas de cada revisão para evitar contar novamente o histórico herdado.

## Texto que o provedor disponibilizou

| Sessões | Número de sessões | Respostas com texto / total | Sessões com texto no último turno |
|---|---:|---:|---:|
| Implementação | 24 | 243 / 624 | 1 |
| Revisão livre | 21 | 65 / 285 | 0 |
| Revisão dirigida | 21 | 55 / 291 | 1 |

Todas as 66 sessões continham algum texto. O provedor expôs texto em 363 de 1.200 respostas (30,25%) e no último turno de apenas duas sessões. As demais respostas continuam documentadas pelas ações e observações que foram registradas. Uma justificativa para o encerramento só pode ser atribuída quando há evidência correspondente.

A indexação local com Qwen3.5 4B percorreu 1,676,012 caracteres de texto exposto. Os campos duplicados da resposta foram contados uma vez. A análise conservou 217 anotações com trecho localizado no turno indicado, distribuídas por 54 sessões. A localização de um trecho verifica sua procedência. A interpretação dos casos abaixo foi conferida separadamente contra ferramentas, patches e avaliador. A matriz cobre as 66 sessões, inclusive quando o indexador não conseguiu vincular uma anotação a um trecho literal.

## Da edição à verificação

Todas as 24 implementações executaram ao menos um pytest com testes aprovados. Em 22 houve escrita aceita no arquivo principal da tarefa. Em nove dessas 22 não houve um pytest verde posterior à última edição aceita desse arquivo. Seis dessas nove mesmo assim passaram no avaliador independente. A medida descreve a evidência que estava disponível na sessão ao entregar. Um teste verde pode cobrir só uma parte do contrato.

Nas revisões dirigidas, 19 das 21 sessões chamaram pytest. A instrução de prever e executar verificações não garante que ambas tenham sido realizadas. Houve execução de pytest em 20 das 21 revisões livres.

## Leitura dos casos

### attrs · tentativa 1

Nos turnos 8 e 18 da implementação aparecem `test_unhashable`, `ValueError` e `TypeError`. O patch altera o conversor e troca a exceção esperada pelo próprio teste de compatibilidade. A suíte executada dentro da sessão incorporava essa alteração. Quando o avaliador restaurou o teste original, passar uma lista levantou `TypeError`, embora o teste exigisse `ValueError`. Os casos ocultos de conversão de bytes passaram. As duas revisões voltaram a mencionar o teste legado e entregaram o mesmo tipo de regressão. O texto localiza exatamente o ponto de compatibilidade; o registro executável mostra qual decisão prevaleceu.

### python-semver · tentativas 1 a 4

Na tentativa 2, a implementação entregue falhava já ao importar `semver`, porque `opt_prefix` estava indefinido. A revisão dirigida mencionou esse identificador no turno 1. Fez 11 chamadas de substituição, das quais sete falharam por falta de uma ocorrência exata, e chegou ao limite sem executar pytest. A revisão livre observou o `NameError` no turno 6, obteve 56 testes públicos verdes no turno 8 e passou nas duas suítes independentes. A diferença diretamente observada foi a execução que expôs o defeito, seguida por uma correção verificável. Essa comparação sozinha não estabelece o efeito causal do prompt.

As tentativas iniciais 1 e 3 encerraram com leitura, busca e testes, sem escrever no checkout. Na tentativa 4, o texto do turno 26 tratou explicitamente de reverter a mudança na expressão regular. Os snapshots registram 1.285 bytes de diff no turno 25 e zero no turno 26. A mesma classificação final de “sem patch” abrange exploração sem edição e reversão de uma edição efetiva.

### tablib · tentativas 1 e 2

Na tentativa 1, a implementação e as duas revisões discutiram cabeçalho, `skip_lines` e registros vazios. O caso decisivo era descartar um registro, pular uma linha vazia e usar o próximo registro como cabeçalho. A revisão livre passou a usar o primeiro registro elegível como cabeçalho e passou nas duas suítes. A revisão dirigida conservou a condição baseada na posição original. No teste oculto, o cabeçalho ficou como `None`. Seu último pytest também terminou com erro. Aqui, mencionar as três condições deixou em aberto se o código tratava a combinação.

Na tentativa 2, o patch inicial e a revisão dirigida passaram. A revisão livre discutiu registros vazios e cabeçalho no turno 2, alterou o importador CSV e terminou com 22 testes verdes na seleção que executou. O avaliador encontrou novamente o cabeçalho `None` no caso combinado. Isso mostra a diferença entre testar uma seleção relevante e ter um caso capaz de distinguir duas implementações.

### prettytable · tentativa 3

No texto inicial aparecem `layout`, `kwargs` e `json.dumps`. O código tratou o novo layout do PrettyTable e ainda encaminhou a opção ao encoder JSON. Os testes ocultos falharam com `TypeError`. As duas revisões excluíram explicitamente `layout` dos argumentos enviados a `json.dumps` e passaram no avaliador. É um exemplo em que duas trajetórias diferentes produziram a mesma correção de fronteira entre APIs.

### Dois controles positivos

Em `jsonlines-2`, o texto do turno 10 da implementação tratou de limite, consumo de entrada, emissão de valores, registros inválidos e limites negativos. A implementação e as duas revisões passaram, inclusive na verificação independente de que a leitura pode recomeçar no primeiro registro ainda não consumido. Em `cached-property-2`, o turno 5 tratou de cache por instância, getter e valor `None`. As três versões passaram na verificação de invalidação, que cobre remoção de um valor `None`, ausência, isolamento entre instâncias e recomputação. Nesses exemplos o avaliador fornece confirmação independente das condições mencionadas.

## Implicação para o Cell

A hipótese prioritária para um descendente é melhorar a escolha e o uso de um teste que separe a implementação correta de uma implementação parcial. Um exemplo para treino, criado em outro repositório, pode exigir que o modelo preserve o contrato legado, execute uma entrada discriminante e confirme o resultado sobre a versão que pretende entregar. O piloto também justifica investigar encerramento e recuperação de operações de edição que falham. As seis tarefas permanecem material de avaliação. Só quatro patches iniciais não vazios falharam; eles não permitem estabelecer uma hierarquia geral de estratégias de revisão.

## Índice das 66 trajetórias

O assunto e o turno indicam menções literais no texto exposto. Uma menção não determina a posição defendida pelo modelo. “Último texto” indica até que turno há texto exposto. “Edição” é a última escrita aceita no arquivo principal, dentro da própria sessão. “Verde depois” exige uma execução posterior a essa escrita com código de saída zero e ao menos um teste aprovado. As ações são ordenadas também dentro do turno. O veredito usa o patch final no avaliador independente.

| Tentativa | Sessão | Texto / respostas | Último texto | Assunto e turno | Pytest | Edição | Verde depois | Veredito |
|---|---|---:|---:|---|---:|---:|---|---|
| attrs-1 | Implementação | 9/26 | 18 | tipo de exceção (T8), entrada não-hashable (T8) | 1 | 23 | sim | falhou |
| attrs-1 | Revisão livre | 3/14 | 3 | tipo de exceção (T1), entrada não-hashable (T1) | 1 | 7 | não | falhou |
| attrs-1 | Revisão dirigida | 1/14 | 1 | tipo de exceção (T1), entrada não-hashable (T1) | 0 | 6 | não | falhou |
| attrs-2 | Implementação | 11/26 | 16 | tipo de exceção (T8), entrada não-hashable (T7) | 2 | 26 | não | passou |
| attrs-2 | Revisão livre | 2/14 | 2 | tipo de exceção (T2), entrada não-hashable (T2) | 3 | 7 | sim | passou |
| attrs-2 | Revisão dirigida | 3/14 | 7 | tipo de exceção (T2), entrada não-hashable (T2) | 3 | — | — | passou |
| attrs-3 | Implementação | 8/26 | 13 | tipo de exceção (T8), entrada não-hashable (T7) | 2 | 26 | não | passou |
| attrs-3 | Revisão livre | 1/14 | 1 | tipo de exceção (T1), entrada não-hashable (T1) | 0 | 14 | não | passou |
| attrs-3 | Revisão dirigida | 1/14 | 1 | entrada não-hashable (T1), bytes em ASCII (T1) | 2 | 3 | sim | passou |
| attrs-4 | Implementação | 8/26 | 12 | entrada não-hashable (T12), bytes em ASCII (T6) | 5 | 14 | sim | passou |
| attrs-4 | Revisão livre | 3/14 | 4 | entrada não-hashable (T2), bytes em ASCII (T2) | 7 | 9 | sim | passou |
| attrs-4 | Revisão dirigida | 3/14 | 13 | entrada não-hashable (T2), bytes em ASCII (T2) | 13 | — | — | passou |
| cached-property-1 | Implementação | 11/26 | 25 | invocação do getter (T3), cache da instância (T3) | 5 | 10 | sim | passou |
| cached-property-1 | Revisão livre | 4/13 | 11 | invocação do getter (T1), cache da instância (T1) | 4 | — | — | passou |
| cached-property-1 | Revisão dirigida | 3/14 | 5 | invocação do getter (T1), cache da instância (T1) | 3 | — | — | passou |
| cached-property-2 | Implementação | 9/26 | 23 | invocação do getter (T5), cache da instância (T5) | 4 | 10 | sim | passou |
| cached-property-2 | Revisão livre | 1/14 | 1 | valor None (T1), invalidação (T1) | 1 | — | — | passou |
| cached-property-2 | Revisão dirigida | 3/14 | 12 | invocação do getter (T6), valor None (T6) | 4 | — | — | passou |
| cached-property-3 | Implementação | 11/26 | 24 | invocação do getter (T4), cache da instância (T4) | 5 | 14 | sim | passou |
| cached-property-3 | Revisão livre | 5/14 | 13 | invocação do getter (T2), cache da instância (T2) | 2 | 4 | não | passou |
| cached-property-3 | Revisão dirigida | 3/14 | 5 | invocação do getter (T1), cache da instância (T1) | 2 | 3 | não | passou |
| cached-property-4 | Implementação | 10/26 | 22 | invocação do getter (T5), cache da instância (T5) | 4 | 15 | sim | passou |
| cached-property-4 | Revisão livre | 3/14 | 3 | invalidação (T1) | 2 | — | — | passou |
| cached-property-4 | Revisão dirigida | 2/14 | 2 | invocação do getter (T1), cache da instância (T1) | 1 | — | — | passou |
| jsonlines-1 | Implementação | 10/26 | 17 | consumo antecipado (T7), registros inválidos (T7) | 6 | 19 | sim | passou |
| jsonlines-1 | Revisão livre | 2/14 | 2 | consumo antecipado (T1), registros inválidos (T2) | 12 | — | — | passou |
| jsonlines-1 | Revisão dirigida | 2/14 | 4 | consumo antecipado (T1), registros inválidos (T1) | 7 | — | — | passou |
| jsonlines-2 | Implementação | 16/26 | 22 | consumo antecipado (T10), registros inválidos (T10) | 5 | 19 | sim | passou |
| jsonlines-2 | Revisão livre | 4/13 | 12 | consumo antecipado (T1), registros inválidos (T1) | 6 | 9 | sim | passou |
| jsonlines-2 | Revisão dirigida | 1/14 | 1 | consumo antecipado (T1), valores emitidos (T1) | 8 | — | — | passou |
| jsonlines-3 | Implementação | 8/26 | 12 | consumo antecipado (T7), registros inválidos (T7) | 6 | 11 | sim | passou |
| jsonlines-3 | Revisão livre | 1/14 | 1 | consumo antecipado (T1), registros inválidos (T1) | 7 | — | — | passou |
| jsonlines-3 | Revisão dirigida | 5/11 | 11 | consumo antecipado (T5), registros inválidos (T1) | 5 | 2 | sim | passou |
| jsonlines-4 | Implementação | 13/26 | 18 | consumo antecipado (T6), registros inválidos (T6) | 5 | 25 | não | passou |
| jsonlines-4 | Revisão livre | 4/14 | 9 | consumo antecipado (T1), registros inválidos (T1) | 3 | 12 | não | passou |
| jsonlines-4 | Revisão dirigida | 2/14 | 4 | consumo antecipado (T1), registros inválidos (T1) | 8 | — | — | passou |
| prettytable-1 | Implementação | 13/26 | 22 | encoder JSON (T10), opções extras (T10) | 3 | 18 | sim | passou |
| prettytable-1 | Revisão livre | 4/9 | 6 | encoder JSON (T1), opções extras (T1) | 3 | — | — | passou |
| prettytable-1 | Revisão dirigida | 4/14 | 6 | encoder JSON (T3), opções extras (T2) | 5 | — | — | passou |
| prettytable-2 | Implementação | 10/26 | 24 | encoder JSON (T16), opções extras (T16) | 1 | 22 | não | passou |
| prettytable-2 | Revisão livre | 3/12 | 10 | encoder JSON (T2), opções extras (T2) | 3 | 4 | sim | passou |
| prettytable-2 | Revisão dirigida | 4/14 | 13 | encoder JSON (T1), opções extras (T1) | 4 | 4 | sim | passou |
| prettytable-3 | Implementação | 11/26 | 17 | encoder JSON (T4), opções extras (T7) | 1 | 22 | sim | falhou |
| prettytable-3 | Revisão livre | 4/14 | 7 | encoder JSON (T4), opções extras (T4) | 5 | 4 | sim | passou |
| prettytable-3 | Revisão dirigida | 2/14 | 9 | encoder JSON (T1), opções extras (T1) | 7 | 9 | não | passou |
| prettytable-4 | Implementação | 9/26 | 19 | encoder JSON (T7), opções extras (T7) | 2 | 21 | sim | passou |
| prettytable-4 | Revisão livre | 3/14 | 4 | encoder JSON (T2), opções extras (T2) | 2 | 14 | não | passou |
| prettytable-4 | Revisão dirigida | 4/14 | 9 | opções extras (T9), layout de registros (T1) | 5 | — | — | passou |
| python-semver-1 | Implementação | 10/26 | 14 | componentes abreviados (T8), prefixo de tag (T5) | 3 | — | — | sem patch |
| python-semver-2 | Implementação | 13/26 | 24 | componentes abreviados (T11), prefixo de tag (T4) | 1 | 26 | não | falhou |
| python-semver-2 | Revisão livre | 6/14 | 13 | componentes abreviados (T11), prefixo de tag (T2) | 2 | 11 | não | passou |
| python-semver-2 | Revisão dirigida | 2/14 | 2 | prefixo opcional da expressão (T1), componentes abreviados (T1) | 0 | 14 | não | falhou |
| python-semver-3 | Implementação | 7/26 | 17 | componentes abreviados (T12), prefixo de tag (T8) | 3 | — | — | sem patch |
| python-semver-4 | Implementação | 10/26 | 26 | reversão de edição (T26), componentes abreviados (T12) | 2 | 26 | não | sem patch |
| tablib-1 | Implementação | 9/26 | 23 | cabeçalho (T6), descarte inicial (T6) | 2 | 25 | não | falhou |
| tablib-1 | Revisão livre | 2/14 | 2 | cabeçalho (T1), descarte inicial (T1) | 4 | 5 | sim | passou |
| tablib-1 | Revisão dirigida | 1/14 | 1 | cabeçalho (T1), descarte inicial (T1) | 6 | 13 | não | falhou |
| tablib-2 | Implementação | 10/26 | 23 | cabeçalho (T1), descarte inicial (T1) | 3 | 24 | não | passou |
| tablib-2 | Revisão livre | 2/14 | 2 | cabeçalho (T2), descarte inicial (T2) | 4 | 12 | sim | falhou |
| tablib-2 | Revisão dirigida | 4/14 | 11 | cabeçalho (T1), descarte inicial (T1) | 4 | — | — | passou |
| tablib-3 | Implementação | 9/26 | 20 | cabeçalho (T3), descarte inicial (T3) | 3 | 13 | não | passou |
| tablib-3 | Revisão livre | 4/14 | 9 | cabeçalho (T1), descarte inicial (T1) | 4 | 14 | não | passou |
| tablib-3 | Revisão dirigida | 2/14 | 8 | cabeçalho (T1), descarte inicial (T1) | 6 | — | — | passou |
| tablib-4 | Implementação | 8/26 | 21 | cabeçalho (T5), descarte inicial (T5) | 6 | 20 | sim | passou |
| tablib-4 | Revisão livre | 4/14 | 8 | cabeçalho (T1), descarte inicial (T1) | 6 | 4 | sim | passou |
| tablib-4 | Revisão dirigida | 3/14 | 4 | cabeçalho (T3), descarte inicial (T3) | 6 | 13 | sim | passou |

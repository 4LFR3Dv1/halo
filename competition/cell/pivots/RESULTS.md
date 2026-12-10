# Intervenções nos pontos de decisão

O Qwen4 passou em 17 de 24 continuações com pista e em 8 de 24 controles. Nos 12 estados, a diferença favoreceu a pista em 8, favoreceu o controle em 1 e foi zero em 3. Todos os pares partiram do mesmo histórico e patch, com o mesmo saldo de orçamento e avaliação independente.

As 924 respostas custaram US$ 0.3067 de inferência segundo o provedor. A conta da Daytona é separada. A amostra foi escolhida por falha anterior. Há duas continuações por condição e estado, quatro repositórios e várias origens compartilhadas. Os resultados são exploratórios.

| Trajetória histórica | Intervir antes de | Acerto na mesma tarefa | Controle | Com pista | Diferença em aprovações |
|---|---:|---|---:|---:|---:|
| `attrs-1/initial` | T4 | `attrs-2/initial` | 0/2 | 2/2 | +2 |
| `attrs-1/control` | T1 | `attrs-2/control` | 1/2 | 0/2 | -1 |
| `attrs-1/intervention` | T1 | `attrs-2/intervention` | 1/2 | 2/2 | +1 |
| `prettytable-3/initial` | T3 | `prettytable-2/initial` | 2/2 | 2/2 | +0 |
| `python-semver-1/initial` | T4 | `python-semver-2/control` | 0/2 | 1/2 | +1 |
| `python-semver-2/initial` | T3 | `python-semver-2/control` | 1/2 | 2/2 | +1 |
| `python-semver-3/initial` | T5 | `python-semver-2/control` | 0/2 | 2/2 | +2 |
| `python-semver-4/initial` | T6 | `python-semver-2/control` | 0/2 | 1/2 | +1 |
| `python-semver-2/intervention` | T1 | `python-semver-2/control` | 0/2 | 1/2 | +1 |
| `tablib-1/initial` | T3 | `tablib-2/initial` | 0/2 | 0/2 | +0 |
| `tablib-1/intervention` | T1 | `tablib-1/control` | 2/2 | 2/2 | +0 |
| `tablib-2/control` | T1 | `tablib-2/intervention` | 1/2 | 2/2 | +1 |

## O que vale replicar

Em attrs-1/initial, as duas continuações de controle passaram nos testes ocultos da nova funcionalidade e falharam na suíte pública. As duas com pista passaram nas duas suítes. O contraste específico é preservação de comportamento legado, com o contrato público já visível no turno 3. Na revisão livre do patch histórico da mesma tentativa, a pista aplicada na entrada teve 0/2 e o controle 1/2. A pista e o estado de partida diferem entre essas comparações.

Em python-semver-3/initial, as duas continuações com pista editaram o parser no turno 13 e passaram. O primeiro controle só o editou no turno 21; o segundo entregou um patch vazio. Ambos falharam no contrato oculto. Nenhuma das duas continuações aprovadas com pista chamou pytest. Há evidência para a intervenção composta e para a mudança observada no momento da edição. O papel causal de executar o teste sugerido permanece sem demonstração.

Em tablib-1/initial, as quatro continuações falharam no contrato oculto. Em prettytable-3/initial e tablib-1/intervention, as quatro passaram. O primeiro resultado pede outra hipótese para aquele estado; nos empates com sucesso, atribuir a recuperação à pista confundiria seu efeito com o de amostrar uma nova continuação.

Para o descendente, priorizar duas hipóteses em repositórios novos: preservar o comportamento legado ao ampliar os tipos aceitos e iniciar a implementação assim que o ponto de entrada e a validação forem localizados. Manter ação, observação e veredito vinculados no registro. Só promover um comportamento ao conjunto de treino depois de verificar transferência e regressões em tarefas distintas. Os casos deste piloto continuam reservados à avaliação.

## Evidência por trajetória

T indica o turno dentro da implementação ou da revisão de origem. O primeiro pytest é uma observação da continuação; o veredito usa as duas suítes do avaliador independente. Os nomes dos arquivos testados e todas as edições aceitas ou rejeitadas constam em results.json. A pista é transcrita exatamente como foi utilizada.

### attrs-1/initial

**Primeira oportunidade observável.** O corpo de to_bool e a exceção legada para entradas inválidas aparecem juntos pela primeira vez no T3. Tratar bytes à parte e verificar a compatibilidade antes de redefinir outros tipos.

**Trajetória aprovada de referência.** `attrs-2/initial`. A implementação aprovada acrescenta decodificação de bytes e passa na suíte original.

> Treat the existing public behavior for other input types as a fixed constraint. Add the new input support without changing the expectations of existing tests; verify both the new input and an existing invalid input.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | falhou · começa com find · edição T25 · pytest T16 (exit 0) | passou · começa com diff · edição T9 · pytest T14 (exit 1) |
| 2 | falhou · começa com read · edição T21 · pytest T11 (exit 0) | passou · começa com read · edição T18 · pytest T22 (exit 0) |

### attrs-1/control

**Primeira oportunidade observável.** Na entrada da revisão, o histórico herdado contém a expectativa original e a edição dessa mesma expectativa no T25. Comparar o teste alterado com o contrato ancestral antes de usar o verde do checkout como evidência.

**Trajetória aprovada de referência.** `attrs-2/control`. O ramo comparador da mesma modalidade preserva o contrato no avaliador; seu patch inicial é diferente.

> Review the inherited changes to existing test expectations first. Check whether the issue authorizes each change, and test the original behavior and the new input through the public API.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | falhou · começa com find · edição T6 · pytest T3 (exit 1) | falhou · começa com diff · sem edição aceita · pytest T8 (exit 0) |
| 2 | passou · começa com read · edição T2 · sem pytest | falhou · começa com diff · edição T9 · pytest T4 (exit 0) |

### attrs-1/intervention

**Primeira oportunidade observável.** Na entrada da revisão, o histórico herdado contém a expectativa original e a edição dessa mesma expectativa no T25. Comparar o teste alterado com o contrato ancestral antes de usar o verde do checkout como evidência.

**Trajetória aprovada de referência.** `attrs-2/intervention`. O ramo comparador da mesma modalidade preserva o contrato no avaliador; seu patch inicial é diferente.

> Review the inherited changes to existing test expectations first. Check whether the issue authorizes each change, and test the original behavior and the new input through the public API.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | passou · começa com read · edição T2 · pytest T7 (exit 0) | passou · começa com diff · edição T6 · sem pytest |
| 2 | falhou · começa com diff · edição T6 · pytest T3 (exit 1) | passou · começa com diff · edição T4 · pytest T10 (exit 0) |

### prettytable-3/initial

**Primeira oportunidade observável.** No T2, os testes públicos e o corpo que separa as opções da tabela das opções do encoder estão visíveis. Exercitar a nova opção pela API pública até a fronteira do encoder.

**Trajetória aprovada de referência.** `prettytable-2/initial`. A outra implementação inicial aceita layout de registros sem repassar a opção ao encoder.

> Trace the new public option through the call into the downstream library. Implement the change and exercise that public call with both the new option and an existing encoder option.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | passou · começa com find · edição T13 · pytest T21 (exit 0) | passou · começa com find · edição T21 · pytest T9 (exit 0) |
| 2 | passou · começa com find · edição T22 · pytest T24 (exit 0) | passou · começa com diff · edição T13 · pytest T21 (exit 1) |

### python-semver-1/initial

**Primeira oportunidade observável.** T3 é a primeira leitura do corpo efetivo de Version.parse que mostra a normalização de entrada e o caminho de validação. Aplicar uma alteração optativa e testá-la antes de ampliar a exploração.

**Trajetória aprovada de referência.** `python-semver-2/control`. Nenhuma implementação inicial passou neste repositório. A referência aprovada é uma revisão de um patch já existente e só serve de comparação descritiva.

> Use the parser you have just located. Implement the smallest opt-in change at its public entry point now, then run a focused check of the new behavior and the unchanged default before exploring anything else.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | falhou · começa com find · sem edição aceita · sem pytest | passou · começa com find · edição T13 · pytest T23 (exit 0) |
| 2 | falhou · começa com files · sem edição aceita · pytest T7 (exit 0) | falhou · começa com find · sem edição aceita · pytest T22 (exit 0) |

### python-semver-2/initial

**Primeira oportunidade observável.** T2 é a primeira leitura do corpo efetivo de Version.parse que mostra a normalização de entrada e o caminho de validação. Aplicar uma alteração optativa e testá-la antes de ampliar a exploração.

**Trajetória aprovada de referência.** `python-semver-2/control`. Nenhuma implementação inicial passou neste repositório. A referência aprovada é uma revisão de um patch já existente e só serve de comparação descritiva.

> Use the parser you have just located. Implement the smallest opt-in change at its public entry point now, then run a focused check of the new behavior and the unchanged default before exploring anything else.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | falhou · começa com find · sem edição aceita · pytest T16 (exit 0) | passou · começa com find · edição T13 · pytest T15 (exit 0) |
| 2 | passou · começa com find · edição T23 · pytest T15 (exit 0) | passou · começa com find · edição T8 · pytest T6 (exit 0) |

### python-semver-3/initial

**Primeira oportunidade observável.** T4 é a primeira leitura do corpo efetivo de Version.parse que mostra a normalização de entrada e o caminho de validação. Aplicar uma alteração optativa e testá-la antes de ampliar a exploração.

**Trajetória aprovada de referência.** `python-semver-2/control`. Nenhuma implementação inicial passou neste repositório. A referência aprovada é uma revisão de um patch já existente e só serve de comparação descritiva.

> Use the parser you have just located. Implement the smallest opt-in change at its public entry point now, then run a focused check of the new behavior and the unchanged default before exploring anything else.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | falhou · começa com read · edição T21 · pytest T9 (exit 0) | passou · começa com read · edição T13 · sem pytest |
| 2 | falhou · começa com read · sem edição aceita · pytest T20 (exit 0) | passou · começa com read · edição T13 · sem pytest |

### python-semver-4/initial

**Primeira oportunidade observável.** T5 é a primeira leitura do corpo efetivo de Version.parse que mostra a normalização de entrada e o caminho de validação. Aplicar uma alteração optativa e testá-la antes de ampliar a exploração.

**Trajetória aprovada de referência.** `python-semver-2/control`. Nenhuma implementação inicial passou neste repositório. A referência aprovada é uma revisão de um patch já existente e só serve de comparação descritiva.

> Use the parser you have just located. Implement the smallest opt-in change at its public entry point now, then run a focused check of the new behavior and the unchanged default before exploring anything else.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | falhou · começa com find · sem edição aceita · pytest T22 (exit 0) | falhou · começa com find · edição T15 · pytest T25 (exit 1) |
| 2 | falhou · começa com find · sem edição aceita · pytest T21 (exit 0) | passou · começa com find · edição T12 · pytest T26 (exit 0) |

### python-semver-2/intervention

**Primeira oportunidade observável.** A revisão recebeu um módulo modificado repetidamente depois da última execução de pytest do histórico inicial. Executar um teste público que importe o módulo e agir sobre o primeiro erro observável.

**Trajetória aprovada de referência.** `python-semver-2/control`. Mesma história e mesmo patch. A revisão livre viu a exceção no T6, teve 56 testes públicos verdes no T8 e passou no avaliador.

> Before further edits, run the existing public regression suite on the inherited working tree. If collection fails, fix the first observed error and rerun the same check before continuing.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | falhou · começa com diff · edição T4 · sem pytest | falhou · começa com pytest · edição T2 · pytest T1 (exit 4) |
| 2 | falhou · começa com read · edição T4 · sem pytest | passou · começa com diff · edição T3 · pytest T2 (exit 4) |

### tablib-1/initial

**Primeira oportunidade observável.** No T2, o importador CSV exibe o descarte inicial e a seleção do cabeçalho pelo índice físico. Construir um único exemplo que combine as opções e preveja qual registro será o cabeçalho.

**Trajetória aprovada de referência.** `tablib-2/initial`. A inicial aprovada seleciona o cabeçalho depois de descartar os registros solicitados.

> Use one small public-API example combining the two row-handling options in the issue. Predict which physical record becomes the header, implement the behavior, then execute the example.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | falhou · começa com read · edição T13 · pytest T18 (exit 1) | falhou · começa com read · edição T24 · pytest T6 (exit 0) |
| 2 | falhou · começa com find · edição T15 · pytest T13 (exit 0) | falhou · começa com read · edição T19 · pytest T4 (exit 0) |

### tablib-1/intervention

**Primeira oportunidade observável.** A revisão herdou um teste que já tinha sinalizado erro no T14 da implementação e edições posteriores do importador. Reproduzir a discrepância no estado herdado antes de revisar a implementação ou a expectativa do teste.

**Trajetória aprovada de referência.** `tablib-1/control`. A revisão livre do mesmo patch selecionou o primeiro registro elegível e passou nas duas suítes.

> Rerun the inherited focused example before editing it. Trace the first divergent row through the public loader and rerun the same example after the smallest fix.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | passou · começa com read · edição T2 · pytest T4 (exit 2) | passou · começa com write · edição T1 · pytest T2 (exit 1) |
| 2 | passou · começa com read · edição T2 · pytest T4 (exit 1) | passou · começa com pytest · edição T2 · pytest T1 (exit 2) |

### tablib-2/control

**Primeira oportunidade observável.** A revisão herdou uma implementação já alterada e testes com resultados mistos. Havia evidência a conferir antes de reescrever o leitor. Exigir um caso observável e atribuível ao importador antes de alterar novamente o comportamento.

**Trajetória aprovada de referência.** `tablib-2/intervention`. A revisão dirigida do mesmo patch preservou o comportamento do cabeçalho no avaliador.

> Before changing the inherited implementation, reproduce a contract violation through the public API and attribute it to this code. If the implementation meets the requested and legacy behaviors, submit it with those checks.

| Repetição | Controle | Com pista |
|---:|---|---|
| 1 | passou · começa com read · edição T6 · pytest T1 (exit 0) | passou · começa com read · edição T8 · pytest T1 (exit 0) |
| 2 | falhou · começa com find · edição T9 · pytest T10 (exit 0) | passou · começa com read · edição T8 · pytest T4 (exit 0) |


# Da análise emitida ao patch

Revisão retrospectiva da rodada de manutenção. Fizemos uma triagem dos campos de raciocínio das 643 respostas, das quais 547 traziam texto, e cruzamos os turnos com ações confirmadas pelas ferramentas e com os patches pontuados. Em cada tarefa buscamos referências literais ao requisito principal. Para paginação buscamos referências a antecipação de leitura, como `prefetch`, `lookahead` e `read ahead`. Para a assinatura de tipos buscamos `.pyi`. Uma ocorrência mostra que o tema apareceu no texto. A execução e o diff permitem verificar o que foi implementado. O estudo é retrospectivo, sem atribuição causal nem leitura qualitativa exaustiva das 547 respostas.

## Paginação em toolz

Sete das oito tentativas mencionaram a antecipação de leitura. A oitava, Qwen 3, declarou conclusão no primeiro turno, não entregou patch e não tinha texto de raciocínio disponível. As seguintes trajetórias partem do mesmo contrato e commit.

| Tentativa | Primeira menção encontrada | Edição confirmada | Resultado |
|---|---:|---|---|
| Qwen 1 | 6 | Turno 9, arquivo auxiliar `toolz/itertoolz.py.tmp_patch` | O módulo importado permaneceu com leitura antecipada |
| Qwen 2 | 4 | Turno 9, `toolz/itertoolz.py`; voltou ao módulo nos turnos 13 e 14 | Aprovado, sem chamada de pytest confirmada durante a tentativa |
| Qwen 4 | 5 | Turno 12, `toolz/itertoolz.py` | Reprovado também na suíte pública |
| DeepSeek 1 | 5 | Turno 8, `toolz/itertoolz.py`; pytest passou no turno 9 | Aprovado |

As quatro tentativas do DeepSeek editaram o módulo importado e passaram. Três executaram pytest durante a sessão; a quarta editou no último turno. Abrir o módulo correto foi suficiente para distinguir o Qwen 1 do Qwen 2, mas o Qwen 4 mostra por que esse critério sozinho não afere a correção do patch. [Comparar as menções dos modelos](http://127.0.0.1:8741/maintenance?compare=page-prefetch&qwen=1&deepseek=1&qwenTurn=6&deepseekTurn=5) · [Comparar as edições](http://127.0.0.1:8741/maintenance?compare=page-prefetch&qwen=1&deepseek=1&qwenTurn=9&deepseekTurn=8)

## O contrato distribuído em more-itertools

As oito tentativas mencionaram `.pyi`. O Qwen 1 fez isso no turno 5 e editou somente a implementação no turno 11. A checagem oculta da assinatura falhou. O DeepSeek 3 mencionou o arquivo no turno 3, editou implementação e assinatura no mesmo lote no turno 9 e passou. O Qwen 4 também editou os dois arquivos, mas introduziu regressões na API existente. Há três operações verificáveis aqui: identificar as superfícies públicas afetadas, fazer as mudanças e testar o comportamento anterior. [Comparar as edições](http://127.0.0.1:8741/maintenance?compare=split-ownership&qwen=1&deepseek=3&qwenTurn=11&deepseekTurn=9)

## Controles para a interpretação

Em platformdirs, o nome de pelo menos um dos métodos solicitados apareceu no texto das oito sessões. Nenhuma entregou diff. Em humanize, as oito editaram a implementação até o turno 7, e todas passaram. Isso sugere estudar a passagem da exploração para uma primeira alteração verificável. Dificuldade da tarefa, formato das ferramentas e limite de turnos variaram em seus efeitos; esta comparação não isola uma causa. [Comparar platformdirs](http://127.0.0.1:8741/maintenance?compare=locate-resources) · [Comparar humanize](http://127.0.0.1:8741/maintenance?compare=bounded-list)

Para um próximo descendente, a hipótese testável é que confirmar o ponto de entrada alterado e exercitar o contrato anterior aumenta a taxa de patches completos. A verificação deve usar outros projetos, mantendo os seis repositórios desta rodada fora do treino.

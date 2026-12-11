# Capacidade autônoma do ancestral em xHigh

O Qwen4-35B-A3B via Hugging Face e Prime Intellect resolveu 11 dos 12 contratos da segunda geração pelo menos uma vez em quatro tentativas independentes por contrato. Cada solução aceita passou nas 30 entradas primárias e nas 48 de estresse. Os testes ficaram fora do prompt. A condição usa temperatura 0,7, 32.768 tokens por tentativa e uma nova geração de até 65.536 quando a primeira esgota o teto. Houve uma repetição por comprimento. Todas as 48 tentativas finais terminaram. Custo de inferência informado de US$ 0,09184, incluindo a repetição. [Resultados por tentativa](ceiling-results.json) · [Driver e política de limite](ceiling.py)

| Domínio | Aprovações por tentativa | Contratos resolvidos ao menos uma vez |
| --- | ---: | ---: |
| Transporte de posições em edições | 18/32 | 7/8 |
| Operações sobre intervalos | 15/16 | 4/4 |

Em sete dos oito contratos de transporte, uma solução correta já está ao alcance do ancestral quando ele pode raciocinar e terminar o programa. Há espaço para investigar a **confiabilidade** nos contratos em que algumas tentativas falharam. Os oito contratos passaram a ser diagnósticos expostos ao laboratório e continuam fora do treino. A avaliação curta dos descendentes F–I permanece como medida secundária, e nenhum deles foi promovido. O serviço informa o modelo e o provedor. A revisão exata dos pesos servidos não é atestada. O ensaio local anterior usou pesos fixados, decodificação gulosa e orçamento diferente. A diferença entre os estudos não estima isoladamente o efeito do esforço. [Avaliação local com 512 tokens](../inheritance/budget-scores.json)

## Um enunciado pode simular uma lacuna

O único contrato com 0/4 foi `unwind`, que solicita transportar uma posição para trás ao longo do histórico de edições. O enunciado apresenta os lados −1 e +1 e termina com “Use s throughout”. Algumas implementações tomaram `s` por uma string. Fizemos oito novas gerações nas mesmas condições. Uma condição preservou o texto original. Na outra, a única adição foi “The argument s is a numeric side value, either -1 or +1.” A referência e os testes foram idênticos. [Pontuações das oito gerações](wording-results.json)

| Formulação de unwind | Aprovações completas |
| --- | ---: |
| Original, nova amostra | 0/4 |
| Tipo de s declarado | 3/4 |

A declaração do tipo foi suficiente para obter três soluções autônomas. Conservamos o placar original e o controle em separado. A amostra é pequena, mas a explicação por capacidade ausente perde sustentação. O custo adicional foi US$ 0,02774. A próxima unidade de investigação é uma manutenção de repositório com contrato explícito, implementação ancestral reproduzível, asserção que falha antes da correção e avaliação xHigh com orçamento registrado. [Qualificação das manutenções](DATA.md)

## Quatro manutenções de Ramda

Executamos quatro tentativas xHigh para cada uma de quatro mudanças reais de Ramda. O modelo viu a solicitação, o arquivo anterior e seus imports diretos. A referência posterior e as suítes ficaram fora do prompt. Os testes do repositório já haviam passado no código corrigido e falhado por asserção no código anterior. As 16 gerações terminaram. Na entrega estrita do arquivo, 10/16 passaram. Em seis respostas havia texto ou rótulos Markdown incompatíveis com a extração inicial. Fizemos uma segunda leitura das mesmas saídas, admitindo um bloco único com o módulo exportado. Mantivemos todas as linhas do código proposto e executamos as mesmas suítes. [Entregas originais](repo-ceiling-results.json) · [Reexecução do código extraído](repo-extracted-results.json)

| Manutenção | Entrega estrita | Código extraído |
| --- | ---: | ---: |
| Finalização de transdutores em chain | 2/4 | 3/4 |
| Estado de dropLastWhile durante o flush | 4/4 | 4/4 |
| Limites de índice em swap | 1/4 | 4/4 |
| Repropagação do primeiro erro em once | 3/4 | 4/4 |

O único módulo extraído que falhou passou em 12 dos 14 testes de chain. Todos os quatro contratos tiveram pelo menos uma solução correta do ancestral. Cinco das seis falhas de entrega se resolveram apenas pelo tratamento da apresentação, sem nova inferência. A hipótese que resta em chain diz respeito à confiabilidade na composição de transdutores. A amostra não evidencia uma capacidade ausente. As quatro tarefas são diagnósticas e ficaram fora do corpus candidato. A inferência adicional custou US$ 0,05952. [Enunciados, contexto e avaliador](repository_ceiling.py)

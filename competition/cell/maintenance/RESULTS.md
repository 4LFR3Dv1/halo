# Cell · manutenção em seis repositórios públicos

Em 10 de dezembro de 2026, o Qwen4 35B A3B xhigh entregou **8 patches aprovados em 24 tentativas**. O DeepSeek V4.1 Flash 1017 Max entregou **14/24 pelo protocolo congelado** e **16/24 após a auditoria de streaming**. Cada aprovação exige um patch não vazio que se aplique a um checkout limpo, atenda ao contrato oculto e preserve a suíte pública selecionada. As seis issues foram redigidas para o estudo e fixadas com os commits e testes em `456240a5`, antes da primeira tentativa. Não houve treinamento ou promoção de checkpoint. [Protocolo](protocol.json) · [Issues e commits](tasks.json) · [Resultados por tentativa](results.json)

| Repositório e mudança | Qwen4, congelado e auditado | DeepSeek, congelado | DeepSeek, após auditoria |
|---|---:|---:|---:|
| boltons · observar erros ao ler JSON Lines | 3/4 | 4/4 | 4/4 |
| more-itertools · anexar o separador ao grupo vizinho | 0/4 | 1/4 | 1/4 |
| toolz · entregar a página completa sem leitura antecipada | 1/4 | 4/4 | 4/4 |
| python-slugify · processar stdin linha a linha | 0/4 | 1/4 | 3/4 |
| humanize · limitar a lista exibida preservando a contagem | 4/4 | 4/4 | 4/4 |
| platformdirs · procurar nomes alternativos em ordem de precedência | 0/4 | 0/4 | 0/4 |
| **Total** | **8/24** | **14/24** | **16/24** |

## Revisão da pontuação de streaming

O teste original usava um objeto cujo iterador fornecia duas linhas e cujo método `readline()` indicava EOF imediato. Isso rejeitou uma implementação válida. Depois de identificar o problema na primeira repetição do DeepSeek, registramos uma auditoria pós-congelamento. Reaplicamos **os oito patches**, inclusive os vazios, sem nova inferência. O teste corrigido escreve uma linha em um pipe real e verifica que a saída chega enquanto a entrada permanece aberta. Depois verifica a última linha sem terminador, a saída do processo e a compatibilidade de `--stdin`. Mantivemos os demais testes. As repetições 1 e 4 do DeepSeek mudaram para aprovação. O painel preserva as duas decisões. [Teste congelado](hidden/batch-slugs.py) · [Auditoria](audit/streaming.py) · [Recibos dos oito patches](audit/results.json)

## Onde as tentativas terminaram

| Medida | Qwen4 | DeepSeek |
|---|---:|---:|
| Patches não vazios e aplicáveis | 13/24 | 17/24 |
| Checkouts que passaram na suíte pública selecionada, incluindo patches vazios | 22/24 | 24/24 |
| Tentativas com execução de pytest identificada nos retornos das ferramentas | 6/24 | 13/24 |
| Respostas do provedor | 314 | 329 |
| Respostas com texto de raciocínio disponível | 240 | 307 |
| Respostas com chamada nativa de ferramenta | 0 | 86 |
| Respostas com ação inválida para o controlador JSON | 29 | 128 |
| Tokens de saída reportados | 355.314 | 393.262 |
| Inferência reportada em USD | 0,344828 | 0,313971 |

Na tarefa de paginação, o DeepSeek entregou quatro patches completos e o Qwen entregou um. Na primeira tentativa do Qwen a alteração foi salva em um arquivo auxiliar `.tmp_patch`. O código importado pela biblioteca continuou consumindo quatro elementos antes de entregar uma página de dois. Em more-itertools, a primeira tentativa do Qwen implementou o comportamento em Python e passou nos casos de execução, mas deixou a assinatura distribuída em `.pyi` inalterada. Em platformdirs, os dois modelos encerraram as oito tentativas sem alterações no checkout. Os controles independentes de more-itertools e platformdirs passaram nos testes públicos e ocultos. [Controle positivo](controls/checks.json) · [Paginação, Qwen 1](http://127.0.0.1:8741/maintenance?id=page-prefetch-qwen-1) · [Assinatura, Qwen 1](http://127.0.0.1:8741/maintenance?id=split-ownership-qwen-1)

## Interpretação para a linhagem Cell

Os dados sugerem duas perguntas de treinamento que podem ser verificadas por execução. O descendente consegue confirmar que seu patch altera o arquivo usado pelo ponto de entrada público? Consegue identificar representações do mesmo contrato que também precisam mudar, como uma assinatura de tipos distribuída? Uma decisão de promoção exige repetir a medição em outros repositórios reservados e verificar regressões. Os seis projetos desta rodada permanecem fora do treino.

O controlador exigia ações em texto JSON. Os provedores também devolveram chamadas nativas que esse controlador não executava. Trinta e nove tentativas encerraram no limite de 14 respostas, sete no limite de tokens e duas com conclusão explícita. Portanto, o placar mede a combinação de modelo, provedor e interface de ferramentas. Uma comparação seguinte com chamadas nativas comuns aos dois braços pode medir a contribuição dessa interface. As quatro repetições por projeto fornecem 48 trajetórias sobre seis tarefas. Estes dados não estabelecem a posição de Cell em benchmarks externos.

## Execução e evidência

Cada tentativa começou em uma conversa nova e em um checkout Daytona isolado. Foram usados Qwen em PrimeIntellect Fast com `xhigh` e o ID versionado do DeepSeek em Fireworks com `max`, sem fallback. O esforço corresponde ao parâmetro aceito pelo endpoint. A API direta do DeepSeek retornou HTTP 402 na verificação preliminar. Os três incidentes recuperados foram duas falhas de provisionamento antes de qualquer resposta e uma interrupção de transporte após o início da tentativa. Para esta última, o controlador reconstituiu o checkout pelas ações salvas e continuou do histórico original.

O arquivo privado contém 643 respostas com IDs distintos, ações, observações, patches e resultados por tentativa. O controlador verificou os hashes dos arquivos depois da compactação. O SHA-256 do arquivo privado é `ac235c61392567fb7a1c1ca0ddcde441b2d88166c7b244584ef3be290b9c15b4`. A soma de US$ 0,658799 corresponde à inferência reportada nas 48 tentativas e exclui sandboxes, calibração e armazenamento. Consultamos o Daytona após a rodada e a auditoria e verificamos que não havia sandboxes com o rótulo do experimento. A chave temporária da rodada foi revogada. [Recibo de integridade](evidence-receipt.json) · [Painel de trajetórias](http://127.0.0.1:8741/maintenance)

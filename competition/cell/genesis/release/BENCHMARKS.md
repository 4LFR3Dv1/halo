# Avaliação do Cell na Daytona

## Primeiro painel independente

Use os seis reparos congelados de simple-statistics. O Qwen4 xHigh e o DeepSeek 1017 Max obtiveram 20/24 cada nas execuções hospedadas arquivadas. A política registrada para a próxima coleta tem temperatura 0,7, top-p 1, top-k 0, quatro amostras por tarefa, teto inicial de 32.768 e repetição até 65.536 apenas por comprimento. As referências históricas usaram temperaturas padrão dos provedores. Os resultados pareados do Cell para esse painel ainda precisam ser medidos. [Como reproduzir](REPRODUCAO.md)

O piloto da primeira repetição limitou cada perfil a 16 minutos na H200 e começou pelo reparo de `chi_squared_goodness_of_fit`. O 35B gerou 9.370 tokens e o 36B gerou 9.432. Ambos chegaram ao limite de tempo antes de concluir a resposta. A ordem sequencial deixou os cinco reparos seguintes sem tentativa. As duas trajetórias parciais foram verificadas no repositório privado. A rodada durou 34 min 22 s e custou US$ 2,86 estimados. A Daytona ficou sem patches completos para pontuar. [Recibo do piloto](cg02-pilot-results.json)

O protocolo original do CG-02 previa quatro tentativas por tarefa para cada um dos dois perfis, totalizando 48. Uma interrupção operacional mantém a trajetória como observação separada. Na retomada, a tentativa interrompida começa novamente com a mesma semente, e as tentativas concluídas permanecem na coleta.

A avaliação da trilha `ft-hf` concluiu os seis reparos com o Qwen4 ancestral e o Cell Hereditary `halo-sft` em `low`. As três sementes produziram 36 respostas válidas para pontuação. O Qwen4 passou em 14/18 e o Cell em 13/18. O custo estimado de GPU foi US$ 4,59 em dois jobs sequenciais, usando uma H200 por vez. [Resultado](halo-low-results.json)

A Daytona reavaliou as 36 respostas existentes com o mesmo extrator para ambos os modelos. O extrator usa apenas o código armazenado pela extração original e o contexto visível no enunciado. Duas respostas do Cell para `quantile_rank_sorted` perderam linhas de contexto duplicadas e passaram nos testes. O Cell passou em 15/18 na reavaliação e o Qwen4 permaneceu em 14/18. O extrator foi definido após o diagnóstico desse reparo, por isso o placar é retrospectivo. A confirmação usa os 11 reparos reservados, os mesmos checkpoints e a mesma política Low, nas sementes 11, 29 e 47. [Reavaliação completa](halo-low-span-results.json) · [Protocolo congelado](halo-low-span-reserve-plan.json) · [Ledger local](http://127.0.0.1:8741/#runs/cell-halo-low-extraction)

A prova CG-01 rodou os dois perfis em sequência numa H200 do Hugging Face Jobs. Em xHigh, o 35B `post-grpo` gerou 627 tokens a 10,32 tokens/s e o 36B `integrated-auxiliary` gerou 619 a 9,85 tokens/s. Ambos concluíram a resposta. O processamento inicial de 32.768 tokens teve picos amostrados de 85,9 GiB e 86,9 GiB, respectivamente. A prova usou um prompt sintético e o contexto longo mediu somente o processamento da entrada. A prova na H100 continua pendente. Node 22 reexecuta localmente as suítes, e a Daytona continua disponível para os testes isolados. [Etapas](qualification.json) · [Medições H200](cg01-h200-results.json) · [Provisionamento H100](cg01-provisioning.json)

## LiveCodeBench

A geração pode rodar em lote no ambiente GPU homologado usando o carregador do Cell. O avaliador oficial `lcb_runner.runner.custom_evaluator` lê as respostas de um arquivo no formato do benchmark. Fixar a revisão, o recorte temporal, o cenário de geração de código, o protocolo de inferência e a ordem oficial dos problemas. A pontuação usa os testes do benchmark em um ambiente de CPU isolado. A montagem de um servidor de inferência é dispensável para esse formato. [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)

## DeepSWE

A revisão consultada de DeepSWE tem 113 tarefas e usa um verificador separado do ambiente do agente a partir da v1.1. O repositório exige Pier posterior a 0.3.0. O código atual do Pier implementa o backend Daytona e registra o argumento `--agent-kwarg`. A configuração precisa passar primeiro por uma tarefa completa, com coleta do patch e execução do verificador preservadas. Fixar a revisão do Pier e do DeepSWE, o agente e a tarefa antes da homologação. A documentação atribui as pontuações do leaderboard ao Pier com mini-SWE-agent na Modal. [DeepSWE](https://github.com/datacurve-ai/deep-swe/tree/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea) · [Backend Daytona do Pier](https://github.com/datacurve-ai/pier/blob/b26211ed2bbee6d145f6b8c5b80e39f18b296f08/src/pier/environments/daytona.py)

Servir o Cell em um endpoint de GPU privado e executar o agente e o verificador em sandboxes separados da Daytona. O mini-SWE-agent do Pier seleciona a API Responses quando detecta automaticamente um modelo com prefixo `openai/`. Passar `--agent-kwarg model_class=litellm` para usar Chat Completions e verificar uma rodada real de chamadas antes da coleta. Conferir o acesso de rede à rota de inferência e fixar os IDs das tarefas de manutenção antes das chamadas. [Adaptador mini-SWE-agent](https://github.com/datacurve-ai/pier/blob/b26211ed2bbee6d145f6b8c5b80e39f18b296f08/src/pier/agents/installed/mini_swe_agent.py)

Nenhum endpoint de inferência e nenhuma execução de LiveCodeBench ou DeepSWE foram iniciados nesta consolidação.

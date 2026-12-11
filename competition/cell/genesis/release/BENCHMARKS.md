# Avaliação do Cell na Daytona

## Primeiro painel independente

Use os seis reparos congelados de simple-statistics. O Qwen4 xHigh e o DeepSeek 1017 Max obtiveram 20/24 cada nas execuções hospedadas arquivadas. A política registrada para a próxima coleta tem temperatura 0,7, top-p 1, top-k 0, quatro amostras por tarefa, teto inicial de 32.768 e repetição até 65.536 apenas por comprimento. As referências históricas usaram temperaturas padrão dos provedores. Os resultados pareados do Cell para esse painel ainda precisam ser medidos. [Como reproduzir](REPRODUCAO.md)

A etapa CG-01 mede o pico de memória, tempo de carregamento e tokens por segundo dos dois perfis em uma H100. O laboratório já executou o carregador em H200. A Daytona recusou o provisionamento por falta de créditos de GPU. A Modal exigiu um método de pagamento para a função H100. A prova permanece pendente. Node 22 reexecuta localmente as suítes, e a Daytona continua disponível para testes isolados do laboratório. [Etapas](qualification.json) · [Recibo de provisionamento](cg01-provisioning.json)

## LiveCodeBench

A geração pode rodar em lote no ambiente GPU homologado usando o carregador do Cell. O avaliador oficial `lcb_runner.runner.custom_evaluator` lê as respostas de um arquivo no formato do benchmark. Fixar a revisão, o recorte temporal, o cenário de geração de código, o protocolo de inferência e a ordem oficial dos problemas. A pontuação usa os testes do benchmark em um ambiente de CPU isolado. A montagem de um servidor de inferência é dispensável para esse formato. [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)

## DeepSWE

A revisão consultada de DeepSWE tem 113 tarefas e usa um verificador separado do ambiente do agente a partir da v1.1. O repositório exige Pier posterior a 0.3.0. O código atual do Pier implementa o backend Daytona e registra o argumento `--agent-kwarg`. A configuração precisa passar primeiro por uma tarefa completa, com coleta do patch e execução do verificador preservadas. Fixar a revisão do Pier e do DeepSWE, o agente e a tarefa antes da homologação. A documentação atribui as pontuações do leaderboard ao Pier com mini-SWE-agent na Modal. [DeepSWE](https://github.com/datacurve-ai/deep-swe/tree/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea) · [Backend Daytona do Pier](https://github.com/datacurve-ai/pier/blob/b26211ed2bbee6d145f6b8c5b80e39f18b296f08/src/pier/environments/daytona.py)

Servir o Cell em um endpoint de GPU privado e executar o agente e o verificador em sandboxes separados da Daytona. O mini-SWE-agent do Pier seleciona a API Responses quando detecta automaticamente um modelo com prefixo `openai/`. Passar `--agent-kwarg model_class=litellm` para usar Chat Completions e verificar uma rodada real de chamadas antes da coleta. Conferir o acesso de rede à rota de inferência e fixar os IDs das tarefas de manutenção antes das chamadas. [Adaptador mini-SWE-agent](https://github.com/datacurve-ai/pier/blob/b26211ed2bbee6d145f6b8c5b80e39f18b296f08/src/pier/agents/installed/mini_swe_agent.py)

Nenhum endpoint de inferência e nenhuma execução de LiveCodeBench ou DeepSWE foram iniciados nesta consolidação.

# Avaliação do Cell na Daytona

## Primeiro painel independente

Use os seis reparos congelados de simple-statistics. O Qwen4 xHigh e o DeepSeek 1017 Max obtiveram 20/24 cada nas execuções hospedadas arquivadas. A política registrada para a próxima coleta tem temperatura 0,7, top-p 1, top-k 0, quatro amostras por tarefa, teto inicial de 32.768 e repetição até 65.536 apenas por comprimento. As referências históricas usaram temperaturas padrão dos provedores. Os resultados pareados do Cell para esse painel ainda precisam ser medidos. [Como reproduzir](REPRODUCAO.md)

Na Daytona, testar o carregamento de cada perfil com uma GPU antes de executar o painel. O workspace mostrou um snapshot H100. O carregamento e a inferência dos perfis integrados foram demonstrados em H200 no laboratório. A prova curta na Daytona precisa registrar memória de pico, tempo de carregamento e tokens por segundo, incluindo uma resposta que conclua. O desempenho dessa prova orienta o orçamento da rodada. Node 22 reexecuta localmente as suítes, e a Daytona continua disponível para testes isolados do laboratório. [GPUs Daytona](https://www.daytona.io/docs/en/gpu-sandboxes/)

## LiveCodeBench

A geração pode rodar como lote no sandbox GPU da Daytona usando o carregador do Cell. O avaliador oficial `lcb_runner.runner.custom_evaluator` lê as respostas de um arquivo no formato do benchmark. Fixar a revisão, o recorte temporal, o cenário de geração de código, o protocolo de inferência e a ordem oficial dos problemas. A pontuação usa os testes do benchmark em um ambiente de CPU isolado. A montagem de um servidor de inferência é dispensável para esse formato. [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)

## DeepSWE

A revisão consultada de DeepSWE tem 113 tarefas e usa um verificador separado do ambiente do agente a partir da v1.1. O repositório exige Pier posterior a 0.3.0. O código atual do Pier implementa o backend Daytona e registra o argumento `--agent-kwarg`. A configuração precisa passar primeiro por uma tarefa completa, com coleta do patch e execução do verificador preservadas. Fixar a revisão do Pier e do DeepSWE, o agente e a tarefa antes da homologação. A documentação atribui as pontuações do leaderboard ao Pier com mini-SWE-agent na Modal. [DeepSWE](https://github.com/datacurve-ai/deep-swe/tree/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea) · [Backend Daytona do Pier](https://github.com/datacurve-ai/pier/blob/b26211ed2bbee6d145f6b8c5b80e39f18b296f08/src/pier/environments/daytona.py)

Uma opção é servir o Cell em um sandbox GPU privado e executar o agente e o verificador nos sandboxes do Pier. O preview da Daytona oferece autenticação temporária. O mini-SWE-agent do Pier seleciona a API Responses quando detecta automaticamente um modelo com prefixo `openai/`. Se o endpoint implementar apenas Chat Completions, selecionar explicitamente a classe LiteLLM para essa interface e verificar uma rodada real de chamadas antes da coleta. Confirmar que a regra de rede da tarefa admite somente a rota necessária para inferência. A amostra exploratória deve fixar os IDs das tarefas de manutenção antes das chamadas. [Preview privado](https://www.daytona.io/docs/en/preview/) · [Adaptador mini-SWE-agent](https://github.com/datacurve-ai/pier/blob/b26211ed2bbee6d145f6b8c5b80e39f18b296f08/src/pier/agents/installed/mini_swe_agent.py)

Nenhum endpoint de inferência e nenhuma execução de LiveCodeBench ou DeepSWE foram iniciados nesta consolidação.

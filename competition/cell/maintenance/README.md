# Cell · manutenção em repositórios públicos

Seis issues de laboratório escritas para commits de seis projetos públicos. O plano tem quatro conversas independentes por modelo e tarefa. A unidade de generalização é o repositório. Nenhuma issue ou PR é enviada aos mantenedores.

O roteiro e os limites ficam em [protocol.json](protocol.json), [tasks.json](tasks.json) e [prompt.txt](prompt.txt). A réplica usa o snapshot Daytona indicado no protocolo. A instalação editável resolve as dependências de build do upstream na data da instalação. [baseline.json](baseline.json) registra os testes públicos selecionados e as falhas ocultas antes da intervenção. As suítes públicas correspondem à área afetada de cada projeto. O mesmo conjunto e orçamento é apresentado aos dois braços. O avaliador executa ambos os conjuntos em um novo checkout e restaura os testes públicos originais. São avaliações de patches locais, sem submissão upstream.

O controle de esforço é o parâmetro solicitado ao provedor. O DeepSeek usa o ID versionado 1017 com Fireworks; o Qwen4 usa PrimeIntellect Fast. O roteamento exclui fallback. O ledger local recebe os resultados. O diretório de evidências contém respostas integrais do provedor, inclusive texto de raciocínio quando retornado, ações, saídas, patches e resultados. Use um diretório privado fora do repositório e proteja seu backup. As respostas não devem entrar no controle de versão.

Com Python 3.12 no controlador, `daytona[v0-sdk]==2.10.0`, `DAYTONA_API_KEY` e `OPENROUTER_API_KEY` (ou a integração OpenRouter ativa do OpenCode), execute na raiz do repo:

```sh
python competition/cell/maintenance/run.py --output /caminho/privado/rodada --workers 4
```

Cada tentativa usa ferramentas para navegar, editar e testar o checkout. O agente não recebe o gabarito, os testes ocultos, as anotações do pesquisador nem a trajetória de outra sessão. O tempo do provisionamento fica fora do orçamento de inferência. O registro distingue falha de patch de falha de infraestrutura. Os hashes de congelamento usam UTF-8 com fins de linha LF.

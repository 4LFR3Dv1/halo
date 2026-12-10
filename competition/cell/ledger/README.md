# Cell Research Ledger

Interface local do laboratório para acompanhar a linhagem do Qwen4, as execuções de treino e inferência, as comparações pareadas e as decisões de pesquisa.

## Abrir

Na raiz do repositório, com Node.js 24 ou superior:

```sh
node competition/cell/ledger/server.cjs
```

Abra [o painel](http://127.0.0.1:8741/). O servidor escuta em loopback. A leitura dos estudos e a gravação de notas funcionam sem credenciais. Use `--offline` para iniciar apenas com o histórico e o banco local. Para acompanhar Hugging Face Jobs, use um Python com `huggingface_hub` e a sessão autenticada no namespace que executa os jobs. `CELL_PYTHON` seleciona o interpretador. `CELL_LEDGER_PORT` altera a porta.

## Usar

- Em **Linhagem**, abra um adaptador para consultar o hash dos pesos, a revisão ancestral, a receita e a decisão experimental.
- Em **Comparações**, escolha o experimento e o braço. Clique num par para consultar o contrato, o código, as respostas brutas e, para chamadas dentro do domínio, as saídas reproduzidas do candidato e da referência. Um par equivale a um candidato e uma semente. O ensaio de esforço tem 15 candidatos e três sementes.
- Na comparação em `xhigh`, os filtros por projeto e mudança de decisão atualizam a soma e a mediana dos tokens de raciocínio. Cada tentativa preserva a contagem até o delimitador de fechamento, os tokens da resposta final, o limite e o truncamento. O total gerado inclui os tokens especiais. Em `off`, os arquivos históricos registram apenas o total.
- Em **Execuções**, consulte o manifesto de artefatos, o início, o término e as métricas por atualização. Os hashes dos arquivos de texto do manifesto usam UTF-8 com finais de linha LF. Os pesos têm o hash binário informado no recibo de treino.
- Em **Caderno**, registre hipóteses, observações, referências e decisões por experimento ou para o Programa Cell. A página guarda um recorte datado das referências públicas, com links para o ranking e para os resultados por modelo.
- As estimativas de GPU usam o intervalo entre início e término do job na H200 a US$ 5/h. O registro histórico de uma série de treino usa a hora de término do job. Cada ponto preserva a época e a loss. Os cinco logs de origem pertencem às revisões de saída documentadas nos relatórios do piloto e do fatorial. O arquivo [training-series.json](training-series.json) conserva os pontos e hashes dos logs.

## Persistência e telemetria

O SQLite fica em `competition/cell/ledger/ledger.sqlite`. Defina `CELL_LEDGER_DB` para usar outro caminho. Guarde uma cópia pelo mecanismo de backup do SQLite ou com o servidor encerrado. Os novos registros são privados desta máquina. O código e os experimentos históricos podem ser reinstalados a partir do repositório. O histórico possui chaves estáveis e a reimportação preserva as anotações. Correções são novos registros. A tabela rejeita updates e deletes.

O observador consulta a cada 30 s os jobs com rótulo `name` iniciado por `cell-`. Registra fase, início, término, falha, métricas e progresso a partir dos estados e logs disponíveis. Os horários sem timestamp do provedor indicam a primeira observação. A página consulta o banco a cada cinco segundos. A leitura de telemetria não inicia compute.

Para que um novo worker registre um checkpoint, emita uma linha no stdout com o prefixo `CELL_EVENT ` seguido de JSON. Preencha `id` com o hash real dos pesos, `parent` com a revisão ancestral e `source` com a URL do artefato fixada na revisão. Exemplo de formato:

```text
CELL_EVENT {"type":"checkpoint","title":"Candidato A","id":"<sha256 dos pesos>","parent":"<revisão ancestral>","source":"https://huggingface.co/<conta>/<modelo>/tree/<revisão>"}
```

O worker xhigh grava cada tentativa de calibração e avaliação no dataset privado do job. Um único commit guarda o texto UTF-8 em `outputs/reasoning/<fase>/<candidato>/<semente>-<limite>.txt` e atualiza o JSONL com a resposta, as contagens, o caminho do texto e seu SHA-256. O arquivo conserva espaços e quebras de linha e inclui o trecho disponível quando a geração termina antes do fechamento. As 45 tentativas do primeiro ensaio guardaram apenas as contagens e a resposta final.

Depois de confirmar a gravação, o worker emite o evento `generation`. Abra **Execuções → job → Ler raciocínio emitido** usando uma conta com acesso ao dataset. O link aponta para o arquivo na revisão exata. O ledger e os logs recebem os metadados. Outros workers podem emitir esse evento com `id`, `seed`, `arm` e as contagens fornecidas pelo runtime ou provedor. Os campos ausentes ficam sem medição. Exemplo ilustrativo:

```text
CELL_EVENT {"type":"generation","id":"caso-01","seed":11,"arm":"xhigh","reasoning_tokens":100,"final_tokens":18,"generated_tokens":120,"cap":4096,"closed":true,"truncated":false}
```

O mesmo formato admite `progress`, `training`, `artifact`, `phase` e `failure`. Para instrumentar uma execução local ou de outro provedor, encaminhe um evento em JSON pela entrada padrão:

```sh
node competition/cell/ledger/server.cjs append < evento.json
```

```json
{"key":"experimento-01/planejamento","run":"experimento-01","type":"registered","data":{"title":"Avaliação de transferência"}}
```

Reutilize a mesma chave para repetir a entrega do mesmo evento. O campo opcional `time` aceita um instante ISO 8601. Resultados pareados dos três estudos possuem importadores específicos em [history.cjs](history.cjs). Um novo protocolo pode usar a telemetria imediatamente e acrescentar o seu importador para reproduzir comparações por tarefa.

## Verificar

```sh
node --test competition/cell/ledger/ledger.test.cjs
```

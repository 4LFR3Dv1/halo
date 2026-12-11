# Cell Genesis

Os dois modelos são pacotes incrementais. O carregador combina a revisão Qwen4 fixada em `lineage.json` com os tensores em `weights/`. Ele incorpora o adaptador D, restaura as famílias de experts e reinstala o roteador aprendido. O perfil de 36B também cria o bloco decoder de índice 40 com cache próprio. Os rótulos 35B e 36B são nominais. Os manifestos registram a contagem incremental exata.

| Modelo | Perfil padrão | Parâmetros acrescentados | Evidência do perfil |
| --- | --- | ---: | --- |
| Cell-Genesis-35B-Hereditary | `retention` | 25.500.680 | Preservou os seis acertos de D no ensaio de retenção |
| Cell-Genesis-36B | `integrated-auxiliary` | 871.524.105 | Preservou cinco acertos, ganhou dois e perdeu `transfer/3/0` |

O perfil `post-grpo` do 35B é o checkpoint que obteve 32/76 aprovações nos reparos de Ramda sob o teto operacional. `auxiliary` e `post-psd` permitem acessar os estados intermediários com o mesmo carregador. A seleção padrão privilegia a retenção registrada. A revisão original do ancestral e os caminhos privados dos componentes constam de `lineage.json`.

## Verificar e carregar

Execute da raiz deste pacote.

```sh
python runtime/bundle.py .
python runtime/evaluate.py report
python runtime/evaluate.py plan
python runtime/evaluate.py replay
```

A verificação offline reconcilia os hashes, o tamanho e a contagem dos parâmetros em cada tensor. `report` reconta os placares arquivados. `replay` executa os testes de novo em Node 22.24.0 usando as revisões incluídas no pacote, sem credenciais. Passe `--node` com o executável dessa versão quando necessário. Use `--container` para executar código gerado no Docker local com a imagem `node:22.24.0-bookworm` e a rede desativada. As instruções de inferência abaixo usam o ambiente Halo fixado em `lineage.json`, PyTorch com CUDA e a revisão pública do Qwen4 no Hub. A mesma arquitetura foi testada em H200. A instalação dos deltas valida o hash antes da montagem, a compatibilidade dos experts copiados com os pesos do pai e os nomes de tensor de cada perfil.

```sh
python runtime/cell_genesis.py Cell-Genesis-35B-Hereditary --check-nll
python runtime/cell_genesis.py Cell-Genesis-36B --check-nll
```

As médias de referência nas 64 janelas são 0,96223 e 0,92823, respectivamente. O comando também aceita `--prompt`, `--profile` e `--offline`. O modo offline de inferência usa a revisão ancestral já em cache. As amostras e a latência dependem do hardware e do ambiente CUDA.

## Dataset e reprodução do treinamento

`dataset/manifest.json` lista os arquivos e hashes. `dataset/train` inclui as 3.056 sequências de código, os 24 candidatos de Ramda, as 19 experiências qualificadas para a fase privilegiada e as 152 propostas pareadas com resultados dos testes. O arquivo `auxiliary_first_cycle.json` fixa a ordem das 512 sequências efetivamente usadas e seus 151.276 tokens de alvo. Cada grupo de propostas preserva o prompt neutro, a origem e seus próprios resultados executáveis.

`dataset/evaluation` contém os reparos de simple-statistics, as leituras de retenção e o painel de perda de código. O manifesto de proveniência preserva commits, origem dos arquivos e recibos das coletas privadas. A receita de treino foi arquivada em `reproduction/recipe`. Os recibos de entrada permitem restaurar o diretório de cada job histórico na revisão correspondente do dataset privado. A reprodução usa a mesma ordem do corpus e os checkpoints identificados em `lineage.json`. Consulte o protocolo arquivado para os limites de treino, a qualificação e o agrupamento da recompensa. Os repositórios públicos, o checkpoint ancestral e seus termos originais governam a reutilização dos respectivos componentes.

## Próxima avaliação independente

`dataset/evaluation/next_panel.json` fixa seis manutenções de simple-statistics reservadas para avaliação dos perfis do Cell. Qwen4 xHigh e DeepSeek 1017 Max tiveram 20/24 aprovações no painel arquivado. A avaliação principal usa `post-grpo` do 35B e `integrated-auxiliary` do 36B. Outros 11 reparos elegíveis permanecem reservados. O protocolo mantém o mesmo pedido textual, quatro tentativas por mudança, o teto inicial de 32.768 tokens e repetição até 65.536 por comprimento. As referências hospedadas usaram temperaturas padrão nos recibos arquivados. Novas comparações entre provedores devem registrar a política de geração de todos os braços. A nota cobre substituição localizada de uma região com o restante da revisão preparado.

O comando de geração nativa exige GPU. A pontuação usa as revisões e os testes locais por padrão. No laboratório, `--backend daytona` executa a mesma avaliação na Daytona. O avaliador repete os controles da referência e da região anterior. Cada proposta carrega o hash do prompt e da política, a identidade do perfil, o hash da composição do checkpoint, o esforço, o teto e o motivo de término. Os braços nativos seguem a mesma regra de sementes. Para os dois braços hospedados, as repetições são independentes e sem semente remota, pois a rota Fireworks do DeepSeek não anuncia esse controle. A temperatura 0,7, top-p 1, top-k 0, os dois limites de geração e a regra de repetição são comuns. O esforço de raciocínio usa o máximo disponível em cada família. Os placares históricos ficam identificados com as temperaturas padrão do provedor.

```sh
python runtime/evaluate.py run --model Qwen4-Ancestral --seed 10673 --proposals base-10673.json
python runtime/evaluate.py run --model Cell-Genesis-35B-Hereditary --profile post-grpo --seed 10673 --proposals hereditary-10673.json
python runtime/evaluate.py run --model Cell-Genesis-36B --profile integrated-auxiliary --seed 10673 --proposals cell-36b-10673.json
```

Os braços hospedados usam os nomes `Qwen4-Hosted` e `DeepSeek-1017` e pedem a chave OpenRouter apenas para gerar novas respostas. A pontuação local reexecuta os patches já presentes em um arquivo. Para avançar ao painel reservado, passe `--reserve` nas duas etapas. O plano de execução na Daytona inclui LiveCodeBench e DeepSWE. [Benchmark na Daytona](BENCHMARKS.md) · [Auditoria da ft-hf](FT-HF.md)

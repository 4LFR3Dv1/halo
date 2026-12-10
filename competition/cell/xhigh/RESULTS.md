# Cell · Qwen4 em xhigh nativo

**Replicar a configuração em novos projetos.** Sem atualizar os pesos, o Qwen4 passou de 12 para 28 contraexemplos confirmados em 30 apresentações de programas defeituosos. Preservou 14 das 15 apresentações de programas corretos, frente a 10 no controle. As duas configurações receberam as mesmas implementações e contratos. Houve 20 ganhos e zero perdas nas 45 decisões pareadas. O critério foi fixado em `ea15a22d` antes da execução. [Método](METHOD.md) · [Pares pontuados](results/pairs.json)

| Medida | off | xhigh |
|---|---:|---:|
| Entradas que separam o candidato defeituoso da referência / 30 | 13 | 29 |
| Contraexemplos com resultado esperado correto / 30 | 12 | 28 |
| Defeitos distintos detectados ao menos uma vez / 10 | 5 | 10 |
| Preservações corretas / 15 | 10 | 14 |
| Alarmes em código correto / 15 | 3 | 1 |
| Respostas inválidas / 45 | 5 | 1 |
| Chamadas no domínio / propostas reconhecidas | 26/26 | 30/31 |
| Decisões corretas / 45 | 22 | 42 |

O efeito mais direto apareceu na escolha de entradas. Nas dez tentativas em que o controle previa a saída certa para um teste que deixava o defeito passar, xhigh escolheu uma entrada discriminativa em todas as dez. Nove também tinham o resultado esperado correto. Essas dez tentativas correspondem a quatro defeitos distintos. [Resumo por repositório e semente](results/summary.json)

| Projeto | Contraexemplos off → xhigh / 6 | Preservações off → xhigh / 3 |
|---|---:|---:|
| arr-diff | 0 → 5 | 3 → 3 |
| arr-rotate | 1 → 6 | 0 → 2 |
| array-uniq | 2 → 5 | 3 → 3 |
| median | 3 → 6 | 1 → 3 |
| strip-bom | 6 → 6 | 3 → 3 |

Em arr-diff, o candidato que ignora o terceiro array recebeu os argumentos `[["a","b","c"],["b"],["c"]]` na semente 11. O modelo previu `["a"]`, confirmado pela referência. O candidato devolve `["a","c"]`. A base em off havia declarado essa implementação correta nas três sementes. As três falhas restantes em xhigh foram uma previsão errada sobre valores de tipos diferentes em arr-diff, um array entregue como vários argumentos em array-uniq e um alarme contra a rotação correta. [Respostas finais](results/xhigh.jsonl)

## Orçamento e alcance

As 45 gerações consumiram 35.942 tokens em xhigh e 723 em off. As medianas foram 468 e 14. A resposta mais longa em xhigh consumiu 4.038 tokens. Todas terminaram antes do teto de 4.096 e tiveram uma resposta final delimitada. Foram 3.326,5 segundos de geração, frente a 95,1 segundos em off. O job completo em uma H200 durou 58 min 40 s e custou aproximadamente US$ 4,89 à tarifa de US$ 5/h, incluindo preparação e calibração e excluindo armazenamento. [Calibração externa](results/calibration.jsonl) · [Recibo](results/receipt.json)

O estudo compara configurações completas. O controle histórico usou esforço off, temperatura 0,7, top-p 0,9, top-k desativado e teto de 144 tokens. O xhigh usou temperatura 1,0, top-p 0,95, top-k 20 e o teto calibrado externamente. As três sementes repetem os mesmos 15 programas dos cinco pacotes já examinados. A melhora demonstra que a configuração mobiliza a competência nesses casos. A contribuição isolada do esforço e a generalização para novos repositórios permanecem em aberto. A extensão com instruções numéricas requer seu próprio controle verbal e uma avaliação independente.

## Reprodução

Na raiz do checkout, execute `python competition/cell/xhigh/report.py` com Python e Node. O relatório reexecuta as chamadas nos programas e nas referências e verifica os registros históricos dos 45 pares antes de pontuar xhigh. Para repetir a geração na H200, defina `CELL_XHIGH_REPO` como um novo repositório privado de dados no seu namespace Hugging Face e execute `python competition/cell/xhigh/run.py submit`. Após a conclusão, o comando `python competition/cell/xhigh/report.py --collect ID_DO_JOB` coleta as respostas e reconta os resultados. [Job privado da medição](https://huggingface.co/jobs/4lFREDv3/6b1ac8e086bd7fc23542c7cb)

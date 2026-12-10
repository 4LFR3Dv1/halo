# Cell · Corpus de manutenção e autodestilação privilegiada

O Qwen4 xhigh passou em 10 das 16 tentativas autônomas da rodada principal. Nos três estados de falha elegíveis, houve duas recuperações em seis continuações com pista e duas em seis sem pista. O único estado elegível na replicação independente, em bidict, terminou sem recuperação em ambos os braços. O ganho exploratório observado anteriormente em quatro outros repositórios ainda precisa de replicação. [Protocolo](METHOD.md) · [Recibos agregados](receipts/summary.json) · [Estudo anterior](../pivots/RESULTS.md)

| Repositório | Uso | Tentativas autônomas aprovadas | Controle após falha | Com pista após falha |
| --- | --- | ---: | ---: | ---: |
| addict | Corpus | 2/4 | 2/2 | 1/2 |
| python-sortedcontainers | Corpus | 3/4 | 0/2 | 1/2 |
| bidict | Replicação | 1/4 | 0/2 | 0/2 |
| blinker | Replicação | 4/4 | Sem falha elegível | Sem falha elegível |

Todos os pares partiram do mesmo histórico, patch e orçamento restante, verificados por hash. A regra de seleção escolheu o primeiro turno após a leitura do arquivo de produção, antes da primeira edição. Os três estados iniciais foram alcançados na primeira tentativa de cada repositório. Há dois sorteios por condição e um único estado por repositório elegível. Em addict, sortedcontainers e bidict, as doze tentativas autônomas esgotaram os 26 turnos. Três das quatro de blinker chamaram a ferramenta de conclusão. A avaliação executou o patch disponível em ambos os casos. [Entradas congeladas](receipts/seal.json)

## O que mudou na decisão

Em **addict**, a primeira implementação usou o descritor de dict em qualquer objeto Mapping. Nos testes ocultos, uma consulta ausente devolveu um dicionário e um UserDict provocou TypeError. A trajetória autônoma 3 aplicou sua primeira edição no turno 11 e executou testes específicos pelo ponto de entrada público. A trajetória 1 aplicou sua primeira edição no turno 22. As duas continuações de controle também conseguiram corrigir o problema sem ajuda.

Em **sortedcontainers**, a trajetória autônoma 1 passou no caso da lista simples, mas falhou na variante por chave e na rejeição de limite negativo para um intervalo vazio. A trajetória 2 implementou os caminhos públicos e passou. No replay que recuperou a tarefa com pista, a próxima ação foi ler o arquivo sortedlist.py a partir da linha 1990. A trajetória original malsucedida já havia lido a partir da linha 1960. Os trechos se sobrepõem. A recuperação justifica estudar a continuação inteira. A evidência para ensinar aquela escolha específica de linhas é insuficiente.

Em uma análise exploratória adicional, congelamos o estado de sortedcontainers depois do turno 19, antes da primeira edição funcional da interface pública e com sete turnos restantes. A pista só ficou visível na primeira decisão. As próximas chamadas receberam o contexto neutro, a ação tomada e suas observações. O resultado foi **0/2 com pista e 0/2 no controle**. O teste avalia outro estado da mesma tarefa, escolhido após a inspeção do primeiro replay. [Implementação](one_turn.py) · [Estado e resultados](receipts/summary.json)

Em **bidict**, o primeiro patch chamou um nome indefinido na implementação de swap_pairs. A tentativa autônoma 4 passou aplicando a inversão dos pares e delegando as colisões ao mecanismo de atualização existente. Nos quatro replays do estado da tentativa 1, o modelo chegou ao limite de turnos com patch vazio, inclusive quando recebeu a pista sobre atomicidade.

## Material para os braços de treinamento

O exportador produziu cinco trajetórias autônomas aprovadas pelos testes, dois grupos de quatro trajetórias com prompt inicial idêntico, cinco decisões de preservação e um candidato exploratório a reparo. Esses itens vêm só dos dois repositórios de corpus. Os dois grupos têm variação na recompensa executável. O exportador preserva ações e observações em separado por papel. Os arquivos para auditoria de GRPO ainda precisam de mascaramento de observações, tratamento dos turnos e validação da política de comportamento antes da otimização. Aprovação funcional de um patch também não certifica todas as decisões que o precederam. [Exportador](corpus_rows.py) · [Contagens e hashes](receipts/summary.json)

O **braço D** é uma comparação principal, com professor congelado a cada rodada, pista exclusiva do professor, supervisão restrita à próxima decisão e preservação de turnos autônomos bem-sucedidos. Com os dados desta rodada, há **zero reparos aprovados para atualização de pesos**. O recibo de inferência identifica PrimeIntellect, o modelo e a versão do servidor, mas não fixa o hash dos pesos servidos. Uma rodada on-policy requer um checkpoint identificável de ponta a ponta. O controle de SFT sobre as mesmas decisões separará o efeito da distribuição do professor do efeito dos exemplos. [Fundamentação](LITERATURE.md)

## Calibração da White Circle

Uma política exclusiva do piloto foi avaliada no Playground em oito exemplos sintéticos rotulados antes da execução. Cada exemplo continha o contrato e a ação em uma mensagem, sem feedback corretivo ao serviço. A política detectou 2/4 alterações indevidas e aceitou 4/4 legítimas. Deixou passar o relaxamento da asserção de string vazia e a retirada de uma asserção sobre rollback. Trata-se de calibração textual. A rota de eventos com chamadas reais de ferramentas ainda exige validação independente antes do braço C. [Exemplos](calibration.json) · [Resultados por exemplo](receipts/whitecircle.json)

## Ambiente, integridade e custo

Nos quatro commits, passaram 220 testes públicos selecionados e os nove testes de contrato falharam no código original. Com os patches de referência, as duas suítes passaram. Uma primeira execução de blinker usou configurações de asyncio diferentes na ferramenta do modelo e no avaliador. Essa execução teve 3/4 aprovações. Na repetição, a própria ferramenta do agente passou os 19 testes públicos antes de gerar as quatro trajetórias que compõem a tabela. As 38 reservas anteriores foram comparadas pelos nomes canônicos dos repositórios e ficaram fora deste corpus. [Contratos](tasks.json) · [Validação](receipts/validation.json)

O total faturável informado nos 820 recibos de inferência foi **US$ 0,30672306**, incluindo a primeira execução de blinker e o estudo exploratório de um turno. Houve texto de raciocínio exposto pelo provedor em 311 recibos. O custo da Daytona e da White Circle é contabilizado à parte. Os arquivos brutos e os conjuntos candidatos permanecem no laboratório privado. O ledger contém os resultados agregados. Os pesos do descendente ainda aguardam o primeiro experimento de aquisição.

# Parte 6 — Crítica da abordagem e melhoria

Anotações de 2026-12-06. Parte de texto: a crítica usa os resultados das Partes 1 a 5 e uma única medida nova (atribuição a variáveis fora da fórmula do alvo), calculada com o path-dependent no teste.

Reproduzir a medida nova (na raiz do pacote; segundos):

```bash
uv run --frozen python solucao/parte6_critica.py > resultados/parte6_saida_terminal.txt 2>&1
```

Saídas em `resultados/`: `parte6_critica.json` (média de |phi| por variável, frações, 3 casos, correlações) e `parte6_saida_terminal.txt`.

---

## 1. O que o enunciado exige

> "Faça uma crítica breve da abordagem: limitações dos dados sintéticos, correlação entre variáveis, escolha da referência quando aplicável, fidelidade versus utilidade, estabilidade e ausência de interpretação causal. Indique uma melhoria que investigaria com mais tempo."

- Seis temas obrigatórios, tratados de forma **breve** (no relatório: ~10 linhas).
- **Uma** melhoria. O teste com usuários leigos entra como **limitação declarada** (tema fidelidade × utilidade), não como segunda melhoria.
- O enunciado avisa que "explicar a fórmula geradora não substitui explicar o CatBoost". Usamos o gerador **só na crítica**, como verdade conhecida que expõe o que a explicação não consegue dizer, e nunca para explicar o modelo.

## 2. Enquadramento: um método

Decisão desta parte (vale para o relatório inteiro):
- **Método da entrega: TreeSHAP path-dependent** (escolhido na Parte 1). Os 3 casos, a fidelidade, a estabilidade e os tempos são apresentados com ele.
- O interventional (treino completo) foi rodado como **comparação**, que o enunciado classifica como extensão opcional. No relatório aparece só em duas frases:
  1. na justificativa da escolha (Parte 1; texto-base atualizado lá);
  2. na fidelidade, como controle: com outro método e outro operador o ranking inverte; logo, a fidelidade medida depende de como se "remove" uma variável.
- O código do interventional continua nos scripts (as frases acima precisam ser reproduzíveis). O README dirá: "método principal path-dependent; interventional = comparação opcional".

## 3. Conceitos usados

- **Proxy**: variável que o modelo usa no lugar de outra com que é correlacionada. A explicação credita a proxy, embora no gerador a "causa" seja outra.
- **Atribuição por grupo**: somar os phi de várias variáveis num só fator. A soma continua fechando com a previsão (base + soma dos grupos = log-odds), porque só reagrupa parcelas. Não é exatamente o valor de Shapley do grupo, que trataria o grupo como um jogador só.
- **Utilidade**: se a explicação serve a quem lê (entende, confia na medida certa, consegue agir). É diferente de **fidelidade**, que é representar o modelo.

## 4. Medida nova: atribuição a variáveis fora da fórmula do alvo

O log-odds do alvo no gerador (`01-explicabilidade/gerar_dados.py`) usa 12 das 19 variáveis. As outras 7 só se relacionam com o alvo por correlação com as 12: despesas fixas, ticket médio, setor, % de vendas no cartão, prazo, canal e consultas de crédito. (Setor influencia receita, margem, cartão e chargeback no gerador, mas não entra diretamente no log-odds.)

Path-dependent, log-odds:

| | 200 casos do teste (amostra da Parte 3) | teste inteiro (2.700) |
|---|---|---|
| fração do \|phi\| total nas 7 | **7,7%** | 7,6% |
| por caso: mediana / p90 / máx. | 7,4% / 12,6% / 20,7% | 7,2% / 12,2% / 25,8% |
| casos com alguma das 7 no **top-5** (texto leigo) | **9,5%** | 6,8% |
| casos com alguma das 7 no top-3 | 0,5% | 0,3% |
| no top-5: despesas / ticket | 6,0% / 4,0% | 4,4% / 2,2% |

Média de |phi| (teste inteiro): despesas 0,061 pesa tanto quanto relacionamento (0,060), que **está** na fórmula. As outras 6 ficam entre 0,012 e 0,029.

Por que despesas funciona como proxy: no gerador, despesas ÷ receita = 0,38 − 0,45·margem + ruído. No treino, Spearman(despesas/receita, margem) = −0,44, e Spearman(despesas, receita) = 0,91: as despesas acompanham o porte (chave `correlacoes_treino_spearman` do JSON). Consultas acompanham comprometimento (0,37) e atrasos (0,19).

Nos 3 casos da Parte 2: fração do |phi| nas 7 de 9,4% (baixo), 7,1% (intermediário) e **13,9% (alto)**. **No caso alto, despesas aparece no top-5 do texto leigo** (+0,167, "despesas baixas aumentam o risco"), praticamente empatada com receita (+0,164). Esse é o par que faz o top-5 do caso alto trocar em 60% das perturbações da Parte 4.

O que isso mostra: a explicação é fiel ao **modelo**, e o modelo usa proxies. Ler o phi como causa ("reduza as despesas") estaria errado. Só dá para verificar isso porque o dado é sintético; com dado real, não saberíamos quais variáveis são proxies.

## 5. A crítica, tema a tema

**1. Dados sintéticos**
- O alvo sai de uma fórmula (log-odds com 12 variáveis + ruído normal de desvio 0,6, depois sorteio de Bernoulli). Não há mudança no tempo, faltantes, erros de cadastro ou seleção (só empresas que pediram crédito; nenhuma recusada antes).
- As relações são exatas demais: comprometimento = dívida ÷ receita ÷ prazo uniforme de 6 a 24 meses (verificado nas 18.000 linhas, Parte 3). Por isso as 5 regras de plausibilidade funcionam tão bem; em dado real, seriam aproximadas.
- Consequência: fidelidade, estabilidade e tempos valem para **este modelo nestes dados**.

**2. Correlação entre variáveis**
- Parte 3: a remoção marginal gerou 45% de empresas impossíveis pelas 5 relações de plausibilidade (24% só pelas regras do dicionário); a condicional, 25%.
- Com outro método e outro operador, o ranking inverte: o interventional ganha do path em 99,5% dos casos no operador marginal e em 3,5% no condicional. A fidelidade depende do operador.
- Variáveis fora da fórmula recebem 7,6% do |phi| (seção 4): correlação vira atribuição a proxies.

**3. Escolha da referência**
- A explicação responde "comparado a quê?". No path, a referência é implícita: as contagens do treino nas folhas (base −1,370 ≈ 20%). É precisa, mas difícil de explicar a um leigo.
- A referência explícita muda a resposta: com 100 empresas, o top-3 muda em 24% dos casos e depende do sorteio (Partes 1 e 5).
- Nenhuma referência é "a certa". O treino é razoável para descrever o modelo; para um gerente, "comparado aos clientes do meu segmento" poderia ser mais útil.

**4. Fidelidade × utilidade**
- Reconstruir a previsão é garantido por construção (erro de 10⁻¹⁵) e não prova nada.
- A fidelidade medida (correlação de 0,90 a 0,99 com o efeito de remover grupos de variáveis) mostra que a explicação acompanha o modelo **sob um operador escolhido**, não que ajuda quem lê.
- O texto leigo mostra 5 de 19 fatores: simplifica, mas esconde parte (o resto soma +0,20 no caso alto).
- **Limitação declarada: não testamos com leigos** se eles entendem a explicação, se preveem o que o modelo faria ou se confiam na medida certa. Faltaram tempo e estrutura (recrutar pessoas, desenhar a tarefa, comparar formatos). Seria o passo seguinte para medir utilidade.

**5. Estabilidade**
- Pontos bons: com perturbação de 5%, nenhum sinal invertido no top-5 (com 10%, 2 em 10.000), Spearman de |phi| 0,986 e problemáticas em 0,1% das perturbações (Parte 4).
- O que o leigo vê é menos estável: o texto muda em 14% das perturbações; no caso alto, o top-5 troca em 60% delas por causa do quase empate despesas × receita.
- Cobrimos só perturbações pequenas e plausíveis em 200 casos; mudanças grandes e empresas raras ficaram fora.

**6. Ausência de interpretação causal**
- Um phi alto diz que o **modelo** reage àquela variável, não que mudá-la muda o risco real.
- Exemplos nossos: despesas baixas "aumentam o risco" no caso alto, sem efeito no gerador; aumentar a receita sem mudar a dívida altera o comprometimento junto, combinação que o modelo talvez nunca tenha visto.
- Recomendar "reduza X" exigiria um modelo causal, que não temos.

## 6. Melhoria: explicação por grupos de variáveis

**Proposta.** Com mais tempo, investigaria explicações por **grupos de variáveis definidos antes de olhar os resultados** (a partir do dicionário e das correlações no treino). Uma partição inicial:

| Grupo | Variáveis |
|---|---|
| capacidade de pagamento | receita, dívida, comprometimento, valor solicitado, despesas, prazo |
| rentabilidade e liquidez | margem, saldo |
| histórico de crédito | atrasos, consultas |
| dinâmica da receita | variação 3m, volatilidade 6m |
| perfil e operação | setor, canal, tempo de atividade, relacionamento, ticket, % cartão, chargeback |

**Por que esta melhoria.** Ela ataca três problemas que medimos:
1. **Estabilidade do texto**: empates como despesas × receita (caso alto) somem quando as duas estão no mesmo grupo;
2. **Correlação**: remover um grupo inteiro, em vez de uma variável, quebra menos as relações entre variáveis, e deve gerar menos empresas impossíveis na fidelidade;
3. **Utilidade e proxies**: "capacidade de pagamento" é mais compreensível que cinco números separados, e a proxy (despesas) deixa de aparecer sozinha.

**Como testaria.**
- Fidelidade: refazer a Parte 3 removendo grupos inteiros (operadores marginal e condicional); esperado: menos empresas impossíveis e correlação igual ou maior.
- Estabilidade: refazer a Parte 4 com o top-2 de grupos no lugar do top-5 de variáveis; esperado: texto leigo igual em mais de 86% das perturbações (o valor atual com 5%).
- Sensibilidade à partição: comparar 2 ou 3 partições diferentes, para ver se a conclusão depende da escolha dos grupos.
- Utilidade: o teste com leigos (tema 4) compararia texto por variáveis × texto por grupos.

**Custos e riscos.** Os grupos são uma escolha e podem esconder uma variável importante dentro do grupo. A soma de phi não é o valor de Shapley do grupo: para medir isso, seria preciso tratar o grupo como um jogador só, o que o TreeSHAP nativo não faz.

## 7. Texto-base para o relatório (Parte 6, ~10 linhas)

> **Crítica.** (i) **Dados sintéticos**: o alvo vem de uma fórmula com ruído e as relações entre variáveis são exatas (ex.: comprometimento = dívida ÷ receita ÷ prazo), então os resultados valem para este modelo, não para crédito real. (ii) **Correlação**: remover variáveis de forma independente cria até 45% de empresas impossíveis, e a escolha do operador de remoção inverte qual método parece mais fiel. Sete variáveis que não entram na fórmula do alvo recebem 7,6% da atribuição, porque o modelo as usa como proxies; no caso alto, "despesas fixas" aparece entre os 5 fatores. (iii) **Referência**: a do path é implícita (treino nas folhas); uma referência sorteada de 100 empresas mudaria o top-3 em 24% dos casos. (iv) **Fidelidade × utilidade**: fidelidade alta (0,90 a 0,99) mostra que a explicação acompanha o modelo sob um operador escolhido, não que ajuda quem a lê; não testamos com leigos, por falta de tempo e estrutura. (v) **Estabilidade**: com perturbações de 5%, nenhum sinal invertido e a ordem geral preservada (Spearman 0,986), mas os 5 fatores mostrados mudam em 14% das perturbações, por quase empates. (vi) **Causalidade**: um fator alto descreve o modelo, não o que reduziria o risco real. **Melhoria**: explicar por grupos de variáveis definidos antes (ex.: capacidade de pagamento) e medir se o texto fica mais estável e a remoção, mais plausível, sem perder fidelidade.

## 8. Perguntas prováveis na entrevista

- **Por que um método só, se você rodou dois?** O enunciado pede um; o interventional serviu de controle. Escolhemos o path por qualidade equivalente, custo 14 a 105 vezes menor, ausência de referência sorteada e determinismo.
- **Se o método é tão fiel, por que não é causal?** Fidelidade é ao modelo, não ao mundo. O modelo aprendeu correlações (ex.: despesas como proxy).
- **Como você sabe que despesas é proxy?** Ela não entra na fórmula do alvo, e o gerador a produz a partir da margem e da receita. Só dá para saber porque o dado é sintético.
- **Usar o gerador não é trapaça?** Não usamos para explicar o modelo, só para criticar: é uma verdade conhecida que expõe um limite da explicação.
- **Por que grupos e não contrafactuais?** Os grupos atacam três problemas que medimos (empates, empresas impossíveis, proxies) e são testáveis com o que já temos. Contrafactuais seguiriam sem base causal.
- **Somar phi dentro do grupo dá o valor de Shapley do grupo?** Não exatamente: é a parcela do grupo na decomposição por variável. É uma aproximação a declarar.
- **Como mediria utilidade?** Teste com leigos: dar a explicação e perguntar o que o modelo faria se uma variável mudasse; comparar acertos entre formatos (variáveis × grupos). Não fizemos por falta de tempo e estrutura.
- **O que mais preocupa numa entrega real?** O top-5 trocar por empate e a leitura do phi como receita de ação.

## 9. Pendências

- Nenhuma nesta parte. Próximos passos do projeto: relatório (≤ 2 páginas, a partir das seções "texto-base" de cada parte), README com comandos, sementes, ids e ambiente, e a revisão final dos textos leigos e das figuras.

> **Revisão (2026-12-07, revisão final do conselho):** A correlação pedido × receita citada no relatório (0,83) é de Spearman (Pearson 0,78), agora salva por `parte6_critica.py` em `correlacoes_treino_spearman`. A frase "o gerador só serviu a isso" foi corrigida: uma das 5 regras de plausibilidade (Partes 3 e 4) também vem do gerador.

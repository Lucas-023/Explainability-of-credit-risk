# Parte 2 — Três casos e explicação para leigos (+ calibração)

Anotações de 2026-12-03. Esta é a **primeira parte que usa o teste**. As escolhas abaixo foram fixadas antes de rodar.

Reproduzir (na raiz do pacote `desafio-01-explicabilidade`):

```bash
uv run --frozen python solucao/parte2_casos.py
```

Saídas em `resultados/`:

| Arquivo | Conteúdo |
|---|---|
| `parte2_casos.json` | casos, previsões, top-3 de cada método, comparação, grupo de calibração, valores das 19 features |
| `parte2_tabela_casos.csv` | tabela dos 5 fatores + "demais" de cada caso |
| `parte2_calibracao.csv` | tabela de calibração por decil |
| `figuras/parte2_cascata_p10.png`, `_p50.png`, `_p90.png` | cascatas dos 3 casos |
| `figuras/parte2_calibracao.png` | diagrama de confiabilidade |

---

## 1. O que o enunciado exige nesta parte

> "Selecione três casos de teste com riscos previstos baixo, intermediário e alto. Defina seu critério de seleção. Para cada caso, apresente a previsão, os fatores que mais influenciam a explicação e uma interpretação compreensível para alguém que não conhece o método. Não trate o rótulo observado como se fosse a probabilidade correta de um indivíduo."

O enunciado **não orienta** sobre percentis ou limiares: o critério é nosso, e só precisa ser declarado. Prever o teste inteiro para escolher os casos é **necessário**, porque não dá para saber quem tem risco baixo sem prever. Isso não é ajuste: o critério foi fixado antes.

---

## 2. Escolhas declaradas (antes de rodar no teste)

| Item | Escolha | Motivo |
|---|---|---|
| Critério de seleção | empresa com risco previsto mais próximo dos **percentis 10, 50 e 90** do teste | relativo à população; sem escolha manual |
| Por que 10/50/90 e não 5/50/95 | percentis menos extremos | menos risco de outliers (combinações atípicas de features), casos mais representativos |
| Desempate | menor `solicitacao_id` | determinístico |
| Rótulo na escolha | **não usado** | o rótulo é um sorteio, não o risco |
| Explicação mostrada | path-dependent (principal); interventional (treino completo) só na análise técnica | definido na Parte 1 |
| Fatores por caso | k = 5 maiores \|phi\| + linha "demais (14 features)" | a soma fecha com a previsão |
| Ordem da cascata | \|phi\| decrescente | declarada, porque a probabilidade acumulada depende da ordem |
| Contexto de cada valor | percentil do valor no treino (numéricas) ou frequência da categoria no treino (categóricas) | o leigo entende "maior que 99% das empresas" sem conhecer a escala |
| Calibração | no **teste**, 10 grupos de mesmo tamanho (decis do risco previsto) | é avaliação, não ajuste; a validação foi usada no early stopping do treino |

---

## 3. Conceitos desta parte

- **Risco previsto:** p(x), a probabilidade dada pelo modelo. É o que define baixo, intermediário e alto.
- **Rótulo observado:** `inadimplente_90d` (0/1), o que aconteceu. É **um sorteio**: o gerador faz `logit = fórmula + ruído N(0; 0,6)` e sorteia o atraso com probabilidade sigmoide(logit). Uma empresa com 50% de risco que não atrasou **não é um erro do modelo**.
- **Percentil:** p10 = valor abaixo do qual ficam 10% das previsões.
- **Multiplicador de chance:** exp(phi). Chance (odds) = p/(1−p). Como o modelo soma em log-odds, **cada fator multiplica a chance por exp(phi)**, e isso é **exato e não depende da ordem**. Exemplo: phi = +0,41 → a chance fica 1,51 vezes maior.
- **Calibração:** um modelo é calibrado se, entre as empresas a quem ele dá cerca de X%, cerca de X% de fato atrasam. Um modelo pode ordenar bem (AUC alto) e mesmo assim estar descalibrado.
- **ECE (erro de calibração esperado):** média ponderada de |taxa observada − risco previsto médio| sobre os grupos.

**Por que a calibração usa o rótulo sem contradizer o enunciado:** o enunciado proíbe tratar o rótulo de **uma** empresa como a probabilidade dela. A calibração usa a **média dos rótulos de 270 empresas** de cada grupo, que é a forma correta de estimar uma taxa.

---

## 4. Resultados

### 4.1 Distribuição do risco previsto no teste (2.700 empresas)

| p5 | p10 | p25 | p50 | p75 | p90 | p95 | média |
|---|---|---|---|---|---|---|---|
| 5,3% | 6,4% | 10,1% | 18,0% | 33,0% | 53,5% | 65,7% | 24,3% |

A distribuição é **assimétrica à direita**: a mediana (18%) é menor que a média (24%). Muitas empresas têm risco baixo, e há uma cauda de risco alto. A mediana fica perto do ponto de partida do SHAP (20,3%).

### 4.2 Os três casos

| Caso | ID | Risco previsto | log-odds | Percentil no teste | Rótulo observado |
|---|---|---|---|---|---|
| baixo (p10) | **S0007173** | 6,45% | −2,675 | 10% | 0 |
| intermediário (p50) | **S0016371** | 17,97% | −1,518 | 50% | 0 |
| alto (p90) | **S0005455** | 53,47% | +0,139 | 90% | 0 |

Ponto de partida (valor base) nos três: −1,370 em log-odds, ≈ 20,3%. A aditividade fecha com erro ≤ 1,3e-15 nos três.

**Sobre o rótulo do caso alto ser 0:** o modelo deu 53% e a empresa não atrasou. Isso não é erro. Na calibração (4.4), entre as empresas com risco previsto parecido (37% a 53%), 44% atrasaram e 56% não. Esta caiu no grupo das que não atrasaram.

### 4.3 Explicação de cada caso

Valores de phi em log-odds (path-dependent). Entre parênteses: interventional. "Mult." é o multiplicador de chance exp(phi).

#### Caso baixo — S0007173 — 6,45%

| Fator | Valor | Posição no treino | phi path (interv.) | Mult. | Efeito |
|---|---|---|---|---|---|
| valor_solicitado | R$ 147.402 | maior que 98,9% | +1,017 (+1,210) | ×2,77 | ↑ |
| receita_mensal | R$ 154.184 | maior que 99,6% | −0,545 (−0,656) | ×0,58 | ↓ |
| comprometimento_receita | 0,010 | maior que só 4,5% | −0,500 (−0,510) | ×0,61 | ↓ |
| saldo_medio | R$ 83.737 | maior que 99,1% | −0,398 (−0,477) | ×0,67 | ↓ |
| variacao_receita_3m | +0,180 | maior que 81,6% | −0,305 (−0,303) | ×0,74 | ↓ |
| demais (14) | | | −0,575 (−0,575) | ×0,56 | ↓ |

**Leitura técnica:**
- É uma empresa **muito grande**: receita, saldo e valor pedido estão no 1% superior do treino. Ela quase não tem dívida comprometendo a receita (1%) e a receita está crescendo (+18% em 3 meses).
- **Achado importante (correlação):** o fator de maior |phi| é o **valor solicitado alto**, que **aumenta** o risco (×2,77). Mas o valor pedido (R$ 147 mil) é menos de 1 mês de receita (R$ 154 mil): a **razão** solicitado/receita é 0,96, um valor comum (o dicionário vai de 0,1 a 4).
  - O modelo vê os valores **brutos**, então divide o efeito entre "pedido grande" (↑) e "receita grande" (↓). O efeito líquido do par é +1,017 − 0,545 = **+0,47**.
  - Ler o phi do valor solicitado isoladamente ("pedir muito dinheiro aumentou seu risco") **engana o leigo**.
  - Para o texto, a proposta é apresentar o par junto. Na crítica (Parte 6), isso motiva a melhoria "SHAP por grupos de features correlacionadas".
  - Checagem de sanidade (não substitui explicar o modelo): o gerador usa justamente a razão solicitado/receita e a liquidez saldo/receita.
- Path e interventional concordam no top-3 (Jaccard 1). O interventional dá **mais magnitude** às variáveis monetárias (1,21 vs 1,02; −0,66 vs −0,55; −0,48 vs −0,40), como na prévia da Parte 1.

#### Caso intermediário — S0016371 — 17,97%

| Fator | Valor | Posição no treino | phi path (interv.) | Mult. | Efeito |
|---|---|---|---|---|---|
| variacao_receita_3m | −0,150 | maior que 14,9% | +0,365 (+0,351) | ×1,44 | ↑ |
| comprometimento_receita | 0,051 | maior que 35,9% | −0,332 (−0,335) | ×0,72 | ↓ |
| atrasos_12m | 0 | maior que 33,1%* | −0,305 (−0,288) | ×0,74 | ↓ |
| valor_solicitado | R$ 6.732 | maior que 22,4% | −0,200 (−0,313) | ×0,82 | ↓ |
| saldo_medio | R$ 4.688 | maior que 30,1% | +0,136 (+0,185) | ×1,15 | ↑ |
| demais (14) | | | +0,187 (+0,243) | ×1,21 | ↑ |

\* Com empates contados pela metade: cerca de 66% das empresas do treino têm 0 atrasos.

**Leitura técnica:**
- **O caso intermediário não é um caso "sem fatores".** Fatores fortes **se compensam**: a receita caindo 15% em 3 meses empurra para cima (×1,44); o comprometimento baixo, nenhum atraso e um pedido pequeno puxam para baixo. O resultado fica perto do ponto de partida (−1,518 vs −1,370).
- **Path vs interventional discordam no top-3 (Jaccard 0,5).** O 3º lugar é "atrasos" no path (−0,305) e "valor solicitado" no interventional (−0,313 vs −0,288).
  - É um **quase empate**: diferenças de 0,01 a 0,03 em log-odds trocam a ordem.
  - **Lição para a Parte 4:** o Jaccard do top-3 é **frágil perto de empates**. Uma troca de posição entre fatores quase iguais não é uma discordância substantiva. Na estabilidade, olhar também a **margem** entre o 3º e o 4º fator.
  - A feature que troca de lugar é de novo uma **monetária** (valor solicitado), em que o interventional dá mais magnitude (−0,31 vs −0,20).

#### Caso alto — S0005455 — 53,47%

| Fator | Valor | Posição no treino | phi path (interv.) | Mult. | Efeito |
|---|---|---|---|---|---|
| atrasos_12m | 1 | maior que 79,1%* | +0,413 (+0,407) | ×1,51 | ↑ |
| variacao_receita_3m | −0,145 | maior que 15,6% | +0,338 (+0,344) | ×1,40 | ↑ |
| margem_liquida | 0,116 | maior que 23,4% | +0,226 (+0,219) | ×1,25 | ↑ |
| despesas_fixas_mensais | R$ 1.764 | maior que 16,1% | +0,167 (+0,169) | ×1,18 | ↑ |
| receita_mensal | R$ 9.146 | maior que 25,2% | +0,164 (+0,201) | ×1,18 | ↑ |
| demais (14) | | | +0,200 (+0,162) | ×1,22 | ↑ |

\* Inteiro com empates: a posição é aproximada.

**Leitura técnica:**
- **Não há um fator dominante.** É um **acúmulo de sinais moderadamente ruins**, todos na mesma direção: 1 atraso no último ano, receita caindo 14,5%, margem baixa, empresa pequena. Multiplicando: a chance total fica exp(1,509) ≈ **4,5 vezes** a do ponto de partida.
- **Exemplo perfeito de "não é causal":** `despesas_fixas_mensais` aparece no top-5 (+0,17), com despesas **baixas** (16º percentil) **aumentando** o risco.
  - No gerador, as despesas **não têm efeito direto** no risco. Elas dependem da receita e da margem. O modelo usa as despesas como **sinal indireto** (proxy) de empresa pequena ou de margem apertada.
  - Para o leigo, "reduzir as despesas aumentaria o risco" seria absurdo. A explicação descreve **o que o modelo usa**, não o que causa inadimplência.
  - É evidência concreta para a crítica (Parte 6).
- Path e interventional concordam no top-3 (Jaccard 1).

### 4.4 Comparação path-dependent vs interventional nos 3 casos (oficial, no teste)

| Caso | Spearman \|phi\| | Spearman com sinal | Jaccard top-3 | Sinal top-5 | Dif. relativa L1 |
|---|---|---|---|---|---|
| baixo | 0,982 | 0,995 | 1,00 | 1,00 | 0,142 |
| intermediário | 0,991 | 0,998 | **0,50** | 1,00 | 0,178 |
| alto | 0,968 | 0,984 | 1,00 | 1,00 | 0,098 |

**Leitura:**
- Os métodos concordam nos sinais e quase totalmente na ordem.
- A única troca de top-3 é um quase empate no caso intermediário.
- As diferenças de magnitude se concentram nas variáveis monetárias correlacionadas, o que confirma a prévia da validação (Parte 1, seção 5.4).

### 4.5 Calibração no teste

| Grupo | Faixa de risco previsto | Previsto médio | Observado | Erro padrão | Diferença |
|---|---|---|---|---|---|
| 0 | 1,4% – 6,4% | 4,9% | 3,3% | 1,1 | −1,6 |
| 1 | 6,4% – 8,8% | 7,6% | 6,3% | 1,5 | −1,3 |
| 2 | 8,8% – 11,6% | 10,1% | 6,3% | 1,5 | **−3,8** |
| 3 | 11,6% – 14,2% | 12,8% | 11,9% | 2,0 | −1,0 |
| 4 | 14,2% – 18,0% | 16,1% | 15,2% | 2,2 | −0,9 |
| 5 | 18,0% – 22,5% | 20,1% | 27,0% | 2,7 | **+7,0** |
| 6 | 22,5% – 28,8% | 25,5% | 22,6% | 2,5 | −2,9 |
| 7 | 28,9% – 37,5% | 33,0% | 38,1% | 3,0 | +5,2 |
| 8 | 37,6% – 53,5% | 44,8% | 44,4% | 3,0 | −0,3 |
| 9 | 53,6% – 95,2% | 68,2% | 69,6% | 2,8 | +1,4 |

(Erro padrão e diferença em pontos percentuais; 270 empresas por grupo.)

**ECE = 2,5 pontos percentuais** (2,545).

**Leitura:**
- O modelo é **razoavelmente calibrado**: o previsto acompanha o observado do começo ao fim (ver `figuras/parte2_calibracao.png`).
- 8 dos 10 grupos ficam dentro do intervalo de 95%. Os grupos 2 (−3,8 pp) e 5 (+7,0 pp) ficam fora. Com 10 grupos, espera-se cerca de 0,5 fora por puro acaso; 2 é um pouco acima, mas os desvios **alternam de sinal** (não há um viés sistemático de super ou subestimar).
- **Conclusão honesta:** calibrado no geral, com desvios locais de alguns pontos que podem ser em parte ruído (±2 a 3 pp de erro padrão por grupo).

**Os grupos dos 3 casos** (sustentam as frases do texto para leigo):

| Caso | Grupo | Faixa | Previsto médio | Observado |
|---|---|---|---|---|
| baixo | 1 | 6,4% – 8,8% | 7,6% | 6,3% |
| intermediário | 4 | 14,2% – 18,0% | 16,1% | 15,2% |
| alto | 8 | 37,6% – 53,5% | 44,8% | 44,4% |

Os casos intermediário e alto ficam no limite superior dos seus grupos, porque os percentis 50 e 90 coincidem com as bordas dos decis.

**Janela centrada (revisão de 2026-12-07, conselho de revisores).** Por cair na borda, o decil compara cada caso só com vizinhos de um lado (o caso alto, 53,5%, é o máximo de um grupo de média 44,8%). Acrescentamos a `parte2_casos.py` uma janela do mesmo tamanho (270 empresas) **centrada** em cada caso: as 270 empresas do teste de risco previsto mais próximo, sem o próprio caso (chave `janela_centrada` do JSON).

| Caso | Faixa de risco da janela | Previsto médio | Observado | Erro padrão |
|---|---|---|---|---|
| baixo | 5,3% – 7,6% | 6,4% | **4,1%** | 1,2 |
| intermediário | 16,0% – 19,9% | 18,0% | 18,1% | 2,3 |
| alto | 42,6% – 64,3% | 52,4% | 50,7% | 3,0 |

- Intermediário e alto batem de perto. No baixo, observou-se menos do que o previsto (4,1% contra 6,4%, cerca de 2 erros padrão): o modelo pode estar um pouco pessimista nessa faixa, coerente com os grupos 0–2 da tabela de decis, todos abaixo do previsto.
- As frases leigas passam a usar a janela centrada (4, 18 e 51 em cada 100). A tabela por decis continua sendo a medida de calibração (ECE).

---

## 5. Rascunhos de texto para leigo (revisar e reescrever com suas palavras)

**Caso de risco baixo — S0007173 — 6%**
> O modelo estima **6% de chance** de esta empresa atrasar o pagamento por mais de 30 dias nos próximos 90 dias. É uma das 10% de menor risco no conjunto analisado. O ponto de partida do modelo, que corresponde a uma empresa típica, é de cerca de 20%.
> O risco ficou baixo principalmente porque a empresa **quase não tem a receita comprometida com dívidas** (1%), **tem saldo médio alto** e a **receita cresceu 18%** nos últimos 3 meses.
> O valor pedido (R$ 147 mil) é alto em termos absolutos, e o modelo o conta como fator de aumento. Mas ele equivale a menos de um mês de receita (R$ 154 mil), que também é muito alta. O modelo avalia os dois números separadamente, e o efeito combinado deles é pequeno.
> Entre as empresas com estimativa parecida, cerca de 4 em cada 100 atrasaram. *(revisado: janela centrada)*

**Caso de risco intermediário — S0016371 — 18%**
> O modelo estima **18% de chance** de atraso, perto do meio do conjunto analisado.
> Esse número intermediário **não significa que nada pesou**: há fatores fortes nos dois sentidos que se compensam. A **queda de 15% na receita** nos últimos 3 meses aumentou a estimativa. Já o **baixo comprometimento da receita com dívidas** (5%), a **ausência de atrasos** no último ano e o **valor pedido pequeno** a reduziram.
> Entre as empresas com estimativa parecida, cerca de 18 em cada 100 atrasaram. *(revisado: janela centrada)*

**Caso de risco alto — S0005455 — 53%**
> O modelo estima **53% de chance** de atraso. É uma das 10% de maior risco no conjunto analisado.
> Não há um motivo único: vários sinais desfavoráveis se somam. A empresa **teve um atraso** no último ano, a **receita caiu 14%** nos últimos 3 meses e a **margem de lucro é baixa** (12%). O porte pequeno (receita de R$ 9 mil por mês) também pesou.
> Entre as empresas com estimativa parecida, cerca de 51 em cada 100 atrasaram. Esta empresa, especificamente, não atrasou; um único desfecho não confirma nem desmente uma estimativa de 53%. *(revisado: janela centrada; frase do rótulo reescrita)*

**Ressalva comum aos três** (uma vez no relatório):
> As explicações descrevem **como o modelo chegou à estimativa**, e não o que causa inadimplência. Mudar um desses fatores não garante mudar o risco real. Por exemplo, o modelo usa as despesas fixas como sinal indireto do porte da empresa.

---

## 6. Texto-base para o relatório (Parte 2)

> **Seleção.** Previmos as 2.700 empresas do teste e escolhemos, para cada um dos percentis 10, 50 e 90 do risco previsto, a empresa de risco mais próximo (desempate pelo menor ID): S0007173 (6,4%), S0016371 (18,0%) e S0005455 (53,5%). O critério foi fixado antes de calcular as explicações e não usa o rótulo. Preferimos 10/50/90 a percentis mais extremos para reduzir o risco de casos atípicos.
>
> **Apresentação.** Para cada caso mostramos os 5 fatores de maior |phi|, o valor de cada feature com a sua posição no treino, a cascata em probabilidade acumulada (ordem |phi|; a ordem afeta quantos pontos cada degrau parece valer) e o multiplicador de chance exp(phi), que é exato e independe da ordem.
>
> **Achados.** (i) No caso baixo, o fator de maior |phi| (valor solicitado alto, ↑) é compensado pela receita alta (↓); o efeito líquido do par é pequeno, e lê-los isoladamente engana. (ii) O caso intermediário resulta de fatores fortes que se compensam. (iii) O caso alto é um acúmulo de sinais moderados e inclui despesas fixas, que no gerador não têm efeito direto: o modelo as usa como proxy. Path-dependent e interventional concordam nos sinais e no top-3, exceto por um quase empate no caso intermediário.
>
> **Calibração.** No teste, com 10 decis, ECE = 2,5 pp (2,545; antes arredondado duas vezes para 2,6); 8 de 10 grupos dentro do IC de 95%, sem viés sistemático. Isso sustenta frases do tipo "entre empresas com estimativa parecida, cerca de X em cada 100 atrasaram".

---

## 7. O que esta parte entrega para as próximas

- **Parte 3 (fidelidade):** os 3 IDs, mais uma amostra maior do teste para a média.
- **Parte 4 (estabilidade):** os 3 casos são o alvo das perturbações. Lição: o Jaccard do top-3 é frágil em quase empates (caso intermediário); registrar a margem entre o 3º e o 4º fator. **O caso baixo é um bom teste de estresse:** escalar receita e valor solicitado juntos mantém a razão, mas pode mudar os phi individuais.
- **Parte 6 (crítica):**
  - correlação: o par valor solicitado/receita no caso baixo;
  - não causalidade: despesas fixas no caso alto;
  - fidelidade vs utilidade: phi correto para o modelo, mas enganoso para o leigo se lido isoladamente;
  - melhoria: SHAP por grupos.

---

## 8. Perguntas prováveis na entrevista

- **Por que esses três casos?** Percentis 10/50/90 do risco previsto, fixados antes de ver as explicações, sem rótulo. Menos extremos para evitar outliers.
- **Vocês usaram o teste para escolher os casos. Isso não é vazamento?** Não. O enunciado manda escolher os casos no teste. Prever não é ajustar: o critério estava fixado, e nenhum parâmetro foi escolhido olhando o teste.
- **O caso alto não atrasou. O modelo errou?** Não dá para dizer com um caso. No grupo dele, 44% atrasaram. Acerto se mede em muitos casos (AUC, calibração).
- **O valor solicitado aumentou o risco da empresa de baixo risco?** Para o modelo, sim (+1,02), mas ele é compensado pela receita (−0,55), porque o pedido equivale a menos de um mês de receita. É o efeito de variáveis correlacionadas vistas em valor bruto.
- **Quantos pontos percentuais o atraso adicionou no caso alto?** Não há resposta única: depende da ordem e do ponto da curva. A forma exata: multiplicou a chance por 1,51.
- **Despesas baixas aumentam o risco?** No modelo, para este caso, sim. Mas no gerador as despesas não têm efeito direto: são um proxy de porte e margem. Explicação não é causalidade.
- **O modelo é calibrado?** Razoavelmente: ECE de 2,5 pp no teste, sem viés sistemático, com dois decis fora do IC de 95%.
- **Usar o rótulo na calibração não contradiz o enunciado?** Não. O enunciado proíbe usar o rótulo de uma empresa como a probabilidade dela. A calibração usa a taxa média de 270 empresas por grupo.


> **Revisão (2026-12-07):** o risco do caso baixo é 6,449% e o p10 é 6,448%; ambos arredondam para **6,4%** (antes estava 6,5%, arredondamento duplo a partir de 6,45%). Corrigido no relatório e nesta anotação.

> **Revisão (2026-12-07, revisão final do conselho):** A frase "as 2 faixas fora do intervalo erram em sentidos opostos" saiu do relatório porque sugeria ausência de viés: no risco baixo o modelo superestima um pouco (faixas 0–2 abaixo do previsto; perto do caso baixo atrasaram 4 em 100 contra 6,4% previstos). A correlação despesas × receita (0,91) é de Spearman.

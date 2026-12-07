# Parte 1 — Método de explicação, escala e referência

Anotações de 2026-12-02. Tudo aqui foi calculado só com **treino** e **validação**; o teste ainda não foi usado.

Reproduzir (na raiz do pacote `desafio-01-explicabilidade`):

```bash
uv run --frozen python solucao/parte1_metodo.py
```

Saída completa (números, sementes, IDs, ambiente): `resultados/parte1_metodo.json`.

---

## 1. O que o enunciado exige nesta parte

> "Escolha e aplique um método de explicação local. Justifique a escolha e diga em qual escala a explicação opera: probabilidade, log-odds ou outra saída."

Mais a regra transversal (vale para todas as partes):

- se o método usa **referência**, ela vem do **treino**;
- parâmetros são escolhidos na **validação** e declarados antes da análise final;
- o **teste** fica reservado para os 3 casos e a avaliação final.

---

## 2. Decisões tomadas

| Item | Decisão |
|---|---|
| Método principal | TreeSHAP **path-dependent** nativo do CatBoost (`get_feature_importance(type="ShapValues")`, sem `reference_data`) |
| Método comparativo | TreeSHAP **interventional** nativo (`reference_data=<Pool>`; a documentação do CatBoost chama de "Independent Tree SHAP") |
| Escala | **log-odds** (`model_output="Raw"`) nos dois |
| Referência do path-dependent | implícita: contagens do treino guardadas nas folhas das árvores |
| Referência do interventional | **treino completo** (12.600 linhas) |
| Parâmetros fixos | `shap_calc_type="Regular"` (exato), `thread_count=2` (igual ao `predizer.py`) |
| Semente | 20261117 (a mesma do material entregue) |

Ambiente: Python 3.12.10, catboost 1.2.8, numpy 2.2.6, pandas 2.2.3, AMD Ryzen 7 5700U (8 núcleos / 16 threads, boost ligado).

---

## 3. Revisão rápida dos conceitos

**Modelo.** O CatBoost soma 189 árvores simétricas de profundidade até 6. O número 189 vem do early stopping pela AUC na validação.

```
s(x) = viés + folha_1(x) + ... + folha_189(x)     (log-odds)
p(x) = 1 / (1 + exp(-s(x)))                       (probabilidade)
```

**Shapley.** v(S) = saída esperada quando só as features de S são conhecidas.

```
phi_i = soma sobre S sem i de  peso(S) · [ v(S ∪ {i}) - v(S) ]
peso(S) = |S|! · (M - |S| - 1)! / M!          (M = 19 features)
valor_base + soma(phi) = s(x)                 (aditividade)
```

**O que muda entre os dois modos é só como v(S) preenche as features escondidas:**

- **path-dependent:** desce a árvore; se a feature do split é conhecida, segue o caminho de x; se é escondida, vai para os dois lados ponderando por n(filho)/n(nó), as contagens do treino. Isso equivale a usar empresas **parecidas** (as que caíram no mesmo nó), ou seja, uma distribuição **condicional**, só que aproximada (só condiciona no que aparece no caminho da árvore). Não tem hiperparâmetro.
- **interventional:** preenche as features escondidas com linhas inteiras da referência, **sem condicionar** no que se sabe (distribuição **marginal**). Tem hiperparâmetro: quais e quantas linhas.
- Os dois coincidem quando as features são independentes. Diferem quando há correlação, e aqui há (receita, saldo, dívida, valor solicitado, despesas).

**Exemplo à mão** (2 features correlacionadas, x = C alto e A = 2, saída 0,8, base −0,02):

| | phi_C | phi_A | soma |
|---|---|---|---|
| interventional | 0,46 | 0,36 | 0,82 |
| path-dependent | 0,605 | 0,215 | 0,82 |

A soma é a mesma, mas o crédito é dividido de outro jeito. No path-dependent, conhecer C já "traz" parte da informação de A.

**Por que log-odds:** as árvores se somam em log-odds e o Shapley é linear (o Shapley de uma soma é a soma dos Shapley). A sigmoide no fim não é linear. Por isso **uma contribuição em log-odds não é ponto percentual**.

---

## 4. Implementação

| Arquivo | Conteúdo |
|---|---|
| `solucao/explicadores.py` | funções usadas por todas as partes: `carregar_tudo`, `montar_pool`, `log_odds`, `sigmoide`, `shap_path`, `montar_referencia`, `shap_interv` e as medidas de comparação (`spearman_linhas`, `jaccard_topk`, `concordancia_sinal_topk`, `diferenca_relativa_l1`, `comparar_explicacoes`) |
| `solucao/parte1_metodo.py` | verificações, escolha da referência na validação e prévia da comparação entre os dois métodos |

**Detalhe da API descoberto na prática:** o CatBoost **exige** um rótulo nos Pools para calcular o interventional (erro "Binary classification loss/metrics require label data"), mas não o usa com `model_output="Raw"`. O `montar_pool` passa um rótulo fictício (zeros). A verificação "rótulo altera o SHAP" troca para uns e confere que a diferença é **0**. Isso deixa explícito que o alvo observado não entra na explicação.

---

## 5. Resultados

### 5.1 Verificações de sanidade (100 casos sorteados da validação)

| Verificação | Resultado | Leitura |
|---|---|---|
| Aditividade, path-dependent | erro máx. 3,1e-15 | base + soma(phi) = log-odds ✔ |
| Aditividade, interventional | erro máx. 3,6e-15 | idem ✔ |
| Base do interventional (R = 500) vs média do log-odds das 500 linhas | −1,31448 vs −1,31448 (dif. 7e-16) | **prova que a referência do interventional é a amostra passada** ✔ |
| Base do path-dependent vs média do log-odds no treino | −1,36958 vs −1,36285 (dif. **−0,0067**) | quase igual; ver 5.2 |
| Rótulo altera o SHAP? | dif. máx. 0 | o rótulo não é usado ✔ |
| Soma vs probabilidade (feito na etapa 0) | não bate; sigmoide(soma) bate com erro de 1e-16 | **a escala é log-odds** ✔ |

**Valor base em probabilidade:** sigmoide(−1,3696) ≈ **20,3%**, enquanto a prevalência no treino é **24,5%**. Não é erro. A base é a média dos **log-odds**, e a sigmoide da média não é a média das sigmoides (desigualdade de Jensen: a sigmoide é curva). Na explicação para leigos, não chamar a base de "taxa média de inadimplência".

### 5.2 Achado: por que a base do path-dependent não é exatamente a média do treino

Investigação (`get_leaf_weights`, `calc_leaf_indexes`):

- os pesos de folha guardados no modelo somam **exatamente 12.600 em cada árvore** (são inteiros), então são de fato o treino;
- mas em **53 das 189 árvores**, as contagens guardadas diferem das contagens obtidas ao passar o treino pelo modelo final;
- **todas as 53 usam split em feature categórica** (`setor`, `canal_origem`, convertidas pelo CatBoost em estatísticas numéricas chamadas CTR). Das 118 árvores sem split categórico, **nenhuma** difere.

**Explicação, que é uma inferência consistente com esses números:** o CatBoost converte categóricas com *ordered target statistics*. Durante o treino, a estatística de cada linha é calculada só com as linhas que vêm antes dela numa permutação aleatória (para evitar vazamento do alvo). Na previsão, usa-se a estatística final, calculada com todo o treino. Por isso algumas empresas do treino caíram numa folha durante o treinamento e caem em outra na previsão.

**Conclusão para o relatório:** a referência do path-dependent é "o treino **como foi visto durante o treinamento**". Ela é quase igual, mas não idêntica, ao treino passado pelo modelo final. A diferença (0,0067 em log-odds) é desprezível na prática, mas mostra que a referência implícita não é totalmente transparente. Isso vira argumento a favor de mostrar também o interventional, cuja referência é explícita.

### 5.3 Escolha da referência do interventional (validação, 100 casos, 3 sementes)

Comparação com o interventional usando o treino completo como referência:

| R | Spearman de abs(phi) vs completo (mediana) | Jaccard top-3 vs completo (média) | Casos com top-3 diferente (média; mín.–máx. entre sementes) | Spearman de abs(phi) entre sementes (mediana) | ms por caso |
|---|---|---|---|---|---|
| 100 | 0,973 | 0,879 | **24%** (16–35%) | 0,958 | 4,3 |
| 500 | 0,990 | 0,947 | 11% (8–15%) | 0,986 | 4,8 |
| 2.000 | 0,997 | 0,978 | 4% (4–5%) | 0,995 | 6,4 |
| **12.600 (treino completo)** | — | — | — | — | **~20** |
| path-dependent (sem referência) | — | — | — | — | **1,3** |

*Revisão de 2026-12-07 (conselho de revisores): a coluna "casos com top-3 diferente" foi acrescentada a `parte1_metodo.py` (chave `frac_casos_top3_diferente_media`). Antes, as anotações liam "1 − Jaccard" (12% com R = 100) como fração de casos, o que está errado: trocar 1 de 3 fatores dá Jaccard 0,5, então a fração de casos é maior que 1 − Jaccard. O restante da saída da Parte 1 ficou idêntico.*

Spearman calculado sobre abs(phi) (medida principal; ver seção 5.5). Tempos: mediana de 3 repetições depois de 1 aquecimento, lote de 100 casos, 2 threads. A análise de tempo formal fica na Parte 5.

**Decisão e histórico (para declarar no relatório):**

1. A regra declarada antes de rodar era: "menor R com mediana do Spearman de abs(phi) vs treino completo ≥ 0,95 e mediana do Spearman entre sementes ≥ 0,95". Ela escolheu **R = 100**.
2. Ao olhar o resultado, **ainda na validação**, a regra se mostrou frouxa. O Spearman sobre 19 features é dominado pelas features de contribuição pequena e quase não percebe trocas nos fatores principais. Com R = 100, o top-3 difere do completo em 24% dos casos (Jaccard médio 0,879), e o top-3 é exatamente o que o leigo lê.
3. **Decisão revista: usar o treino completo como referência do interventional.** Motivos:
   - custa só ~20 ms por caso, viável para 3 casos e para avaliações com algumas centenas de casos;
   - elimina o ruído de amostragem da referência: o resultado não depende de semente;
   - os dois métodos passam a usar **os mesmos dados** de referência, então a comparação isola só a diferença conceitual (condicional vs marginal).
4. A tabela acima serve de análise de **custo vs qualidade** da referência na Parte 5. Também mostra que o interventional com amostra **depende da semente**, o que é relevante para a estabilidade na Parte 4.

### 5.4 Prévia: path-dependent vs interventional (treino completo), validação

Esta é só uma prévia. A comparação oficial será no teste, junto com os 3 casos.

Concordância por caso (100 casos):

| Medida | Média | Mediana | Mínimo |
|---|---|---|---|
| **Spearman de abs(phi)** (principal) | 0,966 | 0,972 | 0,872 |
| Spearman de phi com sinal (comparativo) | 0,983 | 0,989 | 0,905 |
| Jaccard do top-3 | 0,845 | 1,000 | 0,500 |
| Concordância de sinal no top-5 | 1,000 | 1,000 | 1,000 |
| Diferença relativa L1 | 0,130 | 0,133 | 0,045 |

Média de |diferença| por feature (as maiores primeiro):

| Feature | média abs. phi (path) | média abs. phi (interv.) | média abs. diferença |
|---|---|---|---|
| valor_solicitado | 0,210 | 0,276 | **0,074** |
| receita_mensal | 0,126 | 0,179 | **0,055** |
| saldo_medio | 0,193 | 0,225 | **0,041** |
| divida_atual | 0,212 | 0,234 | **0,028** |
| atrasos_12m | 0,335 | 0,316 | 0,020 |
| comprometimento_receita | 0,430 | 0,428 | 0,016 |
| despesas_fixas_mensais | 0,059 | 0,065 | 0,012 |
| (demais 12 features) | | | ≤ 0,011 |

**Leitura:**

- Os dois métodos **concordam bem no geral**: os sinais dos 5 principais fatores coincidem sempre, e a ordem de importância tem Spearman de abs(phi) com mediana de 0,97.
- **No top-3 discordam em parte dos casos**: o Jaccard médio é 0,845, e o pior caso divide só 2 de 4 features entre os dois top-3. A escolha do modo muda o que o leigo leria em uma parte dos casos.
- **As maiores diferenças estão exatamente nas variáveis monetárias correlacionadas** (valor solicitado, receita, saldo, dívida), como previa a teoria: os dois modos só diferem quando há correlação. Variáveis com pouca relação com as demais (prazo, chargeback, volatilidade) quase não mudam.
- O interventional dá **mais magnitude** a essas variáveis monetárias. A hipótese é que, no modo marginal, cada uma é tratada como alavanca independente e recebe o crédito pelo próprio efeito. No path-dependent, revelar uma delas já "traz" informação das outras, como no exemplo à mão. Isso deve ser confirmado olhando casos concretos na Parte 2.
- Relação com o gerador (só como checagem de sanidade): ele usa **razões** como dívida/receita e solicitado/receita, mas o modelo vê os valores brutos. O efeito de uma razão precisa ser espalhado entre numerador e denominador, que é exatamente onde os métodos divergem.

### 5.5 Medida principal de concordância: Spearman sobre abs(phi)

A correlação de Spearman compara a **ordem** de duas listas: troca cada valor pela posição (1 para o menor, 2 para o seguinte…) e calcula a correlação entre as posições. Vai de −1 (ordem invertida) a 1 (mesma ordem).

- **Principal: sobre abs(phi).** Compara "quais fatores pesaram mais", sem olhar a direção. É a pergunta que o leigo faz.
- **Comparativo: sobre phi com sinal.** Ordena do que mais reduz o risco ao que mais aumenta.
- **O sinal é avaliado à parte** pela concordância de sinal no top-5.
- **Fraqueza:** o Spearman pesa igualmente as 19 posições, então trocas entre features irrelevantes contam tanto quanto trocas no topo. Por isso ele é sempre acompanhado do **Jaccard do top-3**.
- Com abs(phi), os valores ficam um pouco mais baixos que com sinal (mediana de 0,97 vs 0,99 na prévia 5.4). Isso faz sentido: com sinal, as features muito negativas e muito positivas ficam "presas" nas pontas, o que infla a concordância.

---

## 6. Texto-base para o relatório (Parte 1)

*Atualizado em 2026-12-06 (Parte 6): enquadramento "um método", com a justificativa usando os números das Partes 3 a 5.*

> **Método.** Usamos o TreeSHAP nativo do CatBoost 1.2.8 (`ShapValues`, `shap_calc_type="Regular"`, 2 threads), no modo **path-dependent**: é o único método da entrega. Como controle, rodamos também o modo interventional (treino completo como referência), uma extensão opcional. Ficamos com o path porque, nos nossos testes: (i) a qualidade é equivalente (fidelidade 0,987 × 0,992 no operador marginal e 0,902 × 0,877 no condicional; estabilidade 0,986 × 0,988 com perturbação de 5%), sem vencedor consistente; (ii) custa 14 a 105 vezes menos (4 ms por empresa isolada e 0,16 ms em lote, contra 93 e 17 ms); (iii) não depende de sortear uma referência (com 100 empresas sorteadas, o top-3 do interventional muda em 24% dos casos); (iv) é nativo e determinístico (idêntico em repetições e com 1, 2 ou 8 threads). Ponto fraco declarado: a referência é implícita (as contagens do treino nas folhas), mais difícil de explicar a um leigo.
>
> **Escala.** Log-odds (saída bruta). Verificamos que base + soma das contribuições é igual ao log-odds do modelo (erro máximo de 3e-15) e que a probabilidade é a sigmoide desse total. Contribuições individuais não são pontos percentuais.
>
> **Referência.** No path-dependent ela é implícita: são as contagens do treino registradas nas folhas. O valor base é −1,37 (≈ 20% após a sigmoide), diferente da prevalência de 24,5% porque é uma média de log-odds. No interventional ela é explícita: são as 12.600 linhas do treino. Confirmamos que a base de cada modo é a média do log-odds sobre a respectiva referência; no path-dependent há uma diferença de 0,007 atribuível às estatísticas ordenadas das categóricas. A escolha da referência foi feita na validação: amostras de 100 a 2.000 linhas aproximam o treino completo, mas trocam o top-3 em até 24% dos casos, e o custo do treino completo (~20 ms/caso) é aceitável. (O interventional é só comparação; ver Método.)

---

## 7. O que esta parte já entrega para as próximas

- **Parte 2 (3 casos):** comparar os top fatores dos dois métodos em cada caso. Se diferirem, comentar.
- **Parte 3 (fidelidade):** as funções `log_odds` e `montar_referencia` servem para o teste de remoção (substituir features por valores do treino).
- **Parte 4 (estabilidade):** `comparar_explicacoes` já calcula Spearman de abs(phi) (principal) e com sinal (comparativo), Jaccard do top-3, sinal do top-5 e diferença L1. O path-dependent é determinístico (repetir dá igual); o interventional com amostra depende da semente (tabela 5.3).
- **Parte 5 (tempo):** path ~1,3 ms/caso, interventional ~4 a 20 ms/caso conforme R. A tabela 5.3 é a base da discussão de custo vs qualidade. Falta separar preparação e explicação formalmente.
- **Parte 6 (crítica):**
  - correlação: evidência da tabela 5.4;
  - referência: o achado 5.2 e a dependência de R e semente;
  - a aditividade é garantida por construção, então não prova fidelidade.

---

## 8. Perguntas prováveis na entrevista

- **Por que TreeSHAP e não KernelSHAP ou LIME?** É exato, determinístico e soma fechada, por ~1 ms. O KernelSHAP aproxima o mesmo alvo com ruído e semente; o LIME não fecha a soma e é conhecido por ser instável.
- **Qual é a escala?** Log-odds. Mostrar a verificação de aditividade.
- **Qual é a referência?** Path: o treino nas folhas, com a nuance das categóricas (5.2). Interv.: o treino completo.
- **Por que a base dá 20% e não 24,5%?** Jensen.
- **Path vs interventional: qual é o "certo"?** Respondem perguntas diferentes. O path é "fiel aos dados" (condicional, aproximado); o interv. é "fiel ao modelo" (marginal, mas cria combinações irreais). Concordam no geral e divergem justamente nas variáveis monetárias correlacionadas (5.4).
- **Você mudou a regra de escolha de R depois de ver os números?** Sim, ainda na validação, antes de tocar o teste. A regra original era frouxa porque o Spearman sobre 19 features não percebe trocas no top-3. A mudança está declarada.
- **O rótulo entra na explicação?** Não. O CatBoost exige um rótulo no Pool, mas verificamos que trocá-lo não altera nada.

---

## 9. Pendências

- Comparação oficial path vs interventional **no teste** (depois de escolher os 3 casos na Parte 2).
- Apagar o arquivo `pd` na raiz do pacote. É um print de tela criado sem querer pelo comando `import` do ImageMagick, quando código Python foi colado no bash.

> **Revisão (2026-12-07, revisão final do conselho):** O modo `Regular` dá valores de Shapley exatos para a definição path-dependent; o CatBoost tem também um modo `Exact`, com outra definição, que aqui dá valores diferentes (em 200 casos do teste: diferença média 0,016, máx. 0,19; top-3 muda em 30,5%; no caso baixo o pedido vale +1,21 em vez de +1,02) e fica próximo do interventional. Não foi usado nem investigado; "exato" nesta anotação significa exato para a definição path-dependent. O relatório também passou a dizer que o path foi escolhido nesta parte, antes do teste, e que as seções 3 a 5 confirmam a escolha no teste. A base (−1,37 ≈ 20%) é o ponto de partida do modelo, não a empresa típica (a prevalência é 24,5%).

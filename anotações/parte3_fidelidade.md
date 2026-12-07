# Parte 3 — Fidelidade das explicações ao modelo

Anotações de 2026-12-03. Parâmetros escolhidos na **validação**; avaliação no **teste** (3 casos da Parte 2 + 200 casos sorteados).

Reproduzir (na raiz do pacote `desafio-01-explicabilidade`; ~5,5 min):

```bash
uv run --frozen python solucao/parte3_fidelidade.py
```

Saídas em `resultados/`:

| Arquivo | Conteúdo |
|---|---|
| `parte3_fidelidade.json` | escolhas, validação (M, subconjuntos, k), 3 casos, resumo dos 200 casos, desenho cruzado, empresas impossíveis, erro por tamanho, tempos |
| `parte3_por_caso.csv` | métricas de cada um dos 203 casos |
| `parte3_saida_terminal.txt` | saída impressa da execução final |
| `figuras/parte3_dispersao_casos.png` | efeito previsto × real nos 3 casos; linha de cima marginal, de baixo condicional |
| `figuras/parte3_distribuicao_correlacao.png` | correlação por caso nos 200 casos (path, interv., piso), marginal e condicional lado a lado |
| `parte3_fidelidade_execucao1_M1000.json` e `.csv` | registro da 1ª execução, antes da correção de M (seção 5.1) |

---

## 1. O que o enunciado exige

> "Avalie a fidelidade das explicações ao modelo com um critério quantitativo, deixando claro o que ele mede e o que não mede. Discuta as hipóteses necessárias para esse critério."

E nos conceitos: "Reconstruir uma previsão, por exemplo, não demonstra que a explicação seja útil para uma pessoa."

---

## 2. A diferença para a Parte 2

- **Parte 2:** o que a explicação **diz** (calcula os phi e os comunica ao leigo; confiamos no método).
- **Parte 3:** o que ela diz **é verdade sobre o modelo?** Mexemos nas entradas e comparamos a reação do modelo com os phi (auditoria).

**Por que "a soma fecha" não basta.** Demonstração num caso da **validação** (S0000426, 52,5%): uma explicação falsa que põe todo o efeito (+1,468) em `prazo_meses` soma exatamente o mesmo que o SHAP. Removendo grupos de features:

| Grupo removido | SHAP prevê | Falsa prevê | Modelo realmente muda |
|---|---|---|---|
| comprometimento | 0,751 | 0 | 0,783 |
| atrasos | 0,382 | 0 | 0,411 |
| comprometimento + atrasos | 1,134 | 0 | 1,157 |
| prazo_meses | −0,011 | 1,468 | −0,020 |

O SHAP acerta a reação do modelo; a falsa erra, apesar de as duas "fecharem a soma".

---

## 3. Decisões

| Item | Decisão |
|---|---|
| **Operador de remoção** | remover o grupo S de x = trocar as colunas de S pelos valores de M empresas do **treino**, prever e tirar a média do log-odds (**remoção marginal**) |
| **Critério principal** | **correlação de fidelidade** (*faithfulness correlation*, Bhatt et al. 2020): para cada caso, 100 subconjuntos S sorteados; correlação de Pearson entre o efeito previsto (soma dos phi de S) e o efeito real (log-odds(x) − log-odds sem S) |
| Métricas auxiliares | inclinação da reta real ~ previsto (ideal 1) e erro relativo = média\|real − previsto\| / média\|real\| |
| Sorteio dos subconjuntos | primeiro o **tamanho** (uniforme de 1 a 19), depois as features; assim, grupos pequenos, médios e grandes aparecem na mesma proporção |
| Bases de comparação | path-dependent × interventional (treino completo) × **explicação embaralhada** (os mesmos phi do path atribuídos a features sorteadas, média de 20 sorteios) = piso |
| Mesmos subconjuntos para todos | sim: os três métodos são avaliados nos mesmos grupos e nos mesmos efeitos reais |
| Complemento | efeito real de remover os **5 fatores mostrados ao leigo** vs soma dos 5 phi vs 50 conjuntos aleatórios de 5 features |
| Amostra | 3 casos da Parte 2 + 200 casos do teste (semente 20261117) |
| Empresas impossíveis (nível 1) | contar as linhas geradas que violam as relações do dicionário e recalcular a fidelidade descartando-as ("marginal filtrada"); seção 5.6 |
| Remoção condicional (nível 2) | operador por **k vizinhos** no treino; **desenho cruzado** 2 métodos × 2 operadores; k escolhido na validação; seção 5.7 |

---

## 4. A relação com o interventional (hipótese central, declarada)

O operador de remoção **é a mesma operação** que define o interventional:

```
efeito_real(S) = f(x) − v_interv(todas − S)
```

Consequências:

- **O critério favorece o interventional por construção.** Ele é avaliado "na própria regra". O path-dependent (condicional) é avaliado numa regra que não é a dele.
- **Para o interventional, o teste não é trivial.** Se o modelo fosse aditivo em torno de x (v(T) = v(∅) + soma de a_j), então phi_j = a_j e a remoção de qualquer S mudaria a saída exatamente em soma(phi_S): correlação 1. Com **interações**, nenhum número único por feature reproduz todos os grupos. Portanto, para o interventional, o critério mede **o quanto o comportamento do modelo em torno de x é aditivo**, que é exatamente a leitura que o leigo faz ("estes fatores somados explicam a estimativa").
- **Para o path-dependent,** a perda mistura interações com a diferença de definição (condicional vs marginal).

---

## 5. Resultados

### 5.1 Validação: escolha de M e do número de subconjuntos

**Histórico (declarar no relatório):**

1. A regra declarada era: "menor M em {50, 200, 1000} com desvio-padrão mediano, entre sementes, do log-odds sem S < 0,02". O DP era medido com **3 sementes** em 20 casos × 20 subconjuntos.
2. A 1ª execução escolheu **M = 1000** (nenhum candidato passou, e a regra caiu no maior). Mas os números não seguiam 1/raiz(M) (200: 0,031; 1000: 0,034): **o DP estimado com 3 sementes é ruidoso demais**.
3. Diagnóstico com 10 sementes (ainda na validação): o DP cai como esperado, e só M = 4000 fica abaixo de 0,02.
4. **Correção:** 10 sementes e candidatos {200, 1000, 4000}. A regra escolheu **M = 4000**.
5. Os números do teste da 1ª execução (M = 1000) ficaram guardados. As medianas são **iguais às da execução final até a 3ª casa** (correlação path 0,986 vs 0,987; interv. 0,992 vs 0,992). **As conclusões não dependem de M.** A correção foi motivada pelo diagnóstico na validação, não pelos resultados do teste.

| M | DP mediano entre 10 sementes (log-odds) | DP p90 | Tempo por caso (20 subconj.) |
|---|---|---|---|
| 200 | 0,082 | 0,095 | 0,02 s |
| 1000 | 0,037 | 0,046 | 0,03 s |
| **4000** | **0,010** | 0,012 | 0,09 s |

**Número de subconjuntos:** a correlação com 100 subconjuntos vs com 400 independentes (20 casos da validação) difere em **0,002** na mediana (máximo 0,013). Fica **100** (a regra pedia ≤ 0,02). Pela transformação de Fisher, com 100 pontos e correlação ~0,95, o intervalo de 95% é de cerca de ±0,02.

### 5.2 Os três casos

| | baixo S0007173 | intermediário S0016371 | alto S0005455 |
|---|---|---|---|
| Correlação path | 0,980 | 0,973 | 0,982 |
| Correlação interv. | 0,985 | 0,991 | 0,987 |
| Correlação embaralhada (piso) | 0,208 | 0,063 | 0,695 |
| Inclinação path / interv. | 1,07 / 0,96 | 1,07 / 0,99 | 0,99 / 0,97 |
| Erro relativo path / interv. / embaralhada | 0,18 / 0,19 / 0,79 | 0,21 / 0,13 / 1,21 | 0,13 / 0,13 / 0,35 |
| Top-5 (path): soma dos phi | −0,730 | −0,336 | +1,308 |
| Top-5 (path): efeito real | −0,888 | −0,397 | +1,542 |
| Fração de 5-conjuntos aleatórios com efeito maior | 0,40 | 0,28 | 0,00 |

Ver `figuras/parte3_dispersao_casos.png`.

**Leitura:**
- **Os três casos são fiéis** (correlação ≥ 0,97 nos dois métodos), muito acima do piso.
- **O intermediário é o pior para o path** (0,973; erro 0,21 vs 0,13 do interv.). É o caso de forças opostas com variável monetária (valor solicitado) entre os principais, onde condicional e marginal mais divergem (Parte 2).
- **O caso alto mostra uma interação clara.** No gráfico, os pontos ficam **acima** da diagonal: remover grupos de fatores de risco muda a previsão **mais** do que a soma dos phi diz. Remover os 5 fatores mostrados muda +1,54, e a explicação dizia +1,31 (18% a menos). **Os fatores de risco se reforçam**, e a leitura aditiva **subestima o efeito conjunto**. Para o leigo: "os sinais ruins juntos pesam mais do que cada um somado".

### 5.3 Distribuição em 200 casos do teste

| Métrica | path (mediana; p10–p90; mínimo) | interventional | embaralhada (piso) |
|---|---|---|---|
| Correlação | **0,987**; 0,969–0,996; 0,953 | **0,992**; 0,984–0,997; 0,963 | **0,248**; −0,002–0,601; −0,120 |
| Inclinação | 1,022; 0,968–1,107 | 1,001; 0,976–1,021 | 0,264 |
| Erro relativo | 0,140; 0,062–0,256 | 0,111; 0,047–0,198 | 0,828 |

- O path supera o piso em **100%** dos casos; o **pior** caso do path (0,953) ainda está acima do **melhor** p90 do piso (0,601).
- O interventional supera o path em **99,5%** dos casos, **como esperado por construção** (seção 4). A diferença é pequena (mediana 0,992 vs 0,987).
- **Inclinação:** o interventional fica em ~1,00 (a mesma função v do teste). O path fica em ~1,02 e chega a 1,11 no p90: para ele, os efeitos reais tendem a ser um pouco maiores do que os phi indicam.
- **Erro relativo:** a leitura aditiva erra tipicamente de 11% a 14% da magnitude do efeito real.

**Por que o piso não é zero** (mediana 0,25; 0,70 no caso alto): os phi embaralhados mantêm a **mesma soma total**. Em grupos grandes, a soma prevista se aproxima da soma total, e grupos grandes têm efeitos reais grandes. Isso gera correlação só pelo tamanho do grupo. No caso alto, todos os phi são positivos, então qualquer soma cresce com o tamanho e o piso sobe para 0,70. **O piso depende do caso** e deve ser comparado caso a caso.

### 5.4 Erro por tamanho do grupo removido (200 casos)

| Tamanho do grupo | Média \|efeito real\| | Erro abs. mediano path | interv. | embaralhada |
|---|---|---|---|---|
| 1–3 | 0,232 | 0,034 | 0,032 | 0,215 |
| 4–9 | 0,457 | 0,063 | 0,053 | 0,376 |
| 10–15 | 0,656 | 0,056 | 0,047 | 0,381 |
| 16–19 | 0,796 | 0,017 | 0,014 | 0,113 |

O erro é maior nos **grupos intermediários**, onde há mais pares "feature removida × feature mantida" para interagir. Remover quase tudo se aproxima de "remover tudo", caso em que a soma fecha por construção. Para grupos pequenos (1 a 3 features, o tamanho do que o leigo lê), o erro é pequeno (~0,03).

### 5.5 Complemento do top-5: primeira versão, defeito e correção (post hoc)

**A pergunta.** O leigo vê os 5 fatores de maior |phi|. Esses 5 são mesmo os que mais importam para o modelo?

**1ª versão (declarada antes do teste): remover os 5 juntos.** Medimos o efeito real de remover o top-5 de uma vez e comparamos com 50 conjuntos aleatórios de 5 features.
- Previsto × real bate razoavelmente nos 3 casos (−0,73 vs −0,89; −0,34 vs −0,40; +1,31 vs +1,54).
- Mas a comparação com aleatórios **falha por cancelamento de sinais**. No caso baixo, o top-5 tem +1,02 (valor solicitado) e quatro negativos (−0,55, −0,50, −0,40, −0,31). Removidos juntos, eles se anulam em parte, e o efeito do grupo fica em −0,89. Um conjunto aleatório só de negativos médios move mais. Resultado: **40% dos aleatórios "ganham"** no caso baixo e 28% no intermediário. No caso alto (todos positivos) nenhum ganha.
- Nos 200 casos: em só **27%** dos casos nenhum aleatório ganha.
- **Diagnóstico:** o teste mede o **efeito líquido do grupo**, mas a pergunta é **"cada um destes fatores é forte?"**. Um bom top-5 com sinais mistos é penalizado.

**2ª versão (post hoc, percebida depois de ver o teste): sem cancelamento.**
1. Remover **cada feature sozinha** (19 remoções marginais por caso) e medir |efeito(j)|.
2. Pontuação de um conjunto = soma dos |efeito(j)| dos membros. Sinais não se anulam.
3. Comparar o top-5 mostrado com os **mesmos** 50 conjuntos aleatórios e com o "ótimo" (os 5 maiores |efeito(j)|).

| | baixo | intermediário | alto | 200 casos |
|---|---|---|---|---|
| Aleatórios que ganham (1ª versão) | 40% | 28% | 0% | nenhum ganha em 27% dos casos |
| **Aleatórios que ganham (2ª versão)** | **0%** | **0%** | **0%** | nenhum ganha em **98%** dos casos (path); 97,5% (interv.) |
| Top-5 / ótimo | 0,98 | 1,00 | 0,93 | mediana 0,99 (path); 1,00 (interv.) |
| Quantos dos 5 mostrados estão entre os 5 individualmente mais fortes | 4 | 5 | 4 | média 4,4 (path); 4,5 (interv.) |

**Leitura:** os 5 fatores mostrados ao leigo **são os que, um a um, mais movem o modelo**. Eles capturam ~99% do que os 5 melhores possíveis capturariam, e em média 4,4 dos 5 coincidem. O "fracasso" da 1ª versão era do desenho do teste, não da explicação.

**Por que reportar as duas:** a 1ª era a declarada; trocá-la em silêncio esconderia uma decisão tomada depois de ver o teste. Mostramos o defeito, o motivo e a correção, rotulada como post hoc. A 2ª usa a remoção marginal, logo tem as mesmas hipóteses da seção 7.

### 5.6 Nível 1: quantas empresas impossíveis a remoção marginal cria

**Quando foi decidido (declarar):** níveis 1 e 2 foram acrescentados **depois** de ver os resultados marginais do teste, em resposta à objeção "o teste é o próprio interventional". Os parâmetros novos (k) foram escolhidos **na validação**; a parte marginal foi reexecutada e reproduziu os números anteriores **exatamente**.

**Regras de plausibilidade** (`violacoes` em `explicadores.py`). Uma empresa é impossível se viola alguma:

| Regra | Origem |
|---|---|
| relacionamento_meses ≤ tempo_atividade_meses | dicionário |
| despesas_fixas entre 10% e 85% da receita | dicionário |
| divida_atual entre 0,01× e 9× a receita | dicionário |
| valor_solicitado entre 0,1× e 4× a receita | dicionário |
| comprometimento entre (dívida/receita)/24 e (dívida/receita)/6 | `gerar_dados.py` (prestação = dívida dividida por um prazo de 6 a 24 meses) |

Conferência: **0 violações** em treino, validação e teste. Qualquer violação nas linhas geradas é, portanto, artefato da remoção. Tolerância de 0,1% para o arredondamento do CSV.

**A regra do comprometimento é bem embasada?** Ela não está no dicionário (que só diz que as variáveis "estão relacionadas"); vem do código do gerador:

```
comprometimento = clip( (divida / receita) / U, 0,001, 0,90 ),  com U sorteado uniforme entre 6 e 24
```

Ou seja: prestação mensal = dívida dividida por um prazo de 6 a 24 meses. Conferência nos 18.000 registros originais:
- o **prazo implícito** (dívida/receita ÷ comprometimento) fica entre **6,002 e 24,002 meses** em todos os 17.966 registros não cortados pelo clip (34 estão no limite 0,001 ou 0,90, e a regra já considera o clip);
- ele se distribui **uniformemente** nas seis faixas de 3 meses entre 6 e 24 (2.980, 3.006, 2.986, 2.935, 3.065, 2.994), exatamente como o código diz;
- **nenhuma** empresa original foge da regra.

É uma regra **exata** desta população, não uma aproximação nossa. Ela é estreita (a faixa vai de 1× a 4×), por isso é a que mais acusa as combinações artificiais. Mesmo assim, como não está no dicionário, reportamos também o resultado **só com as 4 regras do dicionário** (sensibilidade, abaixo).

**Resultado (200 casos, 100 grupos × 4000 linhas cada):**

| Regra violada | Remoção marginal | Remoção condicional (k=100) |
|---|---|---|
| relacionamento > atividade | 5,5% | 2,5% |
| despesas fora de 10–85% | 15,1% | 4,4% |
| dívida fora de 0,01–9× | 2,6% | 0,4% |
| solicitado fora de 0,1–4× | 7,4% | 1,3% |
| comprometimento incompatível com a dívida | 33,6% | 20,2% |
| **qualquer uma** | **45,4%** | **25,0%** |

Por tamanho do grupo removido (fração impossível, marginal → condicional): 1–3: 28% → 19%; 4–9: 58% → 38%; 10–15: 58% → 29%; 16–19: 21% → 3%. Grupos intermediários quebram mais pares de features relacionadas; remover quase tudo troca a empresa quase inteira por uma real.

**Quase metade do "efeito real" marginal é medido em empresas que não existem.** Por caso: baixo 71%, intermediário 44%, alto 45%.

**Fidelidade só nas empresas plausíveis ("marginal filtrada").** É a mesma remoção, mas a média do log-odds usa só as linhas que respeitam as regras. Um grupo precisa de ≥ 200 linhas plausíveis, e um caso de ≥ 20 grupos; na prática, todos os 200 casos entraram, com 100 grupos na mediana.

| 200 casos (mediana) | Marginal | Marginal filtrada |
|---|---|---|
| Correlação path | 0,987 | 0,933 |
| Correlação interv. | 0,992 | 0,926 |
| Correlação embaralhada (piso) | 0,248 | 0,293 |
| Interv. supera path | 99,5% dos casos | **15,5%** dos casos |

**Sensibilidade: só as 4 regras do dicionário** (sem a do comprometimento): **24,4%** das linhas marginais são impossíveis (condicional: 7,8%). Filtrando só por elas, a correlação mediana fica em 0,984 (path) e 0,978 (interv.), e o interv. supera o path em só **20,5%** dos casos. **A conclusão principal (a vantagem do interventional vem das empresas impossíveis) não depende da regra do gerador.** A queda menor da correlação é esperada: descartam-se menos linhas.

Jogar fora as empresas impossíveis muda o efeito real em 0,056 log-odds na mediana (p90: 0,38). **A vantagem do interventional quase desaparece:** ela vinha em boa parte das empresas impossíveis, isto é, da coincidência entre o teste e a definição dele.

Cuidado na leitura: a filtrada não é neutra. Ela já é "meio condicional" (descarta combinações incompatíveis com x), então nenhum dos dois métodos foi construído para ela, e a queda geral para ~0,93 também reflete isso.

### 5.7 Nível 2: remoção condicional e desenho cruzado

**Operador condicional por k vizinhos** (`VizinhosCondicionais` em `explicadores.py`). Para remover S de x:
1. Calcula a distância de x a cada empresa do treino usando **só as features mantidas**:
   - numéricas convertidas em percentil do treino (0 a 1), para que escala e cauda longa (receita, saldo) não dominem; diferença ao quadrado;
   - categóricas: 0 se igual, 1 se diferente;
   - distância = soma das parcelas.
2. Pega as k empresas mais próximas.
3. Preenche S com os valores delas, prevê e tira a média do log-odds.
4. Se S = todas as features, não há o que condicionar: usa a média do log-odds no treino inteiro (o mesmo v(vazio) dos dois métodos).

Custo: preparo 0,06 s; muito mais barato por grupo que a marginal (k linhas em vez de 4000).

**Escolha de k (validação, 200 casos × 100 grupos).** Regra declarada: menor erro quadrático médio ao usar v(mantidas) como previsão de f(x).

Por que essa regra: a esperança condicional E[f(X) | features mantidas] é, por definição, o previsor de **menor erro quadrático** de f(X) dado o que se manteve. Então erro(estimativa) = erro(verdadeira) + distância(estimativa, verdadeira)². A estimativa de menor erro fora da amostra é a mais próxima da condicional verdadeira. As empresas da validação não estão no treino, o que evita vazamento.

| k | Erro quadrático médio | Fração de linhas impossíveis |
|---|---|---|
| 10 | 0,462 | 18,4% |
| 30 | 0,436 | 20,6% |
| **100** | **0,428** | 23,7% |
| 300 | 0,431 | 27,0% |

O trade-off: k pequeno é ruidoso (poucas empresas na média); k grande fica menos parecido com x (aproxima a marginal; a fração impossível sobe). **k = 100.** Como contexto (20 casos), o mesmo erro com a remoção marginal é 0,702, contra 0,595 da condicional nesses casos: os vizinhos capturam de fato a dependência entre as features.

**Desenho cruzado (200 casos do teste, correlação mediana):**

| | Teste marginal | Teste marginal filtrado | Teste condicional (k=100) |
|---|---|---|---|
| **path-dependent** | 0,987 | 0,933 | **0,902** |
| **interventional** | **0,992** | 0,926 | 0,877 |
| embaralhada (piso) | 0,248 | 0,293 | 0,262 |
| Quem ganha, caso a caso | interv. em 99,5% | path em 84,5% | **path em 96,5%** |

Outras métricas condicionais (mediana): inclinação path 0,95, interv. 0,90; erro relativo path 0,39, interv. 0,43, piso 0,94. Path supera o piso em 100% dos casos também no condicional.

**Três casos (condicional):** correlação path / interv. / piso = baixo 0,910 / 0,885 / 0,296; intermediário 0,773 / 0,677 / −0,110; alto 0,933 / 0,926 / 0,680.

**Ruído da média (quanto da queda é imprecisão, e não infidelidade).** O efeito real é uma média de previsões (4000 empresas na marginal, 100 vizinhos na condicional), e toda média tem uma imprecisão:

```
erro-padrão = desvio-padrão das previsões / raiz(número de empresas)
```

Se o efeito medido = efeito verdadeiro + ruído, nem uma explicação perfeita alcança correlação 1. O teto é:

```
teto = raiz( 1 − média(erro-padrão²) / variância(efeito medido) )
```

| | Marginal | Condicional (k=100) |
|---|---|---|
| Erro-padrão mediano por grupo | 0,012 | 0,061 |
| Teto de correlação (mediana, 200 casos) | 1,000 | **0,987** |
| Correlação observada path / interv. | 0,987 / 0,992 | 0,902 / 0,877 |

**O ruído explica no máximo ~0,013 da queda; a queda observada é ~0,09 a 0,11. A queda no condicional é real**, e não um artefato de usar só 100 vizinhos. (Ressalva: o erro-padrão trata os vizinhos como amostra das empresas parecidas; eles são os mais próximos, não sorteados.)

**Leitura:**
- **Cada método ganha no operador que corresponde à sua definição**, como a teoria prevê (Covert, Lundberg e Lee, 2021). A vantagem do interventional na Parte 3 original era do **operador**, não do método. A escolha entre os dois é uma escolha de **pergunta**: "como a função do modelo reage" (interventional) ou "que informação cada feature traz dado o resto" (path).
- **Os dois continuam muito acima do piso** em qualquer operador (≥ 0,88 vs ~0,26). A conclusão "as explicações são fiéis" não depende do operador; a ordem entre os métodos depende.
- **No condicional a correlação cai para os dois.** Motivos:
  1. nenhum dos dois é o SHAP condicional exato (o path é uma aproximação pelas folhas das árvores);
  2. vizinhos imperfeitos (ainda 25% de linhas impossíveis, quase todas pela regra fina do comprometimento). O ruído da média de 100 vizinhos foi medido e é pequeno (teto 0,987);
  3. **redundância**: o efeito real condicional é menor (média |efeito| 0,18 vs 0,23 nos grupos de 1–3), porque o que se remove continua parcialmente presente nas features correlacionadas que ficaram.
- **Redundância visível no caso baixo** (figura, linha de baixo): grupos com efeito previsto perto de +1 (que contêm valor_solicitado) têm efeito real condicional de só ~+0,5. Removendo o valor solicitado mas mantendo a receita, os vizinhos têm receita parecida e, portanto, valor solicitado parecido. É a armadilha do par solicitado/receita da Parte 2 aparecendo na fidelidade.
- **O intermediário é o caso mais sensível ao operador** (0,97 → 0,77 no path; 0,99 → 0,68 no interv.). É o caso de forças opostas com variável monetária, o mesmo em que path e interv. já divergiam na Parte 2.

**Erro absoluto mediano por tamanho do grupo (condicional vs marginal):**

| Tamanho | path cond. (marg.) | interv. cond. (marg.) |
|---|---|---|
| 1–3 | 0,058 (0,034) | 0,067 (0,032) |
| 4–9 | 0,131 (0,063) | 0,152 (0,053) |
| 10–15 | 0,192 (0,056) | 0,210 (0,047) |
| 16–19 | 0,092 (0,017) | 0,095 (0,014) |

### 5.8 Tempo (insumo para a Parte 5)

| Etapa | Tempo |
|---|---|
| SHAP path + interventional (treino completo) para 203 casos | 4,3 s |
| Avaliação no teste (marginal 171 remoções × 4000 linhas + filtrada + condicional 100 × 100 linhas) | 149 s (0,73 s por caso) |
| Validação: escolha de M e conferência dos subconjuntos | 69 s |
| Validação: escolha de k (200 casos × 4 valores) + contexto marginal | 57 s |

(Os tempos de validação variam entre execuções na mesma máquina: 109 s e 69 s para a mesma etapa; ver Parte 5.)
| Preparo do operador condicional | 0,06 s |

**Avaliar** a fidelidade custa ~100 a 500 vezes mais que **produzir** a explicação.

---

## 6. O que o critério mede e o que não mede

**Mede:** se os phi predizem a reação do modelo quando grupos de features são substituídos por valores do treino, de forma quantitativa, por caso e na distribuição de 200 casos, com piso de comparação. Com três operadores (marginal, marginal filtrada, condicional), mede também **o quanto a conclusão depende do jeito de remover**.

**Não mede:**
- **Utilidade para uma pessoa.** No caso baixo, a explicação é fiel (0,98) e mesmo assim o par valor solicitado/receita engana o leigo se lido isoladamente.
- **Causalidade no mundo.** Fiel ao modelo, que usa proxies (despesas fixas no caso alto).
- **Fidelidade sob um operador condicional exato.** O operador por vizinhos é uma aproximação (25% de linhas ainda impossíveis; o ruído da média foi medido e é pequeno).
- **Estabilidade** (Parte 4).
- **Se a referência é a "certa".**

---

## 7. Hipóteses

1. **Substituir por valores do treino representa "não saber" a feature.**
2. **Independência:** a substituição marginal troca S sem olhar as features mantidas. Com receita, saldo, dívida e valor solicitado correlacionados, cria **empresas impossíveis**: medido, **45%** das linhas geradas (seção 5.6). O modelo é avaliado fora da distribuição.
3. **O operador coincide com a definição do interventional**, que é favorecido por construção (seção 4). Testado: no operador condicional a ordem se inverte (seção 5.7).
4. **Aditividade como alvo:** com interações, nem uma explicação exata chega a 1 (caso alto).
5. **Erro de Monte Carlo pequeno:** M = 4000 dá DP ~0,01, pequeno perto dos erros medidos (~0,03 a 0,06).
6. **A amostra de 200 casos representa o teste**, e os 100 subconjuntos representam os ~524 mil possíveis (verificado contra 400).
7. **Condicional por vizinhos:** "parecida" = distância em percentis nas features mantidas, com peso igual por feature; k = 100 escolhido na validação.

---

## 8. Texto-base para o relatório (Parte 3)

> **Critério.** Correlação de fidelidade: para cada caso, sorteamos 100 subconjuntos de features (tamanho uniforme de 1 a 19) e comparamos a soma das contribuições do subconjunto com a variação real do log-odds quando essas features são substituídas por valores de 4.000 empresas do treino (média). Reportamos a correlação, a inclinação e o erro relativo. M e o número de subconjuntos foram escolhidos na validação; a medição de M foi corrigida na validação (de 3 para 10 sementes), sem alterar as conclusões.
>
> **Resultados.** Em 200 casos do teste, a correlação mediana é 0,987 (path-dependent) e 0,992 (interventional), contra 0,248 de uma explicação embaralhada; o path supera o piso em todos os casos (mínimo 0,953). A leitura aditiva erra tipicamente 11% a 14% da magnitude do efeito, mais nos grupos de tamanho intermediário. No caso de risco alto, os fatores de risco se reforçam: remover os 5 fatores mostrados muda o log-odds em 1,54, e a explicação previa 1,31.
>
> **O que mede / não mede; hipóteses.** Mede se as contribuições predizem a reação do modelo à substituição de grupos de features. Não mede utilidade, causalidade nem estabilidade. A substituição marginal supõe independência: 45% das empresas geradas violam alguma das 5 relações de plausibilidade (24% só as 4 regras do dicionário; a 5ª, do comprometimento, vem do gerador). Ela coincide com a definição do interventional, favorecido por construção. Por isso repetimos o teste com dois operadores alternativos: descartando as empresas impossíveis, o interventional supera o path em só 15,5% dos casos; com remoção condicional por 100 vizinhos (k escolhido na validação), o path supera o interventional em 96,5% (correlação mediana 0,90 vs 0,88; piso 0,26). Cada método é fiel à pergunta que define; a conclusão de fidelidade não depende do operador, a ordem entre os métodos sim. O resultado se mantém usando só as 4 regras do dicionário, e o ruído da média dos vizinhos explica no máximo 0,013 da queda no condicional. Interações impedem correlação 1 mesmo para uma explicação exata.
>
> **Os 5 fatores mostrados ao leigo.** A versão declarada (remover os 5 juntos e comparar com 5 features aleatórias) mostrou-se inadequada depois de rodada no teste: com sinais opostos, os efeitos se anulam, e conjuntos aleatórios "ganham" (40% no caso de risco baixo) mesmo com um bom top-5. Corrigimos (post hoc) pontuando cada conjunto pela soma dos efeitos individuais em módulo: nenhum conjunto aleatório supera o top-5 em 98% dos casos, e o top-5 captura 99% do efeito dos 5 melhores possíveis.

---

## 9. Perguntas prováveis na entrevista

- **A soma fecha, então é fiel?** Não. Qualquer divisão do total fecha a soma (demonstração da seção 2). Fidelidade é prever a reação do modelo.
- **Como vocês removem uma feature?** Trocando por valores de 4.000 empresas do treino e tirando a média do log-odds.
- **Isso não é o interventional?** É. Por isso ele é favorecido por construção, e a vantagem dele não prova superioridade. Para ele, o teste mede o quanto o modelo é aditivo em torno de x. E testamos o outro lado: com remoção condicional, o path ganha em 96,5% dos casos.
- **A remoção marginal cria empresas impossíveis?** Sim, medimos: 45% das linhas violam alguma das 5 relações de plausibilidade; 24% violam as 4 regras do dicionário (a 5ª, do comprometimento, vem do gerador). *(Correção de 2026-12-07: antes dizia "relação do dicionário" para os 45%.)* Descartando-as, a vantagem do interventional quase some (ganha em 15,5% dos casos).
- **Por que não usar só a condicional?** Porque ela responde outra pergunta: com features correlacionadas, a informação removida continua nas que ficaram, e features que o modelo usa parecem pouco importantes (caso baixo: valor solicitado). O enunciado pede fidelidade **ao modelo**, o que aponta para a marginal como principal; a condicional mostra a sensibilidade.
- **Como escolheram k?** Na validação, pelo menor erro quadrático ao prever f(x) a partir das features mantidas. A esperança condicional é o previsor de menor erro quadrático, então a estimativa que erra menos é a mais próxima dela. Deu k = 100 (curva rasa entre 30 e 300).
- **Vocês acrescentaram isso depois de ver o teste?** Sim, os níveis foram motivados por uma objeção de método, não pelos números. O k foi escolhido na validação e os resultados marginais não mudaram.
- **Por que a correlação não é 1?** Interações (caso alto: os fatores de risco se reforçam) e um pouco de ruído de Monte Carlo (~0,01).
- **0,987 é bom?** Comparado ao piso embaralhado (0,25) e ao pior caso (0,95), sim. O número isolado não diz nada.
- **Por que o piso não é zero?** Os phi embaralhados mantêm a soma total; grupos grandes têm somas e efeitos grandes.
- **Vocês mudaram M depois de rodar?** Sim. O diagnóstico na validação mostrou que o DP com 3 sementes era ruidoso; corrigimos para 10 sementes. Os resultados do teste com o M antigo foram guardados e coincidem até a 3ª casa.
- **Por que 100 subconjuntos?** Pela transformação de Fisher, dá cerca de ±0,02 de precisão, e a correlação com 400 difere 0,002 na mediana.
- **O complemento do top-5 funcionou?** A 1ª versão não: removendo os 5 juntos, sinais opostos se anulam, e conjuntos aleatórios ganham (40% no caso baixo). Percebemos depois de rodar no teste, declaramos isso e corrigimos pontuando pelos efeitos individuais em módulo: nenhum aleatório ganha em 98% dos casos. Reportamos as duas versões.
- **A regra do comprometimento não é inventada?** Vem do código do gerador (prestação = dívida ÷ prazo de 6 a 24 meses). Os 18.000 registros a satisfazem, com prazo implícito uniforme entre 6 e 24. Como não está no dicionário, mostramos também o resultado só com as 4 regras do dicionário: a conclusão se mantém.
- **A queda para 0,90 no condicional não é só ruído de usar 100 vizinhos?** Medimos: o ruído limita a correlação a 0,987, então explica no máximo ~0,013 da queda.

---

## 10. Pendências

Nenhuma. Feitos nesta parte: níveis 1 e 2 (5.6 e 5.7), sensibilidade às regras do dicionário (5.6), ruído da média dos vizinhos (5.7) e top-5 sem cancelamento (5.5, post hoc).

> **Revisão (2026-12-07, revisão final do conselho):** O "erro relativo" é média do |real − soma dos phi| / média do |real|. No condicional, 0,39 é um erro (o controle embaralhado dá 0,94), não um efeito "que faltou"; a frase "parte é ruído dos vizinhos" saiu, porque o ruído da média explica muito pouco (o teto de correlação por ruído é ~0,987).

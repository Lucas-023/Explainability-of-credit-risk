# Parte 4 — Estabilidade das explicações

Anotações de 2026-12-05. Limiares e níveis declarados **antes** do teste; validação usada para conferir a taxa de rejeição, o número de perturbações e se as classes não são degeneradas (nada foi ajustado). Avaliação no **teste**: 3 casos da Parte 2 + os mesmos 200 casos da Parte 3.

Reproduzir (na raiz do pacote `desafio-01-explicabilidade`; ~17 min, quase tudo é o interventional):

```bash
systemd-run --user --scope -p MemoryMax=1500M uv run --frozen python solucao/parte4_estabilidade.py > resultados/parte4_saida_terminal.txt 2>&1
```

O teto de memória (`systemd-run ... MemoryMax=1500M`) é precaução: numa tentativa anterior, com a RAM da máquina (5,6 GB) já cheia de outros programas, o kernel matou o VS Code por falta de memória. O script em si usa pouca memória (~140 MB medidos naquele momento); com o teto, se algo passar do limite, só ele morre. Sem o teto, o comando simples `uv run --frozen python solucao/parte4_estabilidade.py` também funciona.

Saídas em `resultados/`:

| Arquivo | Conteúdo |
|---|---|
| `parte4_estabilidade.json` | escolhas declaradas, validação, repetição, rejeição, resumo por método e δ, 3 casos, régua, tempos |
| `parte4_por_perturbacao.csv` | uma linha por perturbação × método (60.900 linhas): Δs, Δp, árvores trocadas, medidas, classe |
| `parte4_por_caso.csv` | resumo por caso (path, δ = 5%) |
| `parte4_saida_terminal.txt` | saída impressa da execução final |
| `figuras/parte4_curvas_delta.png` | 4 painéis × nível de perturbação (idêntica, Spearman, top-5 igual, problemáticas) |
| `figuras/parte4_mudanca_previsao_vs_explicacao.png` | \|Δs\| × mudança da explicação, problemáticas em vermelho |

Código: `perturbar` e as listas de tipos/domínios em `solucao/explicadores.py`; classificação e o resto em `solucao/parte4_estabilidade.py`.

---

## 1. O que o enunciado exige

> "Investigue a estabilidade com um procedimento simples: repita a explicação e/ou perturbe ligeiramente as entradas. Preserve tipos, categorias, domínios e relações explícitas do dicionário e discuta a plausibilidade das alterações; não é necessário reconstruir toda a distribuição conjunta. Defina uma medida de comparação e descreva quando uma diferença é esperada ou problemática. Se apenas repetir um método determinístico, explique por que obter resultados idênticos não garante estabilidade a mudanças das entradas."

E nos conceitos: "Uma mudança na própria previsão pode justificar mudanças na explicação."

**Sobre "trocar de lado num nó":** o enunciado não exige nem proíbe. Cruzar limiares das árvores é consequência possível de perturbar; forçar o cruzamento (busca adversarial da menor mudança que inverte o top-3) seria outra pergunta, fora do "procedimento simples". O que fazemos: **medir** quantas árvores trocaram de folha em cada perturbação, para não chamar de "estável" algo que simplesmente não mexeu no modelo.

---

## 2. Conceitos usados

- **Perturbação:** alteração pequena e proposital na entrada (receita de R$ 100.000 → R$ 103.000).
- **Determinístico:** a mesma entrada dá sempre exatamente a mesma saída.
- **Função em degraus:** cada árvore compara features com limiares ("receita < 15.230?"). Mover um valor sem cruzar limiar não muda nada; cruzar troca a folha e a saída salta. O CatBoost soma 189 árvores: uma escada de muitos degraus pequenos.
- **Quase empate:** dois fatores com |phi| parecidos; uma mudança mínima pode inverter a ordem sem que nada importante tenha mudado.
- **Δs:** mudança da previsão em **log-odds** (a escala dos phi). Como soma(phi) fecha no log-odds, Δs é exatamente a mudança total que a explicação "deveria" absorver. Δp em pontos percentuais aparece só como tradução: 1 p.p. vale ≈ 0,18 em log-odds a 6% e ≈ 0,04 a 50%, então um limiar em p.p. seria 4× mais rígido no caso alto.

---

## 3. Decisões (todas declaradas antes do teste)

| Item | Decisão |
|---|---|
| **Bloco A — repetição** | path 3 vezes e com 1, 2 e 8 threads; interventional (treino completo) 3 vezes; 3 casos da Parte 2 |
| **Bloco B — perturbação** | 50 versões por empresa, em 3 níveis δ = 1%, **5% (principal)**, 10% |
| Monetárias (receita, saldo, despesas, dívida, valor solicitado, ticket) | x · (1 + e), e ~ uniforme(−δ, δ); centavos |
| Frações (variação, volatilidade, margem, comprometimento, % cartão, chargeback) | x + e · DP da feature no treino; 5 casas |
| Meses (atividade, relacionamento) | x · (1 + e), arredondado |
| **Fixas** | setor, canal, prazo (4 valores), atrasos, consultas (contagens): mudar não seria "leve" |
| Domínios | cortados nos limites do dicionário (ex.: variação em [−0,65; 0,65]) |
| Relações | versões que violam alguma das **5 regras da Parte 3** são sorteadas de novo (taxa de rejeição reportada) |
| Cada feature | sorteio independente (não reconstruímos a distribuição conjunta, como o enunciado permite) |
| **Medidas** | Spearman de \|phi\| (principal), Jaccard top-3, sinal top-5, diferença relativa L1 (as da Parte 1); Δs; árvores que trocaram de folha (`calc_leaf_indexes`); "texto ao leigo igual" = mesmo conjunto e mesmas direções no top-5 |
| **Métodos** | path e **interventional** (treino completo) em todos os casos e níveis, explicando **as mesmas versões perturbadas** (comparação pareada) |
| **Régua** | discordância path × interventional nos mesmos 200 casos: uma perturbação que muda menos que a troca de método é pequena perto de uma incerteza já aceita |
| Amostra | 3 casos da Parte 2 + 200 sorteados do teste por **sorteio simples sem reposição** (`teste.sample(200, random_state=20261117)`, as mesmas empresas da Parte 3), N = 50 por caso e nível. Não estratificado por risco; a amostra ficou um pouco mais arriscada que o teste por acaso (mediana do risco 19,4% vs 18,0%; p90 57,1% vs 53,5%) |

**Revisão (declarar):** na 1ª execução, por custo, o interventional rodou só em δ = 5% nos 200 casos (e nos 3 níveis só para os 3 casos). Isso impedia comparar as **curvas** dos dois métodos. Na execução final ele roda em todos os níveis. Os resultados do path não mudaram (mesmas sementes; conferido igual campo a campo).

### Critério esperado × problemático

Cada perturbação recebe **uma** classe, avaliada nesta ordem:

| Ordem | Classe | Condição | Por quê |
|---|---|---|---|
| 1 | idêntica | nenhum phi mudou (< 1e-9) | nenhum limiar relevante cruzado |
| 2 | mudou, mesma história | top-3 igual e nenhum sinal invertido | os números mexeram, o que se conta ao leigo não |
| 3 | **esperado: previsão mudou** | \|Δs\| > 0,20 | o próprio modelo mudou de opinião (enunciado) |
| 4 | **problemático: sinal invertido** | fator do top-5 original com \|phi\| > 0,10 trocou de sinal | "aumenta o risco" vira "reduz o risco" |
| 5 | **esperado: quase empate** | toda feature que entrou no top-3 estava a menos de 0,05 do 3º lugar original | a diferença entre eles era menor que o efeito da perturbação |
| 6 | **problemático: top-3 sem empate** | top-3 mudou sem quase empate e \|Δs\| < 0,05 | a explicação reorganizou o "porquê" sem o modelo mudar de ideia |
| 7 | zona cinza | o resto (top-3 mudou sem empate, 0,05 ≤ \|Δs\| ≤ 0,20) | a previsão mudou um pouco; não dá para afirmar nem um nem outro |

---

## 4. Resultados

### 4.1 Validação (20 casos)

| | δ = 1% | 5% | 10% |
|---|---|---|---|
| Taxa de rejeição | 0% | 2,6% | 7,4% |
| Idêntica | 39% | 1,4% | 0% |
| Mudou, mesma história | 55% | 86% | 82% |
| Esperado: quase empate | 5% | 11% | 12% |
| Problemático (soma) | 0% | 0,6% | 1,6% |

- **N = 50 basta:** a mediana de Spearman com 50 vs 200 perturbações difere em 0,0018 (regra: < 0,01).
- As classes não são degeneradas (não cai tudo numa só), então os limiares declarados discriminam alguma coisa. **Nada foi ajustado.**

### 4.2 Bloco A — repetição

| | Diferença máxima entre execuções |
|---|---|
| path, 3 repetições | **0** (bit a bit) |
| path com 1, 2 e 8 threads | **0** |
| interventional (treino completo), 3 repetições | **0** |

**Por que isso não basta:** só prova que o cálculo não tem sorteio. Não diz nada sobre empresas **vizinhas**. Como o modelo é uma escada, uma mudança de R$ 1 que cruza um limiar pode alterar a explicação, e repetir o mesmo cálculo nunca vai mostrar isso. Repetir testa o **algoritmo**; perturbar testa a **explicação**.

A variação do interventional com **amostras diferentes de referência** já foi medida na Parte 1 (com 100 empresas sorteadas, o top-3 mudava; por isso adotamos o treino completo, que elimina esse sorteio).

### 4.3 Bloco B — 200 casos do teste

**Taxa de rejeição no teste:** 3,0% (1%), 8,7% (5%), 14,5% (10%). Maior que na validação: a amostra do teste tem mais empresas perto dos limites das regras.

| Path-dependent | δ = 1% | **δ = 5%** | δ = 10% |
|---|---|---|---|
| Árvores que trocaram de folha (mediana, de 189) | 1 | **5** | 11 |
| \|Δs\| mediano (log-odds) | 0,005 | **0,035** | 0,061 |
| Explicação idêntica | 38% | **1,1%** | 0% |
| Spearman \|phi\| mediano (p10) | 1,000 (0,988) | **0,986 (0,953)** | 0,970 (0,914) |
| Jaccard top-3 (média) | 0,987 | **0,948** | 0,910 |
| Sinal top-5 (média) | 1,000 | **1,000** | 1,000 |
| Diferença relativa L1 (mediana) | 0,5% | **4,1%** | 7,8% |
| Top-3 mudou | 2,6% | **10,4%** | 17,9% |
| Top-5 ao leigo igual (conjunto e direções) | 97% | **86%** | 77% |
| **Problemáticas** | 0% | **0,1%** | 0,6% |

Classes em δ = 5% (path / interventional): mudou, mesma história 88,6% / 88,6%; quase empate 9,5% / 9,0%; previsão mudou 0,5% / 0,5%; zona cinza 0,3% / 0,7%; problemático 0,1% / 0,1%; idêntica 1,1% / 1,1%.

**Path × interventional em todos os níveis** (mesmas 10.000 versões por nível):

| | δ = 1% path / interv. | δ = 5% path / interv. | δ = 10% path / interv. |
|---|---|---|---|
| Spearman \|phi\| mediano | 1,000 / 1,000 | 0,986 / 0,988 | 0,970 / 0,970 |
| Jaccard top-3 (média) | 0,987 / 0,988 | 0,948 / 0,948 | 0,910 / 0,911 |
| Top-3 mudou | 2,6% / 2,4% | 10,4% / 10,3% | 17,9% / 17,7% |
| Top-5 ao leigo igual | 96,8% / 94,4% | 86,2% / 84,0% | 77,0% / 74,6% |
| Problemáticas | 0% / 0% | 0,10% / 0,14% | 0,63% / 0,72% |
| Sinal invertido (fator do top-5 com \|phi\| > 0,10) | 0 / 0 | 0 / 0 | **2 / 0** (path: 2 perturbações de 1 caso, S0014435) |
| Qualquer sinal do top-5 invertido (inclui \|phi\| ≤ 0,10) | 0 / 0 | 0 / 0 | 5 / 3 (os 3 restantes: S0015005, fator pequeno) |

As explicações idênticas e as árvores trocadas são as mesmas nos dois (dependem só do modelo e da perturbação).

**Os dois métodos degradam no mesmo ritmo.** A única diferença consistente é pequena: o top-5 ao leigo do interventional muda ~2 p.p. mais vezes. **A estabilidade não depende do método**: o que muda a explicação é o modelo (os degraus), não a forma de calcular o SHAP. Atenção ao ler `figuras/parte4_curvas_delta.png`: os eixos verticais têm faixas estreitas (por exemplo, Spearman de 0,970 a 0,995), o que amplia visualmente diferenças pequenas.

**Régua:** path × interventional nos mesmos casos dá Spearman 0,973 e Jaccard top-3 0,841. Uma perturbação de 5% (0,986; 0,948) muda a explicação **menos** que trocar de método; a de 10% (0,970) muda mais ou menos o mesmo.

**Leitura:**
- **Com 1% e 5%, nenhum sinal se inverteu**; com 10%, 2 de 10.000 perturbações do path inverteram um fator relevante (|phi| > 0,10), ambas no caso S0014435 (no interventional, nenhuma). As direções contadas ao leigo ("aumenta/reduz o risco") são quase totalmente estáveis. *(Correção de 2026-12-06: a versão anterior desta anotação dizia "nenhum sinal em nenhum nível", o que só vale até 5%.)*
- Quase todas as mudanças são "mesma história" ou "quase empate".
- A **ordem** dos fatores é o que mais varia, e quase sempre onde já estava empatada.
- A curva é monotônica: quanto maior a perturbação, mais árvores trocam de folha e mais a explicação muda (`figuras/parte4_curvas_delta.png`).

### 4.4 As problemáticas

δ = 5%, path: **10 de 10.000 perturbações**, em **4 dos 200 casos** (2%). Todas são "top-3 sem empate"; nenhuma é sinal invertido.

| Caso | p | Entrou no top-3 | \|phi\| do 3º | \|phi\| da que entrou | Folga |
|---|---|---|---|---|---|
| S0000307 | 6,2% | margem_liquida | 0,259 | 0,149 | 0,110 |
| S0013534 | 13,0% | comprometimento | 0,111 | 0,050 | 0,060 |
| S0016028 | 43,9% | receita / dívida | 0,187 | 0,111 / 0,122 | 0,076 / 0,065 |
| S0015659 | 42,0% | comprometimento | 0,238 | 0,138 | 0,100 |

**Honestidade sobre o limiar:** todas têm folga entre 0,06 e 0,11, ou seja, **logo acima** do limiar de quase empate (0,05). Com um limiar de 0,10, 4 das 10 virariam "esperado" (as de folga 0,060 a 0,076); as de folga 0,100 e 0,110 continuariam problemáticas. *(Correção de 2026-12-07, revisor de números: antes dizia "quase todas".)* O número de problemáticas é sensível a esse limiar declarado; a conclusão qualitativa em δ = 5% (raras, só na ordem, nunca no sinal) não é.

Na figura de dispersão, as problemáticas mudam pouco a explicação como um todo (1 − Spearman entre 0,01 e 0,14): o "problema" é só a troca de quem é 3º.

### 4.5 Os três casos (δ = 5%)

| | baixo S0007173 | intermediário S0016371 | alto S0005455 |
|---|---|---|---|
| Árvores trocadas (mediana) | 5 | 7 | 7 |
| \|Δs\| mediano | 0,043 | 0,017 | 0,032 |
| Spearman path (interv.) | 0,995 (0,989) | 0,979 (0,989) | 0,989 (0,984) |
| Top-3 mudou, path (interv.) | 0% (**48%**) | 0% (2%) | 0% (0%) |
| Top-5 ao leigo igual, path (interv.) | 100% (86%) | 100% (100%) | **40%** (64%) |
| Problemáticas | 0% | 0% | 0% |
| Folga 3º–4º (path) | 0,102 | 0,106 | 0,059 |

Em δ = 10%, o top-3 do path continua igual em 100% das perturbações nos três casos (Spearman 0,988 / 0,966 / 0,956).

**Leitura:**
- **Caso baixo, interventional:** o top-3 muda em 48% das perturbações porque, no interventional, o 3º e o 4º estão em **quase empate** (comprometimento −0,510 vs saldo −0,477, folga 0,033). No path a folga é 0,102 e o top-3 nunca muda. É o critério funcionando: essas trocas são "esperado: quase empate".
- **Caso alto, texto ao leigo:** o top-3 é sempre o mesmo, mas o **top-5 muda em 60%** das perturbações. Motivo: 4º, 5º e 6º estão praticamente empatados (despesas 0,167; receita 0,164; volatilidade 0,152). A lista de 5 fatores mostrada na Parte 2 é frágil **nas últimas posições**.
- **Consequência prática para a Parte 2** (e melhoria para a crítica): mostrar ao leigo o top-3 como firme e agrupar fatores de peso quase igual ("despesas, receita e volatilidade pesam de forma parecida"), em vez de uma ordem que muda com R$ 1.

### 4.6 Tempo (insumo para a Parte 5)

| Etapa | Tempo |
|---|---|
| Explicação por perturbação, path (lotes de 50) | 2,2 ms |
| Explicação por perturbação, interventional com treino completo (lotes de 50) | 27,6 ms |
| Repetição (bloco A) | 0,6 s |
| Validação | 16 s |
| Perturbação no teste (todos os níveis, os dois métodos) | 1.004 s (~17 min) |

O interventional custa ~13× o path por explicação nesta configuração (lotes de 50, treino completo como referência).

---

## 5. O que o procedimento mede e o que não mede

**Mede:** quanto a explicação de uma empresa muda quando os valores contínuos variam alguns por cento, de forma plausível (dicionário respeitado), separando mudanças justificadas (previsão mudou, quase empate) das que mudam a história sem motivo.

**Não mede:**
- **Pior caso.** Perturbações aleatórias não procuram a mudança mínima que inverte a explicação (busca adversarial).
- **Mudanças em categorias, prazo e contagens**, que mantivemos fixas.
- **Estabilidade a mudanças correlacionadas reais** (a receita cair e o saldo cair junto): as features são perturbadas de forma independente, só com as 5 regras como restrição.
- **Estabilidade a retreinar o modelo** (outra semente de treino daria outras árvores e outros degraus).
- **Se a explicação é correta.** Uma explicação pode ser estável e infiel; isso é a Parte 3.

---

## 6. Hipóteses e limitações

1. **"Leve" = 1% a 10%**, multiplicativo nas monetárias e em desvios-padrão do treino nas frações. Não há um valor certo; reportamos a curva. Nas frações, o ruído em DP pode ser relativamente grande para valores pequenos (um comprometimento de 0,067 pode virar 0,059).
2. **Rejeição condiciona a perturbação:** empresas perto de uma regra só podem ser perturbadas "para dentro", então a perturbação fica assimétrica para elas (8,7% de rejeição em δ = 5%).
3. **Ruído independente por feature:** não reconstrói a distribuição conjunta, como o enunciado permite.
4. **Limiares do critério** (0,05; 0,20; 0,10; empate 0,05) são declarados, não derivados. As problemáticas estão logo acima do limiar de empate (seção 4.4).
5. **Amostra por sorteio simples**, não estratificada; levemente mais arriscada que o teste por acaso.

---

## 7. Texto-base para o relatório (Parte 4)

> **Repetição.** O TreeSHAP é determinístico: 3 repetições e 1, 2 ou 8 threads dão resultados idênticos bit a bit, nos dois métodos. Isso só mostra que o cálculo não tem sorteio. Como o modelo é uma soma de árvores (uma função em degraus), uma mudança mínima que cruza um limiar pode alterar a explicação, o que a repetição nunca revela.
>
> **Perturbação.** Para 200 casos do teste e os três casos, geramos 50 versões com as variáveis contínuas alteradas em ±1%, 5% ou 10% (multiplicativo nas monetárias, em desvios-padrão do treino nas frações), mantendo fixos setor, canal, prazo, atrasos e consultas, cortando nos domínios e rejeitando versões que violam as 5 relações de plausibilidade (4 do dicionário + 1 do gerador; 8,7% em 5%). Comparamos a explicação de cada versão com a original (Spearman de |phi|, top-3, sinais) e registramos a mudança da previsão em log-odds e quantas árvores trocaram de folha.
>
> **Resultados.** Com 5%, cinco das 189 árvores trocam de folha na mediana, e a explicação quase sempre muda pouco (Spearman 0,986; diferença L1 de 4%). Nenhum fator relevante inverteu o sinal com 1% ou 5% (com 10%, 2 em 10.000). O top-3 mudou em 10% das perturbações, quase sempre entre fatores em quase empate; só 0,1% (4 de 200 casos) foram classificadas como problemáticas, todas logo acima do limiar de empate. O interventional se comporta igual em todos os níveis. A perturbação de 5% muda a explicação menos do que trocar de método (Spearman 0,973 entre path e interventional). Ponto fraco: no caso de risco alto, o 4º, 5º e 6º fatores estão empatados, e a lista de 5 fatores mostrada ao leigo muda em 60% das perturbações, embora o top-3 nunca mude.

---

## 8. Perguntas prováveis na entrevista

- **Por que repetir não basta?** O path é determinístico: repetir dá sempre o mesmo resultado, o que só prova ausência de sorteio. Estabilidade é sobre empresas vizinhas, e o modelo é uma escada.
- **Como garantiram plausibilidade?** Tipos preservados, categorias e contagens fixas, domínios do dicionário, rejeição pelas 5 regras (taxa reportada).
- **Por que não perturbar setor, prazo e atrasos?** Mudar de setor ou ganhar um atraso não é "leve"; seria outra empresa.
- **Por que 5%?** É um nível declarado; mostramos 1, 5 e 10% e o resultado se degrada suavemente. Não há um valor certo.
- **Por que Δs em log-odds e não em probabilidade?** Os phi estão em log-odds e somam exatamente Δs; um limiar em p.p. seria 4× mais rígido no caso alto que no baixo.
- **Quando a mudança é aceitável?** Quando a previsão mudou bastante ou quando os fatores trocados estavam empatados. Problemático é inverter o sinal de um fator relevante ou reordenar o top-3 sem empate e sem a previsão mudar.
- **Vocês forçaram o dado a cruzar limiares?** Não; o enunciado não pede. Medimos quantas árvores trocaram de folha (5 de 189 na mediana com 5%), o que mostra que a perturbação mexe de fato no modelo.
- **As problemáticas são graves?** Em δ = 5%: raras (0,1%), nunca envolvem sinal e estão logo acima do limiar de empate; com limiar de 0,10, 4 das 10 seriam "esperadas".
- **A instabilidade é do SHAP ou do modelo?** Path e interventional dão números quase iguais, então vem do modelo (os degraus), não do método de explicação.
- **O que mudariam na explicação ao leigo?** Mostrar o top-3 como firme e agrupar fatores de peso quase igual, em vez de uma lista de 5 em ordem fixa (caso alto).

---

## 9. Pendências

Nenhuma da Parte 4. Para a Parte 6 (crítica): a fragilidade das últimas posições do top-5 (caso alto) é candidata natural à "melhoria que investigaria".

> **Revisão (2026-12-07, revisão final do conselho):** Descrição corrigida no relatório: valores fora dos domínios são cortados no limite e versões que violam uma das 5 regras são sorteadas de novo (8,7%); nada é descartado. Os 14% (top-5 muda) são para δ = 5%; com δ = 10% seriam 23%. Acrescentada uma frase sobre plausibilidade: ±5% é variação mensal comum, mas mudar campos correlacionados de forma independente ainda gera combinações raras.

# Parte 5 — Tempo de execução

Anotações de 2026-12-06. Desenho decidido antes de medir: lotes de 1, 10, 100 e 1.000 empresas; R = 100, 500, 2.000 e 12.600; 1 aquecimento + 3 repetições; preparação em 3 processos novos; threads 1, 2 e 8; pico de memória. Não usa o teste para avaliar nada: os lotes vêm da **validação**, e o lote de 1 empresa são os 3 casos da Parte 2.

Reproduzir (na raiz do pacote `desafio-01-explicabilidade`; ~9 min, metade é o interventional com 8 threads):

```bash
systemd-run --user --scope -p MemoryMax=1500M uv run --frozen python solucao/parte5_tempo.py > resultados/parte5_saida_terminal.txt 2>&1
```

Só redesenhar a figura a partir dos resultados salvos: `uv run --frozen python solucao/parte5_tempo.py --so-figura`.

Só refazer a sonda do path (seção 4.3; ~25 s, com 10 s de aquecimento), que grava `parte5_sonda_path.csv` e atualiza a chave `sonda_path` do JSON:

```bash
systemd-run --user --scope -p MemoryMax=1500M uv run --frozen python solucao/parte5_tempo.py --so-sonda > resultados/parte5_sonda_saida_terminal.txt 2>&1
```

A sonda foi incluída no script **depois** da execução principal; os números da seção 4.3 vêm do modo `--so-sonda` (o JSON registra `"medida_em": "execução separada (--so-sonda)"` e o ambiente daquele momento). Quem rodar o script inteiro de novo terá a sonda dentro da mesma execução.

Saídas em `resultados/`:

| Arquivo | Conteúdo |
|---|---|
| `parte5_tempo.json` | escolhas, ambiente no início e no fim, preparação (por processo e resumo), ajuste a + b·n, razões, custo × qualidade, custo de avaliar |
| `parte5_lotes.csv` | uma linha por método × lote: relógio (mediana, mín., máx.), CPU, tempo de montar o Pool, pico de memória |
| `parte5_threads.csv` | path e interventional completo × n = 100, 1.000 × 1, 2, 8 threads |
| `parte5_sonda_path.csv` | sonda do path: n = 20 a 5.000, relógio (mediana, mín., máx.), CPU, ms por empresa |
| `parte5_saida_terminal.txt` | saída impressa da execução final |
| `parte5_sonda_saida_terminal.txt` | saída impressa da sonda |
| `figuras/parte5_tempo.png` | esquerda: ms por empresa × tamanho do lote (log-log); direita: custo × qualidade do interventional por R, com o custo do path marcado |


---

## 1. O que o enunciado exige

> "Meça o tempo de execução. Separe preparação e explicação por caso, faça repetições — por exemplo, três — e registre ambiente, parâmetros e tamanho da amostra de referência, quando houver. Discuta o compromisso entre custo e qualidade observado ou uma limitação dessa avaliação."

| Exigido | Onde está |
|---|---|
| Medir o tempo | blocos A, B e C |
| Separar preparação e explicação por caso | bloco A (preparação) × bloco B (explicação, por tamanho de lote) |
| Repetições (ex.: 3) | 1 aquecimento descartado + 3 medidas em tudo; preparação em 3 processos novos |
| Ambiente, parâmetros, tamanho da referência | seção 3; R = 100, 500, 2.000, 12.600 |
| Custo × qualidade **ou** limitação | fazemos os dois: seções 4.6 e 6 |

## 2. Conceitos usados

- **Preparação**: o que se paga uma vez antes de explicar qualquer empresa: importar as bibliotecas, carregar o modelo, ler os dados, montar o Pool da referência.
- **Explicação por caso**: o custo de explicar cada empresa com tudo já pronto.
- **Tempo de relógio** (`time.perf_counter`): o que se espera. **Tempo de CPU** (`time.process_time`): soma do trabalho de todas as threads do processo. Com 2 threads ocupadas, a CPU fica perto do dobro do relógio.
- **Aquecimento**: a 1ª chamada pode pagar custos únicos (carregar código, alocar memória). Ela é descartada antes de medir.
- **Ajuste a + b·n**: reta do tempo de uma chamada em função do número n de empresas. a é o custo fixo por chamada e b o custo de cada empresa a mais. **Só vale se o tempo cresce em linha reta com n**; o path não cresce assim (4.3).
- **Processo novo**: o Python começa do zero, como num servidor que acabou de subir. Mede a preparação de verdade, sem nada em cache dentro do processo (os arquivos podem estar no cache do sistema operacional; ver Limitações).

## 3. Decisões e ambiente

| Item | Valor |
|---|---|
| Métodos | path-dependent (principal); interventional com R = 100, 500, 2.000 (semente 20261117, sorteio de `montar_referencia`) e 12.600 (treino completo, o adotado) |
| Base de comparação | só prever (`predict`, log-odds), nos mesmos lotes |
| Lotes | n = 1: os 3 casos da Parte 2, cada um separado (baixo S0007173, intermediário S0016371, alto S0005455); n = 10, 100, 1.000: `validacao.sample(1000, random_state=20261117)`, prefixos |
| Repetições | 1 aquecimento + 3 medidas; relatamos mediana, mín. e máx.; n = 1 = mediana dos 3 casos |
| Preparação | 3 processos novos (`python parte5_tempo.py --preparacao`), cada etapa cronometrada |
| Threads | 2 (principal, igual a `predizer.py`); sensibilidade 1 e 8 com n = 100 e 1.000 |
| Sonda do path | n = 20, 40, 60, 80, 100, 150, 200, 300, 500, 1.000, 2.000, 5.000; `treino.sample(5000, random_state=20261117)`, prefixos (5.000 não cabe na validação, de 2.700 linhas; o tempo não depende do conteúdo da empresa); 10 s de carga antes de medir |
| Parâmetros SHAP | `type="ShapValues"`, `model_output="Raw"`, `shap_calc_type="Regular"`, `thread_count=2` |
| Memória | pico do processo (`ru_maxrss`) |
| Python / bibliotecas | 3.12.10; catboost 1.2.8; numpy 2.2.6; pandas 2.2.3 |
| SO | Linux 7.0.0-44 (glibc 2.39) |
| CPU | AMD Ryzen 7 5700U (8 núcleos / 16 threads, turbo), governor `powersave` (no driver amd-pstate ainda sobe a frequência sob carga), **na tomada** |
| Memória da máquina | 5,6 GB RAM (1,6 GB livres no início) + 4 GB swap (0,5 GB livres): máquina já carregada por outros programas |
| Carga no início | load average 1,9 (1 min) |
| Modelo | 189 árvores simétricas, 11.640 folhas no total |

## 4. Resultados

### 4.1 Preparação (custo único; mediana de 3 processos novos)

*Revisão de 2026-12-07 (conselho de revisores): a versão anterior desta tabela trazia, por engano, os números da 1ª execução, que quebrou no bloco B. Abaixo, os da execução final (`parte5_tempo.json`, `preparacao.resumo`). As conclusões não mudam.*

| Etapa | Mediana | Mín.–máx. |
|---|---|---|
| import numpy | 97 ms | 96–134 |
| import pandas | 246 ms | 224–303 |
| import catboost | 165 ms | 164–201 |
| import do módulo da solução (+ `predizer`, scipy) | 289 ms | 281–306 |
| carregar o modelo | **2 ms** | 2–11 |
| ler os 3 CSVs | 39 ms | 38–51 |
| montar a referência completa (12.600 linhas) | 19 ms | 18–20 |
| montar as referências R = 100, 500, 2.000 | 19 ms | 19–20 |
| **processo inteiro** (inclui iniciar o Python) | **1,28 s** | 1,26–1,44 |
| 1ª explicação path (1 empresa, fria) | 54 ms | 53–55 |
| 2ª explicação path (mesma empresa) | 4 ms | 4–6 |
| 1ª explicação interventional completo | 83 ms | 83–87 |
| 2ª explicação interventional completo | 81 ms | 80–86 |
| pico de memória do processo | 203 MB | |

Leitura:
- A preparação é dominada por **importar bibliotecas** (~0,8 s). O modelo carrega em 2 ms; dados e referência, em ~60 ms.
- O path tem um **custo de partida a frio** de ~50 ms, pago só na 1ª chamada do processo (54 → 4 ms).
- O interventional **quase não melhora na 2ª chamada** (83 → 81 ms): o trabalho dele com a referência é refeito a cada chamada, nada fica guardado entre chamadas.

### 4.2 Explicação por tamanho de lote (2 threads; mediana de 3 após aquecimento)

ms **por empresa** (tempo da chamada ÷ n):

| Método | n = 1 | n = 10 | n = 100 | n = 1.000 |
|---|---|---|---|---|
| só prever | 0,09 | 0,01 | 0,002 | 0,0004 |
| **path-dependent** | **4,0** | 2,1 | 1,35 | **0,16** |
| interv. R = 100 | 13,5 | 6,4 | 4,2 | 0,64 |
| interv. R = 500 | 15,1 | 6,7 | 4,8 | 1,03 |
| interv. R = 2.000 | 23,9 | 8,9 | 6,3 | 2,5 |
| **interv. R = 12.600** | **93** | 29 | 21 | **17,1** |

Tempo da chamada inteira (ms): path 4 / 21 / 135 / 163; interv. completo 93 / 294 / 2.072 / 17.086.

Razões:
- **interventional completo ÷ path**: 23× (n = 1), 14× (10), 15× (100), **105×** (1.000), ou seja, **de 14× a 105×** conforme o lote. O "~13×" das partes anteriores valia para lotes de 50; a razão depende do lote.
- **path ÷ só prever**: de 46× (n = 1) a ~400–800× (lotes). Explicar custa centenas de previsões.
- **Montar o Pool** do lote: ~5 ms (n = 1), colunas em `parte5_lotes.csv`; está fora dos tempos acima (só a chamada ao CatBoost).

Pico de memória do processo principal: 361 MB (interventional completo com n = 1.000).

### 4.3 O path-dependent tem dois regimes (achado, confirmado no código do CatBoost)

O ajuste a + b·n deu para o path a = 46,5 ms, mas uma empresa isolada custa **4 ms**: a reta não descreve o path. Para entender, a sonda (bloco C2 do script) mediu mais tamanhos (lotes do treino, 1 aquecimento + 3 repetições, mediana):

| n | 20 | 40 | 60 | 80 | 100 | 150 | 200 | 300 | 500 | 1.000 | 2.000 | 5.000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ms por chamada | 44 | 89 | 130 | 135 | 120 | 123 | 139 | 144 | 149 | 161 | 190 | 272 |
| ms por empresa | 2,2 | 2,2 | 2,2 | 1,7 | 1,2 | 0,82 | 0,70 | 0,48 | 0,30 | 0,16 | 0,09 | 0,05 |

(Execução final de `--so-sonda`, 2026-12-07; três execuções anteriores deram os mesmos valores com diferença de até ~10%.)

Os valores batem com o bloco B da execução principal (n = 100: 135 ms; n = 1.000: 163 ms).

- **Até 61 empresas**: custo proporcional, ~2,1 ms por empresa (o TreeSHAP percorre as 189 árvores para cada empresa).
- **A partir de 62**: o tempo **salta para ~130 ms e quase para de crescer** (+~0,03 ms por empresa): o CatBoost pré-calcula a contribuição de **cada uma das 11.640 folhas** uma vez e depois só consulta a folha em que cada empresa cai.

**Confirmação no código-fonte** (catboost 1.2.8, `catboost/libs/fstr/shap_prepared_trees.cpp`, função `IsPrepareTreesCalcShapValues`). O parâmetro `shap_mode` de `get_feature_importance` tem três valores:
- `"Auto"` (padrão, o que usamos): pré-calcula **se a média de folhas por árvore for menor que o número de empresas da chamada**. No nosso modelo: 11.640 folhas ÷ 189 árvores = 61,6, e o código faz divisão inteira (61). Logo: até 61 empresas, sem pré-cálculo; a partir de 62, com pré-cálculo. Bate com a sonda (60 → 80).
- `"NoPreCalc"`: nunca pré-calcula.
- `"UsePreCalc"`: sempre pré-calcula.

A sonda força cada modo (chave `sonda_path.por_shap_mode` do JSON), ms por chamada:

| `shap_mode` | n = 20 | n = 61 | n = 62 | n = 1.000 |
|---|---|---|---|---|
| `Auto` (padrão) | 45 | 133 | 140 | 161 |
| `NoPreCalc` | 45 | 132 | 135 | **2.182** |
| `UsePreCalc` | **133** | 135 | 139 | 160 |

- Os valores SHAP são **idênticos** nos três modos (diferença máxima 0,0): o modo só muda o caminho do cálculo, não o resultado.
- O `Auto` escolhe sempre o mais barato (ou quase): sem pré-cálculo, 1.000 empresas custariam 2,2 s em vez de 0,16 s; com pré-cálculo forçado, 20 empresas custariam 133 ms em vez de 45.
- Perto do limiar os dois caminhos custam o mesmo (~130 ms em n = 61–62); a regra do CatBoost acerta o ponto de troca para este modelo.
- Consequência: o pré-cálculo **não fica guardado entre chamadas**. Um serviço que explica uma solicitação por vez paga ~4 ms; um lote noturno de 5.000 paga 0,05 ms por empresa.

Para o interventional completo a reta vale bem (a ≈ 188 ms, b ≈ 16,9 ms por empresa): o custo é dominado por empresa × referência. Com R pequeno aparece o mesmo salto do path entre n = 100 e 1.000.

### 4.3b Aquecimento do processador (observado uma vez; não se repetiu)

*Revisão de 2026-12-07: o efeito abaixo NÃO se reproduziu numa nova medição (ver o fim desta seção). Fica registrado como observação do estado da máquina naquele momento, não como propriedade do método. Saiu do relatório.*

Rodando a sonda sozinha num processo novo, ela saiu ~2× mais lenta em tudo (n = 1.000: 309 ms em vez de 158). Para testar, medimos os mesmos tamanhos 3 vezes seguidas no mesmo processo, alternando a ordem (n decrescente, crescente, decrescente):

| Rodada | n = 20 | n = 60 | n = 100 | n = 1.000 |
|---|---|---|---|---|
| 1ª (processo recém-iniciado) | 84 ms | 247 ms | 256 ms | 309 ms |
| 2ª | 74 ms | 179 ms | 145 ms | 158 ms |
| 3ª | 45 ms | 131 ms | 130 ms | 174 ms |

- A lentidão depende do **tempo desde o início do processo**, não do tamanho do lote: nos primeiros segundos de carga tudo custa ~2×, depois estabiliza.
- 1 chamada de aquecimento não basta. Por isso a sonda faz 10 s de carga contínua antes de medir.
- Causa provável: o processador sobe a frequência aos poucos (governor `powersave`, notebook). Hipótese, sem medição direta da frequência durante o teste.
- O script principal não foi afetado: o bloco B começa depois dos 3 processos do bloco A e da leitura dos dados, e os números dele batem com a 3ª rodada.
- Consequência prática: num servidor que acabou de subir, as primeiras explicações podem custar o dobro. É mais um motivo para o bloco A medir a 1ª explicação à parte.

**Tentativa de reprodução (2026-12-07).** O modo `--so-sonda` passou a medir 5 vezes n = 1.000 logo no início do processo e 5 vezes depois dos 10 s de carga (chave `sonda_path.efeito_aquecimento_n1000_ms` do JSON): antes 157, 162, 160, 145, 158 ms; depois 161, 159, 150, 161, 146 ms. **Sem diferença.** A tabela acima foi medida em 2026-12-06, logo depois de a máquina reiniciar; a hipótese mais provável é que o processador estivesse num estado de energia diferente. Conclusão: a lentidão inicial existe às vezes, mas não é sistemática; não sustenta uma afirmação no relatório. O aquecimento de 10 s continua na sonda como precaução.

### 4.4 Threads (n = 100 e 1.000)

| Método | n | 1 thread | 2 threads | 8 threads |
|---|---|---|---|---|
| path | 100 | 229 ms | 135 ms | **45 ms** |
| path | 1.000 | 270 ms | 163 ms | **53 ms** |
| interv. completo | 100 | 3,6 s | **2,1 s** | 6,7 s |
| interv. completo | 1.000 | 31,9 s | **17,1 s** | 66,0 s (CPU 524 s) |

- **Path**: paraleliza bem; 8 threads ≈ 3× mais rápido que 2.
- **Interventional**: 2 threads quase dobra a velocidade de 1, mas **8 threads deixa 3–4× mais lento**, com a CPU somada 8× o relógio (as 8 threads ocupadas sem render). Hipótese: disputa entre threads (sincronização fina ou acesso à memória) neste processador com a máquina já carregada; **não testamos em outra máquina**. Lição prática: mais threads não é sempre melhor; mede-se antes de escolher.
- A carga da máquina subiu para 10 (load average) no fim, por causa desse teste.

Repetição e threads não mudam os valores das explicações (verificado na Parte 4); aqui só o tempo muda.

### 4.5 Custo de avaliar × custo de explicar

| O que | Custo por caso |
|---|---|
| explicar (path, isolada) | 4 ms |
| avaliar a fidelidade (Parte 3: 3 operadores, 1.019 grupos, vizinhos) | **734 ms** (~180× explicar) |
| avaliar a estabilidade (Parte 4: 3 δ × 50 versões, os 2 métodos) | **~4,9 s** (~1.200×) |

Avaliar uma explicação custa duas a três ordens de grandeza mais que produzi-la. Por isso a avaliação roda numa amostra (200 casos), não em produção.

### 4.6 Custo × qualidade

| Configuração | ms/empresa isolada | ms/empresa (lote 1.000) | Qualidade |
|---|---|---|---|
| **path-dependent** | **4,0** | **0,16** | fidelidade 0,987 (marginal) / 0,902 (condicional); estabilidade (Spearman, δ = 5%) 0,986 |
| interv. R = 100 | 13,5 | 0,64 | vs. completo: Spearman 0,973, top-3 igual (Jaccard) 0,879; entre sementes 0,958 |
| interv. R = 500 | 15,1 | 1,03 | Spearman 0,989, Jaccard 0,947; entre sementes 0,986 |
| interv. R = 2.000 | 23,9 | 2,5 | Spearman 0,996, Jaccard 0,978; entre sementes 0,995 |
| interv. R = 12.600 | 93 | 17,1 | fidelidade 0,992 / 0,877; estabilidade 0,988 |

Leitura:
- **Dentro do interventional**: reduzir a referência de 12.600 para 2.000 corta o custo ~4× (isolada) a ~7× (lote) e muda o conjunto top-3 em **4% dos casos**; para 100, corta ~7–27× mas muda o top-3 em **24% dos casos** (16% a 35% conforme a semente), e a explicação passa a depender do sorteio. *(Revisão de 2026-12-07: antes estava "~2%" e "~12%", que eram 1 − Jaccard médio, não a fração de casos; a fração agora é calculada em `parte1_metodo.py`, chave `frac_casos_top3_diferente_media`.)*
- **Entre métodos**: o path entrega fidelidade e estabilidade equivalentes ao interventional completo (Partes 3 e 4) por **1/23** do custo isolado e **1/105** do custo em lote. É mais barato até que o interventional com R = 100, que é pior.
- Ressalva: "qualidade" aqui não é uma única medida. A fidelidade de cada método depende do operador (desenho cruzado da Parte 3), e a comparação por R é **contra o interventional completo**, não contra uma verdade.

## 5. O que a medição mede e o que não mede

Mede:
- tempo de relógio e de CPU nesta máquina, nestas condições, com mediana e faixa de 3 repetições;
- como o custo por empresa depende do tamanho do lote, do tamanho da referência e das threads;
- custo único (preparação) separado do custo por chamada.

Não mede:
- desempenho em outra máquina, outro sistema ou outra versão do CatBoost;
- latência de um serviço real (rede, serialização, fila, concorrência entre pedidos);
- o tempo de montar o Pool está medido à parte e **não** somado nas tabelas de 4.2;
- causa interna da lentidão com 8 threads (hipótese; os regimes do path, ao contrário, foram confirmados no código-fonte);
- preparação "fria" de verdade: os CSVs e o modelo podem estar no cache do sistema operacional desde as execuções anteriores (não limpamos o cache, o que exige root).

## 6. Limitações (a discutir no relatório)

1. **Máquina compartilhada e variável**: notebook com turbo, governor `powersave`, RAM quase cheia (swap 88% usado) e outros programas abertos. Observamos a mesma etapa da Parte 3 levar 109 s numa execução e 69 s em outra, mas **só o 69 s ficou registrado** (a execução de 109 s não teve a saída guardada); por isso esse exemplo não vai para o relatório. Dentro de uma execução, a faixa mín.–máx. das 3 repetições ficou em até 18% nas explicações (`parte5_lotes.csv`). Por isso: mediana de 3, faixa mín.–máx., carga registrada no início e no fim.
2. **Os números absolutos não transferem; as razões, provavelmente sim**: interventional ≫ path, avaliar ≫ explicar, o salto do path entre 60 e 80 empresas (depende do número de folhas do modelo, não da máquina).
3. **3 repetições** captam pouco da variação entre execuções em momentos diferentes (por exemplo, uma diferença entre execuções em dias diferentes, como o aquecimento de 4.3b, não aparece dentro de uma execução).
4. **O ajuste a + b·n engana para o path**; usamos a tabela por n e a sonda.
5. **Aquecimento do processador**: numa ocasião, os primeiros segundos de um processo saíram ~2× mais lentos; não se repetiu (4.3b). A sonda usa 10 s de carga por precaução, e o bloco B foi medido depois de outros blocos.
6. **Montar a entrada** (Pool) custa ~5 ms para 1 empresa, mais que a explicação path (4 ms); está fora das tabelas de 4.2.

## 7. Texto-base para o relatório (Parte 5)

> **Tempo.** Medido em [AMD Ryzen 7 5700U, 5,6 GB, Linux, Python 3.12.10, catboost 1.2.8, 2 threads], mediana de 3 repetições após 1 aquecimento. **Preparação** (uma vez, processo novo): 1,3 s, quase toda em importar bibliotecas; o modelo carrega em 2 ms e a referência (12.600 linhas) em 19 ms. **Explicação**: o custo por empresa depende de quantas vão juntas. O path-dependent custa 4 ms para uma empresa isolada e 0,16 ms por empresa num lote de 1.000: acima de 61 empresas por chamada o CatBoost pré-calcula todas as folhas (~130 ms por chamada, quase fixo), regra que conferimos no código-fonte e forçando cada modo (`shap_mode`), sem mudar os valores. O interventional com o treino completo custa 93 ms isolado e 17 ms por empresa em lote (14× a 105× o path, conforme o lote), porque percorre a referência para cada empresa e refaz esse trabalho a cada chamada. **Custo × qualidade**: reduzir a referência para 2.000 empresas corta o custo 4–7× e muda o top-3 em 4% dos casos; para 100, muda em 24% e passa a depender do sorteio. O path tem fidelidade e estabilidade equivalentes ao interventional completo por uma fração do custo. Avaliar a explicação (fidelidade, 734 ms por caso) custa ~180× produzi-la. **Limitação**: notebook compartilhado, com outros programas abertos; os números valem para esta máquina, as razões são o que se espera transferir. Mais threads não é sempre melhor: com 8 threads o interventional ficou 3–4× mais lento.

## 8. Perguntas prováveis na entrevista

- **Quanto custa explicar uma empresa?** Isolada, 4 ms (path) ou 93 ms (interventional completo). Em lote de 1.000, 0,16 ms ou 17 ms. A pergunta só tem resposta com o tamanho do lote.
- **Por que o path tem dois regimes?** No modo padrão (`shap_mode="Auto"`) o CatBoost pré-calcula as 11.640 folhas quando a chamada tem mais empresas que a média de folhas por árvore (61 no nosso modelo). Medi o efeito, achei a regra no código-fonte (`shap_prepared_trees.cpp`) e conferi forçando `NoPreCalc` e `UsePreCalc`: mesmos valores, tempos diferentes.
- **Por que o interventional é mais caro e não melhora na 2ª chamada?** Cada empresa é combinada com a referência inteira, e o CatBoost não guarda o processamento da referência entre chamadas.
- **Valeria usar R = 100?** É 7–27× mais barato, mas muda o top-3 em 24% dos casos e depende da semente; o path é mais barato e não tem esse problema.
- **Por que 8 threads ficou mais lento?** Observado: CPU 8× o relógio sem ganho. Hipótese: disputa entre threads; mediria em outra máquina antes de concluir.
- **O que custa mais, explicar ou avaliar?** Avaliar, 180× (fidelidade) a ~1.200× (estabilidade).
- **Os números valem em outra máquina?** Os absolutos não; as razões e os regimes devem valer.
- **Por que só 1 aquecimento no bloco B?** A lentidão inicial apareceu uma vez e não se repetiu (4.3b); além disso, o bloco B roda depois do bloco A e da leitura dos dados, e seus números batem com os da sonda após 10 s de carga.
- **Por que mediana de 3 e não média?** Uma repetição atrapalhada por outro programa puxa a média; a mediana resiste, e o mín.–máx. mostra a dispersão.

## 9. Pendências

- Nenhuma.

> **Revisão (2026-12-07, revisão final do conselho):** Reduzir a referência do interventional de 12.600 para 2.000 corta o custo 3,9× (n = 1), 3,3× (n = 10 e 100) e 6,9× (n = 1.000): a faixa correta é **3 a 7×**, não 4 a 7×. Acima de 61 empresas, a chamada do path custa ~120–160 ms até n = 1.000 (sonda: 120–161 ms), não ~130–160.

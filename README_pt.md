# Explicabilidade de um modelo de risco de crédito — Desafio 1 (CloudWalk × IMPA Tech)

**Autor:** Lucas Barcelos

*Versão em português. Versão principal, em inglês: [README.md](README.md).*

## Visão geral

Este projeto resolve o **Desafio 1 — Explicabilidade de risco de crédito** ([enunciado](01-explicabilidade/README.md)). Um classificador CatBoost já treinado (189 árvores) estima a chance de uma empresa atrasar mais de 30 dias em até 90 dias após um crédito. Os dados são inteiramente sintéticos.

Respondemos se uma explicação local representa bem o modelo, se ela é estável e quanto custa produzi-la:

- **Método:** TreeSHAP **path-dependent**, nativo do CatBoost, em **log-odds**. Para cada empresa, ele dá uma contribuição (phi) por variável, e base + soma dos phi = log-odds do modelo, com erro máximo de 3e-15. O modo **interventional** foi rodado só como **comparação**, como extensão opcional.
- **Entregas do enunciado:**

| Exigência | Onde está |
|---|---|
| Script executável, instruções e dependências fixadas | [`solucao/`](solucao/) e esta página; nenhuma dependência além de `pyproject.toml` / `uv.lock` |
| Relatório de até 2 páginas: 3 explicações, fidelidade, estabilidade, tempos e crítica | [`relatorio/relatorio_pt.pdf`](relatorio/relatorio_pt.pdf) (fonte em [`relatorio/relatorio_pt.md`](relatorio/relatorio_pt.md)); versão principal em inglês: [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf) |
| Sementes, ids escolhidos, parâmetros e comandos | seções [Como executar](#como-executar) e [Reprodutibilidade](#reprodutibilidade) abaixo |

- **Resultados principais** (detalhes e ressalvas no relatório):

| Tarefa | Resultado |
|---|---|
| 1. Método e escala | path-dependent em log-odds. Os dois modos empatam em qualidade; o interventional custa de 14 a 105 vezes mais |
| 2. Três casos (teste) | baixo **S0007173** (6,4%), intermediário **S0016371** (18,0%), alto **S0005455** (53,5%) |
| 3. Fidelidade | correlação mediana 0,987 com remoção marginal e 0,902 com vizinhos; controle embaralhado: 0,25 |
| 4. Estabilidade | perturbações de 5%: Spearman mediano 0,986, nenhum sinal invertido, 0,1% de mudanças problemáticas |
| 5. Tempo | 0,8 s de preparação; 4,0 ms por empresa isolada; 0,16 ms por empresa em lote de 1.000 |
| 6. Crítica e melhoria | 7,6% da atribuição vai para variáveis fora da fórmula do alvo; melhoria proposta: explicar por grupos de variáveis e testar com leigos |

## Arquitetura

Um módulo compartilhado concentra o acesso ao modelo e os blocos de cálculo. Cada tarefa do enunciado é um script independente, que grava seus resultados em `resultados/`.

```mermaid
flowchart LR
    subgraph Entregue["Material entregue (01-explicabilidade/)"]
        M[modelo/catboost.cbm]
        D[dados/treino, validacao, teste.csv<br/>dados/features.json]
    end
    E["solucao/explicadores.py<br/>carga, Pools, SHAP path e interventional,<br/>remoção de variáveis, plausibilidade,<br/>perturbações, medidas de comparação"]
    M --> E
    D --> E
    E --> DEMO[demo.py<br/>demonstração]
    RT[rodar_tudo.py] -. executa em ordem .-> P1
    E --> P1[parte1_metodo.py]
    E --> P2[parte2_casos.py]
    P2 -- escolha dos 3 casos --> P3[parte3_fidelidade.py]
    P2 --> P4[parte4_estabilidade.py]
    P2 --> P5[parte5_tempo.py]
    P2 --> P6[parte6_critica.py]
    E --> P3 & P4 & P5 & P6
    P1 & P3 & P4 -- JSON --> P5
    P1 & P2 & P3 & P4 & P5 & P6 --> R[(resultados/<br/>JSON, CSV, figuras,<br/>saídas de terminal)]
    R --> A[anotações/<br/>análise por parte]
    A --> REL[relatorio/<br/>relatório EN e PT, .md e .pdf]
```

| Arquivo | Papel |
|---|---|
| `solucao/explicadores.py` | módulo compartilhado: caminhos, semente, parâmetros do SHAP, carga do modelo e dos dados, path e interventional, operadores de remoção (marginal e vizinhos), regras de plausibilidade, perturbação e medidas (Spearman, Jaccard, sinais) |
| `solucao/demo.py` | demonstração ponta a ponta para qualquer id |
| `solucao/rodar_tudo.py` | roda as Partes 1 a 6 na ordem, com um log por parte |
| `solucao/parte1_metodo.py` … `parte6_critica.py` | uma tarefa do enunciado cada; o cabeçalho de cada arquivo descreve o desenho, as escolhas e o comando |
| `resultados/` | tudo o que os scripts produzem (veja [Saídas](#saídas-e-rastreabilidade)) |
| `anotações/parteN_*.md` | análise de cada parte: o que o enunciado exige, decisões, números com origem e revisões datadas |
| `relatorio/` | relatório em inglês (`relatorio.md`/`.pdf`, versão principal) e em português (`relatorio_pt.md`/`.pdf`), e o conversor `md2tex.py` |
| `01-explicabilidade/`, `docs/`, `README_PACOTE.md`, `MANIFESTO.json` | material original, sem alterações. O README original do pacote foi renomeado para `README_PACOTE.md`; o SHA-256 dele continua igual ao registrado em `MANIFESTO.json` |

## Como executar

### Preparação

Requisitos: CPU e Python **3.12** (testado em Linux). Não há GPU, chave de API nem **variável de ambiente** necessária. A solução **não acrescenta bibliotecas** às do material entregue.

**Bibliotecas usadas**, com versões fixadas em `pyproject.toml` / `uv.lock`:

| Biblioteca | Versão | Uso |
|---|---|---|
| catboost | 1.2.8 | modelo e TreeSHAP nativo (`get_feature_importance(type="ShapValues")`) |
| numpy | 2.2.6 | cálculos |
| pandas | 2.2.3 | tabelas e leitura dos CSVs |
| scipy | 1.15.3 | correlação de Spearman (`scipy.stats.spearmanr`) |
| matplotlib | 3.10.3 | figuras |

O `pyproject.toml` também traz scikit-learn e psutil, usados pelos scripts originais do pacote.

**Opção A — com uv (recomendada; reproduz exatamente as versões do `uv.lock`).** Todos os comandos são executados **na raiz do pacote** (a pasta deste README):

```bash
python3 -m pip install --user uv        # instala o uv (ou: https://docs.astral.sh/uv/getting-started/installation/)
uv sync --frozen                        # cria .venv com Python 3.12 e as versões fixadas
uv run --frozen python -m unittest discover -s 01-explicabilidade -p 'test_*.py' -v   # opcional: integridade do material
```

**Opção B — sem uv (pip num ambiente virtual com Python 3.12):**

```bash
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install catboost==1.2.8 numpy==2.2.6 pandas==2.2.3 scipy==1.15.3 matplotlib==3.10.3
```

Na opção B, troque `uv run --frozen python` por `python` em todos os comandos abaixo.

### Demonstração (segundos)

Para ver o fluxo principal de ponta a ponta, use `demo.py`. Ele carrega o modelo, prevê o risco, calcula o TreeSHAP, confere que base + soma dos phi = log-odds e mostra os 5 fatores principais e os tempos:

```bash
uv run --frozen python solucao/demo.py                                  # os 3 casos do relatório
uv run --frozen python solucao/demo.py --id S0005455                    # um id do teste
uv run --frozen python solucao/demo.py --conjunto validacao --id <id>   # outro conjunto
```

Saída esperada, resumida, para o caso alto:

```text
S0005455: risco previsto 53.5% (log-odds +0.14); base -1.37 (20%); base + soma dos phi confere (erro 4e-16)
  atrasos_12m                = 1            phi +0.41 ↑
  variacao_receita_3m        = -0.1445      phi +0.34 ↑
  margem_liquida             = 0.1159       phi +0.23 ↑
  despesas_fixas_mensais     = 1_764        phi +0.17 ↑
  receita_mensal             = 9_146        phi +0.16 ↑
  demais 14                                 phi +0.20
  rótulo observado: 0 (um desfecho; não é a probabilidade da empresa)
```

### Fluxo completo: um comando (~32 min nesta máquina)

```bash
uv run --frozen python solucao/rodar_tudo.py
```

Roda as Partes 1 a 6 na ordem certa, grava o log de cada uma em `resultados/parteN_saida_terminal.txt`, mostra o tempo de cada parte e para no primeiro erro. Para rodar só algumas partes: `--partes 2 6`.

A ordem importa: as Partes 3 a 6 reutilizam a escolha de casos da Parte 2, e a Parte 5 lê os resultados das Partes 1, 3 e 4. Equivalente, parte por parte:

```bash
uv run --frozen python solucao/parte1_metodo.py        > resultados/parte1_saida_terminal.txt  2>&1   # ~30 s
uv run --frozen python solucao/parte2_casos.py         > resultados/parte2_saida_terminal.txt  2>&1   # ~5 s
uv run --frozen python solucao/parte3_fidelidade.py    > resultados/parte3_saida_terminal.txt  2>&1   # ~5 min
uv run --frozen python solucao/parte4_estabilidade.py  > resultados/parte4_saida_terminal.txt  2>&1   # ~17 min
uv run --frozen python solucao/parte5_tempo.py         > resultados/parte5_saida_terminal.txt  2>&1   # ~9 min
uv run --frozen python solucao/parte6_critica.py       > resultados/parte6_saida_terminal.txt  2>&1   # segundos
```

Modos extras da Parte 5:

```bash
uv run --frozen python solucao/parte5_tempo.py --so-sonda    # ~25 s: só a sonda do path (regimes, shap_mode, aquecimento)
uv run --frozen python solucao/parte5_tempo.py --so-figura   # só redesenha a figura com os resultados salvos
```

Os scripts usam no máximo ~360 MB de RAM. Em máquinas com pouca memória livre (Linux com systemd), cada comando pode ser prefixado com `systemd-run --user --scope -p MemoryMax=1500M`. Foi assim que as Partes 4 e 5 foram executadas. O teto só evita que o sistema encerre outro programa.

### Regenerar o PDF do relatório (opcional)

Requer `xelatex` (TeX Live ou TinyTeX). Não é necessário para a análise:

```bash
cd relatorio
python3 md2tex.py relatorio_pt.md relatorio_pt.tex && xelatex relatorio_pt.tex   # português
python3 md2tex.py relatorio.md relatorio.tex && xelatex relatorio.tex            # inglês (versão principal)
```

## Reprodutibilidade

**Determinismo.** O TreeSHAP é determinístico: repetições e 1, 2 ou 8 threads dão valores idênticos (Parte 4). Todas as amostragens usam sementes fixas, então explicações, fidelidade e estabilidade se reproduzem exatamente. Só os **tempos** variam com a máquina e a carga.

**Ambiente das medições:**

| Item | Valor |
|---|---|
| Sistema | Linux 7.0.0-44, x86_64, glibc 2.39 |
| Processador | AMD Ryzen 7 5700U, notebook (8 núcleos / 16 threads), com outros programas abertos |
| Memória | 5,6 GB de RAM e 4 GB de swap |
| Software | Python 3.12.10, catboost 1.2.8, numpy 2.2.6, pandas 2.2.3 |
| Threads | `thread_count = 2` em todas as chamadas, igual a `predizer.py`; a Parte 5 também mede 1 e 8 |

**Uso dos dados**, como pede o enunciado:

| Conjunto | Uso |
|---|---|
| treino (12.600) | referência do interventional; amostras de remoção (Parte 3); vizinhos do operador condicional; desvios-padrão das perturbações; correlações da Parte 6; lotes da sonda de tempo |
| validação (2.700) | todas as escolhas de parâmetros (R, M, número de subconjuntos, k), conferências da Parte 4 e lotes de tempo da Parte 5 |
| teste (2.700) | os 3 casos, a calibração e a avaliação final: 200 casos sorteados nas Partes 3 e 4, o teste inteiro na Parte 6 |

Na Parte 3, os operadores "marginal sem impossíveis" e "condicional", e a medida do top-5 sem cancelamento, foram acrescentados **depois** de ver o teste; o k dos vizinhos foi escolhido na validação. Isso está declarado no relatório e detalhado em `anotações/parte3_fidelidade.md`.

**Sementes, ids e parâmetros.** Semente base: **`20261117`**, a mesma do material entregue, definida em `solucao/explicadores.py`. As demais derivam dela.

| Parte | Amostras e sementes | Parâmetros declarados |
|---|---|---|
| 1. Método | 100 casos: `validacao.sample(100, random_state=20261117)` (ids em `parte1_metodo.json`); referências com sementes 20261117, 20261118, 20261119 | SHAP: `type="ShapValues"`, `model_output="Raw"` (log-odds), `shap_calc_type="Regular"`, `thread_count=2`; R ∈ {100, 500, 2.000}; referência do interventional: treino completo (12.600) |
| 2. Casos | empresa mais próxima dos percentis 10, 50 e 90 do risco previsto no teste; desempate pelo menor id; critério sem rótulo | **baixo S0007173**, **intermediário S0016371**, **alto S0005455**; 5 fatores por caso; calibração em 10 decis e janela centrada de 270 empresas |
| 3. Fidelidade | 200 casos: `teste.sample(200, random_state=20261117)` (os mesmos na Parte 4); validação com sementes +7 e +8 | M = 4.000 (de {200, 1.000, 4.000}); 100 subconjuntos de tamanho uniforme entre 1 e 19; k = 100 vizinhos (de {10, 30, 100, 300}); 20 embaralhamentos; 50 conjuntos aleatórios para o top-5; regras de plausibilidade: 4 do dicionário + 1 do gerador (`explicadores.violacoes`) |
| 4. Estabilidade | mesmos 200 casos + os 3 casos; validação com semente +9 | δ ∈ {1%, 5% (principal), 10%}; 50 perturbações por caso; monetárias e meses ×(1+e); frações + e·DP do treino; e ~ U(−δ, δ); fixos: setor, canal, prazo, atrasos e consultas; limiares: empate 0,05, previsão igual \|Δs\| < 0,05, previsão mudou \|Δs\| > 0,20, sinal relevante \|phi\| > 0,10 |
| 5. Tempo | lotes: `validacao.sample(1000, random_state=20261117)` (prefixos); n = 1 são os 3 casos; sonda: `treino.sample(5000, random_state=20261117)` | lotes {1, 10, 100, 1.000}; R ∈ {100, 500, 2.000, 12.600}; 1 aquecimento + 3 repetições (mediana, mín., máx.); 3 processos novos para a preparação; threads {1, 2, 8}; relógio `time.perf_counter` |
| 6. Crítica | teste inteiro e os mesmos 200 casos | 7 variáveis fora da fórmula do alvo: despesas, ticket, setor, % cartão, prazo, canal e consultas (`gerar_dados.py`, usado só como checagem) |

## Saídas e rastreabilidade

Cada script grava os números em JSON/CSV e o log do terminal em `parteN_saida_terminal.txt`. Cada número do relatório pode ser rastreado até um desses arquivos: a anotação da parte correspondente indica a chave de origem.

| Parte | Arquivos em `resultados/` | Figuras em `resultados/figuras/` |
|---|---|---|
| 1 | `parte1_metodo.json` | — |
| 2 | `parte2_casos.json`, `parte2_tabela_casos.csv`, `parte2_calibracao.csv` | `parte2_cascata_p{10,50,90}.png`, `parte2_calibracao.png` |
| 3 | `parte3_fidelidade.json`, `parte3_por_caso.csv`; `*_execucao1_M1000.*` guarda a 1ª execução, anterior à correção da escolha de M | `parte3_dispersao_casos.png`, `parte3_distribuicao_correlacao.png` |
| 4 | `parte4_estabilidade.json`, `parte4_por_perturbacao.csv` (uma linha por perturbação × método), `parte4_por_caso.csv` | `parte4_curvas_delta.png`, `parte4_mudanca_previsao_vs_explicacao.png` |
| 5 | `parte5_tempo.json`, `parte5_lotes.csv`, `parte5_threads.csv`, `parte5_sonda_path.csv`, `parte5_sonda_saida_terminal.txt` | `parte5_tempo.png` |
| 6 | `parte6_critica.json` | — |

## Limitações e simplificações declaradas

- **Dados sintéticos:** os resultados valem para este modelo, não para crédito real.
- **Tempos:** foram medidos num notebook com outros programas abertos. Os valores absolutos valem só para esta máquina.
- **Teste com leigos:** as explicações não foram testadas com leigos, por falta de tempo e estrutura; é a melhoria proposta (seção 6 do relatório).
- **Extensões opcionais:** a comparação com o interventional, os vários tamanhos de referência e os operadores de remoção extras vão além do escopo mínimo do enunciado. O relatório se apoia no path-dependent.

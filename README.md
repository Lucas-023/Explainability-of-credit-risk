# Explainability of a credit-risk model — Challenge 1 (CloudWalk × IMPA Tech)

**Author:** Lucas Barcelos

*Main version, in English. Portuguese version: [README_pt.md](README_pt.md).*

## Overview

This project solves **Challenge 1 — Credit-risk explainability** ([statement, in Portuguese](01-explicabilidade/README.md)). A pre-trained CatBoost classifier (189 trees) estimates the chance that a company is more than 30 days late within 90 days after receiving credit. The data is fully synthetic.

We answer whether a local explanation represents the model well, whether it is stable, and how much it costs to produce:

- **Method:** CatBoost's native **path-dependent** TreeSHAP, in **log-odds**. For each company it gives one contribution (phi) per feature, and base + sum of phi = model log-odds, with a max error of 3e-15. The **interventional** mode was run only as a **comparison**, as an optional extension.
- **Challenge deliverables:**

| Requirement | Where |
|---|---|
| Executable script, instructions and pinned dependencies | [`solucao/`](solucao/) and this page; no dependencies beyond `pyproject.toml` / `uv.lock` |
| Report of up to 2 pages: 3 explanations, fidelity, stability, runtime and critique | [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf) (source: [`relatorio/relatorio.md`](relatorio/relatorio.md)); Portuguese: [`relatorio/relatorio_pt.pdf`](relatorio/relatorio_pt.pdf) |
| Seeds, chosen ids, parameters and commands | sections [How to run](#how-to-run) and [Reproducibility](#reproducibility) below |

- **Main results** (details and caveats in the report):

| Task | Result |
|---|---|
| 1. Method and scale | path-dependent in log-odds. Both modes tie on quality; the interventional costs 14 to 105 times more |
| 2. Three cases (test set) | low **S0007173** (6.4%), intermediate **S0016371** (18.0%), high **S0005455** (53.5%) |
| 3. Fidelity | median correlation 0.987 with marginal removal and 0.902 with neighbors; shuffled control: 0.25 |
| 4. Stability | 5% perturbations: median Spearman 0.986, no sign flips, 0.1% problematic changes |
| 5. Runtime | 0.8 s setup; 4.0 ms per company alone; 0.16 ms per company in a batch of 1,000 |
| 6. Critique and improvement | 7.6% of the attribution goes to features absent from the target formula; proposed improvement: explain by feature groups and test with lay users |

**Language note:** the code, its console output, the per-part notes in `anotações/` and the folder names are in Portuguese. The report and this README exist in both languages.

## Architecture

A shared module concentrates model access and the computation building blocks. Each task of the challenge is an independent script that writes its results to `resultados/`.

```mermaid
flowchart LR
    subgraph Given["Provided material (01-explicabilidade/)"]
        M[modelo/catboost.cbm]
        D[dados/treino, validacao, teste.csv<br/>dados/features.json]
    end
    E["solucao/explicadores.py<br/>loading, Pools, path and interventional SHAP,<br/>feature removal, plausibility rules,<br/>perturbations, comparison measures"]
    M --> E
    D --> E
    E --> DEMO[demo.py<br/>demonstration]
    RT[rodar_tudo.py] -. runs in order .-> P1
    E --> P1[parte1_metodo.py]
    E --> P2[parte2_casos.py]
    P2 -- choice of the 3 cases --> P3[parte3_fidelidade.py]
    P2 --> P4[parte4_estabilidade.py]
    P2 --> P5[parte5_tempo.py]
    P2 --> P6[parte6_critica.py]
    E --> P3 & P4 & P5 & P6
    P1 & P3 & P4 -- JSON --> P5
    P1 & P2 & P3 & P4 & P5 & P6 --> R[(resultados/<br/>JSON, CSV, figures,<br/>console logs)]
    R --> A[anotações/<br/>analysis per part]
    A --> REL[relatorio/<br/>report EN and PT, .md and .pdf]
```

| File | Role |
|---|---|
| `solucao/explicadores.py` | shared module: paths, seed, SHAP parameters, model and data loading, path and interventional SHAP, removal operators (marginal and neighbors), plausibility rules, perturbation and measures (Spearman, Jaccard, signs) |
| `solucao/demo.py` | end-to-end demonstration for any id |
| `solucao/rodar_tudo.py` | runs Parts 1 to 6 in order, with one log per part |
| `solucao/parte1_metodo.py` … `parte6_critica.py` | one challenge task each; each file's header describes the design, the choices and the command |
| `resultados/` | everything the scripts produce (see [Outputs](#outputs-and-traceability)) |
| `anotações/parteN_*.md` | analysis of each part: what the challenge requires, decisions, numbers with their source and dated revisions |
| `relatorio/` | report in English (`relatorio.md`/`.pdf`, main version) and in Portuguese (`relatorio_pt.md`/`.pdf`), and the converter `md2tex.py` |
| `01-explicabilidade/`, `docs/`, `README_PACOTE.md`, `MANIFESTO.json` | original material, unchanged. The package's original README was renamed to `README_PACOTE.md`; its SHA-256 still matches the one in `MANIFESTO.json` |

## How to run

### Setup

Requirements: CPU and Python **3.12** (tested on Linux). No GPU, API key or **environment variable** is needed. The solution **adds no libraries** to those of the provided material.

**Libraries used**, with versions pinned in `pyproject.toml` / `uv.lock`:

| Library | Version | Use |
|---|---|---|
| catboost | 1.2.8 | model and native TreeSHAP (`get_feature_importance(type="ShapValues")`) |
| numpy | 2.2.6 | computation |
| pandas | 2.2.3 | tables and CSV reading |
| scipy | 1.15.3 | Spearman correlation (`scipy.stats.spearmanr`) |
| matplotlib | 3.10.3 | figures |

`pyproject.toml` also lists scikit-learn and psutil, used by the package's original scripts.

**Option A — with uv (recommended; reproduces the exact versions in `uv.lock`).** All commands run **from the package root** (the folder of this README):

```bash
python3 -m pip install --user uv        # installs uv (or: https://docs.astral.sh/uv/getting-started/installation/)
uv sync --frozen                        # creates .venv with Python 3.12 and the pinned versions
uv run --frozen python -m unittest discover -s 01-explicabilidade -p 'test_*.py' -v   # optional: integrity of the material
```

**Option B — without uv (pip in a Python 3.12 virtual environment):**

```bash
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install catboost==1.2.8 numpy==2.2.6 pandas==2.2.3 scipy==1.15.3 matplotlib==3.10.3
```

With option B, replace `uv run --frozen python` with `python` in all commands below.

### Demo (seconds)

To see the main flow end to end, use `demo.py`. It loads the model, predicts the risk, computes TreeSHAP, checks that base + sum of phi = log-odds, and prints the top-5 factors and the timings:

```bash
uv run --frozen python solucao/demo.py                                  # the 3 cases of the report
uv run --frozen python solucao/demo.py --id S0005455                    # one test-set id
uv run --frozen python solucao/demo.py --conjunto validacao --id <id>   # another split
```

Expected output, abridged, for the high case (the script prints in Portuguese):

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

### Full pipeline: one command (~32 min on this machine)

```bash
uv run --frozen python solucao/rodar_tudo.py
```

It runs Parts 1 to 6 in the right order, writes each part's log to `resultados/parteN_saida_terminal.txt`, prints each part's time and stops at the first error. To run only some parts: `--partes 2 6`.

Order matters: Parts 3 to 6 reuse the case selection of Part 2, and Part 5 reads the results of Parts 1, 3 and 4. Equivalent, part by part:

```bash
uv run --frozen python solucao/parte1_metodo.py        > resultados/parte1_saida_terminal.txt  2>&1   # ~30 s
uv run --frozen python solucao/parte2_casos.py         > resultados/parte2_saida_terminal.txt  2>&1   # ~5 s
uv run --frozen python solucao/parte3_fidelidade.py    > resultados/parte3_saida_terminal.txt  2>&1   # ~5 min
uv run --frozen python solucao/parte4_estabilidade.py  > resultados/parte4_saida_terminal.txt  2>&1   # ~17 min
uv run --frozen python solucao/parte5_tempo.py         > resultados/parte5_saida_terminal.txt  2>&1   # ~9 min
uv run --frozen python solucao/parte6_critica.py       > resultados/parte6_saida_terminal.txt  2>&1   # seconds
```

Extra modes of Part 5:

```bash
uv run --frozen python solucao/parte5_tempo.py --so-sonda    # ~25 s: only the path-dependent probe (regimes, shap_mode, warm-up)
uv run --frozen python solucao/parte5_tempo.py --so-figura   # only redraws the figure from saved results
```

The scripts use at most ~360 MB of RAM. On machines with little free memory (Linux with systemd), each command can be prefixed with `systemd-run --user --scope -p MemoryMax=1500M`. Parts 4 and 5 were run that way. The cap only keeps the system from killing another program.

### Rebuild the report PDFs (optional)

Requires `xelatex` (TeX Live or TinyTeX). Not needed for the analysis:

```bash
cd relatorio
python3 md2tex.py relatorio.md relatorio.tex && xelatex relatorio.tex            # English (main)
python3 md2tex.py relatorio_pt.md relatorio_pt.tex && xelatex relatorio_pt.tex   # Portuguese
```

## Reproducibility

**Determinism.** TreeSHAP is deterministic: repetitions and 1, 2 or 8 threads give identical values (Part 4). All sampling uses fixed seeds, so explanations, fidelity and stability reproduce exactly. Only the **runtimes** vary with the machine and its load.

**Measurement environment:**

| Item | Value |
|---|---|
| System | Linux 7.0.0-44, x86_64, glibc 2.39 |
| CPU | AMD Ryzen 7 5700U, laptop (8 cores / 16 threads), with other programs open |
| Memory | 5.6 GB RAM and 4 GB swap |
| Software | Python 3.12.10, catboost 1.2.8, numpy 2.2.6, pandas 2.2.3 |
| Threads | `thread_count = 2` in every call, as in `predizer.py`; Part 5 also measures 1 and 8 |

**Data use**, as the challenge requires:

| Split | Use |
|---|---|
| training (12,600) | interventional reference; removal samples (Part 3); neighbors of the conditional operator; standard deviations for perturbations; correlations in Part 6; batches of the runtime probe |
| validation (2,700) | every parameter choice (R, M, number of subsets, k), Part 4 checks and Part 5 runtime batches |
| test (2,700) | the 3 cases, calibration and the final evaluation: 200 sampled cases in Parts 3 and 4, the full test set in Part 6 |

In Part 3, the "marginal without impossible" and "conditional" operators, and the top-5 measure without cancellation, were added **after** seeing the test set; the number of neighbors k was chosen on validation. This is stated in the report and detailed in `anotações/parte3_fidelidade.md`.

**Seeds, ids and parameters.** Base seed: **`20261117`**, the same as the provided material, defined in `solucao/explicadores.py`. All others derive from it.

| Part | Samples and seeds | Declared parameters |
|---|---|---|
| 1. Method | 100 cases: `validacao.sample(100, random_state=20261117)` (ids in `parte1_metodo.json`); references with seeds 20261117, 20261118, 20261119 | SHAP: `type="ShapValues"`, `model_output="Raw"` (log-odds), `shap_calc_type="Regular"`, `thread_count=2`; R ∈ {100, 500, 2,000}; interventional reference: full training set (12,600) |
| 2. Cases | company closest to the 10th, 50th and 90th percentiles of predicted risk on the test set; tie-break by smallest id; criterion does not use the label | **low S0007173**, **intermediate S0016371**, **high S0005455**; 5 factors per case; calibration over 10 deciles and a centered window of 270 companies |
| 3. Fidelity | 200 cases: `teste.sample(200, random_state=20261117)` (the same in Part 4); validation with seeds +7 and +8 | M = 4,000 (from {200, 1,000, 4,000}); 100 subsets of size uniform in 1–19; k = 100 neighbors (from {10, 30, 100, 300}); 20 shuffles; 50 random sets for the top-5; plausibility rules: 4 from the data dictionary + 1 from the generator (`explicadores.violacoes`) |
| 4. Stability | same 200 cases + the 3 cases; validation with seed +9 | δ ∈ {1%, 5% (main), 10%}; 50 perturbations per case; monetary values and months ×(1+e); fractions + e·training SD; e ~ U(−δ, δ); fixed: sector, channel, term, delays and credit inquiries; thresholds: tie 0.05, same prediction \|Δs\| < 0.05, prediction changed \|Δs\| > 0.20, relevant sign \|phi\| > 0.10 |
| 5. Runtime | batches: `validacao.sample(1000, random_state=20261117)` (prefixes); n = 1 are the 3 cases; probe: `treino.sample(5000, random_state=20261117)` | batches {1, 10, 100, 1,000}; R ∈ {100, 500, 2,000, 12,600}; 1 warm-up + 3 repetitions (median, min, max); 3 fresh processes for setup; threads {1, 2, 8}; clock `time.perf_counter` |
| 6. Critique | full test set and the same 200 cases | 7 features absent from the target formula: expenses, ticket, sector, % card sales, term, channel and credit inquiries (`gerar_dados.py`, used only as a check) |

## Outputs and traceability

Each script writes its numbers to JSON/CSV and its console log to `parteN_saida_terminal.txt`. Every number in the report can be traced to one of these files: the note of the corresponding part gives the source key.

| Part | Files in `resultados/` | Figures in `resultados/figuras/` |
|---|---|---|
| 1 | `parte1_metodo.json` | — |
| 2 | `parte2_casos.json`, `parte2_tabela_casos.csv`, `parte2_calibracao.csv` | `parte2_cascata_p{10,50,90}.png`, `parte2_calibracao.png` |
| 3 | `parte3_fidelidade.json`, `parte3_por_caso.csv`; `*_execucao1_M1000.*` keeps the 1st run, before the correction of the choice of M | `parte3_dispersao_casos.png`, `parte3_distribuicao_correlacao.png` |
| 4 | `parte4_estabilidade.json`, `parte4_por_perturbacao.csv` (one row per perturbation × method), `parte4_por_caso.csv` | `parte4_curvas_delta.png`, `parte4_mudanca_previsao_vs_explicacao.png` |
| 5 | `parte5_tempo.json`, `parte5_lotes.csv`, `parte5_threads.csv`, `parte5_sonda_path.csv`, `parte5_sonda_saida_terminal.txt` | `parte5_tempo.png` |
| 6 | `parte6_critica.json` | — |

## Declared limitations and simplifications

- **Synthetic data:** the results hold for this model, not for real credit.
- **Runtimes:** measured on a laptop with other programs open. Absolute values hold only for this machine.
- **Lay-user testing:** the explanations were not tested with lay users, for lack of time and structure; this is the proposed improvement (report, section 6).
- **Optional extensions:** the comparison with the interventional mode, the several reference sizes and the extra removal operators go beyond the challenge's minimum scope. The report relies on the path-dependent method.

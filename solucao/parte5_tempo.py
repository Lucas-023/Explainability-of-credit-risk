"""Parte 5 — tempo de execução.

Bloco A (preparação, custo único): 3 processos NOVOS medem, cada um do zero, importar as
bibliotecas, carregar o modelo, ler os CSVs, montar as referências e a 1ª explicação (fria).
Bloco B (explicação por caso): path-dependent e interventional com R = 100, 500, 2.000 e
12.600 (treino completo), em lotes de n = 1 (os 3 casos da Parte 2), 10, 100 e 1.000
(empresas da validação). Para cada configuração: 1 aquecimento descartado + 3 repetições.
Ajuste tempo(n) = a + b·n: a = custo fixo por chamada, b = custo por empresa a mais.
Base de comparação: só prever (sem explicar), nos mesmos lotes.
Bloco C (threads): 1, 2 e 8 threads, n = 100 e 1.000, path e interventional completo.
Bloco C2 (sonda do path): só o path, n = 20 a 5.000, para achar onde o custo muda de regime.
         Lotes do TREINO (5.000 não cabe na validação; o tempo não depende do conteúdo da empresa).
Bloco D (custo × qualidade): junta os tempos com a qualidade já medida nas Partes 1, 3 e 4.

Achado (ver anotações/parte5_tempo.md): o path-dependent NÃO segue a + b·n. No modo padrão
(shap_mode="Auto") o CatBoost pré-calcula o SHAP de todas as 11.640 folhas quando o número de
empresas da chamada passa da média de folhas por árvore (11.640 // 189 = 61; código-fonte 1.2.8,
catboost/libs/fstr/shap_prepared_trees.cpp, IsPrepareTreesCalcShapValues). Até 61 empresas: ~2 ms
cada; acima: ~130 ms por chamada + ~0,03 ms por empresa. A sonda confere isso forçando
shap_mode = "NoPreCalc" e "UsePreCalc" (mesmos valores, tempos diferentes). O ajuste a + b·n fica
salvo, mas só descreve bem o interventional com o treino completo.

Uso (na raiz do pacote), com teto de memória:
    systemd-run --user --scope -p MemoryMax=1500M uv run --frozen python solucao/parte5_tempo.py
Só redesenhar a figura (lê os resultados salvos):
    uv run --frozen python solucao/parte5_tempo.py --so-figura
Só refazer a sonda do path (~10 s; grava o CSV e atualiza a chave "sonda_path" do JSON):
    uv run --frozen python solucao/parte5_tempo.py --so-sonda
"""

from __future__ import annotations

import time

T0_PROCESSO = time.perf_counter()  # antes de qualquer import pesado (usado no modo --preparacao)

import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

# ---- Escolhas declaradas ANTES de rodar --------------------------------------
TAMANHOS_LOTE = [1, 10, 100, 1000]
TAMANHOS_R = [100, 500, 2000, None]   # None = treino completo (12.600)
N_AQUECIMENTO = 1
N_REPETICOES = 3
N_PROCESSOS_PREPARACAO = 3
THREADS_SENSIBILIDADE = [1, 2, 8]
LOTES_SENSIBILIDADE = [100, 1000]
TAMANHOS_SONDA_PATH = [20, 40, 60, 80, 100, 150, 200, 300, 500, 1000, 2000, 5000]
AQUECIMENTO_SONDA_S = 10   # carga contínua antes da sonda: num processo novo o notebook roda ~2x mais
                           # devagar nos primeiros segundos (observado; 1 chamada de aquecimento não basta)
# -----------------------------------------------------------------------------

AQUI = Path(__file__).resolve().parent


def _ler(caminho: str) -> str | None:
    try:
        return Path(caminho).read_text().strip()
    except OSError:
        return None


def ambiente() -> dict:
    """Versões, CPU, memória, energia e carga da máquina no momento."""
    import catboost
    import numpy as np
    import pandas as pd

    cpu = None
    for linha in (_ler("/proc/cpuinfo") or "").splitlines():
        if linha.startswith("model name"):
            cpu = linha.split(":", 1)[1].strip()
            break
    mem = {}
    for linha in (_ler("/proc/meminfo") or "").splitlines():
        chave, _, valor = linha.partition(":")
        if chave in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            mem[chave] = round(int(valor.split()[0]) / 1024**2, 2)  # GB
    tomada = None
    for p in Path("/sys/class/power_supply").glob("*"):
        if _ler(str(p / "type")) == "Mains":
            tomada = _ler(str(p / "online")) == "1"
    return {
        "python": platform.python_version(),
        "catboost": catboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "plataforma": platform.platform(),
        "cpu": cpu,
        "nucleos_logicos": os.cpu_count(),
        "memoria_gb": mem,
        "governor_cpu": _ler("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "perfil_energia": _ler("/sys/firmware/acpi/platform_profile"),
        "na_tomada": tomada,
        "carga_media_1_5_15min": [round(x, 2) for x in os.getloadavg()],
    }


def pico_memoria_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KB


# ---------------------------------------------------------------------------
# Bloco A — preparação num processo novo (este mesmo arquivo, com --preparacao)
# ---------------------------------------------------------------------------

def modo_preparacao() -> None:
    """Roda num processo recém-criado e imprime um JSON com os tempos de cada etapa."""
    t = {}
    marca = T0_PROCESSO

    def passo(nome):
        nonlocal marca
        agora = time.perf_counter()
        t[nome] = agora - marca
        marca = agora

    import numpy as np
    passo("import_numpy")
    import pandas as pd
    passo("import_pandas")
    import catboost  # noqa: F401
    passo("import_catboost")
    sys.path.insert(0, str(AQUI))
    import explicadores as ex
    passo("import_explicadores_e_predizer")

    from predizer import carregar_modelo
    modelo, manifesto = carregar_modelo()
    passo("carregar_modelo")
    dados = {nome: pd.read_csv(ex.PASTA_DADOS / f"{nome}.csv") for nome in ("treino", "validacao", "teste")}
    passo("ler_csvs")
    pool_ref = ex.montar_pool(dados["treino"], manifesto)
    passo("montar_referencia_completa")
    for R in (100, 500, 2000):
        ex.montar_referencia(dados["treino"], R, ex.SEMENTE, manifesto)
    passo("montar_referencias_R100_500_2000")

    pool_1 = ex.montar_pool(dados["validacao"].iloc[:1], manifesto)
    passo("montar_pool_1_empresa")
    ex.shap_path(modelo, pool_1)
    passo("primeira_explicacao_path")
    ex.shap_path(modelo, pool_1)
    passo("segunda_explicacao_path")
    ex.shap_interv(modelo, pool_1, pool_ref)
    passo("primeira_explicacao_interv_completo")
    ex.shap_interv(modelo, pool_1, pool_ref)
    passo("segunda_explicacao_interv_completo")
    t["pico_memoria_mb"] = pico_memoria_mb()
    _ = np  # silencia o linter
    print(json.dumps(t))


def medir_preparacao() -> list[dict]:
    resultados = []
    for i in range(N_PROCESSOS_PREPARACAO):
        inicio = time.perf_counter()
        saida = subprocess.run([sys.executable, __file__, "--preparacao"], capture_output=True, text=True,
                               check=True)
        total = time.perf_counter() - inicio
        r = json.loads(saida.stdout.strip().splitlines()[-1])
        r["processo_total_s"] = total   # inclui iniciar o interpretador
        resultados.append(r)
        print(f"  processo {i + 1}: total {total:.2f} s")
    return resultados


# ---------------------------------------------------------------------------
# Bloco C2 — sonda do path (onde o custo muda de regime)
# ---------------------------------------------------------------------------

def medir_sonda_path(modelo, manifesto, treino, pasta_resultados) -> dict:
    """Path-dependent em lotes de 20 a 5.000 empresas do treino (prefixos do mesmo sorteio)."""
    import pandas as pd
    sys.path.insert(0, str(AQUI))
    from explicadores import PARAMETROS_SHAP, SEMENTE, montar_pool
    lote = treino.sample(n=max(TAMANHOS_SONDA_PATH), random_state=SEMENTE)
    pool_aquec = montar_pool(lote.iloc[:1000], manifesto)

    # Revisão (conselho): registrar o efeito do aquecimento do processador. 5 medidas seguidas de n = 1.000
    # logo no início (sem carga prévia além do aquecimento de 1 chamada) e 5 depois dos 10 s de carga.
    # Só faz sentido no modo --so-sonda (processo novo); no script inteiro a máquina já está aquecida.
    def cinco_medidas():
        modelo.get_feature_importance(data=pool_aquec, **PARAMETROS_SHAP)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            modelo.get_feature_importance(data=pool_aquec, **PARAMETROS_SHAP)
            ts.append((time.perf_counter() - t0) * 1000)
        return ts
    antes_ms = cinco_medidas()
    fim = time.perf_counter() + AQUECIMENTO_SONDA_S
    while time.perf_counter() < fim:
        modelo.get_feature_importance(data=pool_aquec, **PARAMETROS_SHAP)
    depois_ms = cinco_medidas()
    print(f"  aquecimento (n = 1.000, ms): antes {[round(x) for x in antes_ms]}  depois {[round(x) for x in depois_ms]}")
    linhas = []
    for n in TAMANHOS_SONDA_PATH:
        pool = montar_pool(lote.iloc[:n], manifesto)
        med = cronometrar(lambda pool=pool: modelo.get_feature_importance(data=pool, **PARAMETROS_SHAP))
        linhas.append({"n": n, "relogio_mediana_s": med["relogio_mediana_s"], "relogio_min_s": med["relogio_min_s"],
                       "relogio_max_s": med["relogio_max_s"], "cpu_mediana_s": med["cpu_mediana_s"],
                       "ms_por_empresa": med["relogio_mediana_s"] * 1000 / n})
        print(f"  path n={n:<5} {med['relogio_mediana_s']*1000:8.1f} ms por chamada"
              f"  {med['relogio_mediana_s']*1000/n:7.3f} ms por empresa")
    tab = pd.DataFrame(linhas)
    tab.to_csv(pasta_resultados / "parte5_sonda_path.csv", index=False)

    # Conferência da regra do CatBoost: forçar cada modo de pré-cálculo em n = 20, 61, 62, 1000
    import numpy as np
    modos = {}
    print("  shap_mode (ms por chamada; dif = maior diferença absoluta vs NoPreCalc)")
    for modo in ("Auto", "NoPreCalc", "UsePreCalc"):
        modos[modo] = {}
        for n in (20, 61, 62, 1000):
            pool = montar_pool(lote.iloc[:n], manifesto)
            f = lambda pool=pool, modo=modo: modelo.get_feature_importance(data=pool, shap_mode=modo,  # noqa: E731
                                                                           **PARAMETROS_SHAP)
            med = cronometrar(f)
            dif = float(np.abs(f() - modelo.get_feature_importance(data=pool, shap_mode="NoPreCalc",
                                                                   **PARAMETROS_SHAP)).max())
            modos[modo][n] = {"ms_por_chamada": med["relogio_mediana_s"] * 1000, "dif_max_vs_noprecalc": dif}
        print(f"    {modo:<11}", {n: f"{v['ms_por_chamada']:.0f} ms (dif {v['dif_max_vs_noprecalc']:.1e})"
                                  for n, v in modos[modo].items()})
    return {"tamanhos": TAMANHOS_SONDA_PATH,
            "lotes": f"treino.sample({max(TAMANHOS_SONDA_PATH)}, random_state={SEMENTE}); prefixos",
            "n_folhas_modelo": int(len(modelo.get_leaf_values())),
            "limiar_precalculo_catboost": int(len(modelo.get_leaf_values()) // modelo.tree_count_),
            "por_shap_mode": modos,
            "aquecimento_s": AQUECIMENTO_SONDA_S,
            "efeito_aquecimento_n1000_ms": {"antes": antes_ms, "depois": depois_ms},
            "ms_por_chamada": {int(r.n): r.relogio_mediana_s * 1000 for r in tab.itertuples()}}


def so_sonda() -> None:
    sys.path.insert(0, str(AQUI))
    from explicadores import PASTA_RESULTADOS, carregar_tudo
    modelo, manifesto, dados = carregar_tudo()
    print("Bloco C2 — sonda do path")
    sonda = medir_sonda_path(modelo, manifesto, dados["treino"], PASTA_RESULTADOS)
    caminho = PASTA_RESULTADOS / "parte5_tempo.json"
    res = json.loads(caminho.read_text())
    res["sonda_path"] = {**sonda, "medida_em": "execução separada (--so-sonda)", "ambiente": ambiente()}
    caminho.write_text(json.dumps(res, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Blocos B e C — cronometragem
# ---------------------------------------------------------------------------

def cronometrar(funcao, n_aquec=N_AQUECIMENTO, n_rep=N_REPETICOES) -> dict:
    """1 aquecimento descartado + n_rep medidas: relógio (perf_counter) e CPU (process_time)."""
    for _ in range(n_aquec):
        funcao()
    relogio, cpu = [], []
    for _ in range(n_rep):
        r0, c0 = time.perf_counter(), time.process_time()
        funcao()
        relogio.append(time.perf_counter() - r0)
        cpu.append(time.process_time() - c0)
    import numpy as np
    return {
        "relogio_s": relogio,
        "relogio_mediana_s": float(np.median(relogio)),
        "relogio_min_s": float(np.min(relogio)),
        "relogio_max_s": float(np.max(relogio)),
        "cpu_mediana_s": float(np.median(cpu)),
    }


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(AQUI))
    from explicadores import (
        PARAMETROS_SHAP, PASTA_RESULTADOS, SEMENTE, THREADS, carregar_tudo, montar_pool, montar_referencia,
    )
    from parte2_casos import escolher_casos

    inicio_total = time.perf_counter()
    amb_inicio = ambiente()
    print("Ambiente:", json.dumps(amb_inicio, ensure_ascii=False))

    # ---- Bloco A ----
    print("\nBloco A — preparação em processos novos")
    prep = medir_preparacao()
    etapas = [k for k in prep[0] if k != "pico_memoria_mb"]
    prep_resumo = {k: {"mediana": float(np.median([p[k] for p in prep])),
                       "min": float(np.min([p[k] for p in prep])),
                       "max": float(np.max([p[k] for p in prep]))} for k in etapas}
    prep_resumo["pico_memoria_mb"] = float(np.median([p["pico_memoria_mb"] for p in prep]))
    for k in etapas:
        v = prep_resumo[k]
        print(f"  {k:<38} mediana {v['mediana']*1000:9.1f} ms  (min {v['min']*1000:.1f}, max {v['max']*1000:.1f})")

    # ---- Dados deste processo ----
    modelo, manifesto, dados = carregar_tudo()
    treino, validacao, teste = dados["treino"], dados["validacao"], dados["teste"]
    col_id = manifesto["id"]
    referencias = {}
    for R in TAMANHOS_R:
        nome = "completo" if R is None else f"R{R}"
        if R is None:
            referencias[nome] = (montar_pool(treino, manifesto), len(treino))
        else:
            pool_r, _ = montar_referencia(treino, R, SEMENTE, manifesto)
            referencias[nome] = (pool_r, R)

    # Casos da Parte 2 (n = 1) e lotes da validação (n = 10, 100, 1000; prefixos do mesmo sorteio)
    prob_teste = modelo.predict_proba(montar_pool(teste, manifesto), thread_count=THREADS)[:, 1]
    casos = escolher_casos(teste, prob_teste, col_id)
    linhas_casos = {nome: teste.iloc[[c["posicao"]]] for nome, c in casos.items()}
    lote_val = validacao.sample(n=max(TAMANHOS_LOTE), random_state=SEMENTE)
    lotes = {n: lote_val.iloc[:n] for n in TAMANHOS_LOTE if n > 1}

    def shap(pool, ref=None, threads=THREADS):
        params = {**PARAMETROS_SHAP, "thread_count": threads}
        if ref is None:
            return modelo.get_feature_importance(data=pool, **params)
        return modelo.get_feature_importance(data=pool, reference_data=ref, **params)

    metodos = {"path": None, **{f"interv_{k}": v[0] for k, v in referencias.items()}}

    # ---- Bloco B ----
    print("\nBloco B — explicação por tamanho de lote (mediana de 3, após 1 aquecimento)")
    linhas = []
    for nome_metodo, ref in [("prever", "prever"), *metodos.items()]:
        for n in TAMANHOS_LOTE:
            entradas = (list(linhas_casos.items()) if n == 1 else [(f"validacao_{n}", lotes[n])])
            for rotulo, df in entradas:
                pool = montar_pool(df, manifesto)
                if isinstance(ref, str):
                    f = lambda pool=pool: modelo.predict(pool, prediction_type="RawFormulaVal", thread_count=THREADS)  # noqa: E731
                else:
                    f = lambda pool=pool, ref=ref: shap(pool, ref)  # noqa: E731
                med = cronometrar(f)
                med_pool = cronometrar(lambda df=df: montar_pool(df, manifesto))
                linhas.append({"metodo": nome_metodo, "n": n, "lote": rotulo, "threads": THREADS,
                               **med, "montar_pool_mediana_s": med_pool["relogio_mediana_s"],
                               "pico_memoria_mb": pico_memoria_mb()})
            ultimo = [x for x in linhas if x["metodo"] == nome_metodo and x["n"] == n]
            t_med = float(np.median([x["relogio_mediana_s"] for x in ultimo]))
            print(f"  {nome_metodo:<18} n={n:<5} {t_med*1000:10.1f} ms por chamada  {t_med/n*1000:9.2f} ms por empresa")
    tab_b = pd.DataFrame(linhas)

    # Ajuste a + b·n (n = 1 entra com a mediana dos 3 casos)
    por_n = tab_b.groupby(["metodo", "n"])["relogio_mediana_s"].median().reset_index()
    ajustes = {}
    for nome_metodo, g in por_n.groupby("metodo", sort=False):
        b, a = np.polyfit(g["n"].to_numpy(float), g["relogio_mediana_s"].to_numpy(), 1)
        ajustes[nome_metodo] = {"a_fixo_por_chamada_ms": float(a * 1000), "b_por_empresa_ms": float(b * 1000),
                                "tempo_por_n_ms": {int(n): float(t * 1000) for n, t in zip(g["n"], g["relogio_mediana_s"])}}
    print("\nAjuste tempo(n) = a + b·n")
    for m, v in ajustes.items():
        print(f"  {m:<18} a = {v['a_fixo_por_chamada_ms']:9.1f} ms   b = {v['b_por_empresa_ms']:8.3f} ms/empresa")

    # ---- Bloco C ----
    print("\nBloco C — threads")
    linhas_c = []
    for nome_metodo in ("path", "interv_completo"):
        ref = metodos[nome_metodo]
        for n in LOTES_SENSIBILIDADE:
            pool = montar_pool(lotes[n], manifesto)
            for th in THREADS_SENSIBILIDADE:
                if th == THREADS:   # já medido no bloco B
                    linha = tab_b[(tab_b.metodo == nome_metodo) & (tab_b.n == n)].iloc[0].to_dict()
                else:
                    linha = {"metodo": nome_metodo, "n": n, "threads": th,
                             **cronometrar(lambda pool=pool, ref=ref, th=th: shap(pool, ref, th))}
                linha["threads"] = th
                linhas_c.append(linha)
                print(f"  {nome_metodo:<16} n={n:<5} threads={th}  {linha['relogio_mediana_s']*1000:10.1f} ms"
                      f"  (CPU {linha['cpu_mediana_s']*1000:.1f} ms)")
    tab_c = pd.DataFrame(linhas_c)

    # ---- Bloco C2 ----
    print("\nBloco C2 — sonda do path")
    sonda = medir_sonda_path(modelo, manifesto, treino, PASTA_RESULTADOS)

    # ---- Bloco D — custo × qualidade (qualidade lida das Partes 1, 3 e 4) ----
    p1 = json.loads((PASTA_RESULTADOS / "parte1_metodo.json").read_text())["escolha_R"]["resumo"]
    p3 = json.loads((PASTA_RESULTADOS / "parte3_fidelidade.json").read_text())
    p4 = json.loads((PASTA_RESULTADOS / "parte4_estabilidade.json").read_text())
    q1 = {f"interv_R{r['R']}": r for r in p1}
    fid = p3["desenho_cruzado_correlacao_mediana"]
    est = p4["resumo_200_casos"]
    custo_qualidade = []
    for m in metodos:
        a = ajustes[m]
        linha = {"metodo": m,
                 "ms_por_empresa_isolada": a["tempo_por_n_ms"][1],
                 "ms_por_empresa_lote_1000": a["tempo_por_n_ms"][1000] / 1000}
        if m in q1:
            linha.update({"spearman_vs_completo_mediana": q1[m]["spearman_vs_completo_mediana"],
                          "jaccard_top3_vs_completo_media": q1[m]["jaccard_top3_vs_completo_media"],
                          "spearman_entre_sementes_mediana": q1[m]["spearman_entre_sementes_mediana"]})
        elif m == "interv_completo":
            linha.update({"spearman_vs_completo_mediana": 1.0, "jaccard_top3_vs_completo_media": 1.0})
        chave = {"path": "path", "interv_completo": "interv"}.get(m)
        if chave:
            linha.update({"fidelidade_marginal": fid[chave]["marginal"],
                          "fidelidade_condicional": fid[chave]["condicional"],
                          "estabilidade_spearman_delta5": est[chave]["0.05"]["spearman_abs_mediana"]})
        custo_qualidade.append(linha)
    custo_avaliar = {
        "avaliar_fidelidade_por_caso_ms (Parte 3)": p3["tempos"]["avaliacao_por_caso_s"] * 1000,
        "avaliar_estabilidade_por_caso_ms (Parte 4, 3 δ x 50 versões, os 2 métodos)":
            p4["tempos"]["perturbacao_teste_s"] / 203 * 1000,
    }
    razao_interv_path = {n: ajustes["interv_completo"]["tempo_por_n_ms"][n] / ajustes["path"]["tempo_por_n_ms"][n]
                         for n in TAMANHOS_LOTE}
    razao_explicar_prever = {n: ajustes["path"]["tempo_por_n_ms"][n] / ajustes["prever"]["tempo_por_n_ms"][n]
                             for n in TAMANHOS_LOTE}
    print("\nRazão interventional completo / path:", {k: round(v, 1) for k, v in razao_interv_path.items()})
    print("Razão path / só prever:", {k: round(v, 1) for k, v in razao_explicar_prever.items()})
    print("Custo de avaliar:", {k: round(v, 1) for k, v in custo_avaliar.items()})

    amb_fim = ambiente()
    total = time.perf_counter() - inicio_total

    # ---- Saídas ----
    saida = {
        "escolhas_declaradas": {
            "tamanhos_lote": TAMANHOS_LOTE, "tamanhos_R": [r or len(treino) for r in TAMANHOS_R],
            "n_aquecimento": N_AQUECIMENTO, "n_repeticoes": N_REPETICOES,
            "n_processos_preparacao": N_PROCESSOS_PREPARACAO, "threads_principal": THREADS,
            "threads_sensibilidade": THREADS_SENSIBILIDADE, "lotes_sensibilidade": LOTES_SENSIBILIDADE,
            "parametros_shap": PARAMETROS_SHAP, "semente": SEMENTE,
            "lote_n1": {k: teste.iloc[c["posicao"]][col_id] for k, c in casos.items()},
            "lotes_n10_100_1000": f"validacao.sample(1000, random_state={SEMENTE}); prefixos",
            "relogio": "time.perf_counter", "cpu": "time.process_time (soma de todas as threads)",
        },
        "ambiente_inicio": amb_inicio, "ambiente_fim": amb_fim,
        "preparacao": {"por_processo": prep, "resumo": prep_resumo},
        "ajuste_a_mais_bn": ajustes,
        "razao_interv_completo_sobre_path": razao_interv_path,
        "razao_path_sobre_prever": razao_explicar_prever,
        "custo_qualidade": custo_qualidade,
        "custo_avaliar": custo_avaliar,
        "sonda_path": {**sonda, "medida_em": "mesma execução"},
        "pico_memoria_mb_processo_principal": pico_memoria_mb(),
        "tempo_total_s": total,
    }
    (PASTA_RESULTADOS / "parte5_tempo.json").write_text(json.dumps(saida, indent=2, ensure_ascii=False))
    tab_b.drop(columns=["relogio_s"]).to_csv(PASTA_RESULTADOS / "parte5_lotes.csv", index=False)
    tab_c.drop(columns=["relogio_s"], errors="ignore").to_csv(PASTA_RESULTADOS / "parte5_threads.csv", index=False)

    desenhar(ajustes, por_n, custo_qualidade, PASTA_RESULTADOS / "figuras" / "parte5_tempo.png", plt)
    print(f"\nTempo total: {total:.1f} s; pico de memória {pico_memoria_mb():.0f} MB")


# ---------------------------------------------------------------------------
# Gráfico
# ---------------------------------------------------------------------------
COR_PATH, COR_PREVER = "#257de0", "#8a8a8a"
CORES_R = {"interv_R100": "#fbc49c", "interv_R500": "#f79a5c", "interv_R2000": "#f47230", "interv_completo": "#b54a12"}
ROTULOS = {"prever": "só prever", "path": "path-dependent", "interv_R100": "interv. R = 100",
           "interv_R500": "interv. R = 500", "interv_R2000": "interv. R = 2.000",
           "interv_completo": "interv. R = 12.600"}
TINTA, TINTA_SEC, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _estilo(ax):
    ax.grid(color=GRADE, linewidth=0.8); ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EIXO)
    ax.tick_params(colors=TINTA_SEC, length=0, labelsize=8)


def desenhar(ajustes, por_n, custo_qualidade, caminho, plt) -> None:
    cores = {"prever": COR_PREVER, "path": COR_PATH, **CORES_R}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
    for m in ROTULOS:
        g = por_n[por_n["metodo"] == m].sort_values("n")
        ms_por_empresa = g["relogio_mediana_s"].to_numpy() * 1000 / g["n"].to_numpy()
        ax1.plot(g["n"], ms_por_empresa, color=cores[m], marker="o", markersize=5, linewidth=2,
                 label=ROTULOS[m], linestyle="--" if m == "prever" else "-")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("Empresas explicadas na mesma chamada (n)", fontsize=8.5, color=TINTA_SEC)
    ax1.set_ylabel("ms por empresa (mediana de 3)", fontsize=8.5, color=TINTA_SEC)
    ax1.set_title("Custo por empresa depende de quantas vão na mesma chamada",
                  loc="left", fontsize=9.5, color=TINTA)
    ax1.legend(fontsize=7.5, frameon=False, ncol=2)
    _estilo(ax1)

    pts = [c for c in custo_qualidade if c["metodo"].startswith("interv")]
    xs = [c["ms_por_empresa_lote_1000"] for c in pts]
    ys = [c["jaccard_top3_vs_completo_media"] for c in pts]
    ax2.plot(xs, ys, color=CORES_R["interv_R2000"], linewidth=2, zorder=1)
    for c, x, y in zip(pts, xs, ys):
        ax2.scatter([x], [y], s=50, color=CORES_R[c["metodo"]], edgecolor="white", linewidth=1.5, zorder=2)
        ax2.annotate(ROTULOS[c["metodo"]], (x, y), textcoords="offset points", xytext=(6, -12),
                     fontsize=7.5, color=TINTA)
    path_ms = next(c for c in custo_qualidade if c["metodo"] == "path")["ms_por_empresa_lote_1000"]
    ax2.axvline(path_ms, color=COR_PATH, linewidth=1.5, linestyle="--")
    ax2.annotate("custo do path-dependent\n(fidelidade e estabilidade\nequivalentes, Partes 3 e 4)",
                 (path_ms, max(ys)), textcoords="offset points", xytext=(6, -30), fontsize=7.5, color=TINTA)
    ax2.set_xscale("log")
    ax2.set_ylim(min(ys) - 0.015, 1.008)
    ax2.set_xlabel("ms por empresa (lote de 1.000)", fontsize=8.5, color=TINTA_SEC)
    ax2.set_ylabel("Jaccard top-3 vs. treino completo (Parte 1)", fontsize=8.5, color=TINTA_SEC)
    ax2.set_title("Interventional: referência menor custa menos e muda o top-3", loc="left",
                  fontsize=9.5, color=TINTA)
    _estilo(ax2)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def so_figura() -> None:
    """Redesenha a figura a partir dos resultados salvos (sem medir de novo)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    sys.path.insert(0, str(AQUI))
    from explicadores import PASTA_RESULTADOS
    tab_b = pd.read_csv(PASTA_RESULTADOS / "parte5_lotes.csv")
    por_n = tab_b.groupby(["metodo", "n"])["relogio_mediana_s"].median().reset_index()
    res = json.loads((PASTA_RESULTADOS / "parte5_tempo.json").read_text())
    desenhar(None, por_n, res["custo_qualidade"], PASTA_RESULTADOS / "figuras" / "parte5_tempo.png", plt)


if __name__ == "__main__":
    if "--preparacao" in sys.argv:
        modo_preparacao()
    elif "--so-figura" in sys.argv:
        so_figura()
    elif "--so-sonda" in sys.argv:
        so_sonda()
    else:
        main()

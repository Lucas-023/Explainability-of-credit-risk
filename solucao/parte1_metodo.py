"""Parte 1 — método, escala e referência.

1. Verificações de sanidade (só treino e validação):
   - aditividade (base + soma(phi) = log-odds) nos dois modos;
   - base do path-dependent = média do log-odds no treino;
   - base do interventional = média do log-odds na amostra de referência;
   - o rótulo do Pool não altera o SHAP.
2. Escolha do tamanho R da referência do interventional, na VALIDAÇÃO,
   com a regra de decisão declarada abaixo antes de rodar.

Saída: resultados/parte1_metodo.json

Uso (na raiz do pacote):
    uv run --frozen python solucao/parte1_metodo.py
"""

from __future__ import annotations

import itertools
import json
import platform
import sys
import time

import catboost
import numpy as np
import pandas as pd

from explicadores import (
    PARAMETROS_SHAP, PASTA_RESULTADOS, SEMENTE, carregar_tudo, comparar_explicacoes, jaccard_topk, log_odds,
    montar_pool, montar_referencia, shap_interv, shap_path, sigmoide, spearman_linhas,
)

# ---- Escolhas declaradas ANTES de rodar -------------------------------------
N_CASOS_VALIDACAO = 100
TAMANHOS_R = [100, 500, 2000]
SEMENTES_REFERENCIA = [SEMENTE, SEMENTE + 1, SEMENTE + 2]
REPETICOES_TEMPO = 3
# Regra: menor R tal que, na mediana dos casos de validação,
#   (a) Spearman contra o interventional com o treino inteiro >= LIMIAR, e
#   (b) Spearman entre sementes diferentes do mesmo R >= LIMIAR.
LIMIAR_SPEARMAN = 0.95
# Revisão (ainda na validação, antes de tocar o teste): a regra acima escolheu
# R = 100, mas o Spearman sobre 19 features é pouco sensível a trocas no top-3
# (Jaccard top-3 de 0,88 com R = 100). Como o custo do treino completo é baixo
# (~20 ms/caso), a referência adotada para o interventional é o TREINO COMPLETO.
# A tabela de R fica como análise de custo x qualidade.
REFERENCIA_ADOTADA = "treino_completo"
# -----------------------------------------------------------------------------


def cronometrar(funcao, repeticoes: int) -> tuple[object, list[float]]:
    """Executa `funcao` uma vez para aquecer e depois `repeticoes` vezes medindo."""
    resultado = funcao()
    tempos = []
    for _ in range(repeticoes):
        inicio = time.perf_counter()
        resultado = funcao()
        tempos.append(time.perf_counter() - inicio)
    return resultado, tempos


def main() -> None:
    modelo, manifesto, dados = carregar_tudo()
    treino, validacao = dados["treino"], dados["validacao"]

    casos = validacao.sample(n=N_CASOS_VALIDACAO, random_state=SEMENTE)
    pool_casos = montar_pool(casos, manifesto)
    s_casos = log_odds(modelo, pool_casos)

    # ---- 1. Verificações de sanidade ----------------------------------------
    phi_p, base_p = shap_path(modelo, pool_casos)
    media_logodds_treino = float(log_odds(modelo, montar_pool(treino, manifesto)).mean())

    pool_ref, _ = montar_referencia(treino, 500, SEMENTE, manifesto)
    phi_i, base_i = shap_interv(modelo, pool_casos, pool_ref)
    media_logodds_ref = float(log_odds(modelo, pool_ref).mean())

    # Mesmo cálculo com rótulo 1 em todas as linhas: o SHAP não deve mudar.
    pool_uns = montar_pool(casos, manifesto, rotulo=1.0)
    phi_i_uns, _ = shap_interv(modelo, pool_uns, pool_ref)

    verificacoes = {
        "path_erro_max_aditividade": float(np.abs(base_p + phi_p.sum(1) - s_casos).max()),
        "path_base": float(base_p[0]),
        "path_base_probabilidade": float(sigmoide(base_p[0])),
        "media_logodds_treino": media_logodds_treino,
        "path_base_menos_media_treino": float(base_p[0] - media_logodds_treino),
        "interv_R500_erro_max_aditividade": float(np.abs(base_i + phi_i.sum(1) - s_casos).max()),
        "interv_R500_base": float(base_i[0]),
        "media_logodds_referencia_R500": media_logodds_ref,
        "interv_R500_base_menos_media_ref": float(base_i[0] - media_logodds_ref),
        "rotulo_altera_shap_dif_max": float(np.abs(phi_i - phi_i_uns).max()),
        "prevalencia_treino": float(treino[manifesto["target"]].mean()),
    }

    # ---- 2. Escolha de R na validação ---------------------------------------
    pool_completo, _ = montar_referencia(treino, len(treino), SEMENTE, manifesto)
    (phi_completo, _), tempos_completo = cronometrar(
        lambda: shap_interv(modelo, pool_casos, pool_completo), REPETICOES_TEMPO)

    linhas = []
    phis = {}
    for R in TAMANHOS_R:
        for semente in SEMENTES_REFERENCIA:
            pool_r, _ = montar_referencia(treino, R, semente, manifesto)
            (phi_r, _), tempos = cronometrar(lambda: shap_interv(modelo, pool_casos, pool_r), REPETICOES_TEMPO)
            phis[(R, semente)] = phi_r
            linhas.append({
                "R": R,
                "semente": semente,
                "spearman_vs_completo_mediana": float(np.median(spearman_linhas(phi_r, phi_completo))),
                "jaccard_top3_vs_completo_media": float(jaccard_topk(phi_r, phi_completo).mean()),
                # revisão (conselho): fração de CASOS cujo conjunto top-3 difere do treino completo
                # (1 − Jaccard médio não é essa fração: trocar 1 de 3 fatores dá Jaccard 0,5)
                "frac_casos_top3_diferente": float((jaccard_topk(phi_r, phi_completo) < 1).mean()),
                "tempo_mediano_s": float(np.median(tempos)),
            })

    resumo = []
    for R in TAMANHOS_R:
        entre_sementes = [
            np.median(spearman_linhas(phis[(R, a)], phis[(R, b)]))
            for a, b in itertools.combinations(SEMENTES_REFERENCIA, 2)
        ]
        do_r = [l for l in linhas if l["R"] == R]
        resumo.append({
            "R": R,
            "spearman_vs_completo_mediana": float(np.median([l["spearman_vs_completo_mediana"] for l in do_r])),
            "jaccard_top3_vs_completo_media": float(np.mean([l["jaccard_top3_vs_completo_media"] for l in do_r])),
            "frac_casos_top3_diferente_media": float(np.mean([l["frac_casos_top3_diferente"] for l in do_r])),
            "frac_casos_top3_diferente_min_max": [float(min(l["frac_casos_top3_diferente"] for l in do_r)),
                                                  float(max(l["frac_casos_top3_diferente"] for l in do_r))],
            "spearman_entre_sementes_mediana": float(np.median(entre_sementes)),
            "tempo_mediano_s": float(np.median([l["tempo_mediano_s"] for l in do_r])),
            "tempo_por_caso_ms": float(np.median([l["tempo_mediano_s"] for l in do_r]) / N_CASOS_VALIDACAO * 1000),
        })

    aprovados = [
        r["R"] for r in resumo
        if r["spearman_vs_completo_mediana"] >= LIMIAR_SPEARMAN and r["spearman_entre_sementes_mediana"] >= LIMIAR_SPEARMAN
    ]
    R_regra_original = min(aprovados) if aprovados else len(treino)

    # Tempo do path-dependent nas mesmas condições, para referência.
    _, tempos_path = cronometrar(lambda: shap_path(modelo, pool_casos), REPETICOES_TEMPO)

    # ---- 3. Prévia (validação): path-dependent x interventional (treino completo)
    comparacao = comparar_explicacoes(phi_p, phi_completo)
    dif_por_feature = pd.Series(np.abs(phi_p - phi_completo).mean(axis=0), index=manifesto["features"])
    media_abs_path = pd.Series(np.abs(phi_p).mean(axis=0), index=manifesto["features"])
    media_abs_interv = pd.Series(np.abs(phi_completo).mean(axis=0), index=manifesto["features"])
    tabela_features = pd.DataFrame({
        "media_abs_phi_path": media_abs_path,
        "media_abs_phi_interv": media_abs_interv,
        "media_abs_diferenca": dif_por_feature,
    }).sort_values("media_abs_diferenca", ascending=False)

    resultado = {
        "ambiente": {
            "python": sys.version.split()[0],
            "catboost": catboost.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "plataforma": platform.platform(),
            "processador": platform.processor(),
        },
        "parametros_shap": PARAMETROS_SHAP,
        "escolhas_declaradas": {
            "n_casos_validacao": N_CASOS_VALIDACAO,
            "semente_casos_validacao": SEMENTE,
            "tamanhos_R": TAMANHOS_R,
            "sementes_referencia": SEMENTES_REFERENCIA,
            "limiar_spearman": LIMIAR_SPEARMAN,
            "regra": "menor R com mediana do Spearman (|phi|) vs treino completo >= limiar e mediana do Spearman entre sementes >= limiar",
        },
        "ids_casos_validacao": casos[manifesto["id"]].tolist(),
        "verificacoes": verificacoes,
        "escolha_R": {
            "por_semente": linhas,
            "resumo": resumo,
            "tempo_treino_completo_s": float(np.median(tempos_completo)),
            "tempo_path_dependent_s": float(np.median(tempos_path)),
            "R_pela_regra_original": R_regra_original,
            "referencia_adotada": REFERENCIA_ADOTADA,
        },
        "previa_path_vs_interv_validacao": {
            "medianas": comparacao.median().to_dict(),
            "medias": comparacao.mean().to_dict(),
            "minimos": comparacao.min().to_dict(),
            "por_feature": tabela_features.round(5).to_dict(orient="index"),
        },
    }

    PASTA_RESULTADOS.mkdir(exist_ok=True)
    caminho = PASTA_RESULTADOS / "parte1_metodo.json"
    caminho.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")

    print("== Verificações ==")
    for chave, valor in verificacoes.items():
        print(f"  {chave:38s} {valor:.6g}")
    print("\n== Escolha de R (validação, 100 casos) ==")
    print(pd.DataFrame(resumo).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"  treino completo ({len(treino)} linhas): {np.median(tempos_completo):.3f} s")
    print(f"  path-dependent:                       {np.median(tempos_path):.4f} s")
    print(f"\nR pela regra original: {R_regra_original} | referência adotada: {REFERENCIA_ADOTADA}")
    print("\n== Prévia path x interventional (treino completo), validação ==")
    print(comparacao.describe().loc[["mean", "50%", "min"]].to_string(float_format=lambda v: f"{v:.3f}"))
    print(tabela_features.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"Salvo em {caminho.relative_to(caminho.parents[1])}")


if __name__ == "__main__":
    main()

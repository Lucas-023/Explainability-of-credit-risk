"""Parte 4 — estabilidade das explicações.

Bloco A (repetição): o path-dependent é determinístico? Repetimos 3 vezes e com 1, 2 e 8
threads; o interventional (treino completo) também é repetido.

Bloco B (perturbação plausível): para cada empresa, 50 versões levemente alteradas
(ver explicadores.perturbar), explicadas e comparadas com a explicação original.
Três níveis de perturbação: 1%, 5% (principal) e 10%.

Bloco C (medida e critério): Spearman de |phi| (principal), Jaccard top-3, sinal top-5,
diferença relativa L1; Δs em log-odds (Δp em p.p. só como tradução); número de árvores
que trocaram de folha; classificação de cada perturbação em esperado / problemático.

Etapas:
1. VALIDAÇÃO: taxa de rejeição por nível; conferência de N (50 vs 200 perturbações);
   distribuição das classes (para ver que os limiares declarados não são degenerados).
2. TESTE: bloco A nos 3 casos; bloco B nos 3 casos da Parte 2 + os mesmos 200 casos da Parte 3.

Custo: o interventional com o treino completo custa ~28 ms por explicação (o path, ~2 ms).
Os dois métodos rodam em todos os níveis e casos, sobre as MESMAS versões perturbadas (pareado).
Revisão: na 1ª execução o interventional rodou só em 5% nos 200 casos; estendido a 1% e 10%
para comparar as curvas (o path não muda: mesmas sementes).

Uso (na raiz do pacote):
    uv run --frozen python solucao/parte4_estabilidade.py
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from explicadores import (  # noqa: E402
    FRACOES, PARAMETROS_SHAP, PASTA_RESULTADOS, SEMENTE, carregar_tudo, comparar_explicacoes, log_odds,
    montar_pool, montar_referencia, perturbar, shap_interv, shap_path, sigmoide,
)
from parte2_casos import escolher_casos  # noqa: E402

# ---- Escolhas declaradas ANTES de rodar no teste ----------------------------
DELTAS = [0.01, 0.05, 0.10]
DELTA_PRINCIPAL = 0.05
N_PERTURBACOES = 50
N_VERIFICACAO = 200          # conferência: 50 vs 200 perturbações
LIMIAR_DIF_N = 0.01          # manter 50 se a mediana de Spearman diferir menos que isso
N_CASOS_VALIDACAO = 20
N_CASOS_TESTE = 200          # os mesmos 200 da Parte 3 (mesma semente)
THREADS_REPETICAO = [1, 2, 8]
N_REPETICOES = 3
# Critério esperado x problemático (log-odds)
LIMIAR_DS_IGUAL = 0.05       # |Δs| abaixo disso: previsão "praticamente igual"
LIMIAR_DS_GRANDE = 0.20      # |Δs| acima disso: previsão "mudou bastante"
LIMIAR_PHI_SINAL = 0.10      # fator do top-5 com |phi| acima disso que troca de sinal = problema
LIMIAR_EMPATE = 0.05         # feature que entra no top-3 estava a menos disso do 3º lugar = quase empate
# -----------------------------------------------------------------------------

CLASSES = ["idêntica", "mudou, mesma história", "esperado: previsão mudou", "esperado: quase empate",
           "zona cinza", "problemático: sinal invertido", "problemático: top-3 sem empate"]
COR_PATH, COR_INTERV = "#257de0", "#f47230"
TINTA, TINTA_SEC, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------------------
# Classificação de uma perturbação
# ---------------------------------------------------------------------------

def classificar(phi0: np.ndarray, phi1: np.ndarray, ds: float) -> dict:
    """Compara a explicação original phi0 com a da versão perturbada phi1."""
    a0, a1 = np.abs(phi0), np.abs(phi1)
    top3_0, top3_1 = set(np.argsort(-a0)[:3]), set(np.argsort(-a1)[:3])
    top5_0 = np.argsort(-a0)[:5]
    top3_mudou = top3_0 != top3_1
    # sinal invertido num fator relevante do top-5 original
    relevantes = [j for j in top5_0 if a0[j] > LIMIAR_PHI_SINAL]
    sinal_invertido = any(np.sign(phi1[j]) == -np.sign(phi0[j]) for j in relevantes)
    # quase empate: toda feature que entrou no top-3 estava a menos de LIMIAR_EMPATE do 3º lugar original
    terceiro = np.sort(a0)[-3]
    entraram = top3_1 - top3_0
    quase_empate = top3_mudou and all(terceiro - a0[j] < LIMIAR_EMPATE for j in entraram)
    # o "texto ao leigo" é o mesmo? (mesmo conjunto e mesmas direções no top-5)
    top5_1 = np.argsort(-a1)[:5]
    texto_igual = set(top5_0) == set(top5_1) and all(np.sign(phi1[j]) == np.sign(phi0[j]) for j in top5_0)

    if np.max(np.abs(phi1 - phi0)) < 1e-9:
        classe = "idêntica"
    elif not (top3_mudou or sinal_invertido):
        classe = "mudou, mesma história"
    elif abs(ds) > LIMIAR_DS_GRANDE:
        classe = "esperado: previsão mudou"
    elif sinal_invertido:
        classe = "problemático: sinal invertido"
    elif quase_empate:
        classe = "esperado: quase empate"
    elif abs(ds) < LIMIAR_DS_IGUAL:
        classe = "problemático: top-3 sem empate"
    else:
        classe = "zona cinza"
    return {"classe": classe, "top3_mudou": top3_mudou, "sinal_invertido": sinal_invertido,
            "texto_igual": texto_igual, "entraram_top3": sorted(int(j) for j in entraram)}


def avaliar(x: pd.Series, delta: float, n: int, semente: int, modelo, manifesto, dp_treino, phi0, s0,
            folhas0, pool_ref=None, phi0_i=None) -> tuple[pd.DataFrame, dict, dict]:
    """Perturba x n vezes, explica (path e, se pool_ref, interventional) e classifica."""
    rng = np.random.default_rng(semente)
    versoes, rej = perturbar(x, n, delta, dp_treino, rng)
    pool = montar_pool(versoes, manifesto)
    s1 = log_odds(modelo, pool)
    folhas1 = modelo.calc_leaf_indexes(pool)
    arvores_trocadas = (folhas1 != folhas0).sum(axis=1)
    tempos = {}
    linhas = []
    metodos = [("path", phi0)]
    if pool_ref is not None:
        metodos.append(("interv", phi0_i))
    for metodo, base in metodos:
        inicio = time.perf_counter()
        phi1 = shap_path(modelo, pool)[0] if metodo == "path" else shap_interv(modelo, pool, pool_ref)[0]
        tempos[metodo] = (time.perf_counter() - inicio) / n
        medidas = comparar_explicacoes(np.tile(base, (n, 1)), phi1)
        for r in range(n):
            ds = float(s1[r] - s0)
            c = classificar(base, phi1[r], ds)
            linhas.append({"metodo": metodo, "delta": delta, "perturbacao": r, "ds": ds,
                           "dp_pp": float(100 * (sigmoide(s1[r]) - sigmoide(s0))),
                           "arvores_trocadas": int(arvores_trocadas[r]), **medidas.iloc[r].to_dict(), **c})
    return pd.DataFrame(linhas), rej, tempos


def resumir(df: pd.DataFrame) -> dict:
    mudou = df[df["classe"] != "idêntica"]
    out = {"n": len(df),
           "frac_identica": float((df["classe"] == "idêntica").mean()),
           "arvores_trocadas_mediana": float(df["arvores_trocadas"].median()),
           "abs_ds_mediana": float(df["ds"].abs().median()),
           "spearman_abs_mediana": float(df["spearman_abs"].median()),
           "spearman_abs_p10": float(df["spearman_abs"].quantile(0.1)),
           "spearman_abs_mediana_entre_as_que_mudaram": float(mudou["spearman_abs"].median()) if len(mudou) else 1.0,
           "jaccard_top3_media": float(df["jaccard_top3"].mean()),
           "sinal_top5_media": float(df["sinal_top5"].mean()),
           "dif_rel_l1_mediana": float(df["dif_rel_l1"].median()),
           "frac_top3_mudou": float(df["top3_mudou"].mean()),
           "frac_texto_igual": float(df["texto_igual"].mean()),
           "frac_problematico": float(df["classe"].str.startswith("problemático").mean())}
    out["classes"] = {c: float((df["classe"] == c).mean()) for c in CLASSES}
    return out


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------

def _estilo(ax):
    ax.grid(color=GRADE, linewidth=0.8); ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EIXO)
    ax.tick_params(colors=TINTA_SEC, length=0, labelsize=8)


def desenhar_curvas(resumo_delta: dict, caminho) -> None:
    """Quatro painéis por nível de perturbação (200 casos, path e interventional)."""
    paineis = [("frac_identica", "Explicação idêntica (fração)"),
               ("spearman_abs_mediana_entre_as_que_mudaram", "Spearman |phi| mediano\n(só as que mudaram)"),
               ("frac_texto_igual", "Top-5 ao leigo igual (fração)"),
               ("frac_problematico", "Problemáticas (fração)")]
    fig, eixos = plt.subplots(1, 4, figsize=(14, 3.4), dpi=150)
    xs = [100 * d for d in DELTAS]
    for ax, (chave, titulo) in zip(eixos, paineis):
        for metodo, cor, rotulo in (("path", COR_PATH, "path-dependent"), ("interv", COR_INTERV, "interventional")):
            ys = [resumo_delta[metodo][str(d)][chave] for d in DELTAS]
            ax.plot(xs, ys, color=cor, marker="o", linewidth=2, label=rotulo)
        ax.set_title(titulo, loc="left", fontsize=9.5, color=TINTA)
        ax.set_xticks(xs, [f"{x:.0f}%" for x in xs])
        ax.set_xlabel("Tamanho da perturbação (δ)", fontsize=8.5, color=TINTA_SEC)
        _estilo(ax)
    eixos[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def desenhar_dispersao(df: pd.DataFrame, caminho) -> None:
    """|Δs| x mudança da explicação (δ principal, path, 200 casos), destacando as problemáticas."""
    d = df[(df["metodo"] == "path") & (df["delta"] == DELTA_PRINCIPAL) & (df["classe"] != "idêntica")]
    prob = d["classe"].str.startswith("problemático")
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.scatter(d.loc[~prob, "ds"].abs(), 1 - d.loc[~prob, "spearman_abs"], s=6, color=COR_PATH, alpha=0.35,
               edgecolor="none", label="não problemática")
    ax.scatter(d.loc[prob, "ds"].abs(), 1 - d.loc[prob, "spearman_abs"], s=14, color="#d62728",
               edgecolor="white", linewidth=0.4, label="problemática")
    for v in (LIMIAR_DS_IGUAL, LIMIAR_DS_GRANDE):
        ax.axvline(v, color=EIXO, linestyle="--", linewidth=1)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(left=0)
    ax.set_xlabel("|Δs|: mudança da previsão (log-odds)", fontsize=9, color=TINTA_SEC)
    ax.set_ylabel("1 − Spearman |phi|: mudança da explicação", fontsize=9, color=TINTA_SEC)
    ax.set_title(f"Perturbação de {100 * DELTA_PRINCIPAL:.0f}%, path-dependent, 200 casos do teste",
                 loc="left", fontsize=10, color=TINTA)
    ax.legend(frameon=False, fontsize=8)
    _estilo(ax)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> None:
    tempos = {}
    modelo, manifesto, dados = carregar_tudo()
    treino, validacao, teste = dados["treino"], dados["validacao"], dados["teste"]
    features, coluna_id = manifesto["features"], manifesto["id"]
    dp_treino = {f: float(treino[f].std()) for f in FRACOES}

    inicio = time.perf_counter()
    pool_ref, _ = montar_referencia(treino, len(treino), SEMENTE, manifesto)
    tempos["preparo_referencia_s"] = time.perf_counter() - inicio

    # ---- 1. Validação --------------------------------------------------------
    inicio = time.perf_counter()
    casos_val = validacao.sample(N_CASOS_VALIDACAO, random_state=SEMENTE + 9)
    pool_v = montar_pool(casos_val, manifesto)
    s_v, phi_v, folhas_v = log_odds(modelo, pool_v), shap_path(modelo, pool_v)[0], modelo.calc_leaf_indexes(pool_v)
    rejeicao_val, por_n, dfs_val = {}, {N_PERTURBACOES: [], N_VERIFICACAO: []}, []
    for d_i, delta in enumerate(DELTAS):
        cand = rej = 0
        for i, (_, x) in enumerate(casos_val.iterrows()):
            df, r, _ = avaliar(x, delta, N_PERTURBACOES, SEMENTE + 300_000 + 1000 * d_i + i, modelo, manifesto,
                               dp_treino, phi_v[i], s_v[i], folhas_v[i])
            cand += r["candidatos"]; rej += r["rejeitados"]
            dfs_val.append(df)
            if delta == DELTA_PRINCIPAL:
                por_n[N_PERTURBACOES].append(df["spearman_abs"].median())
                df2, _, _ = avaliar(x, delta, N_VERIFICACAO, SEMENTE + 400_000 + i, modelo, manifesto,
                                    dp_treino, phi_v[i], s_v[i], folhas_v[i])
                por_n[N_VERIFICACAO].append(df2["spearman_abs"].median())
        rejeicao_val[str(delta)] = rej / cand
    dif_n = float(np.median(np.abs(np.array(por_n[N_PERTURBACOES]) - np.array(por_n[N_VERIFICACAO]))))
    n_pert = N_PERTURBACOES if dif_n < LIMIAR_DIF_N else N_VERIFICACAO
    val = pd.concat(dfs_val)
    classes_val = {str(d): resumir(val[val["delta"] == d])["classes"] for d in DELTAS}
    tempos["validacao_s"] = time.perf_counter() - inicio

    # ---- 2. Teste: casos -----------------------------------------------------
    p_teste = sigmoide(log_odds(modelo, montar_pool(teste, manifesto)))
    escolhidos = escolher_casos(teste, p_teste, coluna_id)
    pos_casos = [c["posicao"] for c in escolhidos.values()]
    pos_amostra = teste.sample(N_CASOS_TESTE, random_state=SEMENTE).index.tolist()
    posicoes = pos_casos + pos_amostra
    linhas = teste.loc[posicoes]
    pool = montar_pool(linhas, manifesto)
    s0 = log_odds(modelo, pool)
    phi_p = shap_path(modelo, pool)[0]
    phi_i = shap_interv(modelo, pool, pool_ref)[0]
    folhas0 = modelo.calc_leaf_indexes(pool)

    # ---- Bloco A: repetição --------------------------------------------------
    inicio = time.perf_counter()
    pool3 = montar_pool(linhas.iloc[:3], manifesto)
    ref_path = modelo.get_feature_importance(data=pool3, **PARAMETROS_SHAP)
    repeticao = {"path": [], "path_threads": {}, "interv": []}
    for _ in range(N_REPETICOES):
        repeticao["path"].append(float(np.abs(modelo.get_feature_importance(data=pool3, **PARAMETROS_SHAP)
                                              - ref_path).max()))
    for t in THREADS_REPETICAO:
        params = {**PARAMETROS_SHAP, "thread_count": t}
        repeticao["path_threads"][str(t)] = float(np.abs(modelo.get_feature_importance(data=pool3, **params)
                                                        - ref_path).max())
    ref_interv = modelo.get_feature_importance(data=pool3, reference_data=pool_ref, **PARAMETROS_SHAP)
    for _ in range(N_REPETICOES):
        repeticao["interv"].append(float(np.abs(
            modelo.get_feature_importance(data=pool3, reference_data=pool_ref, **PARAMETROS_SHAP)
            - ref_interv).max()))
    tempos["repeticao_s"] = time.perf_counter() - inicio

    # ---- Bloco B: perturbação ------------------------------------------------
    inicio = time.perf_counter()
    todos, rejeicao, tempos_expl = [], {}, {"path": [], "interv": []}
    for d_i, delta in enumerate(DELTAS):
        cand = rej = 0
        for i in range(len(posicoes)):
            com_interv = True  # revisão: antes só i < 3 ou delta == DELTA_PRINCIPAL
            df, r, t = avaliar(linhas.iloc[i], delta, n_pert, SEMENTE + 500_000 + 1000 * d_i + i, modelo,
                               manifesto, dp_treino, phi_p[i], s0[i], folhas0[i],
                               pool_ref if com_interv else None, phi_i[i])
            cand += r["candidatos"]; rej += r["rejeitados"]
            df.insert(0, "grupo", list(escolhidos)[i] if i < 3 else "amostra")
            df.insert(1, "solicitacao_id", linhas.iloc[i][coluna_id])
            todos.append(df)
            for metodo, v in t.items():
                tempos_expl[metodo].append(v)
        rejeicao[str(delta)] = rej / cand
    tabela = pd.concat(todos, ignore_index=True)
    tempos["perturbacao_teste_s"] = time.perf_counter() - inicio
    tempos["explicacao_por_perturbacao_path_ms"] = 1000 * float(np.median(tempos_expl["path"]))
    tempos["explicacao_por_perturbacao_interv_ms"] = 1000 * float(np.median(tempos_expl["interv"]))

    # ---- Resumos -------------------------------------------------------------
    amostra = tabela[tabela["grupo"] == "amostra"]
    resumo_delta = {m: {str(d): resumir(amostra[(amostra["metodo"] == m) & (amostra["delta"] == d)])
                        for d in DELTAS if len(amostra[(amostra["metodo"] == m) & (amostra["delta"] == d)])}
                    for m in ("path", "interv")}
    tres = {}
    for nome in escolhidos:
        sub = tabela[tabela["grupo"] == nome]
        tres[nome] = {m: {str(d): resumir(sub[(sub["metodo"] == m) & (sub["delta"] == d)]) for d in DELTAS}
                      for m in ("path", "interv")}
        # quais features mais entram no top-3 sob a perturbação principal (path)
        ent = sub[(sub["metodo"] == "path") & (sub["delta"] == DELTA_PRINCIPAL)]["entraram_top3"].explode().dropna()
        tres[nome]["entram_top3_path_5pct"] = {features[int(j)]: int(c) for j, c in ent.value_counts().items()}
        a0 = np.sort(np.abs(phi_p[list(escolhidos).index(nome)]))[::-1]
        tres[nome]["folga_3o_4o_path"] = float(a0[2] - a0[3])

    # Régua: discordância path x interventional nos mesmos 200 casos
    regua = comparar_explicacoes(phi_p[3:], phi_i[3:])
    regua_resumo = {"spearman_abs_mediana": float(regua["spearman_abs"].median()),
                    "jaccard_top3_media": float(regua["jaccard_top3"].mean()),
                    "dif_rel_l1_mediana": float(regua["dif_rel_l1"].median())}

    # Problemáticas: por caso (quantos casos têm alguma) e qual feature está envolvida
    princ = amostra[(amostra["metodo"] == "path") & (amostra["delta"] == DELTA_PRINCIPAL)]
    por_caso = princ.groupby("solicitacao_id").agg(
        spearman_abs_mediana=("spearman_abs", "median"), frac_identica=("classe", lambda c: (c == "idêntica").mean()),
        frac_problematico=("classe", lambda c: c.str.startswith("problemático").mean()),
        frac_texto_igual=("texto_igual", "mean"), arvores_trocadas_mediana=("arvores_trocadas", "median"))
    casos_com_problema = float((por_caso["frac_problematico"] > 0).mean())

    # ---- Saídas --------------------------------------------------------------
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    pasta_fig = PASTA_RESULTADOS / "figuras"
    pasta_fig.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(PASTA_RESULTADOS / "parte4_por_perturbacao.csv", index=False)
    por_caso.to_csv(PASTA_RESULTADOS / "parte4_por_caso.csv")
    desenhar_curvas(resumo_delta, pasta_fig / "parte4_curvas_delta.png")
    desenhar_dispersao(tabela[tabela["grupo"] == "amostra"], pasta_fig / "parte4_mudanca_previsao_vs_explicacao.png")

    saida = {
        "escolhas_declaradas": {
            "deltas": DELTAS, "delta_principal": DELTA_PRINCIPAL, "n_perturbacoes": N_PERTURBACOES,
            "perturbacao": "monetárias x(1+e); frações x + e*DP_treino; meses x(1+e) arredondado; e ~ U(-δ, δ); "
                           "fixas: setor, canal, prazo, atrasos, consultas; corte no domínio; rejeição pelas 5 regras",
            "dp_treino_fracoes": dp_treino,
            "limiares": {"ds_igual": LIMIAR_DS_IGUAL, "ds_grande": LIMIAR_DS_GRANDE,
                         "phi_sinal": LIMIAR_PHI_SINAL, "empate": LIMIAR_EMPATE},
            "ordem_classificacao": CLASSES,
            "interventional": "treino completo como referência; todos os δ e casos, mesmas versões do path",
            "n_casos_teste": N_CASOS_TESTE, "semente": SEMENTE,
        },
        "validacao": {"rejeicao_por_delta": rejeicao_val, "dif_mediana_spearman_50_vs_200": dif_n,
                      "n_perturbacoes_usado": n_pert, "classes_por_delta_path": classes_val},
        "repeticao": repeticao,
        "rejeicao_teste_por_delta": rejeicao,
        "resumo_200_casos": resumo_delta,
        "casos_com_alguma_problematica_path_5pct": casos_com_problema,
        "regua_path_vs_interv": regua_resumo,
        "tres_casos": tres,
        "tempos": tempos,
    }
    (PASTA_RESULTADOS / "parte4_estabilidade.json").write_text(
        json.dumps(saida, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # ---- Terminal ------------------------------------------------------------
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    print("== Validação ==")
    print("rejeição por δ:", {k: round(v, 3) for k, v in rejeicao_val.items()})
    print(f"Spearman mediano 50 vs 200 perturbações: diferença {dif_n:.4f} -> N = {n_pert}")
    print(pd.DataFrame(classes_val).to_string(float_format=fmt))
    print("\n== Bloco A: repetição (diferença absoluta máxima nos phi) ==")
    print(json.dumps(repeticao, indent=1))
    print("\n== Rejeição no teste ==", {k: round(v, 3) for k, v in rejeicao.items()})
    print("\n== 200 casos: resumo por método e δ ==")
    for m, por_d in resumo_delta.items():
        t = pd.DataFrame({d: {k: v for k, v in r.items() if k != "classes"} for d, r in por_d.items()})
        print(f"-- {m}\n{t.to_string(float_format=fmt)}")
        print(pd.DataFrame({d: r["classes"] for d, r in por_d.items()}).to_string(float_format=fmt))
    print(f"\ncasos com alguma perturbação problemática (path, 5%): {casos_com_problema:.3f}")
    print("régua path x interv (mesmos 200 casos):", {k: round(v, 3) for k, v in regua_resumo.items()})
    print("\n== Três casos (path, δ = 5%; interv entre parênteses) ==")
    for nome, r in tres.items():
        p, iv = r["path"][str(DELTA_PRINCIPAL)], r["interv"][str(DELTA_PRINCIPAL)]
        print(f"{nome}: idêntica {p['frac_identica']:.2f} | Spearman {p['spearman_abs_mediana']:.3f} "
              f"({iv['spearman_abs_mediana']:.3f}) | top-3 mudou {p['frac_top3_mudou']:.2f} "
              f"({iv['frac_top3_mudou']:.2f}) | texto igual {p['frac_texto_igual']:.2f} "
              f"({iv['frac_texto_igual']:.2f}) | problemático {p['frac_problematico']:.2f} "
              f"({iv['frac_problematico']:.2f}) | |Δs| {p['abs_ds_mediana']:.3f} | árvores "
              f"{p['arvores_trocadas_mediana']:.0f} | folga 3º-4º {r['folga_3o_4o_path']:.3f}")
        print(f"   classes path: { {k: round(v, 2) for k, v in p['classes'].items() if v > 0} }")
        print(f"   entram no top-3: {r['entram_top3_path_5pct']}")
        for d in DELTAS:
            q = r["path"][str(d)]
            print(f"   δ={d:.2f}: Spearman {q['spearman_abs_mediana']:.3f}, top-3 mudou {q['frac_top3_mudou']:.2f}, "
                  f"problemático {q['frac_problematico']:.2f}")
    print("\n== Tempos ==", {k: round(v, 3) for k, v in tempos.items()})


if __name__ == "__main__":
    main()

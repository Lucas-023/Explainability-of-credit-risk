"""Parte 3 — fidelidade das explicações ao modelo.

Critério principal: correlação de fidelidade (faithfulness correlation).
Para cada caso, sorteamos subconjuntos S de features e comparamos
    efeito previsto  = soma dos phi de S
    efeito real      = log-odds(x) - média do log-odds com S trocado por M linhas do treino
Métricas por caso: correlação de Pearson, inclinação (real ~ previsto) e erro relativo.

Bases de comparação: path-dependent x interventional (treino completo) x
explicação embaralhada (os mesmos phi do path atribuídos a features sorteadas).
Complemento: efeito real de remover os 5 fatores mostrados ao leigo vs 5 features aleatórias.

Não existe operador de remoção neutro: cada um favorece o método construído com ele.
Por isso usamos três versões do "efeito real":
  MARGINAL (principal): S trocado por M linhas do treino. É a operação que define o
      interventional -> favorece o interventional por construção. Pergunta "fiel ao modelo".
  MARGINAL FILTRADA (nível 1): a mesma, descartando as linhas geradas que violam as
      relações do dicionário (empresas impossíveis). Mede quanto as empresas impossíveis
      pesam no resultado; também contamos a fração de linhas impossíveis.
  CONDICIONAL k vizinhos (nível 2): S preenchido pelas k empresas do treino mais
      parecidas com x nas features mantidas. Próxima da ideia do path-dependent.
      Pergunta "fiel aos dados". Desenho cruzado: 2 métodos x 2 operadores.

Etapas:
1. VALIDAÇÃO: escolher M, conferir o número de subconjuntos e escolher k.
2. TESTE: 3 casos da Parte 2 + 200 casos sorteados, rodado uma vez.

Uso (na raiz do pacote):
    uv run --frozen python solucao/parte3_fidelidade.py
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
    PASTA_RESULTADOS, SEMENTE, VizinhosCondicionais, carregar_tudo, linhas_com_remocao, log_odds,
    log_odds_sem, montar_pool, montar_referencia, shap_interv, shap_path, sigmoide,
    sortear_subconjuntos, violacoes,
)
from parte2_casos import escolher_casos  # noqa: E402

# ---- Escolhas declaradas ANTES de rodar no teste ----------------------------
N_SUBCONJUNTOS = 100
# Revisão (validação): a 1ª execução media o DP com 3 sementes, ruidoso demais; com 10
# sementes o DP cai como 1/raiz(M) e só M = 4000 fica abaixo do limiar. Ver anotações.
CANDIDATOS_M = [200, 1000, 4000]
SEMENTES_M = [SEMENTE + k for k in range(10)]
LIMIAR_DP_M = 0.02          # regra: menor M com desvio-padrão mediano entre sementes < 0,02 log-odds
N_SUBCONJ_VERIFICACAO = 400  # conferência: correlação com 100 vs 400 subconjuntos
LIMIAR_DIF_CORRELACAO = 0.02
N_CASOS_VALIDACAO = 20
N_CASOS_TESTE = 200
N_EMBARALHAMENTOS = 20
TOP_K = 5
N_ALEATORIOS_TOP = 50
FAIXAS_TAMANHO = [(1, 3), (4, 9), (10, 15), (16, 19)]
# Nível 1 (marginal filtrada): um grupo entra na conta só se sobrarem pelo menos
# MIN_LINHAS_PLAUSIVEIS das M linhas; um caso entra só com pelo menos MIN_GRUPOS_FILTRADO grupos.
MIN_LINHAS_PLAUSIVEIS = 200
MIN_GRUPOS_FILTRADO = 20
# Nível 2 (condicional): k escolhido na validação pelo menor erro quadrático médio ao
# prever f(x) a partir das features mantidas. Justificativa: a esperança condicional
# E[f(X) | features mantidas] é exatamente o previsor de menor erro quadrático de f(X);
# então, entre estimativas dela, a de menor erro fora da amostra é a mais próxima.
CANDIDATOS_K = [10, 30, 100, 300]
N_CASOS_VALIDACAO_K = 200
# -----------------------------------------------------------------------------

COR_PATH = "#257de0"
COR_INTERV = "#f47230"
COR_EMB = "#9c9c9c"
TINTA, TINTA_SEC, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def metricas(previsto: np.ndarray, real: np.ndarray) -> dict:
    return {
        "correlacao": float(np.corrcoef(previsto, real)[0, 1]),
        "inclinacao": float(np.polyfit(previsto, real, 1)[0]),
        "erro_relativo": float(np.abs(real - previsto).mean() / np.abs(real).mean()),
    }


# ---------------------------------------------------------------------------
# 1. Validação
# ---------------------------------------------------------------------------

def escolher_M(modelo, manifesto, treino, casos: pd.DataFrame) -> tuple[int, list[dict]]:
    rng = np.random.default_rng(SEMENTE)
    subconj = sortear_subconjuntos(20, len(manifesto["features"]), rng)
    linhas = []
    for M in CANDIDATOS_M:
        refs = [treino.sample(M, random_state=s) for s in SEMENTES_M]
        dps, tempos = [], []
        for _, x in casos.iterrows():
            inicio = time.perf_counter()
            valores = np.array([log_odds_sem(modelo, manifesto, x, subconj, r) for r in refs])
            tempos.append((time.perf_counter() - inicio) / len(refs))
            dps.append(valores.std(axis=0, ddof=1))
        linhas.append({"M": M, "dp_mediano": float(np.median(np.concatenate(dps))),
                       "dp_p90": float(np.percentile(np.concatenate(dps), 90)),
                       "tempo_por_caso_20_subconj_s": float(np.median(tempos))})
    aprovados = [l["M"] for l in linhas if l["dp_mediano"] < LIMIAR_DP_M]
    return (min(aprovados) if aprovados else max(CANDIDATOS_M)), linhas


def conferir_n_subconjuntos(modelo, manifesto, casos: pd.DataFrame, referencia) -> dict:
    """Correlação (path) com 100 subconjuntos vs com 400 subconjuntos independentes."""
    phi, _ = shap_path(modelo, montar_pool(casos, manifesto))
    s = log_odds(modelo, montar_pool(casos, manifesto))
    difs = []
    for i, (_, x) in enumerate(casos.iterrows()):
        correl = []
        for n, semente in ((N_SUBCONJUNTOS, SEMENTE + 10 + i), (N_SUBCONJ_VERIFICACAO, SEMENTE + 1000 + i)):
            S = sortear_subconjuntos(n, phi.shape[1], np.random.default_rng(semente))
            real = s[i] - log_odds_sem(modelo, manifesto, x, S, referencia)
            correl.append(metricas(S @ phi[i], real)["correlacao"])
        difs.append(abs(correl[0] - correl[1]))
    mediana = float(np.median(difs))
    return {"dif_abs_mediana": mediana, "dif_abs_max": float(np.max(difs)),
            "manter_100": mediana <= LIMIAR_DIF_CORRELACAO}


def escolher_k(modelo, manifesto, viz: VizinhosCondicionais, casos: pd.DataFrame,
               casos_marginal: pd.DataFrame, referencia) -> tuple[int, list[dict], dict]:
    """Erro quadrático médio de v(mantidas) como previsor de f(x), por k.

    Inclui, só como contexto, o mesmo erro para o operador marginal (em menos casos, por custo).
    """
    s = log_odds(modelo, montar_pool(casos, manifesto))
    n_f = len(manifesto["features"])
    erros = {k: [] for k in CANDIDATOS_K}
    viol = {k: [] for k in CANDIDATOS_K}
    for i, (_, x) in enumerate(casos.iterrows()):
        S = sortear_subconjuntos(N_SUBCONJUNTOS, n_f, np.random.default_rng(SEMENTE + 20_000 + i))
        for k in CANDIDATOS_K:
            v, linhas, _ = viz.log_odds_sem(modelo, x, S, k)
            erros[k].append((s[i] - v) ** 2)
            viol[k].append(violacoes(linhas)["qualquer"].mean())
    tabela = [{"k": k, "erro_quadratico_medio": float(np.mean(np.concatenate(erros[k]))),
               "frac_linhas_impossiveis": float(np.mean(viol[k]))} for k in CANDIDATOS_K]
    k_escolhido = min(tabela, key=lambda l: l["erro_quadratico_medio"])["k"]

    # Contexto: o mesmo erro com remoção marginal (casos da escolha de M).
    s_m = log_odds(modelo, montar_pool(casos_marginal, manifesto))
    err_m, err_k = [], []
    for i, (_, x) in enumerate(casos_marginal.iterrows()):
        S = sortear_subconjuntos(N_SUBCONJUNTOS, n_f, np.random.default_rng(SEMENTE + 30_000 + i))
        err_m.append((s_m[i] - log_odds_sem(modelo, manifesto, x, S, referencia)) ** 2)
        err_k.append((s_m[i] - viz.log_odds_sem(modelo, x, S, k_escolhido)[0]) ** 2)
    contexto = {"n_casos": len(casos_marginal),
                "erro_quadratico_medio_marginal": float(np.mean(np.concatenate(err_m))),
                "erro_quadratico_medio_condicional_k_escolhido": float(np.mean(np.concatenate(err_k)))}
    return k_escolhido, tabela, contexto


# ---------------------------------------------------------------------------
# 2. Teste
# ---------------------------------------------------------------------------

def avaliar_caso(i, x, s_x, phi_p, phi_i, modelo, manifesto, referencia, n_subconj,
                 viz: VizinhosCondicionais, k: int) -> dict:
    n_f = len(phi_p)
    rng = np.random.default_rng(SEMENTE + 100_000 + i)
    S = sortear_subconjuntos(n_subconj, n_f, rng)

    # Subconjuntos extras do complemento: top-5 de cada método e 50 conjuntos aleatórios de 5.
    top_p = np.zeros(n_f, dtype=bool); top_p[np.argsort(-np.abs(phi_p))[:TOP_K]] = True
    top_i = np.zeros(n_f, dtype=bool); top_i[np.argsort(-np.abs(phi_i))[:TOP_K]] = True
    aleat = np.zeros((N_ALEATORIOS_TOP, n_f), dtype=bool)
    for r in range(N_ALEATORIOS_TOP):
        aleat[r, rng.choice(n_f, size=TOP_K, replace=False)] = True

    # Ao final, as 19 remoções individuais (uma feature por vez) do top-5 sem cancelamento.
    todos = np.vstack([S, top_p, top_i, aleat, np.eye(n_f, dtype=bool)])
    M = len(referencia)
    linhas = linhas_com_remocao(manifesto, x, todos, referencia, np.tile(np.arange(M), (len(todos), 1)))
    por_linha = log_odds(modelo, montar_pool(linhas, manifesto)).reshape(len(todos), M)
    real_todos = s_x - por_linha.mean(axis=1)
    real = real_todos[:n_subconj]
    real_top_p, real_top_i = real_todos[n_subconj], real_todos[n_subconj + 1]
    real_aleat = real_todos[n_subconj + 2: n_subconj + 2 + N_ALEATORIOS_TOP]
    efeito_individual = np.abs(real_todos[-n_f:])  # |efeito de remover só a feature j|

    res = {"path": metricas(S @ phi_p, real), "interv": metricas(S @ phi_i, real)}
    emb = [metricas(S @ rng.permutation(phi_p), real) for _ in range(N_EMBARALHAMENTOS)]
    res["embaralhada"] = {k: float(np.mean([e[k] for e in emb])) for k in emb[0]}

    res["top5"] = {
        "path": {"previsto": float(phi_p[top_p].sum()), "real": float(real_top_p),
                 "frac_aleatorios_com_efeito_maior": float((np.abs(real_aleat) >= abs(real_top_p)).mean())},
        "interv": {"previsto": float(phi_i[top_i].sum()), "real": float(real_top_i),
                   "frac_aleatorios_com_efeito_maior": float((np.abs(real_aleat) >= abs(real_top_i)).mean())},
        "aleatorios_media_abs_real": float(np.abs(real_aleat).mean()),
        "aleatorios_p90_abs_real": float(np.percentile(np.abs(real_aleat), 90)),
    }
    # Top-5 SEM cancelamento (post hoc): pontuação de um conjunto = soma dos |efeito individual|
    # dos seus membros. Os mesmos 50 conjuntos aleatórios. "Ótimo" = os 5 maiores efeitos individuais.
    pont_aleat = aleat.astype(float) @ efeito_individual
    otimo = np.sort(efeito_individual)[-TOP_K:].sum()
    top_ind = set(np.argsort(-efeito_individual)[:TOP_K])
    for metodo, top in (("path", top_p), ("interv", top_i)):
        pont = float(efeito_individual[top].sum())
        res["top5"][metodo].update({
            "ind_pontuacao": pont,
            "ind_frac_aleatorios_maior": float((pont_aleat >= pont).mean()),
            "ind_razao_otimo": float(pont / otimo),
            "ind_sobreposicao": len(set(np.flatnonzero(top)) & top_ind),
        })
    res["top5"]["ind_aleatorios_media"] = float(pont_aleat.mean())
    # Para o detalhamento por tamanho e para os gráficos.
    res["_pontos"] = {"tamanho": S.sum(axis=1), "real": real, "prev_path": S @ phi_p, "prev_interv": S @ phi_i,
                      "prev_emb": S @ rng.permutation(phi_p)}

    # ---- Nível 1: empresas impossíveis na remoção marginal ----------------------
    regras = violacoes(linhas.iloc[: n_subconj * M])
    impossivel = regras["qualquer"].to_numpy().reshape(n_subconj, M)
    # Sensibilidade: filtrando só pelas 4 regras do dicionário.
    plaus_dic = ~regras["qualquer_dicionario"].to_numpy().reshape(n_subconj, M)
    n_dic = plaus_dic.sum(axis=1)
    usar_dic = n_dic >= MIN_LINHAS_PLAUSIVEIS
    real_dic = s_x - (por_linha[:n_subconj] * plaus_dic).sum(axis=1) / np.maximum(n_dic, 1)
    for metodo, phi in (("path", phi_p), ("interv", phi_i)):
        res[f"{metodo}_filtdic"] = (metricas(S[usar_dic] @ phi, real_dic[usar_dic])
                                    if usar_dic.sum() >= MIN_GRUPOS_FILTRADO else {"correlacao": np.nan})
    res["_violacoes_marginal"] = {"n_linhas": n_subconj * M,
                                  **{r: int(regras[r].sum()) for r in regras.columns}}
    frac_imp = impossivel.mean(axis=1)
    plausiveis = ~impossivel
    n_plaus = plausiveis.sum(axis=1)
    usar = n_plaus >= MIN_LINHAS_PLAUSIVEIS
    media_filtrada = np.where(usar, (por_linha[:n_subconj] * plausiveis).sum(axis=1) / np.maximum(n_plaus, 1),
                              np.nan)
    real_filt = s_x - media_filtrada
    perms = [rng.permutation(n_f) for _ in range(N_EMBARALHAMENTOS)]
    if usar.sum() >= MIN_GRUPOS_FILTRADO:
        Su, rf = S[usar], real_filt[usar]
        res["path_filt"] = metricas(Su @ phi_p, rf)
        res["interv_filt"] = metricas(Su @ phi_i, rf)
        emb = [metricas(Su @ phi_p[pm], rf) for pm in perms]
        res["embaralhada_filt"] = {kk: float(np.mean([e[kk] for e in emb])) for kk in emb[0]}
    else:
        nan = {"correlacao": np.nan, "inclinacao": np.nan, "erro_relativo": np.nan}
        res["path_filt"], res["interv_filt"], res["embaralhada_filt"] = nan, nan, nan
    res["n_grupos_filtrado"] = int(usar.sum())
    # quanto o efeito real muda ao jogar fora as empresas impossíveis
    res["_dif_filtrada"] = np.abs(real_filt - real)[usar]

    # ---- Nível 2: remoção condicional (k vizinhos) -----------------------------
    v_cond, linhas_cond, ep_cond = viz.log_odds_sem(modelo, x, S, k)
    real_cond = s_x - v_cond

    # ---- Ruído da média (erro-padrão) e o teto de correlação que ele impõe -------
    # Se o efeito real medido = verdadeiro + ruído independente, a correlação máxima
    # possível (com uma explicação perfeita) é raiz(1 - média(ep^2) / variância(efeito medido)).
    ep_marg = por_linha[:n_subconj].std(axis=1, ddof=1) / np.sqrt(M)

    def teto(ep, efeito):
        return float(np.sqrt(max(0.0, 1 - np.mean(ep ** 2) / np.var(efeito, ddof=1))))

    res["ruido"] = {"ep_mediano_marg": float(np.median(ep_marg)), "ep_mediano_cond": float(np.median(ep_cond)),
                    "teto_corr_marg": teto(ep_marg, real), "teto_corr_cond": teto(ep_cond, real_cond)}
    regras_c = violacoes(linhas_cond)
    res["_violacoes_condicional"] = {"n_linhas": len(linhas_cond),
                                     **{r: int(regras_c[r].sum()) for r in regras_c.columns}}
    res["path_cond"] = metricas(S @ phi_p, real_cond)
    res["interv_cond"] = metricas(S @ phi_i, real_cond)
    emb = [metricas(S @ phi_p[pm], real_cond) for pm in perms]
    res["embaralhada_cond"] = {kk: float(np.mean([e[kk] for e in emb])) for kk in emb[0]}
    res["_pontos"].update({"real_cond": real_cond, "frac_imp_marg": frac_imp,
                           "frac_imp_cond": regras_c["qualquer"].to_numpy().reshape(n_subconj, k).mean(axis=1)})
    return res


def desenhar_dispersao(casos_detalhe: list[tuple[str, str, dict]], M: int, k: int, caminho) -> None:
    fig, eixos = plt.subplots(2, 3, figsize=(13, 8.4), dpi=150)
    linhas_fig = [("real", f"remoção marginal ({M} empresas do treino)"),
                  ("real_cond", f"remoção condicional ({k} vizinhos)")]
    for r, (chave, rotulo_op) in enumerate(linhas_fig):
        for ax, (nome, id_caso, pts) in zip(eixos[r], casos_detalhe):
            tudo = np.concatenate([pts[chave], pts["prev_path"], pts["prev_interv"]])
            lo, hi = tudo.min() - 0.1, tudo.max() + 0.1
            ax.plot([lo, hi], [lo, hi], color=EIXO, linestyle="--", linewidth=1.2, zorder=1)
            ax.scatter(pts["prev_path"], pts[chave], s=22, color=COR_PATH, edgecolor="white", linewidth=0.8,
                       label="path-dependent", zorder=3)
            ax.scatter(pts["prev_interv"], pts[chave], s=22, color=COR_INTERV, edgecolor="white", linewidth=0.8,
                       label="interventional", zorder=2)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_title(f"{nome} — {id_caso}\n{rotulo_op}", loc="left", fontsize=9.5, color=TINTA)
            ax.set_xlabel("Efeito previsto (soma dos phi do grupo)", fontsize=8.5, color=TINTA_SEC)
            ax.grid(color=GRADE, linewidth=0.8); ax.set_axisbelow(True)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
            for lado in ("left", "bottom"):
                ax.spines[lado].set_color(EIXO)
            ax.tick_params(colors=TINTA_SEC, length=0, labelsize=8)
        eixos[r][0].set_ylabel("Efeito real no log-odds ao remover o grupo", fontsize=8.5, color=TINTA_SEC)
    eixos[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.01, "Cada ponto é um grupo de features removido. "
             "Linha tracejada: efeito real = efeito previsto (fidelidade perfeita).", fontsize=7.5, color=TINTA_SEC)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(caminho)
    plt.close(fig)


def desenhar_distribuicao(tabela: pd.DataFrame, k: int, caminho) -> None:
    fig, eixos = plt.subplots(1, 2, figsize=(12, 3.4), dpi=150, sharey=True)
    for ax, (sufixo, titulo) in zip(eixos, [("", "Remoção marginal"), ("_cond", f"Remoção condicional ({k} vizinhos)")]):
        series = [("embaralhada (piso)", f"corr_embaralhada{sufixo}", COR_EMB),
                  ("interventional", f"corr_interv{sufixo}", COR_INTERV),
                  ("path-dependent", f"corr_path{sufixo}", COR_PATH)]
        rng = np.random.default_rng(0)
        for y, (rotulo, coluna, cor) in enumerate(series):
            valores = tabela[coluna].to_numpy()
            ax.scatter(valores, y + rng.uniform(-0.18, 0.18, len(valores)), s=10, color=cor, alpha=0.55,
                       edgecolor="none")
            med = np.median(valores)
            ax.plot([med, med], [y - 0.3, y + 0.3], color=TINTA, linewidth=2)
            ax.text(med, y + 0.36, f"mediana {med:.3f}".replace(".", ","), ha="center", fontsize=8, color=TINTA)
        ax.set_yticks(range(len(series)), [s[0] for s in series], fontsize=9, color=TINTA)
        ax.set_title(titulo, loc="left", fontsize=10, color=TINTA)
        ax.set_xlabel("Correlação de fidelidade por caso (200 casos do teste)", fontsize=9, color=TINTA_SEC)
        ax.set_ylim(-0.6, len(series) - 0.2)
        ax.grid(axis="x", color=GRADE, linewidth=0.8); ax.set_axisbelow(True)
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color(EIXO)
        ax.tick_params(colors=TINTA_SEC, length=0)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def main() -> None:
    tempos = {}
    modelo, manifesto, dados = carregar_tudo()
    treino, validacao, teste = dados["treino"], dados["validacao"], dados["teste"]
    features, coluna_id = manifesto["features"], manifesto["id"]

    # ---- 1. Validação --------------------------------------------------------
    inicio = time.perf_counter()
    casos_val = validacao.sample(N_CASOS_VALIDACAO, random_state=SEMENTE + 7)
    M, tabela_M = escolher_M(modelo, manifesto, treino, casos_val)
    referencia = treino.sample(M, random_state=SEMENTE)
    conferencia = conferir_n_subconjuntos(modelo, manifesto, casos_val, referencia)
    n_subconj = N_SUBCONJUNTOS if conferencia["manter_100"] else N_SUBCONJ_VERIFICACAO
    tempos["validacao_M_s"] = time.perf_counter() - inicio

    inicio = time.perf_counter()
    viz = VizinhosCondicionais(treino, manifesto, modelo)
    tempos["preparo_vizinhos_s"] = time.perf_counter() - inicio
    inicio = time.perf_counter()
    casos_val_k = validacao.sample(N_CASOS_VALIDACAO_K, random_state=SEMENTE + 8)
    k, tabela_k, contexto_k = escolher_k(modelo, manifesto, viz, casos_val_k, casos_val, referencia)
    tempos["validacao_k_s"] = time.perf_counter() - inicio

    # ---- 2. Teste ------------------------------------------------------------
    inicio = time.perf_counter()
    p_teste = sigmoide(log_odds(modelo, montar_pool(teste, manifesto)))
    escolhidos = escolher_casos(teste, p_teste, coluna_id)
    pos_casos = [c["posicao"] for c in escolhidos.values()]
    pos_amostra = teste.sample(N_CASOS_TESTE, random_state=SEMENTE).index.tolist()
    posicoes = pos_casos + pos_amostra
    linhas = teste.loc[posicoes]
    pool = montar_pool(linhas, manifesto)
    s = log_odds(modelo, pool)
    phi_p, base_p = shap_path(modelo, pool)
    pool_ref_completo, _ = montar_referencia(treino, len(treino), SEMENTE, manifesto)
    phi_i, _ = shap_interv(modelo, pool, pool_ref_completo)
    tempos["shap_teste_s"] = time.perf_counter() - inicio

    inicio = time.perf_counter()
    resultados = []
    for i in range(len(posicoes)):
        resultados.append(avaliar_caso(i, linhas.iloc[i], s[i], phi_p[i], phi_i[i], modelo, manifesto,
                                       referencia, n_subconj, viz, k))
    tempos["avaliacao_teste_s"] = time.perf_counter() - inicio
    tempos["avaliacao_por_caso_s"] = tempos["avaliacao_teste_s"] / len(posicoes)

    # ---- Tabelas -------------------------------------------------------------
    por_caso = []
    for i, r in enumerate(resultados):
        grupo = list(escolhidos)[i] if i < 3 else "amostra"
        linha = {"grupo": grupo, "solicitacao_id": linhas.iloc[i][coluna_id], "prob": float(sigmoide(s[i]))}
        for metodo in ("path", "interv", "embaralhada"):
            for sufixo in ("", "_filt", "_cond"):
                for nome_m, v in r[metodo + sufixo].items():
                    curto = nome_m.replace("correlacao", "corr").replace("inclinacao", "incl").replace(
                        "erro_relativo", "erro")
                    linha[f"{curto}_{metodo}{sufixo}"] = v
        linha["n_grupos_filtrado"] = r["n_grupos_filtrado"]
        for metodo in ("path", "interv"):
            linha[f"corr_{metodo}_filtdic"] = r[f"{metodo}_filtdic"]["correlacao"]
            t5 = r["top5"][metodo]
            linha[f"top5ind_frac_aleat_maior_{metodo}"] = t5["ind_frac_aleatorios_maior"]
            linha[f"top5ind_razao_otimo_{metodo}"] = t5["ind_razao_otimo"]
            linha[f"top5ind_sobreposicao_{metodo}"] = t5["ind_sobreposicao"]
        linha.update(r["ruido"])
        linha["frac_linhas_impossiveis_marg_dic"] = (r["_violacoes_marginal"]["qualquer_dicionario"]
                                                     / r["_violacoes_marginal"]["n_linhas"])
        linha["frac_linhas_impossiveis_marg"] = r["_violacoes_marginal"]["qualquer"] / r["_violacoes_marginal"]["n_linhas"]
        linha["frac_linhas_impossiveis_cond"] = (r["_violacoes_condicional"]["qualquer"]
                                                 / r["_violacoes_condicional"]["n_linhas"])
        for metodo in ("path", "interv"):
            t5 = r["top5"][metodo]
            linha[f"top5_prev_{metodo}"] = t5["previsto"]
            linha[f"top5_real_{metodo}"] = t5["real"]
            linha[f"top5_frac_aleat_maior_{metodo}"] = t5["frac_aleatorios_com_efeito_maior"]
        linha["top5_aleat_media_abs_real"] = r["top5"]["aleatorios_media_abs_real"]
        por_caso.append(linha)
    tabela = pd.DataFrame(por_caso)
    amostra = tabela[tabela["grupo"] == "amostra"]

    resumo = {}
    for col in [c for c in tabela.columns if c.startswith(("corr_", "incl_", "erro_"))]:
        v = amostra[col].dropna()
        resumo[col] = {"mediana": float(v.median()), "p10": float(v.quantile(0.1)),
                       "p90": float(v.quantile(0.9)), "minimo": float(v.min()), "n_casos": int(len(v))}
    resumo["path_supera_embaralhada_frac"] = float((amostra["corr_path"] > amostra["corr_embaralhada"]).mean())
    resumo["interv_supera_path_frac"] = float((amostra["corr_interv"] > amostra["corr_path"]).mean())
    resumo["top5_path_real_sobre_aleat_mediana"] = float(
        (amostra["top5_real_path"].abs() / amostra["top5_aleat_media_abs_real"]).median())
    resumo["top5_path_frac_aleat_maior_mediana"] = float(amostra["top5_frac_aleat_maior_path"].median())
    # Top-5 sem cancelamento (post hoc)
    for metodo in ("path", "interv"):
        resumo[f"top5ind_frac_aleat_maior_{metodo}_mediana"] = float(amostra[f"top5ind_frac_aleat_maior_{metodo}"].median())
        resumo[f"top5ind_frac_aleat_maior_{metodo}_media"] = float(amostra[f"top5ind_frac_aleat_maior_{metodo}"].mean())
        resumo[f"top5ind_frac_casos_nenhum_aleat_ganha_{metodo}"] = float(
            (amostra[f"top5ind_frac_aleat_maior_{metodo}"] == 0).mean())
        resumo[f"top5ind_razao_otimo_{metodo}_mediana"] = float(amostra[f"top5ind_razao_otimo_{metodo}"].median())
        resumo[f"top5ind_sobreposicao_{metodo}_media"] = float(amostra[f"top5ind_sobreposicao_{metodo}"].mean())
    resumo["top5_original_frac_casos_nenhum_aleat_ganha_path"] = float(
        (amostra["top5_frac_aleat_maior_path"] == 0).mean())
    # Ruído das médias e teto de correlação
    for col in ("ep_mediano_marg", "ep_mediano_cond", "teto_corr_marg", "teto_corr_cond"):
        resumo[f"{col}_mediana"] = float(amostra[col].median())
    resumo["frac_linhas_impossiveis_marg_dicionario_media"] = float(amostra["frac_linhas_impossiveis_marg_dic"].mean())
    resumo["filtdic_interv_supera_path_frac"] = float(
        (amostra["corr_interv_filtdic"] > amostra["corr_path_filtdic"]).mean())
    # Desenho cruzado (nível 2)
    resumo["cond_path_supera_embaralhada_frac"] = float(
        (amostra["corr_path_cond"] > amostra["corr_embaralhada_cond"]).mean())
    resumo["cond_interv_supera_path_frac"] = float((amostra["corr_interv_cond"] > amostra["corr_path_cond"]).mean())
    filt = amostra.dropna(subset=["corr_path_filt"])
    resumo["filt_interv_supera_path_frac"] = float((filt["corr_interv_filt"] > filt["corr_path_filt"]).mean())
    resumo["filt_n_casos_com_grupos_suficientes"] = int(len(filt))
    resumo["filt_n_grupos_mediano"] = float(amostra["n_grupos_filtrado"].median())
    cruzado = {f"{metodo}": {op: float(amostra[f"corr_{metodo}{suf}"].median())
                             for op, suf in (("marginal", ""), ("marginal_filtrada", "_filt"), ("condicional", "_cond"))}
               for metodo in ("path", "interv", "embaralhada")}

    # Nível 1: empresas impossíveis por regra (200 casos, só os grupos sorteados)
    impossiveis = {}
    for chave, nome_op in (("_violacoes_marginal", "marginal"), ("_violacoes_condicional", "condicional")):
        tot = sum(r[chave]["n_linhas"] for r in resultados[3:])
        impossiveis[nome_op] = {regra: sum(r[chave][regra] for r in resultados[3:]) / tot
                                for regra in resultados[3][chave] if regra != "n_linhas"}
    dif_filtrada = np.concatenate([r["_dif_filtrada"] for r in resultados[3:]])
    impossiveis["dif_abs_efeito_real_filtrado_vs_marginal"] = {
        "mediana": float(np.median(dif_filtrada)), "p90": float(np.percentile(dif_filtrada, 90))}

    # Erro absoluto mediano por faixa de tamanho do subconjunto (amostra de 200 casos).
    pts = [r["_pontos"] for r in resultados[3:]]
    tam = np.concatenate([p["tamanho"] for p in pts])
    real_all = np.concatenate([p["real"] for p in pts])
    real_cond_all = np.concatenate([p["real_cond"] for p in pts])
    por_tamanho = []
    for a, b in FAIXAS_TAMANHO:
        msk = (tam >= a) & (tam <= b)
        linha = {"faixa": f"{a}-{b}", "n_pontos": int(msk.sum()),
                 "media_abs_efeito_real": float(np.abs(real_all[msk]).mean()),
                 "media_abs_efeito_real_cond": float(np.abs(real_cond_all[msk]).mean()),
                 "frac_impossiveis_marg": float(np.concatenate([p["frac_imp_marg"] for p in pts])[msk].mean()),
                 "frac_impossiveis_cond": float(np.concatenate([p["frac_imp_cond"] for p in pts])[msk].mean())}
        for metodo, chave in (("path", "prev_path"), ("interv", "prev_interv"), ("embaralhada", "prev_emb")):
            prev = np.concatenate([p[chave] for p in pts])
            linha[f"erro_abs_mediano_{metodo}"] = float(np.median(np.abs(real_all[msk] - prev[msk])))
            if metodo != "embaralhada":
                linha[f"erro_abs_mediano_{metodo}_cond"] = float(np.median(np.abs(real_cond_all[msk] - prev[msk])))
        por_tamanho.append(linha)

    PASTA_RESULTADOS.mkdir(exist_ok=True)
    pasta_fig = PASTA_RESULTADOS / "figuras"
    pasta_fig.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(PASTA_RESULTADOS / "parte3_por_caso.csv", index=False)
    desenhar_dispersao([(nome, linhas.iloc[i][coluna_id], resultados[i]["_pontos"])
                        for i, nome in enumerate(["Caso baixo", "Caso intermediário", "Caso alto"])],
                       M, k, pasta_fig / "parte3_dispersao_casos.png")
    desenhar_distribuicao(amostra, k, pasta_fig / "parte3_distribuicao_correlacao.png")

    saida = {
        "escolhas_declaradas": {
            "operador_remocao": "marginal: colunas de S trocadas por M linhas do treino, média do log-odds",
            "candidatos_M": CANDIDATOS_M, "regra_M": f"menor M com DP mediano entre sementes < {LIMIAR_DP_M}",
            "n_subconjuntos": N_SUBCONJUNTOS, "sorteio": "tamanho uniforme 1..19, depois features ao acaso",
            "n_casos_teste": N_CASOS_TESTE, "semente_amostra_teste": SEMENTE,
            "n_embaralhamentos": N_EMBARALHAMENTOS, "top_k": TOP_K, "n_aleatorios_top": N_ALEATORIOS_TOP,
            "operador_filtrado": f"marginal descartando linhas que violam as 5 regras; grupo exige >= "
                                 f"{MIN_LINHAS_PLAUSIVEIS} linhas plausíveis; caso exige >= {MIN_GRUPOS_FILTRADO} grupos",
            "operador_condicional": "k vizinhos no treino nas features mantidas; numéricas em percentil do treino, "
                                    "categóricas 0/1; S = todas -> média do treino",
            "top5_sem_cancelamento_post_hoc": "pontuação = soma dos |efeito de remover só a feature j| "
                                              "(remoção marginal); top-5 mostrado vs os mesmos 50 conjuntos aleatórios",
            "ruido_media": "erro-padrão = DP das previsões / raiz(n linhas); teto = raiz(1 - média(ep^2)/var(efeito))",
            "candidatos_k": CANDIDATOS_K, "regra_k": "menor erro quadrático médio de v(mantidas) ao prever f(x) "
                                                     f"em {N_CASOS_VALIDACAO_K} casos da validação",
        },
        "validacao": {"tabela_M": tabela_M, "M_escolhido": M, "conferencia_n_subconjuntos": conferencia,
                      "n_subconjuntos_usado": n_subconj, "tabela_k": tabela_k, "k_escolhido": k,
                      "contexto_k": contexto_k},
        "tres_casos": tabela[tabela["grupo"] != "amostra"].to_dict(orient="records"),
        "resumo_200_casos": resumo,
        "desenho_cruzado_correlacao_mediana": cruzado,
        "empresas_impossiveis": impossiveis,
        "por_tamanho_subconjunto": por_tamanho,
        "tempos": tempos,
    }
    (PASTA_RESULTADOS / "parte3_fidelidade.json").write_text(
        json.dumps(saida, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # ---- Terminal ------------------------------------------------------------
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    print("== Validação: escolha de M ==")
    print(pd.DataFrame(tabela_M).to_string(index=False, float_format=fmt))
    print(f"M escolhido: {M} | conferência 100 vs 400 subconjuntos: {conferencia} | usado: {n_subconj}")
    print("\n== Validação: escolha de k (condicional) ==")
    print(pd.DataFrame(tabela_k).to_string(index=False, float_format=fmt))
    print(f"k escolhido: {k} | contexto: {contexto_k}")
    print("\n== Três casos ==")
    cols = ["grupo", "solicitacao_id", "prob", "corr_path", "corr_interv", "corr_embaralhada",
            "corr_path_filt", "corr_interv_filt", "n_grupos_filtrado", "frac_linhas_impossiveis_marg",
            "corr_path_cond", "corr_interv_cond", "corr_embaralhada_cond", "frac_linhas_impossiveis_cond",
            "ep_mediano_marg", "ep_mediano_cond", "teto_corr_marg", "teto_corr_cond",
            "top5ind_frac_aleat_maior_path", "top5ind_razao_otimo_path", "top5ind_sobreposicao_path",
            "incl_path", "incl_interv", "erro_path", "erro_interv", "erro_embaralhada",
            "top5_prev_path", "top5_real_path", "top5_frac_aleat_maior_path", "top5_aleat_media_abs_real"]
    print(tabela[tabela["grupo"] != "amostra"][cols].T.to_string(float_format=fmt))
    print("\n== 200 casos do teste ==")
    print(pd.DataFrame({k: v for k, v in resumo.items() if isinstance(v, dict)}).T.to_string(float_format=fmt))
    for chave, v in resumo.items():
        if not isinstance(v, dict):
            print(f"  {chave}: {v:.3f}")
    print("\n== Desenho cruzado: correlação mediana (200 casos) ==")
    print(pd.DataFrame(cruzado).T.to_string(float_format=fmt))
    print("\n== Fração de linhas impossíveis (regras do dicionário/gerador) ==")
    print(pd.DataFrame({k_: v for k_, v in impossiveis.items() if k_ != "dif_abs_efeito_real_filtrado_vs_marginal"}
                       ).to_string(float_format=fmt))
    print("  |efeito real filtrado - marginal|:", impossiveis["dif_abs_efeito_real_filtrado_vs_marginal"])
    print("\n== Erro absoluto mediano por tamanho do grupo removido ==")
    print(pd.DataFrame(por_tamanho).to_string(index=False, float_format=fmt))
    print("\n== Tempos ==", {k: round(v, 2) for k, v in tempos.items()})


if __name__ == "__main__":
    main()

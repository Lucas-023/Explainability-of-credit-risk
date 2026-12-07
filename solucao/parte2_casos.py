"""Parte 2 — três casos do teste (risco baixo, intermediário e alto) + calibração.

Escolhas congeladas ANTES de rodar no teste (ver bloco abaixo):
- casos: a empresa com risco previsto mais próximo dos percentis 10, 50 e 90 do
  teste; empate -> menor solicitacao_id; o rótulo observado não entra na escolha;
- k = 5 fatores por caso (maiores |phi| do path-dependent) + linha "demais";
- cascata na ordem de |phi| decrescente, probabilidade acumulada a cada degrau;
- calibração no teste com 10 grupos (decis do risco previsto).

Saídas em resultados/:
    parte2_casos.json, parte2_tabela_casos.csv, parte2_calibracao.csv,
    figuras/parte2_cascata_p{10,50,90}.png, figuras/parte2_calibracao.png

Uso (na raiz do pacote):
    uv run --frozen python solucao/parte2_casos.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from explicadores import (  # noqa: E402
    PASTA_RESULTADOS, SEMENTE, carregar_tudo, comparar_explicacoes, log_odds,
    montar_pool, montar_referencia, shap_interv, shap_path, sigmoide,
)

# ---- Escolhas declaradas ANTES de rodar no teste ----------------------------
PERCENTIS = {"baixo": 10, "intermediario": 50, "alto": 90}
K_FATORES = 5
N_GRUPOS_CALIBRACAO = 10
# -----------------------------------------------------------------------------

# Cores (paleta de referência da skill de visualização): vermelho = aumenta o
# risco, azul = reduz, cinza = totais (base e previsão).
COR_AUMENTA = "#ec4647"
COR_REDUZ = "#257de0"
COR_TOTAL = "#9c9c9c"
TINTA = "#191919"
TINTA_SEC = "#666666"
GRADE = "#e7e7e7"


def escolher_casos(teste: pd.DataFrame, prob: np.ndarray, coluna_id: str) -> dict:
    """Para cada percentil, a empresa de risco mais próximo (empate: menor ID)."""
    escolhidos = {}
    for nome, q in PERCENTIS.items():
        alvo = float(np.percentile(prob, q))
        ordem = pd.DataFrame({"dist": np.abs(prob - alvo), "id": teste[coluna_id].to_numpy()})
        posicao = int(ordem.sort_values(["dist", "id"]).index[0])
        escolhidos[nome] = {"percentil": q, "alvo_prob": alvo, "posicao": posicao}
    return escolhidos


def percentil_no_treino(treino: pd.DataFrame, feature: str, valor, categoricas: list[str]) -> float:
    """Numérica: fração do treino abaixo do valor (empates contam metade).
    Categórica: frequência da categoria no treino."""
    coluna = treino[feature]
    if feature in categoricas:
        return float((coluna.astype(str) == str(valor)).mean())
    return float((coluna < valor).mean() + 0.5 * (coluna == valor).mean())


def tabela_do_caso(linha: pd.Series, phi_p: np.ndarray, phi_i: np.ndarray, features: list[str],
                   treino: pd.DataFrame, categoricas: list[str]) -> pd.DataFrame:
    """Top-k por |phi| do path-dependent + linha com a soma das demais features."""
    ordem = np.argsort(-np.abs(phi_p))
    linhas = []
    for j in ordem[:K_FATORES]:
        f = features[j]
        linhas.append({
            "feature": f,
            "valor": linha[f],
            "percentil_ou_freq_treino": percentil_no_treino(treino, f, linha[f], categoricas),
            "phi_path": phi_p[j],
            "phi_interv": phi_i[j],
            "multiplicador_chance": float(np.exp(phi_p[j])),
            "direcao": "aumenta" if phi_p[j] > 0 else "reduz",
        })
    resto = ordem[K_FATORES:]
    linhas.append({
        "feature": f"demais ({len(resto)} features)",
        "valor": None,
        "percentil_ou_freq_treino": None,
        "phi_path": float(phi_p[resto].sum()),
        "phi_interv": float(phi_i[resto].sum()),
        "multiplicador_chance": float(np.exp(phi_p[resto].sum())),
        "direcao": "aumenta" if phi_p[resto].sum() > 0 else "reduz",
    })
    return pd.DataFrame(linhas)


def formatar_valor(feature: str, valor) -> str:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return ""
    if isinstance(valor, str):
        return valor
    if float(valor).is_integer() and abs(valor) >= 1:
        return f"{int(valor):,}".replace(",", ".")
    if abs(valor) >= 100:
        return f"{valor:,.0f}".replace(",", ".")
    return f"{valor:.3f}".replace(".", ",")


def desenhar_cascata(tabela: pd.DataFrame, base: float, nome: str, id_caso, prob: float, caminho) -> None:
    """Cascata horizontal em probabilidade: base -> fatores (ordem |phi|) -> previsão."""
    rotulos = ["Ponto de partida (média do treino)"]
    inicio, fim, cores, textos = [], [], [], []
    acumulado = base
    inicio.append(0.0); fim.append(sigmoide(base)); cores.append(COR_TOTAL)
    textos.append(f"{100 * sigmoide(base):.1f}%".replace(".", ","))
    for _, r in tabela.iterrows():
        antes = sigmoide(acumulado)
        acumulado += r["phi_path"]
        depois = sigmoide(acumulado)
        valor = formatar_valor(r["feature"], r["valor"])
        rotulos.append(f"{r['feature']} = {valor}" if valor else r["feature"])
        inicio.append(antes); fim.append(depois)
        cores.append(COR_AUMENTA if r["phi_path"] > 0 else COR_REDUZ)
        textos.append(f"{r['phi_path']:+.2f} log-odds  ->  {100 * depois:.1f}%".replace(".", ","))
    rotulos.append("Previsão do modelo")
    inicio.append(0.0); fim.append(prob); cores.append(COR_TOTAL)
    textos.append(f"{100 * prob:.1f}%".replace(".", ","))

    n = len(rotulos)
    y = np.arange(n)[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.55 * n + 1.4), dpi=150)
    for yi, a, b, cor, texto in zip(y, inicio, fim, cores, textos):
        esquerda, largura = min(a, b), abs(b - a)
        ax.barh(yi, max(largura, 0.002), left=esquerda, height=0.55, color=cor, edgecolor="white", linewidth=2)
        ax.text(max(a, b) + 0.01, yi, texto, va="center", ha="left", fontsize=8.5, color=TINTA)
    for yi in range(n - 1):  # conectores entre degraus
        ax.plot([fim[yi], fim[yi]], [y[yi] - 0.28, y[yi + 1] + 0.28], color=TINTA_SEC, linewidth=0.8)
    ax.set_yticks(y, rotulos, fontsize=9, color=TINTA)
    limite = min(1.0, max(fim + inicio) + 0.28)
    ax.set_xlim(0, limite)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Probabilidade de inadimplência estimada (acumulada)", color=TINTA_SEC, fontsize=9)
    ax.grid(axis="x", color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=TINTA_SEC, length=0)
    ax.set_title(f"Caso de risco {nome.replace('intermediario', 'intermediário')} — solicitação {id_caso}: {100 * prob:.1f}%".replace(".", ","),
                 loc="left", fontsize=11, color=TINTA)
    fig.text(0.01, 0.01, "Vermelho aumenta o risco, azul reduz. Contribuições em log-odds (TreeSHAP path-dependent); "
             "a probabilidade acumulada depende da ordem (|phi| decrescente).",
             fontsize=7, color=TINTA_SEC)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(caminho)
    plt.close(fig)


def calibracao(prob: np.ndarray, rotulo: np.ndarray) -> tuple[pd.DataFrame, float]:
    """Taxa observada vs risco previsto médio em grupos de mesmo tamanho (decis)."""
    grupos = pd.qcut(prob, N_GRUPOS_CALIBRACAO, labels=False)
    df = pd.DataFrame({"grupo": grupos, "prob": prob, "rotulo": rotulo})
    tabela = df.groupby("grupo").agg(n=("rotulo", "size"), prob_min=("prob", "min"), prob_max=("prob", "max"),
                                     prob_media=("prob", "mean"), taxa_observada=("rotulo", "mean"))
    tabela["erro_padrao"] = np.sqrt(tabela["taxa_observada"] * (1 - tabela["taxa_observada"]) / tabela["n"])
    tabela["diferenca"] = tabela["taxa_observada"] - tabela["prob_media"]
    ece = float((tabela["n"] / tabela["n"].sum() * tabela["diferenca"].abs()).sum())
    return tabela, ece


def desenhar_calibracao(tabela: pd.DataFrame, ece: float, caminho) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=150)
    ax.plot([0, 1], [0, 1], color="#c2c2c2", linewidth=1.2, linestyle="--")
    ax.text(0.58, 0.53, "calibração perfeita", rotation=45, fontsize=8, color=TINTA_SEC, ha="center", va="top")
    ax.errorbar(tabela["prob_media"], tabela["taxa_observada"], yerr=1.96 * tabela["erro_padrao"],
                color=COR_REDUZ, linewidth=2, marker="o", markersize=6, capsize=3,
                markeredgecolor="white", markeredgewidth=1.5)
    limite = float(max(tabela["prob_media"].max(), tabela["taxa_observada"].max()) + 0.08)
    ax.set_xlim(0, limite); ax.set_ylim(0, limite)
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("Risco previsto médio do grupo", color=TINTA_SEC, fontsize=9)
    ax.set_ylabel("Taxa de inadimplência observada no grupo", color=TINTA_SEC, fontsize=9)
    ax.grid(color=GRADE, linewidth=0.8); ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#c2c2c2")
    ax.tick_params(colors=TINTA_SEC, length=0)
    ax.set_title(f"Calibração no teste (10 decis; ECE = {100 * ece:.1f}".replace(".", ",") + " p.p.)",
                 loc="left", fontsize=10.5, color=TINTA)
    fig.text(0.01, 0.01, "Barras: intervalo de 95% da taxa observada (±1,96 erro padrão; ~270 empresas por grupo).",
             fontsize=7, color=TINTA_SEC)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(caminho)
    plt.close(fig)


N_JANELA = 270  # revisão (conselho): mesmo tamanho de um decil, mas centrado no caso


def janela_centrada(prob: np.ndarray, rotulo: np.ndarray, posicao: int, n: int = N_JANELA) -> dict:
    """Taxa observada entre as n empresas do teste de risco previsto mais próximo (sem o próprio caso).

    Os percentis 10/50/90 caem na borda dos decis; a janela centrada evita comparar o caso
    só com vizinhos de um lado.
    """
    dist = np.abs(prob - prob[posicao])
    dist[posicao] = np.inf
    viz = np.argsort(dist, kind="stable")[:n]
    taxa = float(rotulo[viz].mean())
    return {"n": n, "prob_min": float(prob[viz].min()), "prob_max": float(prob[viz].max()),
            "prob_media": float(prob[viz].mean()), "taxa_observada": taxa,
            "erro_padrao": float(np.sqrt(taxa * (1 - taxa) / n))}


def main() -> None:
    modelo, manifesto, dados = carregar_tudo()
    treino, teste = dados["treino"], dados["teste"]
    features, categoricas = manifesto["features"], manifesto["categorical_features"]
    coluna_id, alvo = manifesto["id"], manifesto["target"]

    # 1. Previsão do teste inteiro e escolha dos casos (sem rótulo, sem SHAP).
    s_teste = log_odds(modelo, montar_pool(teste, manifesto))
    p_teste = sigmoide(s_teste)
    casos = escolher_casos(teste, p_teste, coluna_id)

    # 2. Explicações dos 3 casos (path-dependent e interventional com treino completo).
    posicoes = [c["posicao"] for c in casos.values()]
    linhas_casos = teste.iloc[posicoes]
    pool_casos = montar_pool(linhas_casos, manifesto)
    phi_p, base_p = shap_path(modelo, pool_casos)
    pool_ref, _ = montar_referencia(treino, len(treino), SEMENTE, manifesto)
    phi_i, base_i = shap_interv(modelo, pool_casos, pool_ref)
    comparacao = comparar_explicacoes(phi_p, phi_i)

    # 3. Calibração no teste (usa rótulos AGREGADOS por grupo, nunca de um caso só).
    tab_calib, ece = calibracao(p_teste, teste[alvo].to_numpy())
    grupo_de = pd.qcut(p_teste, N_GRUPOS_CALIBRACAO, labels=False)

    pasta_fig = PASTA_RESULTADOS / "figuras"
    pasta_fig.mkdir(parents=True, exist_ok=True)

    saida_casos, tabelas = {}, []
    for i, (nome, info) in enumerate(casos.items()):
        linha = linhas_casos.iloc[i]
        id_caso = linha[coluna_id]
        tabela = tabela_do_caso(linha, phi_p[i], phi_i[i], features, treino, categoricas)
        tabela.insert(0, "caso", nome)
        tabela.insert(1, "solicitacao_id", id_caso)
        tabelas.append(tabela)

        prob = float(p_teste[info["posicao"]])
        desenhar_cascata(tabela, base_p[i], nome, id_caso, prob, pasta_fig / f"parte2_cascata_p{info['percentil']}.png")

        g = int(grupo_de[info["posicao"]])
        top3_path = [features[j] for j in np.argsort(-np.abs(phi_p[i]))[:3]]
        top3_interv = [features[j] for j in np.argsort(-np.abs(phi_i[i]))[:3]]
        saida_casos[nome] = {
            "solicitacao_id": id_caso,
            "percentil_alvo": info["percentil"],
            "prob_no_percentil": info["alvo_prob"],
            "prob_prevista": prob,
            "log_odds": float(s_teste[info["posicao"]]),
            "percentil_do_risco_no_teste": float((p_teste < prob).mean()),
            "base_path": float(base_p[i]),
            "base_interv": float(base_i[i]),
            "erro_aditividade_path": float(abs(base_p[i] + phi_p[i].sum() - s_teste[info["posicao"]])),
            "multiplicador_chance_total": float(np.exp(s_teste[info["posicao"]] - base_p[i])),
            "top3_path": top3_path,
            "top3_interv": top3_interv,
            "comparacao_path_vs_interv": comparacao.iloc[i].to_dict(),
            "grupo_calibracao": g,
            "taxa_observada_no_grupo": float(tab_calib.loc[g, "taxa_observada"]),
            "prob_media_no_grupo": float(tab_calib.loc[g, "prob_media"]),
            "janela_centrada": janela_centrada(p_teste, teste[alvo].to_numpy(), info["posicao"]),
            "rotulo_observado": int(linha[alvo]),
            "valores_features": {f: (linha[f].item() if hasattr(linha[f], "item") else linha[f]) for f in features},
        }

    tabela_casos = pd.concat(tabelas, ignore_index=True)
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    tabela_casos.to_csv(PASTA_RESULTADOS / "parte2_tabela_casos.csv", index=False)
    tab_calib.to_csv(PASTA_RESULTADOS / "parte2_calibracao.csv")
    desenhar_calibracao(tab_calib, ece, pasta_fig / "parte2_calibracao.png")

    resultado = {
        "escolhas_declaradas": {
            "percentis": PERCENTIS, "k_fatores": K_FATORES, "desempate": "menor solicitacao_id",
            "ordem_cascata": "|phi| path-dependent decrescente", "n_grupos_calibracao": N_GRUPOS_CALIBRACAO,
            "referencia_interventional": "treino completo",
        },
        "distribuicao_risco_teste": {
            "n": int(len(p_teste)), "media": float(p_teste.mean()),
            "percentis": {q: float(np.percentile(p_teste, q)) for q in (5, 10, 25, 50, 75, 90, 95)},
        },
        "casos": saida_casos,
        "calibracao": {"ece": ece, "tabela": tab_calib.reset_index().to_dict(orient="records")},
    }
    (PASTA_RESULTADOS / "parte2_casos.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # Resumo no terminal.
    print("== Distribuição do risco previsto no teste ==")
    print({q: round(v, 4) for q, v in resultado["distribuicao_risco_teste"]["percentis"].items()},
          "média", round(resultado["distribuicao_risco_teste"]["media"], 4))
    for nome, c in saida_casos.items():
        print(f"\n== Caso {nome} (p{c['percentil_alvo']}): solicitação {c['solicitacao_id']} ==")
        print(f"  prob {c['prob_prevista']:.4f} | log-odds {c['log_odds']:.3f} | base {c['base_path']:.3f} "
              f"| erro aditividade {c['erro_aditividade_path']:.1e} | rótulo observado {c['rotulo_observado']}")
        print(f"  grupo de calibração {c['grupo_calibracao']}: previsto médio {c['prob_media_no_grupo']:.3f}, "
              f"observado {c['taxa_observada_no_grupo']:.3f}")
        j = c["janela_centrada"]
        print(f"  janela centrada ({j['n']} vizinhos, risco {j['prob_min']:.3f}–{j['prob_max']:.3f}): "
              f"previsto médio {j['prob_media']:.3f}, observado {j['taxa_observada']:.3f} (EP {j['erro_padrao']:.3f})")
        print(f"  top-3 path {c['top3_path']} | top-3 interv {c['top3_interv']}")
        print("  " + ", ".join(f"{k}={v:.3f}" for k, v in c["comparacao_path_vs_interv"].items()))
        t = tabela_casos[tabela_casos["caso"] == nome].drop(columns=["caso", "solicitacao_id"])
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n== Calibração no teste: ECE = {ece:.4f} ==")
    print(tab_calib.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()

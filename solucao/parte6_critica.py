"""Parte 6 — evidência para a crítica: atribuição a variáveis que NÃO entram na fórmula do alvo.

O gerador (01-explicabilidade/gerar_dados.py) define o log-odds do alvo com 12 das 19 variáveis.
As outras 7 (FORA_DA_FORMULA) só influenciam o alvo por estarem correlacionadas com as 12.
Se o path-dependent atribui peso a elas, o modelo as usa como PROXY: a explicação descreve o
modelo, não a causa no gerador. Isso só é verificável porque os dados são sintéticos; o gerador é
usado aqui apenas para criticar a explicação, não para explicar o modelo.

Medidas (path-dependent, log-odds), nos mesmos 200 casos do teste da Parte 3 e no teste inteiro:
- média de |phi| por variável;
- fração do |phi| total que vai para as 7 variáveis (agregada e por caso);
- fração dos casos em que alguma das 7 aparece no top-5 (o texto leigo da Parte 2 mostra 5);
- os 3 casos da Parte 2;
- correlações no treino que explicam a proxy principal.

Uso (na raiz do pacote; segundos):
    uv run --frozen python solucao/parte6_critica.py > resultados/parte6_saida_terminal.txt
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from explicadores import PASTA_RESULTADOS, SEMENTE, THREADS, carregar_tudo, montar_pool, shap_path
from parte2_casos import escolher_casos

N_CASOS_TESTE = 200   # mesma amostra da Parte 3: teste.sample(200, random_state=SEMENTE)
K_TEXTO = 5           # fatores mostrados no texto leigo (Parte 2)

# Variáveis que aparecem no log-odds do gerador (gerar_dados.py, bloco "logit = ...")
NA_FORMULA = ["divida_atual", "receita_mensal", "atrasos_12m", "comprometimento_receita",
              "variacao_receita_3m", "volatilidade_receita_6m", "margem_liquida", "saldo_medio",
              "valor_solicitado", "taxa_chargeback_90d", "tempo_atividade_meses", "relacionamento_meses"]
FORA_DA_FORMULA = ["despesas_fixas_mensais", "ticket_medio", "setor", "percentual_vendas_cartao",
                   "prazo_meses", "canal_origem", "consultas_credito_6m"]


def resumir(phi: np.ndarray, nomes: list[str]) -> dict:
    absphi = np.abs(phi)
    fora = np.isin(nomes, FORA_DA_FORMULA)
    frac_caso = absphi[:, fora].sum(1) / absphi.sum(1)
    top = np.argsort(-absphi, axis=1)[:, :K_TEXTO]
    algum_fora_no_top = fora[top].any(1)
    media = pd.Series(absphi.mean(0), index=nomes).sort_values(ascending=False)
    return {
        "n": int(len(phi)),
        "media_abs_phi": {k: round(float(v), 4) for k, v in media.items()},
        "frac_abs_phi_fora_agregada": float(absphi[:, fora].sum() / absphi.sum()),
        "frac_abs_phi_fora_por_caso": {"mediana": float(np.median(frac_caso)),
                                       "p90": float(np.percentile(frac_caso, 90)),
                                       "max": float(frac_caso.max())},
        "frac_casos_com_fora_no_top5": float(algum_fora_no_top.mean()),
        "frac_casos_com_fora_no_top3": float(fora[top[:, :3]].any(1).mean()),
        "quais_no_top5": {n: float((top == nomes.index(n)).any(1).mean()) for n in FORA_DA_FORMULA},
    }


def main() -> None:
    modelo, manifesto, dados = carregar_tudo()
    treino, teste = dados["treino"], dados["teste"]
    nomes = list(manifesto["features"])
    assert sorted(NA_FORMULA + FORA_DA_FORMULA) == sorted(nomes), "listas não cobrem as 19 variáveis"

    phi_teste, _ = shap_path(modelo, montar_pool(teste, manifesto))
    pos = teste.sample(N_CASOS_TESTE, random_state=SEMENTE).index
    phi_200 = phi_teste[teste.index.get_indexer(pos)]

    res = {"escolhas": {"metodo": "path-dependent (log-odds)", "n_casos_teste": N_CASOS_TESTE,
                        "semente_amostra": SEMENTE, "k_texto": K_TEXTO,
                        "na_formula": NA_FORMULA, "fora_da_formula": FORA_DA_FORMULA},
           "amostra_200": resumir(phi_200, nomes),
           "teste_inteiro": resumir(phi_teste, nomes)}

    # 3 casos da Parte 2
    prob = modelo.predict_proba(montar_pool(teste, manifesto), thread_count=THREADS)[:, 1]
    casos = escolher_casos(teste, prob, manifesto["id"])
    res["tres_casos"] = {}
    for nome, c in casos.items():
        a = np.abs(phi_teste[c["posicao"]])
        fora = np.isin(nomes, FORA_DA_FORMULA)
        top5 = [nomes[i] for i in np.argsort(-a)[:K_TEXTO]]
        res["tres_casos"][nome] = {"id": teste.iloc[c["posicao"]][manifesto["id"]],
                                   "frac_abs_phi_fora": float(a[fora].sum() / a.sum()),
                                   "fora_no_top5": [n for n in top5 if n in FORA_DA_FORMULA]}

    # Por que despesas funciona como proxy: no gerador, despesas/receita = 0,38 − 0,45·margem + ruído
    t = treino
    res["correlacoes_treino_spearman"] = {
        "despesas/receita x margem": float(pd.Series(t.despesas_fixas_mensais / t.receita_mensal)
                                           .corr(t.margem_liquida, method="spearman")),
        "despesas x receita (porte)": float(t.despesas_fixas_mensais.corr(t.receita_mensal, method="spearman")),
        "valor pedido x receita (porte)": float(t.valor_solicitado.corr(t.receita_mensal, method="spearman")),
        "consultas x comprometimento": float(t.consultas_credito_6m.corr(t.comprometimento_receita,
                                                                         method="spearman")),
        "consultas x atrasos": float(t.consultas_credito_6m.corr(t.atrasos_12m, method="spearman")),
    }

    (PASTA_RESULTADOS / "parte6_critica.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    for chave in ("amostra_200", "teste_inteiro"):
        r = res[chave]
        print(f"\n{chave} (n = {r['n']})")
        for k, v in r["media_abs_phi"].items():
            print(f"  {k:<26} {v:.3f}{'   <- fora da fórmula' if k in FORA_DA_FORMULA else ''}")
        print(f"  fração do |phi| nas 7 fora da fórmula: {r['frac_abs_phi_fora_agregada']:.1%}"
              f"  (por caso: mediana {r['frac_abs_phi_fora_por_caso']['mediana']:.1%},"
              f" p90 {r['frac_abs_phi_fora_por_caso']['p90']:.1%}, máx {r['frac_abs_phi_fora_por_caso']['max']:.1%})")
        print(f"  casos com alguma fora da fórmula no top-5: {r['frac_casos_com_fora_no_top5']:.1%};"
              f" no top-3: {r['frac_casos_com_fora_no_top3']:.1%}")
        print("  no top-5, por variável:", {k: f"{v:.1%}" for k, v in r["quais_no_top5"].items()})
    print("\nTrês casos:", json.dumps(res["tres_casos"], ensure_ascii=False))
    print("Correlações no treino:", {k: round(v, 3) for k, v in res["correlacoes_treino_spearman"].items()})


if __name__ == "__main__":
    main()

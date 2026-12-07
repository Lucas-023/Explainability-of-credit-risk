"""Demonstração ponta a ponta: explica a previsão do CatBoost para empresas escolhidas pelo id.

Fluxo: carrega modelo, manifesto e dados -> prevê o risco -> calcula o TreeSHAP path-dependent
(log-odds) -> confere que base + soma dos phi = log-odds do modelo -> mostra os 5 fatores de maior
|phi| e o tempo de cada etapa. Sem argumentos, usa os 3 casos do relatório (seção 2).

Uso (na raiz do pacote; segundos):
    uv run --frozen python solucao/demo.py
    uv run --frozen python solucao/demo.py --id S0005455
    uv run --frozen python solucao/demo.py --conjunto validacao --id <id> [<id> ...]
"""

from __future__ import annotations

import argparse
import time

t0 = time.perf_counter()

import numpy as np  # noqa: E402

from explicadores import THREADS, carregar_tudo, log_odds, montar_pool, shap_path, sigmoide  # noqa: E402

CASOS_RELATORIO = ["S0007173", "S0016371", "S0005455"]  # baixo, intermediário, alto (Parte 2)
K = 5


def formatar_valor(v) -> str:
    return f"{v:,.4g}".replace(",", "_") if isinstance(v, (int, float, np.number)) else str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", nargs="+", default=CASOS_RELATORIO, help="ids de solicitacao_id")
    ap.add_argument("--conjunto", default="teste", choices=["treino", "validacao", "teste"])
    args = ap.parse_args()

    modelo, manifesto, dados = carregar_tudo()
    t_prep = time.perf_counter() - t0
    df = dados[args.conjunto]
    col_id = manifesto["id"]
    faltando = sorted(set(args.id) - set(df[col_id]))
    if faltando:
        raise SystemExit(f"ids não encontrados em {args.conjunto}: {faltando}")
    linhas = df.set_index(col_id).loc[args.id].reset_index()
    nomes = list(manifesto["features"])

    t1 = time.perf_counter()
    pool = montar_pool(linhas, manifesto)
    s = log_odds(modelo, pool)
    phi, base = shap_path(modelo, pool)
    t_expl = time.perf_counter() - t1

    print(f"Preparação (imports, modelo, CSVs): {t_prep:.2f} s | explicação de {len(linhas)} empresa(s) "
          f"em uma chamada: {1000 * t_expl:.1f} ms | {THREADS} threads")
    print("Escala: log-odds. ↑ aumenta o risco, ↓ reduz. Uma contribuição em log-odds não é ponto percentual.")
    for i, row in linhas.iterrows():
        erro = abs(base[i] + phi[i].sum() - s[i])
        print(f"\n{row[col_id]}: risco previsto {100 * sigmoide(s[i]):.1f}% (log-odds {s[i]:+.2f}); "
              f"base {base[i]:+.2f} ({100 * sigmoide(base[i]):.0f}%); base + soma dos phi confere (erro {erro:.0e})")
        ordem = np.argsort(-np.abs(phi[i]))
        for j in ordem[:K]:
            seta = "↑" if phi[i, j] > 0 else "↓"
            print(f"  {nomes[j]:<26} = {formatar_valor(row[nomes[j]]):<12} phi {phi[i, j]:+.2f} {seta}")
        print(f"  {'demais ' + str(len(nomes) - K):<26}   {'':<12} phi {phi[i, ordem[K:]].sum():+.2f}")
        if "inadimplente_90d" in row:
            print(f"  rótulo observado: {int(row['inadimplente_90d'])} (um desfecho; não é a probabilidade da empresa)")


if __name__ == "__main__":
    main()

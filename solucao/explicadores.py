"""Funções compartilhadas por todas as partes da solução.

Explicador principal: TreeSHAP path-dependent nativo do CatBoost.
Explicador comparativo: TreeSHAP interventional ("Independent Tree SHAP"),
com o treino completo como referência.

Os dois operam em log-odds (model_output="Raw"): base + soma(phi) = log-odds do modelo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import spearmanr

RAIZ = Path(__file__).resolve().parents[1]
PASTA_DESAFIO = RAIZ / "01-explicabilidade"
PASTA_DADOS = PASTA_DESAFIO / "dados"
PASTA_RESULTADOS = RAIZ / "resultados"

sys.path.insert(0, str(PASTA_DESAFIO))
from predizer import carregar_modelo, preparar_features  # noqa: E402

SEMENTE = 20261117  # mesma semente do material entregue
THREADS = 2  # mesmo valor usado em predizer.py

# Parâmetros fixos de todas as chamadas de SHAP (declarados no relatório).
PARAMETROS_SHAP = {
    "type": "ShapValues",
    "model_output": "Raw",  # log-odds
    "shap_calc_type": "Regular",  # padrão: Shapley exato para a definição path-dependent (o modo "Exact" usa outra definição)
    "thread_count": THREADS,
}


def carregar_tudo() -> tuple[CatBoostClassifier, dict, dict[str, pd.DataFrame]]:
    """Carrega modelo, manifesto e os três splits."""
    modelo, manifesto = carregar_modelo()
    dados = {nome: pd.read_csv(PASTA_DADOS / f"{nome}.csv") for nome in ("treino", "validacao", "teste")}
    return modelo, manifesto, dados


def montar_pool(df: pd.DataFrame, manifesto: dict, rotulo: float = 0.0) -> Pool:
    """Pool com as 19 features na ordem do manifesto.

    O CatBoost exige um rótulo no Pool para calcular o SHAP interventional
    (modelo de classificação binária), mas não o usa no cálculo com
    model_output="Raw". Usamos um rótulo fictício (zeros) para deixar claro
    que o alvo observado não entra na explicação; parte1_metodo.py verifica isso.
    """
    X = preparar_features(df, manifesto)
    return Pool(X, label=np.full(len(X), rotulo), cat_features=manifesto["categorical_features"])


def log_odds(modelo: CatBoostClassifier, pool: Pool) -> np.ndarray:
    """Saída bruta do modelo (soma das árvores), antes da sigmoide."""
    return modelo.predict(pool, prediction_type="RawFormulaVal", thread_count=THREADS)


def sigmoide(s: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-s))


def shap_path(modelo: CatBoostClassifier, pool: Pool) -> tuple[np.ndarray, np.ndarray]:
    """TreeSHAP path-dependent: referência implícita = contagens do treino nas folhas.

    Retorna phi (n, 19) e base (n,).
    """
    saida = modelo.get_feature_importance(data=pool, **PARAMETROS_SHAP)
    return saida[:, :-1], saida[:, -1]


def montar_referencia(treino: pd.DataFrame, tamanho: int, semente: int, manifesto: dict) -> tuple[Pool, list]:
    """Sorteia `tamanho` linhas do treino (sem reposição) como referência explícita.

    Retorna o Pool e os IDs sorteados (para reprodutibilidade).
    """
    if tamanho >= len(treino):
        amostra = treino
    else:
        amostra = treino.sample(n=tamanho, random_state=semente, replace=False)
    return montar_pool(amostra, manifesto), amostra[manifesto["id"]].tolist()


def shap_interv(modelo: CatBoostClassifier, pool: Pool, pool_ref: Pool) -> tuple[np.ndarray, np.ndarray]:
    """TreeSHAP interventional: features escondidas preenchidas com as linhas de pool_ref.

    Retorna phi (n, 19) e base (n,).
    """
    saida = modelo.get_feature_importance(data=pool, reference_data=pool_ref, **PARAMETROS_SHAP)
    return saida[:, :-1], saida[:, -1]


# ---------------------------------------------------------------------------
# Operadores de remoção (Parte 3): "remover" um grupo S de features da empresa x
# = trocar as colunas de S pelos valores de empresas do treino e tirar a média do
# log-odds. Dois operadores:
#   MARGINAL: as mesmas M empresas sorteadas para todo grupo (é a operação que o
#             interventional usa para definir v(S));
#   CONDICIONAL (k vizinhos): as k empresas do treino mais parecidas com x nas
#             features MANTIDAS (aproxima o que o path-dependent tenta imitar).
# ---------------------------------------------------------------------------

def linhas_com_remocao(manifesto: dict, x: pd.Series, removidas: np.ndarray, fonte: pd.DataFrame,
                       indices: np.ndarray) -> pd.DataFrame:
    """Monta as linhas "x sem S": para o subconjunto i, gera m linhas em que as features
    removidas vêm de fonte.iloc[indices[i, :]] e as mantidas ficam com o valor de x.

    removidas: booleana (n, 19); indices: inteira (n, m) com posições em `fonte`.
    Retorna DataFrame com n*m linhas (bloco do subconjunto i = linhas i*m ... i*m+m-1).
    """
    n, m = indices.shape
    colunas = {}
    for j, f in enumerate(manifesto["features"]):
        coluna = fonte[f].to_numpy()[indices].ravel()
        mantida = np.repeat(~removidas[:, j], m)
        coluna[mantida] = x[f]
        colunas[f] = coluna
    return pd.DataFrame(colunas)


def log_odds_sem(modelo: CatBoostClassifier, manifesto: dict, x: pd.Series, removidas: np.ndarray,
                 referencia: pd.DataFrame) -> np.ndarray:
    """Remoção MARGINAL: média do log-odds de x com S trocado pelas M linhas de `referencia`.

    Retorna um vetor (n_subconjuntos,).
    """
    n, M = removidas.shape[0], len(referencia)
    indices = np.tile(np.arange(M), (n, 1))
    grande = linhas_com_remocao(manifesto, x, removidas, referencia, indices)
    return log_odds(modelo, montar_pool(grande, manifesto)).reshape(n, M).mean(axis=1)


class VizinhosCondicionais:
    """Remoção CONDICIONAL aproximada por k vizinhos mais próximos no treino.

    Distância entre x e uma empresa do treino, usando só as features mantidas:
      - numéricas: posição no treino (percentil, de 0 a 1), para que escalas e caudas
        longas (receita, saldo, dívida) não dominem; diferença ao quadrado;
      - categóricas: 0 se igual, 1 se diferente.
    Distância = soma dessas parcelas nas features mantidas.
    Se nenhuma feature é mantida (S = todas), não há o que condicionar: usa-se a média
    do log-odds no treino inteiro (o mesmo v(vazio) dos dois métodos).
    """

    def __init__(self, treino: pd.DataFrame, manifesto: dict, modelo: CatBoostClassifier):
        self.treino = treino.reset_index(drop=True)
        self.manifesto = manifesto
        self.categoricas = set(manifesto["categorical_features"])
        self.ordenados = {}
        colunas = []
        for f in manifesto["features"]:
            valores = self.treino[f].to_numpy()
            if f in self.categoricas:
                colunas.append(valores)
            else:
                ordenado = np.sort(valores)
                self.ordenados[f] = ordenado
                colunas.append(self._percentil(f, valores))
        self.Z = colunas
        self.media_treino = float(log_odds(modelo, montar_pool(self.treino, manifesto)).mean())

    def _percentil(self, f: str, v) -> np.ndarray:
        o = self.ordenados[f]
        # média das posições à esquerda e à direita: empates recebem o percentil do meio
        return (np.searchsorted(o, v, side="left") + np.searchsorted(o, v, side="right")) / (2 * len(o))

    def distancias_quadradas(self, x: pd.Series) -> np.ndarray:
        """(N_treino, 19): parcela de cada feature na distância entre x e cada empresa do treino."""
        partes = []
        for f, z in zip(self.manifesto["features"], self.Z):
            if f in self.categoricas:
                partes.append((z != x[f]).astype(float))
            else:
                partes.append((z - self._percentil(f, x[f])) ** 2)
        return np.column_stack(partes)

    def indices(self, x: pd.Series, removidas: np.ndarray, k: int) -> np.ndarray:
        """(n, k): posições no treino dos k vizinhos de x em cada subconjunto (features mantidas)."""
        D = self.distancias_quadradas(x) @ (~removidas).T.astype(float)  # (N_treino, n)
        return np.argpartition(D, k - 1, axis=0)[:k].T

    def log_odds_sem(self, modelo: CatBoostClassifier, x: pd.Series, removidas: np.ndarray,
                     k: int) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
        """Média do log-odds com S preenchido pelos k vizinhos.

        Retorna (valores (n,), linhas geradas, erro-padrão (n,)). O erro-padrão é
        desvio-padrão das k previsões / raiz(k): a imprecisão da média por ter usado
        só k empresas (lido como se os vizinhos fossem uma amostra das empresas parecidas).
        """
        n = removidas.shape[0]
        idx = self.indices(x, removidas, k)
        grande = linhas_com_remocao(self.manifesto, x, removidas, self.treino, idx)
        por_linha = log_odds(modelo, montar_pool(grande, self.manifesto)).reshape(n, k)
        valores = por_linha.mean(axis=1)
        ep = por_linha.std(axis=1, ddof=1) / np.sqrt(k)
        vazio = removidas.all(axis=1)
        valores[vazio], ep[vazio] = self.media_treino, 0.0
        return valores, grande, ep


# ---------------------------------------------------------------------------
# Regras de plausibilidade (Parte 3, nível 1): relações que TODA empresa real da
# população satisfaz. As quatro primeiras estão no DICIONARIO_DADOS.md; a quinta
# vem de gerar_dados.py (comprometimento = dívida/receita dividida por um prazo
# entre 6 e 24 meses). Conferido: 0 violações em treino, validação e teste.
# Tolerâncias cobrem o arredondamento do CSV.
# ---------------------------------------------------------------------------

def violacoes(df: pd.DataFrame) -> pd.DataFrame:
    """Uma coluna booleana por regra (True = linha viola a regra), 'qualquer' e 'qualquer_dicionario'."""
    r = df["receita_mensal"].to_numpy(dtype=float)
    tol = 1e-3

    def fora(razao, lo, hi):
        return (razao < lo * (1 - tol)) | (razao > hi * (1 + tol))

    q_div = df["divida_atual"].to_numpy(dtype=float) / r
    c = df["comprometimento_receita"].to_numpy(dtype=float)
    c_lo, c_hi = np.clip(q_div / 24, 0.001, 0.90), np.clip(q_div / 6, 0.001, 0.90)
    regras = pd.DataFrame({
        "relacionamento_maior_que_atividade":
            df["relacionamento_meses"].to_numpy() > df["tempo_atividade_meses"].to_numpy(),
        "despesas_fora_10a85pct_receita": fora(df["despesas_fixas_mensais"].to_numpy(dtype=float) / r, 0.10, 0.85),
        "divida_fora_0_01a9x_receita": fora(q_div, 0.01, 9.0),
        "solicitado_fora_0_1a4x_receita": fora(df["valor_solicitado"].to_numpy(dtype=float) / r, 0.10, 4.0),
        "comprometimento_incompativel_divida": (c < c_lo * (1 - tol) - 1e-5) | (c > c_hi * (1 + tol) + 1e-5),
    })
    regras["qualquer"] = regras.any(axis=1)
    # Sensibilidade: só as quatro regras escritas no dicionário (sem a do gerador).
    regras["qualquer_dicionario"] = regras.iloc[:, :4].any(axis=1)
    return regras


def sortear_subconjuntos(n: int, n_features: int, rng: np.random.Generator) -> np.ndarray:
    """n subconjuntos: tamanho uniforme em 1..n_features, depois as features ao acaso.

    Sortear o tamanho primeiro garante grupos pequenos, médios e grandes em
    proporções iguais (sortear cada feature com 50% concentraria em 7-12).
    """
    removidas = np.zeros((n, n_features), dtype=bool)
    for i, tamanho in enumerate(rng.integers(1, n_features + 1, size=n)):
        removidas[i, rng.choice(n_features, size=tamanho, replace=False)] = True
    return removidas


# ---------------------------------------------------------------------------
# Medidas de comparação entre duas explicações do mesmo caso (linha a linha).
# Usadas na escolha de R (Parte 1), na comparação path x interventional e na
# estabilidade (Parte 4).
# ---------------------------------------------------------------------------

def spearman_linhas(a: np.ndarray, b: np.ndarray, absoluto: bool = True) -> np.ndarray:
    """Correlação de Spearman entre a[i] e b[i] para cada caso i.

    absoluto=True (medida principal): compara a ordem de |phi|, isto é, quais
    fatores pesaram mais, independentemente da direção.
    absoluto=False (comparativo): compara a ordem dos phi com sinal, do que mais
    reduz o risco ao que mais aumenta.
    """
    if absoluto:
        a, b = np.abs(a), np.abs(b)
    return np.array([spearmanr(x, y).statistic for x, y in zip(a, b)])


def jaccard_topk(a: np.ndarray, b: np.ndarray, k: int = 3) -> np.ndarray:
    """Sobreposição (Jaccard) dos k fatores de maior |phi| em a[i] e b[i]."""
    top_a = np.argsort(-np.abs(a), axis=1)[:, :k]
    top_b = np.argsort(-np.abs(b), axis=1)[:, :k]
    return np.array([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(top_a, top_b)])


def concordancia_sinal_topk(a: np.ndarray, b: np.ndarray, k: int = 5) -> np.ndarray:
    """Fração dos k maiores fatores de a[i] que têm o mesmo sinal em b[i]."""
    top_a = np.argsort(-np.abs(a), axis=1)[:, :k]
    linhas = np.arange(len(a))[:, None]
    return (np.sign(a[linhas, top_a]) == np.sign(b[linhas, top_a])).mean(axis=1)


def diferenca_relativa_l1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """soma|a - b| / soma|a| por caso."""
    return np.abs(a - b).sum(axis=1) / np.abs(a).sum(axis=1)


def comparar_explicacoes(a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    """Tabela com as medidas acima, uma linha por caso."""
    return pd.DataFrame({
        "spearman_abs": spearman_linhas(a, b, absoluto=True),
        "spearman_sinal": spearman_linhas(a, b, absoluto=False),
        "jaccard_top3": jaccard_topk(a, b, k=3),
        "sinal_top5": concordancia_sinal_topk(a, b, k=5),
        "dif_rel_l1": diferenca_relativa_l1(a, b),
    })


# ---------------------------------------------------------------------------
# Perturbação plausível (Parte 4)
# ---------------------------------------------------------------------------
# Tipos de perturbação por feature. As fixas não mudam: categorias, prazo (4 valores)
# e contagens (ganhar um atraso não é uma mudança "leve").
MONETARIAS = ["receita_mensal", "saldo_medio", "despesas_fixas_mensais", "divida_atual",
              "valor_solicitado", "ticket_medio"]
FRACOES = ["variacao_receita_3m", "volatilidade_receita_6m", "margem_liquida", "comprometimento_receita",
           "percentual_vendas_cartao", "taxa_chargeback_90d"]
MESES = ["tempo_atividade_meses", "relacionamento_meses"]
FIXAS = ["atrasos_12m", "consultas_credito_6m", "prazo_meses", "setor", "canal_origem"]
# Domínios do DICIONARIO_DADOS.md (None = sem limite explícito; saldo apenas "positivo").
DOMINIOS = {
    "receita_mensal": (2000, 300000), "variacao_receita_3m": (-0.65, 0.65),
    "volatilidade_receita_6m": (0.025, 0.65), "tempo_atividade_meses": (6, 240),
    "margem_liquida": (-0.15, 0.50), "saldo_medio": (0.01, None), "comprometimento_receita": (0.001, 0.90),
    "percentual_vendas_cartao": (0.03, 0.99), "taxa_chargeback_90d": (0.0, 0.20),
    "ticket_medio": (10, 2500), "relacionamento_meses": (0, None),
    "despesas_fixas_mensais": (0.01, None), "divida_atual": (0.01, None), "valor_solicitado": (0.01, None),
}


def perturbar(x: pd.Series, n: int, delta: float, dp_treino: dict, rng: np.random.Generator,
              max_rodadas: int = 100) -> tuple[pd.DataFrame, dict]:
    """n versões levemente alteradas de x, todas respeitando domínios e as 5 regras.

    - monetárias: x * (1 + e), e ~ U(-delta, delta); arredonda a centavos;
    - frações: x + e * desvio-padrão da feature no treino; 5 casas decimais;
    - meses: x * (1 + e), arredondado para inteiro;
    - fixas: inalteradas.
    Cada feature recebe seu próprio sorteio. Valores fora do domínio do dicionário
    são cortados no limite; versões que violam alguma das 5 regras são sorteadas de novo.
    Retorna (DataFrame com n linhas, {"candidatos": ..., "rejeitados": ...}).
    """
    aceitas, candidatos, rejeitados = [], 0, 0
    for _ in range(max_rodadas):
        falta = n - sum(len(a) for a in aceitas)
        if falta <= 0:
            break
        m = max(falta * 2, 10)
        cand = pd.DataFrame({f: np.repeat(x[f], m) for f in x.index})
        for f in MONETARIAS:
            cand[f] = np.round(x[f] * (1 + rng.uniform(-delta, delta, m)), 2)
        for f in FRACOES:
            cand[f] = np.round(x[f] + rng.uniform(-delta, delta, m) * dp_treino[f], 5)
        for f in MESES:
            cand[f] = np.round(x[f] * (1 + rng.uniform(-delta, delta, m))).astype(int)
        for f, (lo, hi) in DOMINIOS.items():
            cand[f] = cand[f].clip(lower=lo, upper=hi)
        ok = ~violacoes(cand)["qualquer"].to_numpy()
        candidatos += m
        rejeitados += int((~ok).sum())
        aceitas.append(cand[ok])
    saida = pd.concat(aceitas, ignore_index=True).head(n)
    if len(saida) < n:
        raise RuntimeError("não foi possível gerar perturbações plausíveis suficientes")
    return saida, {"candidatos": candidatos, "rejeitados": rejeitados}

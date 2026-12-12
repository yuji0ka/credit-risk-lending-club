"""
modelagem_utils.py

Tratamento das variáveis, validação cruzada temporal e métricas usadas no notebook 02_modelagem.ipynb.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.metrics import roc_auc_score, roc_curve

NULO = "não informado"


# ---------- Tratamento ----------
class FaixasWoE(BaseEstimator, TransformerMixin):
    """Divide cada variável em faixas e troca cada faixa pelo seu WoE (peso de evidência).

    WoE = ln(% dos inadimplentes na faixa / % dos bons pagadores na faixa)
    WoE > 0: faixa mais arriscada que a média | WoE < 0: menos arriscada.
    Cortes e pesos são calculados no fit, ou seja, apenas com os dados de treino.
    """

    def __init__(self, n_faixas=10):
        self.n_faixas = n_faixas

    def _agrupar(self, serie):
        if serie.name in self.cortes_:                     # numérica
            grupo = pd.cut(serie, self.cortes_[serie.name]).astype(str)
            return grupo.mask(serie.isna(), NULO)
        return serie.fillna(NULO).astype(str)              # categórica

    def fit(self, X, y):
        y = np.asarray(y)
        self.cortes_, self.tabelas_ = {}, {}
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                cortes = np.unique(X[col].quantile(np.linspace(0, 1, self.n_faixas + 1)))
                if len(cortes) > 2:
                    cortes = cortes[1:-1]
                self.cortes_[col] = np.r_[-np.inf, cortes, np.inf]
            t = pd.crosstab(self._agrupar(X[col]), y).reindex(columns=[0, 1], fill_value=0)
            bons, maus = (t[0] + 0.5) / t[0].sum(), (t[1] + 0.5) / t[1].sum()      # +0,5 evita divisão por zero
            self.tabelas_[col] = pd.DataFrame({
                "clientes": t.sum(axis=1), "inadimplência": t[1] / t.sum(axis=1), "WoE": np.log(maus / bons)})
        return self

    def transform(self, X):
        # categoria nunca vista no treino recebe WoE 0 (risco neutro)
        return pd.DataFrame({c: self._agrupar(X[c]).map(self.tabelas_[c]["WoE"]).fillna(0.0) for c in X.columns}, index=X.index)

    def set_output(self, *, transform=None):
        return self


# ---------- Validação cruzada temporal ----------
def rodadas_temporais(datas):
    """Devolve (nome, posições de treino, posições de validação): treina no passado e valida no semestre seguinte."""
    semestre = (datas.dt.year * 2 + (datas.dt.month > 6)).to_numpy()
    rodadas = []
    for s in np.unique(semestre)[1:]:
        nome = f"{s % 2 + 1}º sem/{s // 2}"
        rodadas.append((nome, np.flatnonzero(semestre < s), np.flatnonzero(semestre == s)))
    return rodadas


# ---------- Métricas ----------
def ks(y, prob):
    """Maior distância entre as curvas acumuladas de inadimplentes e de bons pagadores."""
    fpr, tpr, _ = roc_curve(y, prob)
    return (tpr - fpr).max()


def avaliar(y, prob, recusa=0.20):
    """Métricas do modelo, supondo a recusa da parcela mais arriscada dos clientes."""
    y = np.asarray(y)
    recusado = pd.Series(prob).rank(method="first", pct=True).to_numpy() > 1 - recusa
    return {
        "AUC": roc_auc_score(y, prob), "KS": ks(y, prob),
        "precisão": y[recusado].mean(), "recall": y[recusado].sum() / y.sum(),
        "prob. média": prob.mean(), "inadimplência real": y.mean(),
    }


def validar(modelos, X, y, rodadas):
    """Testa cada modelo em cada rodada. Devolve as métricas e as previsões de validação."""
    metricas, previsoes = [], []
    for nome, modelo in modelos.items():
        for rodada, tr, va in rodadas:
            m = clone(modelo).fit(X.iloc[tr], y.iloc[tr])
            prob = m.predict_proba(X.iloc[va])[:, 1]
            auc_treino = roc_auc_score(y.iloc[tr], m.predict_proba(X.iloc[tr])[:, 1])
            metricas.append({"modelo": nome, "rodada": rodada, "AUC treino": auc_treino, **avaliar(y.iloc[va], prob)})
            previsoes.append(pd.DataFrame({
                "modelo": nome, "rodada": rodada, "cliente": y.index[va], "y": y.iloc[va].to_numpy(), "prob": prob}))
    return pd.DataFrame(metricas), pd.concat(previsoes, ignore_index=True)


# ---------- Exportação para o simulador ----------
def exportar_simulador(pipeline, X_ref, prob_ref, y_ref, corte, exemplos, caminho):
    """Salva o XGBoost treinado em um arquivo JavaScript usado por app/simulador.html.

    pipeline: tratamento + XGBoost já treinados | X_ref, prob_ref, y_ref: base de referência (teste)
    exemplos: dicionário {nome: índice de um cliente de X_ref} usado como perfil pronto no simulador.
    """
    import json

    tratamento, xgb = pipeline[0], pipeline[-1]
    colunas = [n.split("__", 1)[1] for n in tratamento.get_feature_names_out()]   # ordem que o XGBoost recebe

    def f32(v):
        return float(np.format_float_positional(np.float32(v), unique=True, trim="-"))

    arvores = []
    for arv in json.loads(xgb.get_booster().save_raw("json"))["learner"]["gradient_booster"]["model"]["trees"]:
        folha = np.array(arv["left_children"]) == -1
        arvores.append({
            "f": [-1 if fo else int(i) for fo, i in zip(folha, arv["split_indices"])],
            "t": [f32(v) for v in arv["split_conditions"]],          # corte do nó ou valor da folha
            "l": arv["left_children"], "r": arv["right_children"],
        })

    # valor inicial do modelo (base_score), obtido pela diferença entre a previsão e a soma das folhas
    linha = tratamento.transform(X_ref.iloc[:1]).astype(np.float32)[0]
    soma = 0.0
    for a in arvores:
        n = 0
        while a["f"][n] != -1:
            n = a["l"][n] if linha[a["f"][n]] < a["t"][n] else a["r"][n]
        soma += a["t"][n]
    p = float(xgb.predict_proba(linha.reshape(1, -1))[0, 1])
    base = float(np.log(p / (1 - p)) - soma)

    # grupos de risco do teste: limites de probabilidade e inadimplência real de cada um
    grupo = np.ceil(pd.Series(prob_ref).rank(method="first", pct=True) * 10).astype(int).to_numpy()
    grupos = [{"ate": float(prob_ref[grupo == g].max()), "inadimplencia": float(np.asarray(y_ref)[grupo == g].mean())}
              for g in range(1, 11)]

    num = X_ref.select_dtypes("number").columns
    tipico = {c: float(X_ref[c].median()) for c in num} | {c: X_ref[c].mode()[0] for c in X_ref.columns.difference(num)}
    limpar = lambda v: None if pd.isna(v) else (v if isinstance(v, str) else float(v))

    modelo = {
        "colunas": colunas, "base": base, "arvores": arvores, "corte": float(corte), "grupos": grupos,
        "tipico": tipico, "inadimplencia_media": float(np.mean(y_ref)),
        "exemplos": {nome: {c: limpar(v) for c, v in X_ref.loc[i].items()} for nome, i in exemplos.items()},
    }
    with open(caminho, "w", encoding="utf-8") as arq:
        arq.write("// Gerado por 02_modelagem.ipynb: XGBoost ajustado, treinado com jan/2013 a jun/2015\n")
        arq.write("const MODELO = " + json.dumps(modelo, ensure_ascii=False, separators=(",", ":")) + ";\n")
    return modelo

"""E1 – Предсказване на вниманието: множествена и стъпкова регресия.

Извадка и дефиниции: `e02_prediction.py` и `modeling.py` на вариант 1.
  * наблюдения: публикациите с непразна цел y_age_adjusted; признаци – всички годни;
  * времево разделяне: най-ранните 75 % за обучение, последните 25 % за проверка;
  * липсващите стойности се запълват с медианата от обучаващата част;
  * R² се отчита върху периода за проверка.
Метод: множествена линейна регресия (Enter) и стъпкова регресия (Stepwise с
критериите на SPSS: вход 0,05, изход 0,10). Във вариант 1 моделът е градиентно
усилване, което улавя нелинейности и взаимодействия; тук се очаква по-нисък R².

Проверка, добавена след пилота (22.11.2026; не е избрана предварително):
откъде идва разликата до градиентното усилване на вариант 1. Върху същото
разделяне се оценяват (а) линейна регресия с децилни интервали за всеки признак –
адитивен модел, който позволява произволна форма на всеки признак, но без
взаимодействия; (б) линейна регресия с квадрати и взаимодействия по двойки на
водещите 5 и 10 признака (по |Beta| в модела Enter); (в) за сверка – градиентното
усилване на вариант 1 с дълбочина на дърветата 1 (само адитивно), 2 (по двойки)
и 6 (настройките на вариант 1). Моделите в (в) не са метод на вариант 2: те само
показват дали разликата е в нелинейността на отделните признаци или във
взаимодействията им. Основните таблици и метрики не са променени.

Втора проверка, добавена след пилота (22.11.2026; не е избрана предварително):
предсказуемостта във времето. R² върху периода за проверка е по-голям от R² върху
обучаващата част; затова се дават (а) обратното разделяне – обучение върху късния
период, проверка върху ранния, и (б) R² в извадката, оценен поотделно във всяка
осмина от периода (по дата на публикуване), за всички признаци и за всяка модалност.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..features import TARGET, feature_columns
from .common import attention_frame, cuts, rank_correlation, temporal_split, test_scores

GBDT_DEPTHS = (1, 2, 6)        # 6 – настройките на вариант 1 (attentionlab/modeling.py)
TOP_INTERACTIONS = (5, 10)


def _r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def _ols_predict(make_tr, n_tr: int, ytr: np.ndarray, Xte_design: np.ndarray, chunk: int = 50_000):
    """Най-малки квадрати през нормалните уравнения, натрупани по части (за големи матрици на плана)."""
    first = make_tr(0, min(n_tr, chunk))
    k = first.shape[1]
    XtX, Xty = np.zeros((k, k)), np.zeros(k)
    for s in range(0, n_tr, chunk):
        X = first if s == 0 else make_tr(s, min(n_tr, s + chunk))
        XtX += X.T @ X
        Xty += X.T @ ytr[s:s + chunk]
    beta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
    return Xte_design @ beta, k - 1


def gap_check(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame, yte: np.ndarray,
              ranking: list[str], seed: int) -> pd.DataFrame:
    """Разлика до градиентното усилване: адитивна нелинейност срещу взаимодействия (проверката след пилота)."""
    use = [c for c in Xtr.columns if Xtr[c].nunique() > 1]
    A, B = Xtr[use].to_numpy(float), Xte[use].to_numpy(float)
    rows = []

    def add(kind, model, k, p):
        rows.append({"вид": kind, "модел": model, "параметри": k, "R² (тест)": _r2(yte, p)})

    one = lambda X: np.column_stack([np.ones(len(X)), X])
    p, k = _ols_predict(lambda a, b: one(A[a:b]), len(ytr), ytr, one(B))
    add("линеен", "линейна регресия (Enter)", k, p)

    edges = [np.unique(np.quantile(A[:, j], np.linspace(0, 1, 11)[1:-1])) for j in range(A.shape[1])]

    def binned(X):
        cols = [np.ones((len(X), 1))]
        for j, e in enumerate(edges):
            b = np.digitize(X[:, j], e)
            cols.append((b[:, None] == np.arange(1, len(e) + 1)).astype(float))
        return np.hstack(cols)
    p, k = _ols_predict(lambda a, b: binned(A[a:b]), len(ytr), ytr, binned(B))
    add("адитивен", "линейна регресия с децилни интервали за всеки признак", k, p)

    mu, sd = A.mean(axis=0), A.std(axis=0)
    sd[sd == 0] = 1.0
    Za, Zb = (A - mu) / sd, (B - mu) / sd
    top_all = [c for c in ranking if c in use]
    for n_top in TOP_INTERACTIONS:
        idx = [use.index(c) for c in top_all[:n_top]]
        iu = np.triu_indices(len(idx), 1)

        def inter(Z):
            T = Z[:, idx]
            return np.column_stack([np.ones(len(Z)), Z, T ** 2, T[:, iu[0]] * T[:, iu[1]]])
        p, k = _ols_predict(lambda a, b: inter(Za[a:b]), len(ytr), ytr, inter(Zb))
        add("взаимодействия (линейни)", f"+ квадрати и взаимодействия на водещите {n_top}", k, p)

    from sklearn.ensemble import HistGradientBoostingRegressor
    for depth in GBDT_DEPTHS:
        g = HistGradientBoostingRegressor(max_depth=depth, learning_rate=0.06, max_iter=400, early_stopping=True,
                                          validation_fraction=0.15, random_state=seed).fit(A, ytr)
        kind = "адитивен" if depth == 1 else "взаимодействия"
        add(f"сверка: {kind}", f"градиентно усилване, дълбочина {depth}"
            + (" (настройките на вариант 1)" if depth == 6 else ""), int(g.n_iter_), g.predict(B))
    out = pd.DataFrame(rows)
    ref = float(out.loc[out["модел"].str.contains("настройките на вариант 1"), "R² (тест)"].iloc[0])
    out["дял от R² на градиентното усилване (дълбочина 6)"] = out["R² (тест)"] / ref
    return out


TIME_BINS = 8   # осмини от периода по дата на публикуване (само за проверките)


def time_check(part: pd.DataFrame, Xtr, ytr, Xte, yte, train_idx, test_idx, features: list[str], tol: float):
    """Предсказуемост във времето (само за проверките).

    (а) обратно разделяне: моделът се оценява върху периода за проверка и се проверява върху
    обучаващата част; (б) R² в извадката, оценен поотделно във всяка осмина от периода (по дата
    на публикуване), за всички признаци и за всяка модалност.
    """
    from ..features import MODALITY_GROUPS

    def fit(X, y, cols):
        m = stats.moments(X[cols], y)
        e, _ = stats.enter_with_tolerance(m, cols, tolerance=tol)
        return stats.fit_from_moments(m, e)
    r2 = lambda y, p: _r2(np.asarray(y, float), p)
    fwd = fit(Xtr, ytr, features)
    rev = fit(Xte, yte, features)
    split = pd.DataFrame([
        {"разделяне": "напред (основното): обучение ранни 75 %, проверка късни 25 %",
         "R² обучаваща част": fwd.r2, "R² част за проверка": r2(yte, fwd.predict(Xte[fwd.names]) if fwd.k else np.full(len(yte), ytr.mean()))},
        {"разделяне": "обратно: обучение късни 25 %, проверка ранни 75 %",
         "R² обучаваща част": rev.r2, "R² част за проверка": r2(ytr, rev.predict(Xtr[rev.names]) if rev.k else np.full(len(ytr), yte.mean()))}])
    X = pd.concat([Xtr, Xte]).reset_index(drop=True)
    y = np.concatenate([np.asarray(ytr, float), np.asarray(yte, float)])
    pub = pd.to_datetime(part.reset_index(drop=True)["published_at"], utc=True).iloc[
        np.concatenate([train_idx, test_idx])].reset_index(drop=True)
    q = pd.qcut(pub.rank(method="first"), TIME_BINS, labels=False).to_numpy()
    labels = [f"{k + 1} (от {pub[q == k].min():%Y-%m})" for k in range(TIME_BINS)]
    groups = [("всички признаци", features)] + [(k, [c for c in v if c in features]) for k, v in MODALITY_GROUPS.items()]
    rows = []
    for name, cols in groups:
        if not cols:
            continue
        row = {"признаци": name}
        for k, lab in enumerate(labels):
            s = q == k
            row[lab] = fit(X[s], y[s], cols).r2
        rows.append(row)
    return split, pd.DataFrame(rows)


@register
class Prediction(Experiment):
    id = "E1"
    title = "Предсказване на ангажираността"
    question = ("Каква част от вариацията във вниманието се обяснява от признаците на "
                "съдържанието и от контекста на публикуване?")
    method = "Множествена линейна регресия (Enter) и стъпкова регресия (Stepwise) при времево разделяне"
    v1_method = "Градиентно усилване (HistGradientBoosting) при времево разделяне"
    v1_module = "attentionlab/experiments/e02_prediction.py; attentionlab/modeling.py"

    def run(self, data, **params) -> Result:
        res = Result()
        sw_cfg = data.cfg.raw["method_choices"]["stepwise"]
        usable_all, _ = feature_columns(data.path("frame"))
        df = attention_frame(data, usable_all, extra=["published_at"])
        summary = []
        for label, part in cuts(df):
            suffix = f" · {label}" if label else ""
            Xtr, ytr, Xte, yte, train_idx, test_idx, features = temporal_split(part, usable_all)
            m = stats.moments(Xtr, ytr)
            entered, excluded = stats.enter_with_tolerance(m, tolerance=float(sw_cfg["tolerance"]))
            full = stats.fit_from_moments(m, entered)
            base = stats.fit_from_moments(m, [])
            sw = stats.stepwise_regression(m, p_enter=float(sw_cfg["p_enter"]), p_remove=float(sw_cfg["p_remove"]),
                                           tolerance=float(sw_cfg["tolerance"]))
            s_full, s_base, s_sw = test_scores(full, Xte, yte), test_scores(base, Xte, yte), test_scores(sw["fit"], Xte, yte)
            for name, f, s in [("базова линия (средна)", base, s_base), ("множествена регресия (Enter)", full, s_full),
                               ("стъпкова регресия (Stepwise)", sw["fit"], s_sw)]:
                summary.append({"разрез": label or "всички", "модел": name, "предиктори": f.k,
                                "n (обучение)": len(ytr), "n (тест)": len(yte), "R Square (обучение)": f.r2,
                                "Adjusted R Square": f.adj_r2 if f.k else np.nan, **s})
            res.metric("R² (пълен модел)", s_full["R² (тест)"], label)
            res.metric("R² (базова линия)", s_base["R² (тест)"], label)
            res.metric("R² (стъпкова регресия)", s_sw["R² (тест)"], label)
            res.metric("R² в обучаващата част", full.r2, label)
            res.metric("MAE", s_full["MAE"], label)
            res.metric("r (прогноза ↔ наблюдавано)", s_full["r (прогноза ↔ наблюдавано)"], label)
            res.metric("избрани от стъпковата регресия", float(sw["fit"].k), label)
            res.metric("n (обучение)", float(len(ytr)), label)
            res.metric("n (тест)", float(len(yte)), label)
            res.table(f"Model Summary (Enter){suffix}", full.model_summary())
            res.table(f"ANOVA (Enter){suffix}", full.anova())
            res.table(f"Coefficients (Enter){suffix}", full.coefficients())
            res.table(f"Stepwise: Variables Entered-Removed{suffix}", sw["Variables Entered/Removed"])
            res.table(f"Coefficients (Stepwise){suffix}", sw["fit"].coefficients())

            if data.checks:
                # Spearman ρ между прогнозата и наблюдаваното – само за сравнение с вариант 1
                res.check_metric("рангова корелация (за сравнение със Spearman ρ)", rank_correlation(full, Xte, yte), label)
                # проверка след пилота: откъде идва разликата до градиентното усилване
                ranking = [full.names[i] for i in np.argsort(-np.abs(full.beta))]
                gap = gap_check(Xtr[features], ytr, Xte[features], yte, ranking, data.cfg.seed)
                res.check_table(f"Разлика до градиентното усилване{suffix}", gap)
                g = gap.set_index("модел")["R² (тест)"]
                res.check_metric("R² адитивен (децилни интервали)", float(g["линейна регресия с децилни интервали за всеки признак"]), label)
                for n_top in TOP_INTERACTIONS:
                    res.check_metric(f"R² + взаимодействия на водещите {n_top}",
                               float(g[f"+ квадрати и взаимодействия на водещите {n_top}"]), label)
                for depth in GBDT_DEPTHS:
                    res.check_metric(f"R² градиентно усилване, дълбочина {depth} (сверка)",
                               float(gap.loc[gap["модел"].str.startswith(f"градиентно усилване, дълбочина {depth}"), "R² (тест)"].iloc[0]), label)
                # проверка след пилота: предсказуемостта във времето
                split_t, periods = time_check(part, Xtr, ytr, Xte, yte, train_idx, test_idx, features,
                                              float(sw_cfg["tolerance"]))
                res.check_table(f"Предсказуемост във времето: обратно разделяне{suffix}", split_t)
                res.check_table(f"Предсказуемост във времето: R² по осмини от периода{suffix}", periods)
                allf = periods.iloc[0, 1:].astype(float)
                res.check_metric("R² по осмини: първа", float(allf.iloc[0]), label)
                res.check_metric("R² по осмини: последна", float(allf.iloc[-1]), label)
                res.check_metric("R² по осмини: най-голям", float(allf.max()), label)
                res.check_metric("R² по осмини: най-малък", float(allf.min()), label)
                res.check_metric("обратно разделяне: R² върху ранния период", float(split_t.iloc[1]["R² част за проверка"]), label)
            if excluded:
                res.note(f"{label or 'всички'}: извън модела по толеранс (линейно зависими от останалите) – "
                         + ", ".join(excluded) + ".")
            if not label:
                out = part.reset_index(drop=True)[["platform", "outlet_name", "published_at", TARGET] + features].copy()
                split = np.empty(len(out), dtype=object)
                split[train_idx], split[test_idx] = "обучение", "тест"
                out.insert(0, "част", split)
                res.dataset = out
        res.table("Резултати", pd.DataFrame(summary))
        res.note("Списъкът на избраните от стъпковата регресия предиктори не е класация по важност: "
                 "между силно корелирани признаци изборът е произволен.")
        res.note("Връзката между прогнозата и наблюдаваното е измерена с r на Pearson; Spearman ρ на вариант 1 "
                 "не е в списъка на познатите методи и се смята само в проверките.")
        res.note("В обединения разрез признаците на образа съществуват само за YouTube, а форматът – само "
                 "за Facebook; липсващото е запълнено с медианата, както във вариант 1.")
        return res

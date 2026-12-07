"""E2 – Принос на модалностите: регресия на блокове.

Извадка и дефиниции: `e03_ablation.py` и `modeling.py` на вариант 1 (същото
времево разделяне и запълване на липсващите стойности като в E1).
  * R² на модел само с една модалност; R² на пълния модел;
  * уникален принос = R² на пълния модел − R² на модела без модалността;
  * добавена стойност на мултимодалността = R² пълен − R² на най-добрата единична модалност;
  * всички R² са върху периода за проверка, както във вариант 1.
Метод: множествена регресия на блокове. Освен сравнението върху периода за
проверка се дава и таблицата на SPSS за последователно въвеждане на блоковете
(R Square Change и F Change) върху обучаващата част; редът е текст, изображение,
метаданни/време, формат (редът на вариант 1).

Добавка от 24.11.2026 (раздел 16 на „методи и решения“): същата блокова регресия по
конструкти – десетте групи признаци на вариант 1 (шест текстови, две времеви, образ,
формат). За всяка група: R² на модел само с нея и уникален принос (пълният модел
минус модела без групата), върху периода за проверка, по разрези. На тези числа
стъпват т. 4.2 и т. 4.3 на труда; във вариант 1 те са от аблация с градиентно усилване.

Проверка, добавена след пилота (22.11.2026; не е избрана предварително):
  * подредба на единичните модалности – разликата в R² между първата и втората
    единична модалност върху периода за проверка, с 95 % ДИ от сдвоен блоков
    бутстрап по седмици (периодът за проверка е времеви ред);
  * в разреза YouTube – текст и изображение в линейни модели с нарастваща
    гъвкавост (квадрати, кубове, квадрати и взаимодействия, децилни интервали),
    за да се види дали подредбата зависи от това колко нелинейност моделът улавя.
Поводът е, че в пилота най-добрата единична модалност в YouTube е различна от
тази на вариант 1 (изображение срещу текст).

Втора проверка, добавена след пилота (22.11.2026; не е избрана предварително):
приносът на модалностите при различна гъвкавост на модела. Във всеки разрез
пълният модел, всяка модалност сама и пълният модел без модалността се оценяват
с линейна регресия, с линейна регресия с децилни интервали за всеки признак
(адитивен модел) и с градиентното усилване на вариант 1 с дълбочина 1, 2 и 6
(6 – настройките на вариант 1; моделите без модалност – само с дълбочина 6).
Поводът е, че относителният прираст от съчетаването е различен в двата варианта.
Градиентното усилване не е метод на вариант 2: то показва доколко величините
зависят от гъвкавостта на модела и дали вариант 1 се възпроизвежда върху същите
данни. Основните таблици и метрики не са променени.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..features import (FORMAT_FEATURES, IMAGE_FEATURE_GROUPS, MODALITY_GROUPS, TEMPORAL_FEATURE_GROUPS,
                        TEXT_FEATURE_GROUPS, feature_columns)
from .common import attention_frame, cuts, temporal_split, test_scores

# Групите признаци по конструкти, с имената от таблицата на вариант 1 („аблация по конструкт“).
CONSTRUCT_GROUPS = {
    **{f"текст · {k}": v for k, v in TEXT_FEATURE_GROUPS.items()},
    **{f"време · {k}": v for k, v in TEMPORAL_FEATURE_GROUPS.items()},
    **{f"образ · {k}": v for k, v in IMAGE_FEATURE_GROUPS.items()},
    "формат · публикация": FORMAT_FEATURES,
}

BOOTSTRAP_REPS = 2000
MAX_INTERACTION_FEATURES = 12   # над толкова признака взаимодействията по двойки стават стотици параметри
FLEX_KINDS = {"линеен": "linear", "+ квадрати": "quad", "+ квадрати и кубове": "cubic",
              "+ квадрати и взаимодействия": "quad+int", "децилни интервали": "bins"}


def _r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def _week_blocks(published_at: pd.Series) -> list[np.ndarray]:
    """Позициите на редовете по календарна седмица (ISO)."""
    weeks = pd.to_datetime(published_at, utc=True).dt.strftime("%G-%V").to_numpy()
    return [np.where(weeks == w)[0] for w in np.unique(weeks)]


def _block_bootstrap_diff(y, p1, p2, blocks, rng, reps=BOOTSTRAP_REPS):
    """95 % ДИ на R²(p1) − R²(p2) при сдвоен бутстрап по седмици и дял на повторенията с разлика под 0."""
    d = np.empty(reps)
    for r in range(reps):
        i = np.concatenate([blocks[b] for b in rng.integers(0, len(blocks), len(blocks))])
        d[r] = _r2(y[i], p1[i]) - _r2(y[i], p2[i])
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(np.mean(d < 0))


def _flex_design(Xa: pd.DataFrame, Xb: pd.DataFrame, kind: str):
    """Разширяване на признаците; правилата (средни, стандартни отклонения, децили) идват само от обучаващата част."""
    if kind == "bins":
        A, B = [], []
        for c in Xa.columns:
            edges = np.unique(np.quantile(Xa[c], np.linspace(0, 1, 11)[1:-1]))
            ba, bb = np.digitize(Xa[c], edges), np.digitize(Xb[c], edges)
            levels = np.unique(ba)[1:]
            A.append((ba[:, None] == levels).astype(float))
            B.append((bb[:, None] == levels).astype(float))
    else:
        A, B = [Xa.to_numpy(float)], [Xb.to_numpy(float)]
        if kind != "linear":
            mu, sd = Xa.mean(), Xa.std().replace(0, 1)
            Za, Zb = ((Xa - mu) / sd).to_numpy(), ((Xb - mu) / sd).to_numpy()
            A.append(Za ** 2); B.append(Zb ** 2)
            if kind == "cubic":
                A.append(Za ** 3); B.append(Zb ** 3)
            if kind == "quad+int":
                iu = np.triu_indices(Za.shape[1], 1)
                A.append(Za[:, iu[0]] * Za[:, iu[1]]); B.append(Zb[:, iu[0]] * Zb[:, iu[1]])
    A, B = np.hstack(A), np.hstack(B)
    return np.column_stack([np.ones(len(A)), A]), np.column_stack([np.ones(len(B)), B])


def _flex_fit(Xtr, ytr, Xte, kind):
    A, B = _flex_design(Xtr, Xte, kind)
    coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return A.shape[1] - 1, _r2(ytr, A @ coef), B @ coef


GBDT_FULL = 6                                              # настройките на вариант 1
MODEL_KINDS = ["линеен", "адитивен (децилни интервали)", "градиентно усилване, дълбочина 1",
               "градиентно усилване, дълбочина 2", "градиентно усилване, дълбочина 6 (настройките на вариант 1)"]


def _r2_by_model(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame, yte: np.ndarray, cols: list[str],
                 seed: int, depths=(1, 2, 6)) -> dict:
    """R² върху периода за проверка при линеен, адитивен (децили) модел и градиентно усилване (само за проверките)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from .e1_prediction import _ols_predict
    use = [c for c in cols if Xtr[c].nunique() > 1]
    if not use:
        return {k: _r2(yte, np.full(len(yte), ytr.mean())) for k in MODEL_KINDS}
    A, B = Xtr[use].to_numpy(float), Xte[use].to_numpy(float)
    one = lambda X: np.column_stack([np.ones(len(X)), X])
    out = {MODEL_KINDS[0]: _r2(yte, _ols_predict(lambda a, b: one(A[a:b]), len(ytr), ytr, one(B))[0])}
    edges = [np.unique(np.quantile(A[:, j], np.linspace(0, 1, 11)[1:-1])) for j in range(A.shape[1])]

    def binned(X):
        cs = [np.ones((len(X), 1))]
        for j, e in enumerate(edges):
            b = np.digitize(X[:, j], e)
            cs.append((b[:, None] == np.arange(1, len(e) + 1)).astype(float))
        return np.hstack(cs)
    out[MODEL_KINDS[1]] = _r2(yte, _ols_predict(lambda a, b: binned(A[a:b]), len(ytr), ytr, binned(B))[0])
    for d, name in zip((1, 2, 6), MODEL_KINDS[2:]):
        if d not in depths:
            out[name] = np.nan
            continue
        g = HistGradientBoostingRegressor(max_depth=d, learning_rate=0.06, max_iter=400, early_stopping=True,
                                          validation_fraction=0.15, random_state=seed).fit(A, ytr)
        out[name] = _r2(yte, g.predict(B))
    return out


def flexibility_check(Xtr, ytr, Xte, yte, features: list[str], blocks: dict[str, list[str]], seed: int):
    """Приносът на модалностите при различна гъвкавост на модела: таблица с R² и обобщение по модел."""
    rows = [{"модел": "пълен", "модалност": "", **_r2_by_model(Xtr, ytr, Xte, yte, features, seed)}]
    for name, cols in blocks.items():
        rows.append({"модел": "само тази група", "модалност": name, **_r2_by_model(Xtr, ytr, Xte, yte, cols, seed)})
        rows.append({"модел": "без тази група", "модалност": name,
                     **_r2_by_model(Xtr, ytr, Xte, yte, [c for c in features if c not in set(cols)], seed,
                                    depths=(GBDT_FULL,))})
    r2 = pd.DataFrame(rows)
    full = r2[r2["модел"] == "пълен"].iloc[0]
    only = r2[r2["модел"] == "само тази група"].set_index("модалност")
    without = r2[r2["модел"] == "без тази група"].set_index("модалност")
    summary = []
    for k in MODEL_KINDS:
        best = only[k].idxmax()
        gain = float(full[k] - only.loc[best, k])
        uniq = (full[k] - without[k]).dropna()
        summary.append({"модел": k, "R² пълен": float(full[k]), "най-добра единична модалност": best,
                        "R² на най-добрата": float(only.loc[best, k]), "прираст ΔR²": gain,
                        "относителен прираст": gain / float(only.loc[best, k]) if only.loc[best, k] > 0 else np.nan,
                        "подредба по уникален принос": " > ".join(uniq.sort_values(ascending=False).index) if len(uniq) else ""})
    return r2, pd.DataFrame(summary)


@register
class Blocks(Experiment):
    id = "E2"
    title = "Принос на модалностите"
    question = ("Каква е добавената стойност на съчетаването на модалностите спрямо най-добрата "
                "единична модалност?")
    method = "Множествена регресия на блокове: прираст на R² при добавяне на текст, образ, метаданни и формат"
    v1_method = "Аблация с градиентно усилване (само група / без група)"
    v1_module = "attentionlab/experiments/e03_ablation.py; attentionlab/modeling.py"

    def run(self, data, **params) -> Result:
        res = Result()
        tol = float(data.cfg.raw["method_choices"]["stepwise"]["tolerance"])
        usable_all, _ = feature_columns(data.path("frame"))
        df = attention_frame(data, usable_all, extra=["published_at"])
        for label, part in cuts(df):
            suffix = f" · {label}" if label else ""
            Xtr, ytr, Xte, yte, _, test_idx, features = temporal_split(part, usable_all)
            m = stats.moments(Xtr, ytr)

            def fit(cols):
                entered, _ = stats.enter_with_tolerance(m, cols, tolerance=tol)
                return stats.fit_from_moments(m, entered)

            full = fit(features)
            r2_full = test_scores(full, Xte, yte)["R² (тест)"]
            rows, blocks, preds = [], {}, {}
            for name, cols in MODALITY_GROUPS.items():
                present = [c for c in cols if c in features]
                if not present:
                    res.note(f"{label or 'всички'}: модалността „{name}“ няма налични признаци – пропусната.")
                    continue
                blocks[name] = present
                only = fit(present)
                preds[name] = only.predict(Xte) if only.k else np.full(len(yte), only.intercept)
                without = fit([c for c in features if c not in set(present)])
                r2_only = test_scores(only, Xte, yte)["R² (тест)"]
                r2_without = test_scores(without, Xte, yte)["R² (тест)"]
                coverage = float(part[present].notna().any(axis=1).mean())
                rows.append({"модалност": name, "признаци": len(present), "покритие": coverage,
                             "R² (само тази група), тест": r2_only, "R² (само тази група), обучение": only.r2,
                             "R² (без тази група), тест": r2_without, "уникален принос ΔR², тест": r2_full - r2_without})
            table = pd.DataFrame(rows)
            best = table.loc[table["R² (само тази група), тест"].idxmax()]
            gain = r2_full - float(best["R² (само тази група), тест"])
            res.table(f"Принос по модалности{suffix}", table)
            res.table(f"Model Summary с Change Statistics (обучаваща част){suffix}", stats.block_regression(
                m, {k: stats.enter_with_tolerance(m, v, tolerance=tol)[0] for k, v in blocks.items()}))
            res.metric("R² (пълен)", r2_full, label)
            res.metric("R² (най-добра единична модалност)", float(best["R² (само тази група), тест"]), label)
            res.metric("най-добра единична модалност", str(best["модалност"]), label)
            res.metric("ΔR² мултимодалност", gain, label)
            res.metric("относителен прираст от мултимодалност",
                       gain / float(best["R² (само тази група), тест"]) if best["R² (само тази група), тест"] > 0 else np.nan, label)
            # ---- по конструкти (добавка от 24.11.2026): същата процедура върху десетте групи признаци ----
            crows = []
            for name, cols in CONSTRUCT_GROUPS.items():
                present = [c for c in cols if c in features]
                if not present:
                    continue
                only = fit(present)
                without = fit([c for c in features if c not in set(present)])
                crows.append({"конструкт": name, "признаци": len(present),
                              "покритие": float(part[present].notna().any(axis=1).mean()),
                              "R² (само тази група), тест": test_scores(only, Xte, yte)["R² (тест)"],
                              "R² (само тази група), обучение": only.r2,
                              "R² (без тази група), тест": test_scores(without, Xte, yte)["R² (тест)"]})
            ctable = pd.DataFrame(crows)
            if len(ctable):
                ctable["уникален принос ΔR², тест"] = r2_full - ctable["R² (без тази група), тест"]
                ctable = ctable.sort_values("R² (само тази група), тест", ascending=False).reset_index(drop=True)
                res.table(f"Принос по конструкти{suffix}", ctable)
                res.metric("конструкти в сравнението", float(len(ctable)), label)
                res.metric("конструкт с най-голям R² сам", str(ctable.iloc[0]["конструкт"]), label)
                res.metric("конструкт с най-голям уникален принос",
                           str(ctable.loc[ctable["уникален принос ΔR², тест"].idxmax(), "конструкт"]), label)
                res.metric("конструкт с най-малък уникален принос",
                           str(ctable.loc[ctable["уникален принос ΔR², тест"].idxmin(), "конструкт"]), label)
                for _, r in ctable.iterrows():
                    res.metric(f"R² сам · {r['конструкт']}", float(r["R² (само тази група), тест"]), label)
                    res.metric(f"уникален принос · {r['конструкт']}", float(r["уникален принос ΔR², тест"]), label)

            low = [f"{r['модалност']} ({r['покритие']:.0%})" for _, r in table.iterrows() if r["покритие"] < 0.5]
            if low:
                res.note(f"{label or 'всички'}: модалности, налични за под половината редове – {', '.join(low)}. "
                         "Приносът им се сравнява само вътре в платформата, в която съществуват.")

            if data.checks:
                # ---- проверка след пилота: колко сигурна е подредбата на единичните модалности ----
                rng = np.random.default_rng(data.cfg.seed)
                weeks = _week_blocks(part.reset_index(drop=True)["published_at"].iloc[test_idx].reset_index(drop=True))
                ranked = table.sort_values("R² (само тази група), тест", ascending=False)["модалност"].tolist()
                first, second = ranked[0], ranked[1]
                lo, hi, share_neg = _block_bootstrap_diff(yte, preds[first], preds[second], weeks, rng)
                diff = _r2(yte, preds[first]) - _r2(yte, preds[second])
                res.check_table(f"Подредба на единичните модалности (блоков бутстрап по седмици){suffix}", pd.DataFrame([{
                    "първа": first, "втора": second, "ΔR² първа − втора, тест": diff,
                    "95% ДИ долна": lo, "95% ДИ горна": hi, "дял на повторенията с превес на втората": share_neg,
                    "седмици в периода за проверка": len(weeks), "повторения": BOOTSTRAP_REPS}]))
                res.check_metric("втора единична модалност", second, label)
                res.check_metric("ΔR² първа − втора единична модалност", diff, label)
                res.check_metric("ΔR² първа − втора: 95% ДИ долна", lo, label)
                res.check_metric("ΔR² първа − втора: 95% ДИ горна", hi, label)

                # ---- проверка след пилота: приносът при различна гъвкавост на модела ----
                r2m, summ = flexibility_check(Xtr, ytr, Xte, yte, features, blocks, data.cfg.seed)
                res.check_table(f"R² по модалности при различна гъвкавост на модела{suffix}", r2m)
                res.check_table(f"Прираст от съчетаването при различна гъвкавост на модела{suffix}", summ)
                rel = summ["относителен прираст"]
                ref_best = summ.iloc[-1]["най-добра единична модалност"]
                res.check_metric("относителен прираст от съчетаването: най-малък (по модели)", float(rel.min()), label)
                res.check_metric("относителен прираст от съчетаването: най-голям (по модели)", float(rel.max()), label)
                res.check_metric("модели с положителен прираст от съчетаването",
                                 float((summ["прираст ΔR²"] > 0).sum()), label)
                res.check_metric("модели с най-добра единична модалност като при градиентното усилване (дълбочина 6)",
                                 float((summ["най-добра единична модалност"] == ref_best).sum()), label)

                if label == "youtube" and {"текст", "изображение"} <= set(blocks):
                    flex, fp = [], {}
                    for kind_name, kind in FLEX_KINDS.items():
                        for g in ("текст", "изображение"):
                            if kind == "quad+int" and len(blocks[g]) > MAX_INTERACTION_FEATURES:
                                flex.append({"модел": kind_name, "модалност": g, "параметри": np.nan,
                                             "R² обучение": np.nan, "R² тест": np.nan})
                                continue
                            k, r2tr, p = _flex_fit(Xtr[blocks[g]], ytr, Xte[blocks[g]], kind)
                            fp[(kind, g)] = p
                            flex.append({"модел": kind_name, "модалност": g, "параметри": k,
                                         "R² обучение": r2tr, "R² тест": _r2(yte, p)})
                    ft = pd.DataFrame(flex)
                    piv = ft.pivot(index="модел", columns="модалност", values="R² тест").reindex(list(FLEX_KINDS))
                    ci = [_block_bootstrap_diff(yte, fp[(kind, "текст")], fp[(kind, "изображение")], weeks,
                                                np.random.default_rng(data.cfg.seed))
                          if (kind, "текст") in fp and (kind, "изображение") in fp else (np.nan, np.nan, np.nan)
                          for kind in FLEX_KINDS.values()]
                    piv["ΔR² текст − изображение"] = piv["текст"] - piv["изображение"]
                    piv["95% ДИ долна"] = [c[0] for c in ci]
                    piv["95% ДИ горна"] = [c[1] for c in ci]
                    res.check_table(f"Гъвкавост на модела: текст и изображение{suffix}", ft)
                    res.check_table(f"Гъвкавост на модела: разлика текст − изображение{suffix}", piv.reset_index())
                    res.check_note(f"{label}: моделът с квадрати и взаимодействия се оценява само за група с до "
                             f"{MAX_INTERACTION_FEATURES} признака. За текста ({len(blocks['текст'])} признака) взаимодействията "
                             "по двойки са стотици параметри и моделът се разпада извън обучаващата част (R² върху периода за проверка е силно "
                             "отрицателен), затова клетката е празна.")
        res.note("Наборът от данни е същият като в E1 (вж. В2_E1_данни.csv); тук не се изнася повторно.")
        res.note("В таблицата с Change Statistics приносът на блока зависи от реда на въвеждане; "
                 "уникалният принос (пълен модел без блока) не зависи от реда.")
        return res

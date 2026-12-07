"""E5T – Четвъртото и петото стъпало на E5: контрол на темата и на тематичната област.

Извадка и дефиниции: `e06_fixed_effects.py` на вариант 1 (стъпалата „+ тема“ и „+ област“).
  * същата извадка, същите клетки оператор × месец (поне 30 публикации) и същата
    матрица от стандартизирани признаци като в E5 на пилота (модул `e5_coefficients.py`);
  * тема = веригата от заглавия на вариант 1 (`теми_<платформа>_w48_t0.80.parquet`),
    тематична област = клъстерът на вариант 1 (`области_k20_…parquet`); и двете се
    четат готови и се свързват по `item_id`;
  * изборът на петнайсетте водещи признака е този от най-строгото стъпало на E5
    (оператор × месец).
Метод: множествена регресия върху отклоненията от средните на две невложени групи –
клетката и темата (съответно клетката и областта), получени с редуващо се изваждане
до сходимост. Това е същото като регресия с фиктивни променливи за двете групи.
Стандартните грешки са класически, със степени на свобода, намалени с броя на групите.
Във вариант 1: същите коефициенти; грешките са клъстерирани по оператор.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..features import TARGET, feature_columns
from .common import attention_frame, cuts, demean_two_way, month_of
from .e5_coefficients import MAX_VIF, MIN_CELL, TOLERANCE, TOP, independent_columns, prune_vif


def group_ids(data, item_ids: pd.Series, platforms: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Тема („платформа:номер“) и тематична област за всяка публикация, от файловете на вариант 1."""
    parts = []
    for key, platform in (("topics_fb", "facebook"), ("topics_yt", "youtube")):
        t = data.read(key, ["item_id", "тема"], sample=False)
        parts.append(pd.Series((platform + ":" + t["тема"].astype(str)).to_numpy(), index=t["item_id"].astype(str)))
    topics = pd.concat(parts)
    areas = data.read("areas", ["item_id", "област"], sample=False)
    areas = pd.Series(areas["област"].to_numpy(), index=areas["item_id"].astype(str))
    return item_ids.map(topics), item_ids.map(areas)


@register
class TopicSteps(Experiment):
    id = "E5T"
    title = "Интерпретируеми коефициенти: контрол на темата и на тематичната област"
    question = ("Запазват ли коефициентите на признаците знака и величината си, когато се сравняват публикации по "
                "една и съща тема или в една и съща тематична област?")
    method = ("Множествена регресия върху отклоненията от средните на клетката оператор × месец и на темата "
              "(съответно на тематичната област)")
    v1_method = "Фиксирани ефекти по оператор × месец и тема (област), грешки, клъстерирани по оператор"
    v1_module = "attentionlab/experiments/e06_fixed_effects.py"

    def run(self, data, **params) -> Result:
        res = Result()
        usable_all, _ = feature_columns(data.path("frame"))
        df = attention_frame(data, usable_all, extra=["published_at", "item_id"])
        df["месец"] = month_of(df["published_at"])
        df["item_id"] = df["item_id"].astype(str)
        df["тема"], df["област"] = group_ids(data, df["item_id"], df["platform"])
        min_cell = MIN_CELL if not data.sample else max(3, int(MIN_CELL * data.sample / 612_392))
        for label, part in cuts(df):
            suffix = f" · {label}" if label else ""
            work = part.copy()
            features = [c for c in usable_all if work[c].notna().any()]
            work["оператор"] = work["outlet_name"]
            if work["platform"].nunique() > 1:
                work["оператор"] = work["оператор"] + " @ " + work["platform"]
            work["клетка"] = work["оператор"] + " · " + work["месец"]
            sizes = work.groupby("клетка")["клетка"].transform("size")
            work = work[sizes >= min_cell]

            # ---- същата матрица като в E5 ----
            matrix = work[features].astype(float)
            matrix = matrix.fillna(matrix.median())
            usable = [c for c in features if matrix[c].std() > 1e-9]
            matrix = (matrix[usable] - matrix[usable].mean()) / matrix[usable].std()
            matrix, _dependent = independent_columns(matrix)
            matrix, _inflated = prune_vif(matrix, MAX_VIF)
            y = work[TARGET].astype(float)

            keys = work["клетка"].to_numpy()
            cells = int(work["клетка"].nunique())
            strict, _ = stats.regression_enter(matrix - matrix.groupby(keys).transform("mean"),
                                               y - y.groupby(keys).transform("mean"),
                                               tolerance=TOLERANCE, df_absorbed=cells - 1)
            coef = strict.coefficients(with_constant=False).rename(columns={"": "признак"})
            is_control = coef["признак"].str.startswith("f_format_")
            chosen = list(coef[~is_control].reindex(
                coef[~is_control]["B"].abs().sort_values(ascending=False).index)["признак"][:TOP])
            b_strict = pd.Series(strict.b, index=strict.names)

            ladder = pd.DataFrame({"признак": chosen, "β · + оператор×месец": b_strict.reindex(chosen).to_numpy()})
            quality = [{"спецификация": "+ оператор×месец", "погълнати групи": cells, "наблюдения": strict.n,
                        "R Square (в рамките)": strict.r2}]
            for spec, column in (("+ тема", "тема"), ("+ област", "област")):
                mask = work[column].notna().to_numpy()
                if mask.sum() < 1000:
                    continue
                table = pd.concat([y[mask].rename("__y"), matrix[mask]], axis=1)
                centered, absorbed = demean_two_way(table, work["клетка"][mask], work[column][mask])
                f, out = stats.regression_enter(centered.drop(columns="__y"), centered["__y"],
                                                tolerance=TOLERANCE, df_absorbed=absorbed)
                if out:
                    res.note(f"{label or 'всички'}, „{spec}“: извън модела поради точна линейна зависимост след "
                             f"центрирането – {', '.join(out)}.")
                groups = int(work[column][mask].nunique())
                b = pd.Series(f.b, index=f.names).reindex(chosen)
                ladder[f"β · {spec}"] = b.to_numpy()
                ladder[f"Std. Error · {spec}"] = pd.Series(f.se, index=f.names).reindex(chosen).to_numpy()
                ladder[f"Sig. · {spec}"] = pd.Series(f.p, index=f.names).reindex(chosen).to_numpy()
                last = ladder["β · + оператор×месец"]
                flips = (np.sign(last) != np.sign(ladder[f"β · {spec}"])) & (ladder[f"β · {spec}"].abs() > 1e-6)
                name = "тема" if column == "тема" else "област"
                ladder[f"сменя знак с {name}"] = flips
                quality.append({"спецификация": spec, "погълнати групи": cells + groups, "наблюдения": f.n,
                                "R Square (в рамките)": f.r2})
                res.metric(f"R² в рамките · {spec}", f.r2, label)
                res.metric(f"пазят знака и при {name}", float((~flips).sum()), label)
                res.metric(f"значими при {name} (от {len(chosen)})",
                           float((ladder[f"Sig. · {spec}"] < data.cfg.alpha).sum()), label)
                if column == "тема":
                    size = work["тема"][mask].groupby(work["тема"][mask]).transform("size")
                    res.metric("погълнати теми", float(groups), label)
                    res.metric("наблюдения в повторена тема", float((size > 1).sum()), label)
                else:
                    res.metric("погълнати области", float(groups), label)
            res.table(f"Стълбица: тема и област{suffix}", ladder)
            res.table(f"Model Summary по спецификации{suffix}", pd.DataFrame(quality))
            res.metric("наблюдения", float(strict.n), label)
            res.metric("R² в рамките · + оператор×месец", strict.r2, label)
            res.metric("водещи признаци", float(len(chosen)), label)

        if data.sample:
            res.note("ПРОБА: при извадка почти всяка тема остава с една публикация, така че стъпалото „+ тема“ няма "
                     "вариация, върху която да се оцени; числата не се цитират.")
        res.note("Стъпалото „+ тема“ сравнява публикации по една и съща новина: вариация носят само публикациите в "
                 "тема с повече от една публикация (броят им е в метриките). Стъпалото „+ област“ сравнява публикации "
                 "в една и съща тематична област и използва всички наблюдения.")
        res.note("Коефициентите са същите величини като във вариант 1. Значимостта тук е с класически стандартни "
                 "грешки на равнище публикация; при малко оператори тя е по-оптимистична от грешките, клъстерирани по "
                 "оператор, и за значимост на водещите признаци остава тестът върху операторите от E5.")
        return res

"""S8 – Мултимодална информативност: разпознаваем ли е операторът по признаците на публикациите.

Извадка и дефиниции: `s08_modality.py` на вариант 1 (три пускания – Facebook, уеб, YouTube).
  * всички публикации на платформата; целта е медията (операторът);
  * 56-те годни признака, разделени на модалности както във вариант 1 (текст,
    изображение, метаданни/време, формат).
Метод:
  * резултатът на класификатора (балансирана точност, пъти над случайното ниво,
    добавена стойност на мултимодалността) се пренася от вариант 1 без промяна –
    по решение на автора класификаторът не се заменя;
  * до него, като отделно твърдение: за всеки признак Kruskal-Wallis по оператор
    (водещ) и еднофакторен дисперсионен анализ (втори), с η² като величина на
    ефекта и корекция на Benjamini-Hochberg върху признаците в платформата.
Във вариант 1: градиентно усилване с пермутационна важност на признаците.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..features import MODALITY_GROUPS, feature_columns

PLATFORMS = ("facebook", "web", "youtube")
CARRIED = ["балансирана точност", "случайно ниво", "пъти над случайното",
           "добавена стойност на мултимодалността", "класове"]
MIN_ROWS = 500
MIN_PER_OUTLET = 30


def modality_of(feature: str) -> str:
    for name, columns in MODALITY_GROUPS.items():
        if feature in columns:
            return name
    return "друго"


@register
class Modality(Experiment):
    id = "S8"
    title = "Мултимодална информативност: разпознаване на оператора"
    question = ("Разпознаваем ли е операторът по начина, по който кодира публикациите си, и по кои признаци "
                "операторите се различават най-силно?")
    method = ("Класификаторът се пренася от вариант 1; Kruskal-Wallis по оператор за всеки признак (водещ) и ANOVA "
              "(втори), Benjamini-Hochberg")
    v1_method = "Класификатор (градиентно усилване), балансирана точност, пермутационна важност"
    v1_module = "attentionlab/experiments/s08_modality.py"

    def run(self, data, **params) -> Result:
        res = Result()
        cfg = data.cfg
        alpha = cfg.alpha
        usable, _ = feature_columns(data.path("frame"))
        try:
            ref = pd.read_csv(cfg.reference_dir / "метрики.csv", encoding="utf-8-sig")
        except FileNotFoundError:
            ref = None

        summary = []
        for platform in PLATFORMS:
            outlet = data.read("frame", ["outlet_name"], platforms=[platform])["outlet_name"].astype(str).to_numpy()
            if len(outlet) < MIN_ROWS:
                continue
            sizes = pd.Series(outlet).value_counts()
            keep = np.isin(outlet, sizes[sizes >= MIN_PER_OUTLET].index.to_numpy())
            groups = outlet[keep]
            k = int(pd.Series(groups).nunique())
            if k < 2:
                continue

            # ---- пренесено от вариант 1 ----
            if ref is not None:
                part = ref[ref["експеримент"] == f"S8 · {platform}"].set_index("метрика")["стойност"]
                for name in CARRIED:
                    if name in part.index:
                        res.metric(f"{name} (класификатор, пренесено от вариант 1)", float(part[name]), platform)

            # ---- Kruskal-Wallis и ANOVA по оператор, признак по признак ----
            rows = []
            for feature in usable:
                values = data.read("frame", [feature], platforms=[platform])[feature].to_numpy(float)[keep]
                ok = np.isfinite(values)
                if ok.sum() < MIN_ROWS or np.nanstd(values[ok]) == 0:
                    continue
                v, g = values[ok], groups[ok]
                if pd.Series(g).nunique() < 2:
                    continue
                kw = stats.kruskal_wallis(v, g)
                av = stats.anova_oneway(v, g)
                rows.append({"признак": feature, "модалност": modality_of(feature), "N": kw["N"], "оператори": kw["k"],
                             "Chi-Square (H)": kw["H"], "df": kw["df"], "Asymp. Sig.": kw["p"], "η²(H)": kw["eta2"],
                             "F (ANOVA)": av["F"], "Sig. (ANOVA)": av["p"], "η² (ANOVA)": av["eta2"]})
            if not rows:
                continue
            table = pd.DataFrame(rows)
            bh = stats.benjamini_hochberg(table["Asymp. Sig."], alpha)
            table["Sig. (BH)"] = bh["q (BH)"].to_numpy()
            table["значимо"] = bh["значимо"].to_numpy()
            table = table.sort_values("η²(H)", ascending=False).reset_index(drop=True)
            res.table(f"Различия между операторите по признак · {platform}", table)

            by_modality = table.groupby("модалност").agg(
                признаци=("признак", "size"), значими=("значимо", "sum"),
                медианно_η2=("η²(H)", "median"), най_голямо_η2=("η²(H)", "max")).reset_index()
            by_modality.columns = ["модалност", "признаци", "значими", "медианно η²(H)", "най-голямо η²(H)"]
            by_modality.insert(0, "платформа", platform)
            summary.append(by_modality)

            res.metric("публикации", float(keep.sum()), platform)
            res.metric("оператори", float(k), platform)
            res.metric("признаци в теста", float(len(table)), platform)
            res.metric("признаци със значими различия между операторите", float(table["значимо"].sum()), platform)
            res.metric("медианно η²(H)", float(table["η²(H)"].median()), platform)
            res.metric("признаци с η²(H) ≥ 0.14", float((table["η²(H)"] >= 0.14).sum()), platform)
            res.metric("признаци с η²(H) ≥ 0.06", float((table["η²(H)"] >= 0.06).sum()), platform)
            res.metric("най-различаващ признак", str(table.iloc[0]["признак"]), platform)
            res.metric("най-различаващ признак: η²(H)", float(table.iloc[0]["η²(H)"]), platform)
            top_by_modality = by_modality.sort_values("медианно η²(H)", ascending=False).iloc[0]
            res.metric("модалност с най-голямо медианно η²(H)", str(top_by_modality["модалност"]), platform)

        if summary:
            res.table("Различия между операторите по модалност", pd.concat(summary, ignore_index=True))

        if data.sample:
            res.note("ПРОБА: случайна извадка от публикациите на всяка платформа; числата не се цитират.")
        res.note("Резултатът на класификатора е пренесен от вариант 1 без ново изчисление (метриките с означение "
                 "„пренесено от вариант 1“). Тестовете по признак са отделно твърдение: по кои признаци операторите се "
                 "различават, взети един по един, а не колко добре всички признаци заедно разпознават оператора.")
        res.note("Kruskal-Wallis е водещ, защото признаците са силно асиметрични; ANOVA е втори. При стотици хиляди "
                 "публикации почти всяка разлика е значима, затова изводът се прави по η²: около 0,01 е малък ефект, "
                 "0,06 – среден, 0,14 – голям.")
        res.note("Признакът t_outlet_load_24h (публикации на същата медия през предходните 24 часа) описва самия "
                 "оператор, а не отделната публикация, и е най-информативен и за класификатора на вариант 1; "
                 "високото му η² не е находка за кодирането.")
        res.note(f"В теста влизат операторите с поне {MIN_PER_OUTLET} публикации на платформата. Признаците за "
                 "изображението съществуват само за YouTube, а тези за формата – само за Facebook.")
        return res

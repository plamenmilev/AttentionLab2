"""S6 – Ритъм на публикуване: честотни разпределения по час.

Извадка и дефиниции: `s06_rhythm.py` на вариант 1.
  * всички публикации от трите платформи с момент на публикуване; часът е по софийско време;
  * за всяка двойка медия × платформа с поне 200 публикации: концентрация по часове
    (сума от квадратите на дяловете), нощен дял (0–6 ч), пиков час, медианна пауза и
    коефициент на накъсаност B = (σ − μ)/(σ + μ) върху паузите между публикациите
    (описателна мярка по Goh и Barabási, пренесена като дефиниция).
Метод: честотни разпределения по час; хи-квадрат с Cramer's V за връзката между
час и платформа; доверителен интервал на относителния дял за пиковия час
(нормално приближение; във вариант 1 – бутстрап).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..features import TIMEZONE

MIN_ITEMS = 200


def burstiness(gaps: np.ndarray) -> float:
    if gaps.size < 10:
        return float("nan")
    mean, sd = float(np.mean(gaps)), float(np.std(gaps))
    return (sd - mean) / (sd + mean) if mean + sd else float("nan")


@register
class Rhythm(Experiment):
    id = "S6"
    title = "Ритъм на публикуване и конкуренция за слот"
    question = ("Как медиите разпределят публикациите си във времето и доколко се различават по "
                "концентрация и накъсаност на потока?")
    method = "Честотни разпределения по час; хи-квадрат с Cramer's V (час × платформа); интервал на относителен дял"
    v1_method = "Описателни разпределения; бутстрап интервал за дела в пиковия час"
    v1_module = "attentionlab/experiments/s06_rhythm.py"

    def run(self, data, **params) -> Result:
        res = Result()
        frame = data.read("frame", ["platform", "outlet_name", "published_at"])
        frame = frame.dropna(subset=["published_at"])
        frame["platform"] = frame["platform"].astype(str)
        frame["outlet_name"] = frame["outlet_name"].astype(str)
        frame["час"] = pd.to_datetime(frame["published_at"], utc=True).dt.tz_convert(TIMEZONE).dt.hour.to_numpy()
        min_items = MIN_ITEMS if not data.sample else max(20, int(MIN_ITEMS * data.sample / 4_105_279))

        freq = frame.groupby(["час", "platform"]).size().unstack(fill_value=0).sort_index()
        total = freq.sum(axis=1)
        ft = pd.DataFrame({"час": freq.index, "Frequency": total.to_numpy(), "Percent": 100 * total.to_numpy() / total.sum()})
        ft["Cumulative Percent"] = ft["Percent"].cumsum()
        res.table("Честотно разпределение по час", ft)
        ct = freq.copy()
        ct.columns = [f"{c} (брой)" for c in ct.columns]
        pct = 100 * freq / freq.sum()
        pct.columns = [f"{c} (% в платформата)" for c in pct.columns]
        res.table("Crosstab: час × платформа", pd.concat([ct, pct], axis=1).reset_index())
        chi = stats.chi_square(frame["час"], frame["platform"])
        res.table("Chi-Square Tests", chi["Chi-Square Tests"])
        res.table("Symmetric Measures", chi["Symmetric Measures"])

        peak = int(total.idxmax())
        n = int(total.sum())
        share = float(total.max() / n)
        se = float(np.sqrt(share * (1 - share) / n))
        res.metric("пиков час", float(peak))
        res.metric("дял в пиковия час", share)
        res.metric("дял в пиковия час: 95% ДИ долна", share - 1.96 * se)
        res.metric("дял в пиковия час: 95% ДИ горна", share + 1.96 * se)
        res.metric("хи-квадрат (час × платформа): Cramer's V", chi["V"])
        res.metric("хи-квадрат (час × платформа): Sig.", chi["p"])

        rows, hourly = [], []
        for (outlet, platform), g in frame.groupby(["outlet_name", "platform"], sort=True):
            if len(g) < min_items:
                continue
            dist = g["час"].value_counts(normalize=True).reindex(range(24), fill_value=0.0)
            ordered = g["published_at"].sort_values()
            gaps = ordered.diff().dt.total_seconds().dropna().to_numpy() / 60.0
            gaps = gaps[gaps > 0]
            rows.append({"медия": outlet, "платформа": platform, "записи": len(g),
                         "концентрация (HHI)": float((dist ** 2).sum()), "нощен дял (0–6ч)": float(dist.loc[0:5].sum()),
                         "пиков час": int(dist.idxmax()),
                         "медианна пауза (мин)": float(np.median(gaps)) if gaps.size else np.nan,
                         "накъсаност B": burstiness(gaps)})
            h = g["час"].value_counts().reindex(range(24), fill_value=0)
            hourly.append(pd.DataFrame({"медия": outlet, "платформа": platform, "час": h.index, "публикации": h.to_numpy()}))
        outlets = pd.DataFrame(rows).sort_values("накъсаност B", ascending=False)
        res.table("Ритъм по медии", outlets)
        res.metric("медии в анализа", float(len(outlets)))
        res.metric("средна накъсаност", float(outlets["накъсаност B"].mean()) if len(outlets) else float("nan"))
        res.metric("среден нощен дял (0–6ч)", float(outlets["нощен дял (0–6ч)"].mean()) if len(outlets) else float("nan"))
        res.dataset = pd.concat(hourly, ignore_index=True) if hourly else None
        res.note("Наборът от данни е броят публикации по медия, платформа и час; паузите между публикациите се "
                 "смятат от моментите на публикуване в основната таблица.")
        res.note("При милиони публикации хи-квадрат е значим при всяка разлика; силата на връзката се чете по Cramer's V.")
        if data.sample:
            res.note(f"ПРОБА: прагът за медия е {min_items} публикации вместо {MIN_ITEMS}; паузите в извадка са по-дълги.")
        return res

"""E4A – Афектът и вниманието вътре в предметна област (допълнение към E4).

Извадка и дефиниции: `e05_affect_curiosity.py` на вариант 1, частта „вътре в предметна област“.
  * публикациите с измерено внимание (Facebook и YouTube), поотделно по платформа;
  * предметната област е клъстерът на вариант 1 (`области_k20_…parquet`), свързан по `item_id`;
  * за всяка област с поне 200 публикации: връзката между положителността на заглавието
    (`t_positive`) и вниманието и разликата във вниманието между отрицателно и
    положително оцветените заглавия (поне по 30 във всяка група).
Метод: r на Pearson общо и върху отклоненията от средните на областта (частична
корелация при контрол на областта); Mann-Whitney U с δ = 2U₁/(n₁n₂) − 1 за всяка област
(същата статистика като Cliff's δ във вариант 1), корекция на Benjamini-Hochberg по
областите; Wilcoxon signed ranks върху δ на областите срещу нула (водещ) и t-тест за
една извадка (втори), като единица на наблюдение е областта.
Във вариант 1: Spearman ρ, Cliff's δ за всяка област и средното му, без тест.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..features import TARGET
from .common import attention_frame

MIN_AREA, MIN_GROUP, MIN_ROWS = 200, 30, 1000


@register
class AffectWithinArea(Experiment):
    id = "E4A"
    title = "Афект и внимание вътре в предметна област"
    question = ("Запазва ли се разликата между платформите в действието на афекта, когато се сравняват публикации "
                "от една и съща предметна област?")
    method = ("r на Pearson общо и при контрол на областта; Mann-Whitney U (δ) за всяка област, Benjamini-Hochberg; "
              "Wilcoxon signed ranks върху δ на областите")
    v1_method = "Spearman ρ и Cliff's δ за всяка област; средно δ по области"
    v1_module = "attentionlab/experiments/e05_affect_curiosity.py"

    def run(self, data, **params) -> Result:
        res = Result()
        alpha = data.cfg.alpha
        df = attention_frame(data, ["t_positive", "t_negative", "t_valence"], extra=["item_id"])
        areas = data.read("areas", ["item_id", "област"], sample=False)
        df["област"] = df["item_id"].astype(str).map(pd.Series(areas["област"].to_numpy(), index=areas["item_id"].astype(str)))
        del areas
        min_area = MIN_AREA if not data.sample else max(40, int(MIN_AREA * data.sample / 612_392))
        rows, summary = [], []
        for platform, group in df.groupby("platform", sort=True):
            group = group[group["област"].notna()]
            if len(group) < MIN_ROWS:
                continue
            area = group["област"].astype(int).to_numpy()
            x, y = group["t_positive"].astype(float), group[TARGET].astype(float)
            overall = stats.correlation(x, y)
            xc, yc = x - x.groupby(area).transform("mean"), y - y.groupby(area).transform("mean")
            n_areas = int(pd.Series(area).nunique())
            fit = stats.regression(pd.DataFrame({"x": xc.to_numpy()}), yc.to_numpy(), df_absorbed=n_areas - 1)
            t = float(fit.t[0])
            within = t / np.sqrt(t * t + fit.df_resid)
            part_rows = []
            for a, part in group.groupby(area):
                if len(part) < min_area:
                    continue
                c = stats.correlation(part["t_positive"], part[TARGET])
                neg = part.loc[part["t_valence"] < 0, TARGET].to_numpy(float)
                pos = part.loc[part["t_valence"] > 0, TARGET].to_numpy(float)
                row = {"платформа": platform, "област": f"област:{int(a):02d}", "N": len(part),
                       "r (t_positive ↔ внимание)": c["r"], "Sig. (r)": c["p"],
                       "отрицателни": len(neg), "положителни": len(pos), "δ (отр. срещу пол.)": np.nan,
                       "Mann-Whitney Z": np.nan, "Sig. (δ)": np.nan}
                if len(neg) >= MIN_GROUP and len(pos) >= MIN_GROUP:
                    mw = stats.mann_whitney(neg, pos, labels=("отрицателни", "положителни"))
                    row.update({"δ (отр. срещу пол.)": mw["delta"], "Mann-Whitney Z": mw["Z"], "Sig. (δ)": mw["p"]})
                part_rows.append(row)
            if not part_rows:
                continue
            table = pd.DataFrame(part_rows)
            bh = stats.benjamini_hochberg(table["Sig. (δ)"], alpha)
            table["Sig. (δ, BH)"] = bh["q (BH)"].to_numpy()
            table["δ е значимо"] = bh["значимо"].to_numpy()
            rows.append(table)
            deltas = table["δ (отр. срещу пол.)"].dropna().to_numpy()
            same = int(((np.sign(table["r (t_positive ↔ внимание)"]) == np.sign(overall["r"]))
                        & (table["r (t_positive ↔ внимание)"].abs() > 1e-9)).sum())
            w = stats.wilcoxon_signed_ranks(deltas) if len(deltas) >= 6 else {"Z": np.nan, "p": np.nan, "p_exact": np.nan}
            tt = stats.t_test_one_sample(deltas) if len(deltas) >= 6 else {"t": np.nan, "p": np.nan}
            w_p = w["p_exact"] if np.isfinite(w.get("p_exact", np.nan)) else w["p"]
            summary.append({"платформа": platform, "области": len(table), "N": len(group),
                            "r t_positive, общо": overall["r"], "r t_positive, вътре в област": within,
                            "Sig. (вътре в област)": float(fit.p[0]), "области със същия знак": same,
                            "δ, средно по области": float(np.mean(deltas)) if len(deltas) else np.nan,
                            "δ, медиана по области": float(np.median(deltas)) if len(deltas) else np.nan,
                            "области с отрицателно δ": int((deltas < 0).sum()), "области с положително δ": int((deltas > 0).sum()),
                            "области със значимо δ": int(table["δ е значимо"].sum()),
                            "Wilcoxon Z (δ по области)": w["Z"], "Wilcoxon Sig.": w_p, "t-тест Sig.": tt["p"]})
            s = summary[-1]
            res.metric(f"r t_positive общо · {platform}", s["r t_positive, общо"])
            res.metric(f"r t_positive вътре в област · {platform}", within)
            res.metric(f"области със същия знак · {platform}", float(same))
            res.metric(f"области · {platform}", float(len(table)))
            res.metric(f"δ вътре в област · {platform}", s["δ, средно по области"])
            res.metric(f"области със значимо δ · {platform}", float(s["области със значимо δ"]))
            res.metric(f"Wilcoxon Sig. (δ по области) · {platform}", float(w_p))
            res.metric(f"t-тест Sig. (δ по области) · {platform}", float(tt["p"]))
        if rows:
            res.table("По предметни области", pd.concat(rows, ignore_index=True))
            res.table("Вътре в област – обобщение", pd.DataFrame(summary))
            res.dataset = pd.concat(rows, ignore_index=True)
        if data.sample:
            res.note("ПРОБА: прагът за област е намален пропорционално на извадката; числата не се цитират.")
        res.note("δ е за „отрицателни спрямо положителни“ заглавия: отрицателна стойност означава, че отрицателно "
                 "оцветените заглавия получават по-малко внимание. δ за всяка област е същата статистика като Cliff's δ "
                 "във вариант 1; връзката с положителността тук е r на Pearson, а там – Spearman ρ.")
        res.note("Тестът върху δ на областите използва областта като единица на наблюдение (двайсет области) и "
                 "отговаря на въпроса дали асиметрията има един и същ знак в различните предметни области.")
        return res

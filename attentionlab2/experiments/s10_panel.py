"""S10 – Тренд вътре в оператора: наклон по оператор и тест върху наклоните.

Извадка и дефиниции: `s10_panel.py` на вариант 1.
  * платформа: уеб; клетки „оператор × месец“ с поне 100 публикации;
  * оператори с поне 24 такива месеца; времето е поредният номер на месеца в панела.
Метод (двустъпков, т. 6.1 на заданието): за всеки оператор се оценява линейният
тренд на месечната му средна; получените наклони (по един на оператор) се
проверяват срещу нула с Wilcoxon signed ranks (водещ тест) и с t-тест за една
извадка. Единицата на наблюдение е операторът. Във вариант 1 същият въпрос е
решен с панелна регресия с фиксирани ефекти и клъстерирани грешки.

Проверка, добавена след пилота (22.11.2026; не е избрана предварително):
вътрешната оценка се изчислява и по още пет начина – медиана на наклоните,
средна на наклоните, претеглена по обема на оператора, наклон с фиксирани
ефекти по оператор, претеглен по броя публикации в клетката (центрирането също
е с тегла) и непретеглен, и алгоритъмът на вариант 1. Вариант 1 центрира по
оператор без тегла и след това оценява претеглена регресия с константа; това не
е съвсем същото като претеглените фиксирани ефекти и затова е отделна колона.
Поводът е, че в пилота въпросната рамка е с обърнат знак във вариант 2, но не и
във вариант 1. Основната оценка и тестовете остават непретеглени (операторът е
единицата).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..constructs import cell_means, construct_names, monthly_cells

MIN_ITEMS, MIN_MONTHS = 100, 24


def fe_slope(block: pd.DataFrame, c: str, weighted: bool) -> float:
    """Наклон (за месец) с фиксирани ефекти по оператор: регресия на отклоненията от средните по оператор.

    weighted=True претегля клетките по броя публикации; средните по оператор тогава също са
    претеглени (това е регресия с индикатори за оператор, претеглена по публикации).
    """
    w = block["n"].to_numpy(float) if weighted else np.ones(len(block))
    y, t = block[c].to_numpy(float), block["t"].to_numpy(float)
    sums = pd.DataFrame({"g": block["медия"].to_numpy(), "w": w, "wy": w * y, "wt": w * t}) \
        .groupby("g")[["w", "wy", "wt"]].transform("sum")
    yd = y - (sums["wy"] / sums["w"]).to_numpy()
    td = t - (sums["wt"] / sums["w"]).to_numpy()
    den = float(np.sum(w * td * td))
    return float(np.sum(w * td * yd) / den) if den > 0 else np.nan


def v1_slope(block: pd.DataFrame, c: str) -> float:
    """Вътрешният наклон (за месец), както го смята вариант 1 (`s10_panel.py`, `_demean` и `_ols`).

    Отклоненията от средните по оператор са с непретеглени средни; върху тях се оценява
    регресия с константа, претеглена по броя публикации в клетката.
    """
    g = block["медия"].to_numpy()
    y = block[c] - block[c].groupby(g).transform("mean")
    t = block["t"] - block["t"].groupby(g).transform("mean")
    w = block["n"].to_numpy(float)
    y, t = y.to_numpy(float), t.to_numpy(float)
    tc, yc = t - np.average(t, weights=w), y - np.average(y, weights=w)
    den = float(np.sum(w * tc * tc))
    return float(np.sum(w * tc * yc) / den) if den > 0 else np.nan


@register
class SupplyPanel(Experiment):
    id = "S10"
    title = "Тренд на предлагането вътре в оператора"
    question = ("Каква е промяната в езика на една медия във времето, когато се гледа всяка "
                "медия поотделно, а не общата крива?")
    method = "Линеен тренд за всеки оператор; Wilcoxon signed ranks и t-тест за една извадка върху наклоните; Benjamini-Hochberg"
    v1_method = "Панелна регресия с фиксирани ефекти по оператор, претеглена по обем, клъстерирани грешки"
    v1_module = "attentionlab/experiments/s10_panel.py"
    defaults = {"platform": "web"}

    def run(self, data, platform: str = "web", **params) -> Result:
        res = Result()
        alpha = data.cfg.alpha
        choice = data.cfg.raw["method_choices"]["slopes_test"]["primary"]
        cells = monthly_cells(data)
        sub = cells[cells["platform"] == platform]
        constructs = [c for c in construct_names(cells) if sub[f"{c}|брой"].sum() > 0]
        min_items = MIN_ITEMS if not data.sample else max(5, int(MIN_ITEMS * data.sample / 3_480_025))
        panel = cell_means(sub[sub["n"] >= min_items], constructs)
        months_per = panel.groupby("медия")["месец"].nunique()
        panel = panel[panel["медия"].isin(months_per[months_per >= MIN_MONTHS].index)].copy()
        order = {m: i for i, m in enumerate(sorted(panel["месец"].unique()))}
        panel["t"] = panel["месец"].map(order).astype(float)
        outlets = sorted(panel["медия"].unique())

        slope_rows, test_rows, weight_rows = [], [], []
        volume = panel.groupby("медия")["n"].sum()
        for c in constructs:
            block = panel.dropna(subset=[c])
            # обща крива: месечната средна по публикации в панела
            agg = block.assign(w=block[c] * block["n"]).groupby("t")[["w", "n"]].sum()
            pooled = stats.linear_trend((agg["w"] / agg["n"]).to_numpy(), agg.index.to_numpy(float))
            slopes, slope_outlets = [], []
            for o, g in block.groupby("медия", sort=True):
                tr = stats.linear_trend(g[c].to_numpy(float), g["t"].to_numpy(float))
                slopes.append(tr["slope"] * 12.0)
                slope_outlets.append(o)
                slope_rows.append({"конструкт": c, "оператор": o, "месеци": tr["n"],
                                   "наклон (SD/год)": tr["slope"] * 12.0, "Sig. (на отделния тренд)": tr["p"],
                                   "R Square": tr["r2"], "публикации в панела": int(volume.get(o, 0))})
            slopes = np.array(slopes, dtype=float)
            ok = np.isfinite(slopes)
            vol = volume.reindex(np.array(slope_outlets)[ok]).to_numpy(float)
            slopes = slopes[ok]
            w = stats.wilcoxon_signed_ranks(slopes)
            t = stats.t_test_one_sample(slopes)
            mean_slope = float(np.mean(slopes)) if slopes.size else np.nan
            pooled_year = pooled["slope"] * 12.0
            test_rows.append({
                "конструкт": c, "оператори": int(slopes.size),
                "обща крива (SD/год)": pooled_year, "Sig. (обща крива)": pooled["p"],
                "среден наклон по оператори (SD/год)": mean_slope,
                "медианен наклон (SD/год)": float(np.median(slopes)) if slopes.size else np.nan,
                "възходящи": int((slopes > 0).sum()), "низходящи": int((slopes < 0).sum()),
                "Wilcoxon Z": w["Z"], "Wilcoxon Sig. (точна)": w["p_exact"], "Wilcoxon Sig. (асимпт.)": w["p"],
                "r = Z/√n": w["r"],
                "t": t["t"], "df": t["df"], "t-тест Sig.": t["p"], "d на Cohen": t["d"],
                "разлика обща − вътрешна": pooled_year - mean_slope,
                "обръща знака": bool(np.sign(pooled_year) != np.sign(mean_slope) and abs(mean_slope) > 1e-9),
            })
            if data.checks:
                # ---- проверка след пилота: вътрешната оценка при различно претегляне ----
                est = {
                    "средна на наклоните (основна)": mean_slope,
                    "медиана на наклоните": float(np.median(slopes)) if slopes.size else np.nan,
                    "средна на наклоните, претеглена по обем": float(np.average(slopes, weights=vol)) if slopes.size else np.nan,
                    "фиксирани ефекти, претеглени по публикации": fe_slope(block, c, True) * 12.0,
                    "фиксирани ефекти, непретеглени": fe_slope(block, c, False) * 12.0,
                    "алгоритъм на вариант 1": v1_slope(block, c) * 12.0,
                }
                wr = {"конструкт": c, "обща крива (SD/год)": pooled_year}
                for name, v in est.items():
                    wr[name] = v
                for name, v in est.items():
                    wr[f"обръща знака: {name}"] = bool(np.isfinite(v) and abs(v) > 1e-9 and np.sign(v) != np.sign(pooled_year))
                flags = [wr[f"обръща знака: {n}"] for n in est]
                wr["етикетът зависи от претеглянето"] = bool(any(flags) and not all(flags))
                wr["Spearman ρ наклон ↔ обем"] = float(pd.Series(slopes).rank().corr(pd.Series(vol).rank())) if slopes.size > 2 else np.nan
                weight_rows.append(wr)
        tests = pd.DataFrame(test_rows)
        w_p = tests["Wilcoxon Sig. (точна)"].fillna(tests["Wilcoxon Sig. (асимпт.)"])
        primary_p = w_p if choice == "wilcoxon_signed_ranks" else tests["t-тест Sig."]
        bh = stats.benjamini_hochberg(primary_p, alpha)
        tests["Sig. (BH, водещ тест)"], tests["значимо"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
        bh2 = stats.benjamini_hochberg(tests["t-тест Sig."] if choice == "wilcoxon_signed_ranks" else w_p, alpha)
        tests["значимо (втори тест)"] = bh2["значимо"].to_numpy()

        n_months = int(panel["месец"].nunique())
        structure = pd.DataFrame({"показател": ["оператори", "месеци", "клетки в панела", "пълнота",
                                                "публикации в основата"],
                                  "стойност": [len(outlets), n_months, len(panel),
                                               round(len(panel) / max(1, len(outlets) * n_months), 3),
                                               int(panel["n"].sum())]})
        res.table("Тест върху наклоните по оператори", tests)
        res.table("Наклони по оператори", pd.DataFrame(slope_rows))
        res.table("Структура на панела", structure)
        if data.checks:
            weights = pd.DataFrame(weight_rows)
            res.check_table("Вътрешна оценка при различно претегляне", weights)
            res.check_metric("конструкти, чийто етикет зависи от претеглянето", float(weights["етикетът зависи от претеглянето"].sum()))
            res.check_metric("конструкти с обърнат знак (фиксирани ефекти, претеглени по публикации)",
                             float(weights["обръща знака: фиксирани ефекти, претеглени по публикации"].sum()))
            res.check_metric("конструкти с обърнат знак (алгоритъм на вариант 1)",
                             float(weights["обръща знака: алгоритъм на вариант 1"].sum()))
        res.metric("оператори", float(len(outlets)))
        res.metric("месеци", float(n_months))
        res.metric("клетки", float(len(panel)))
        res.metric("конструкти с обърнат знак", float(tests["обръща знака"].sum()))
        res.metric("значими вътрешни трендове", float(tests["значимо"].sum()))
        res.metric("значими вътрешни трендове (втори тест)", float(tests["значимо (втори тест)"].sum()))
        res.dataset = panel
        res.note(f"Водещ тест: {'Wilcoxon signed ranks' if choice == 'wilcoxon_signed_ranks' else 't-тест за една извадка'} "
                 "(избран и записан в config.yaml преди изчислението). Единицата на наблюдение е операторът.")
        res.note("Общата крива е трендът на месечната средна по публикации в панела; във вариант 1 "
                 "обединената оценка е претеглена регресия върху клетките. Двете величини са близки, "
                 "но не са едно и също число.")
        res.note("Средният наклон по оператори дава еднаква тежест на всяка медия; вътрешната оценка "
                 "във вариант 1 претегля клетките по обем.")
        if data.sample:
            res.note(f"ПРОБА: прагът за клетка е намален пропорционално на извадката ({min_items} вместо {MIN_ITEMS}).")
        return res

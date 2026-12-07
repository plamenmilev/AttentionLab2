"""E3 – Когнитивно натоварване: линеен срещу квадратичен модел (Curve Estimation).

Извадка и дефиниции: `e04_cognitive_load.py` на вариант 1.
  * наблюдения: публикациите с непразни t_lix, y_age_adjusted, outlet_name, platform;
  * индекс на натоварването t_lix, цел y_age_adjusted;
  * и двете са центрирани по източник (изважда се средната на медията);
  * обърнато U се приема само ако β₂ < 0, значим е, върхът е между 5-ия и 95-ия
    персентил на x и ΔR² ≥ 0,001 (същото правило като във вариант 1).
Метод: Curve Estimation с линеен и квадратичен модел. Във вариант 1 същото
сравнение е направено с OLS, поради което се очакват същите коефициенти и R².

Проверка, добавена след пилота (22.11.2026; не е избрана предварително):
таблицата на вариант 1 „Корелации на признаците за натоварване“ върху данните на
вариант 2. За всеки индекс се дават Spearman ρ върху суровите стойности (само за
сравнение с вариант 1) с 95 % интервал върху всички редове (Fisher z с дисперсия
1,06/(n − 3) по Fieller, Hartley и Pearson), r на Pearson върху суровите стойности
и r на Pearson вътре в медията (центрирани по източник, както кривите по-горе) с
интервал по Fisher z. Значимостта е след Benjamini-Hochberg върху индексите. Във
вариант 1 интервалът е бутстрап върху подизвадка от 100 000 реда. Основните таблици
и метрики не са променени.

Добавка от 24.11.2026 (раздел 14 на „методи и решения“): корелациите на отделните
индекси с вниманието влизат в основните изходи, защото на тях стъпва таблицата с
корелациите по признак в труда. За всеки индекс и всеки разрез: r на Pearson върху
суровите стойности (прекият аналог на таблицата на вариант 1, която е върху суровите
стойности със Spearman ρ) и r вътре в медията (двете величини като отклонения от
средната на медията, както кривите по-горе), всяка с Benjamini-Hochberg върху
индексите. Spearman ρ и интервалите остават само в проверките.

Втора проверка, добавена след пилота (22.11.2026; не е избрана предварително):
спецификацията от „Обърнато U по индекс“ поотделно във всяка четвъртина от
периода (по дата на публикуване), за всички индекси и за съставния индекс за
трудност – дали обърнатото U е налице във всеки подпериод.

Добавка от 24.11.2026 (раздел 18 на „методи и решения“): величината на оценената
крива за t_lix в единиците на целта. От същата квадратична регресия, без нова
оценка: 5-ият и 95-ият персентил на x, делът на наблюденията под и над върха и
предсказаната разлика между двата персентила, ŷ(P95) − ŷ(P5) = β₁(P95 − P5) +
β₂(P95² − P5²), дадена и в стандартни отклонения на центрираната цел. Влиза в
таблицата „Проверка за обърнато U“ и в метриките.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .. import stats
from ..base import Experiment, Result, register
from ..features import TARGET, TEXT_FEATURE_GROUPS
from .common import attention_frame, cuts

INDEX = "t_lix"
LOAD = TEXT_FEATURE_GROUPS["load"]
DIFFICULTY = TEXT_FEATURE_GROUPS["difficulty"]
COMPOSITE = "трудност (съставен)"
MIN_DELTA_R2 = 0.001


def _centered(part: pd.DataFrame, column: str):
    work = part[[column, TARGET, "outlet_name", "platform"]].dropna()
    g = work.groupby("outlet_name", observed=True)
    x = work[column].to_numpy(float) - g[column].transform("mean").to_numpy(float)
    y = work[TARGET].to_numpy(float) - g[TARGET].transform("mean").to_numpy(float)
    return work, x, y


def _fisher_ci(r: float, n: int, var: float = 1.0) -> str:
    z, se = np.arctanh(r), np.sqrt(var / (n - 3))
    return f"[{np.tanh(z - 1.96 * se):.3f}; {np.tanh(z + 1.96 * se):.3f}]"


def correlation_check(part: pd.DataFrame, features: list[str], alpha: float) -> pd.DataFrame:
    """Корелациите на индексите с вниманието: сурови и вътре в медията (проверката след пилота)."""
    rows = []
    for f in features:
        sub = part[[f, TARGET, "outlet_name"]].dropna()
        if len(sub) < 60 or sub[f].nunique() <= 1:
            continue
        n, G = len(sub), sub["outlet_name"].nunique()
        rho = stats.correlation(sub[f], sub[TARGET], kind="spearman")
        raw = stats.correlation(sub[f], sub[TARGET])
        g = sub.groupby("outlet_name", observed=True)
        xw = (sub[f] - g[f].transform("mean")).to_numpy(float)
        yw = (sub[TARGET] - g[TARGET].transform("mean")).to_numpy(float)
        rw = float(np.corrcoef(xw, yw)[0, 1])
        dfw = n - G - 1                              # средните на медиите са погълнати
        pw = float(2 * sps.t.sf(abs(rw) * np.sqrt(dfw / max(1e-300, 1 - rw * rw)), dfw))
        rows.append({"признак": f, "n": n, "медии": G, "Spearman ρ (за сравнение)": rho["r"],
                     "95% ДИ ρ (всички редове)": _fisher_ci(rho["r"], n, 1.06), "Sig. ρ": rho["p"],
                     "r (сурови стойности)": raw["r"], "Sig. r": raw["p"],
                     "r вътре в медията": rw, "95% ДИ r вътре в медията": _fisher_ci(rw, n - G), "Sig. r вътре": pw})
    out = pd.DataFrame(rows)
    if len(out):
        out.insert(out.columns.get_loc("Sig. ρ") + 1, "Sig. (BH) ρ", stats.benjamini_hochberg(out["Sig. ρ"], alpha)["q (BH)"].to_numpy())
        bh = stats.benjamini_hochberg(out["Sig. r вътре"], alpha)
        out["Sig. (BH) r вътре"], out["значимо (r вътре, BH)"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
        out["знак ρ ≠ знак r вътре в медията"] = np.sign(out["Spearman ρ (за сравнение)"]) != np.sign(out["r вътре в медията"])
    return out


def correlation_table(part: pd.DataFrame, features: list[str], alpha: float) -> pd.DataFrame:
    """r на Pearson между всеки индекс и вниманието: върху суровите стойности и вътре в медията."""
    rows = []
    for f in features:
        sub = part[[f, TARGET, "outlet_name"]].dropna()
        if len(sub) < 60 or sub[f].nunique() <= 1:
            continue
        n, G = len(sub), sub["outlet_name"].nunique()
        raw = stats.correlation(sub[f], sub[TARGET])
        g = sub.groupby("outlet_name", observed=True)
        xw = (sub[f] - g[f].transform("mean")).to_numpy(float)
        yw = (sub[TARGET] - g[TARGET].transform("mean")).to_numpy(float)
        rw = float(np.corrcoef(xw, yw)[0, 1])
        dfw = n - G - 1                              # средните на медиите са погълнати
        pw = float(2 * sps.t.sf(abs(rw) * np.sqrt(dfw / max(1e-300, 1 - rw * rw)), dfw))
        rows.append({"признак": f, "група": "трудност" if f in DIFFICULTY else "натоварване",
                     "n": n, "медии": G, "r": raw["r"], "Sig.": raw["p"],
                     "r вътре в медията": rw, "Sig. (вътре в медията)": pw})
    out = pd.DataFrame(rows)
    if len(out):
        bh = stats.benjamini_hochberg(out["Sig."], alpha)
        out.insert(out.columns.get_loc("Sig.") + 1, "Sig. (BH)", bh["q (BH)"].to_numpy())
        out.insert(out.columns.get_loc("Sig. (BH)") + 1, "значимо", bh["значимо"].to_numpy())
        bw = stats.benjamini_hochberg(out["Sig. (вътре в медията)"], alpha)
        out["Sig. (BH, вътре в медията)"] = bw["q (BH)"].to_numpy()
        out["значимо (вътре в медията)"] = bw["значимо"].to_numpy()
    return out


def sign_table(by_cut: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Знакът на корелацията в двете платформи, признак по признак."""
    fb, yt, pooled = by_cut.get("facebook"), by_cut.get("youtube"), by_cut.get("")
    if fb is None or yt is None or not len(fb) or not len(yt):
        return pd.DataFrame()
    keep = ["признак", "група", "r", "значимо", "r вътре в медията", "значимо (вътре в медията)"]
    j = fb[keep].merge(yt[keep], on=["признак", "група"], suffixes=(" · facebook", " · youtube"))
    if pooled is not None and len(pooled):
        j = j.merge(pooled[["признак", "r", "r вътре в медията"]].rename(
            columns={"r": "r · всички", "r вътре в медията": "r вътре в медията · всички"}), on="признак", how="left")
    else:
        j["r · всички"], j["r вътре в медията · всички"] = np.nan, np.nan
    j["обръща знака (r)"] = np.sign(j["r · facebook"]) != np.sign(j["r · youtube"])
    j["обръща знака (r вътре в медията)"] = (np.sign(j["r вътре в медията · facebook"])
                                              != np.sign(j["r вътре в медията · youtube"]))
    return j[["признак", "група",
              "r · всички", "r · facebook", "значимо · facebook", "r · youtube", "значимо · youtube", "обръща знака (r)",
              "r вътре в медията · всички", "r вътре в медията · facebook", "значимо (вътре в медията) · facebook",
              "r вътре в медията · youtube", "значимо (вътре в медията) · youtube", "обръща знака (r вътре в медията)"]]


def _verdict(ce: dict, x: np.ndarray, alpha: float) -> dict:
    lin, quad = ce["fits"]["Linear"], ce["fits"]["Quadratic"]
    b1, b2 = quad.b
    lo, hi = np.percentile(x, [5, 95])
    peak = -b1 / (2 * b2) if b2 != 0 else np.nan
    inside = bool(np.isfinite(peak) and lo <= peak <= hi)
    formal = bool(b2 < 0 and quad.p[1] < alpha and inside)
    delta = quad.r2 - lin.r2
    # β₁ на линейния модел (y = b₀ + β₁x) е колоната β₁ на вариант 1; β₂ е от квадратичния (y = b₀ + β₁x + β₂x²),
    # чийто β₁ е друго число – затова и двата β₁ са назовани по модела си
    return {"β₁ (линеен модел)": lin.b[0], "β₁ (квадратичен модел)": b1, "β₂": b2, "p (β₂)": float(quad.p[1]), "R² линеен": lin.r2,
            "R² квадратичен": quad.r2, "ΔR²": delta, "F change": ce["F change"],
            # върхът на параболата е максимум само при β₂ < 0; при β₂ > 0 (U) е най-ниската точка на кривата
            "връх": peak, "вид на върха": "максимум (β₂ < 0)" if b2 < 0 else "минимум (β₂ > 0)" if b2 > 0 else "няма (β₂ = 0)",
            "връх в обхвата (5–95 персентил)": inside,
            "обърнато U (формално)": formal, "обърнато U (съдържателно)": bool(formal and delta >= MIN_DELTA_R2)}


def _magnitude(ce: dict, x: np.ndarray, y: np.ndarray) -> dict:
    """Величината на квадратичната крива в единиците на целта (добавка от 24.11.2026; същата регресия)."""
    b1, b2 = ce["fits"]["Quadratic"].b
    lo, hi = np.percentile(x, [5, 95])
    peak = -b1 / (2 * b2) if b2 != 0 else np.nan
    diff = float(b1 * (hi - lo) + b2 * (hi ** 2 - lo ** 2))
    sd = float(np.std(y, ddof=1))
    return {"5-и персентил на x": float(lo), "95-и персентил на x": float(hi),
            "дял на наблюденията под върха": float(np.mean(x < peak)) if np.isfinite(peak) else np.nan,
            "дял на наблюденията над върха": float(np.mean(x > peak)) if np.isfinite(peak) else np.nan,
            "предсказана разлика между 5-ия и 95-ия персентил": diff,
            "стандартно отклонение на y (центриран по източник)": sd,
            "предсказана разлика в стандартни отклонения на y": diff / sd if sd > 0 else np.nan}


QUARTERS = 4   # само за проверките


def period_check(part: pd.DataFrame, indices: list[str], alpha: float) -> pd.DataFrame:
    """Спецификацията от „Обърнато U по индекс“ поотделно във всяка четвъртина от периода (по дата на публикуване)."""
    pub = pd.to_datetime(part["published_at"], utc=True)
    q = pd.qcut(pub.rank(method="first"), QUARTERS, labels=False).to_numpy()
    rows = []
    for idx in indices:
        for k in range(QUARTERS):
            sub = part[q == k][[idx, TARGET, "outlet_name"]].dropna()
            if len(sub) < 60 or sub[idx].nunique() <= 2:
                continue
            g = sub.groupby("outlet_name", observed=True)
            xi = sub[idx].to_numpy(float) - g[idx].transform("mean").to_numpy(float)
            yi = sub[TARGET].to_numpy(float) - g[TARGET].transform("mean").to_numpy(float)
            v = _verdict(stats.curve_estimation(xi, yi), xi, alpha)
            rows.append({"индекс": idx, "четвъртина": k + 1, "от": f"{pub[q == k].min():%Y-%m}", "до": f"{pub[q == k].max():%Y-%m}",
                         "n": len(sub), **{c: v[c] for c in ("β₂", "p (β₂)", "ΔR²", "връх в обхвата (5–95 персентил)",
                                                               "обърнато U (формално)", "обърнато U (съдържателно)")}})
    return pd.DataFrame(rows)


@register
class CognitiveLoad(Experiment):
    id = "E3"
    title = "Когнитивно натоварване и задържане на вниманието"
    question = ("Съществува ли немонотонна (обърнато U) връзка между когнитивното натоварване "
                "на текста и получената ангажираност?")
    method = "Curve Estimation: линеен срещу квадратичен модел"
    v1_method = "Сравнение на линейна и квадратична спецификация (OLS)"
    v1_module = "attentionlab/experiments/e04_cognitive_load.py"

    def run(self, data, **params) -> Result:
        res = Result()
        alpha = data.cfg.alpha
        indices = LOAD + DIFFICULTY
        by_cut: dict[str, pd.DataFrame] = {}
        df = attention_frame(data, indices, extra=["published_at"] if data.checks else None)
        for label, part in cuts(df):
            suffix = f" · {label}" if label else ""
            work, x, y = _centered(part, INDEX)
            ce = stats.curve_estimation(x, y)
            v = _verdict(ce, x, alpha)
            res.metric("R² линеен", v["R² линеен"], label)
            res.metric("R² квадратичен", v["R² квадратичен"], label)
            res.metric("ΔR²", v["ΔR²"], label)
            res.metric("β₂ (квадратичен член)", v["β₂"], label)
            res.metric("p (β₂)", v["p (β₂)"], label)
            res.metric("n", float(len(work)), label)
            res.metric("обърнато U (съдържателно)", float(v["обърнато U (съдържателно)"]), label)
            res.table(f"Model Summary and Parameter Estimates{suffix}",
                      ce["Model Summary and Parameter Estimates"])
            quad = ce["fits"]["Quadratic"]
            res.table(f"ANOVA (Quadratic){suffix}", quad.anova())
            res.table(f"Coefficients (Quadratic){suffix}", quad.coefficients().drop(columns="Tolerance"))
            # добавка от 24.11.2026 (раздел 18): величината на кривата, от същата регресия
            mag = _magnitude(ce, x, y)
            res.metric("връх на параболата (x)", float(v["връх"]), label)
            res.metric("върхът е минимум (β₂ > 0)", float(v["β₂"] > 0), label)
            res.metric("дял на наблюденията под върха", mag["дял на наблюденията под върха"], label)
            res.metric("дял на наблюденията над върха", mag["дял на наблюденията над върха"], label)
            res.metric("размах на x между 5-ия и 95-ия персентил", mag["95-и персентил на x"] - mag["5-и персентил на x"], label)
            res.metric("предсказана разлика между 5-ия и 95-ия персентил", mag["предсказана разлика между 5-ия и 95-ия персентил"], label)
            res.metric("предсказана разлика в стандартни отклонения на y", mag["предсказана разлика в стандартни отклонения на y"], label)
            shown = {**v, **mag}
            res.table(f"Проверка за обърнато U{suffix}",
                      pd.DataFrame({"показател": list(shown), "стойност": list(shown.values())}))

            # същата спецификация за всеки индекс на натоварване и на трудност
            rows = []
            block = part[DIFFICULTY]
            composite = ((block - block.mean()) / block.std().replace(0, np.nan)).mean(axis=1)
            for idx in indices + [COMPOSITE]:
                src = part.assign(**{COMPOSITE: composite}) if idx == COMPOSITE else part
                sub = src[[idx, TARGET, "outlet_name"]].dropna(subset=[TARGET]).dropna()
                if len(sub) < 60 or sub[idx].nunique() <= 2:
                    continue
                g = sub.groupby("outlet_name", observed=True)
                xi = sub[idx].to_numpy(float) - g[idx].transform("mean").to_numpy(float)
                yi = sub[TARGET].to_numpy(float) - g[TARGET].transform("mean").to_numpy(float)
                vi = _verdict(stats.curve_estimation(xi, yi), xi, alpha)
                rows.append({"индекс": idx,
                             "група": "трудност" if idx in DIFFICULTY or idx == COMPOSITE else "натоварване (дължина)",
                             "n": len(sub), **{k: vi[k] for k in ("β₁ (линеен модел)", "β₁ (квадратичен модел)", "β₂", "p (β₂)", "ΔR²",
                                                                 "връх в обхвата (5–95 персентил)",
                                                                 "обърнато U (формално)", "обърнато U (съдържателно)")}})
            res.table(f"Обърнато U по индекс{suffix}", pd.DataFrame(rows))

            # добавка от 24.11.2026: корелациите по признак в основните изходи
            ct = correlation_table(part, indices, alpha)
            by_cut[label] = ct
            res.table(f"Корелации с вниманието по признак{suffix}", ct)
            if len(ct):
                res.metric("корелации по признак: значими (r, BH)", float(ct["значимо"].sum()), label)
                res.metric("корелации по признак: значими (r вътре в медията, BH)",
                           float(ct["значимо (вътре в медията)"].sum()), label)
                for _, r in ct.iterrows():
                    res.metric(f"r · {r['признак']}", float(r["r"]), label)
                    res.metric(f"r вътре в медията · {r['признак']}", float(r["r вътре в медията"]), label)

            if data.checks:
                # проверка след пилота: корелациите на индексите (таблицата на вариант 1)
                corr = correlation_check(part, indices, alpha)
                res.check_table(f"Корелации на признаците за натоварване{suffix}", corr)
                if len(corr):
                    res.check_metric("корелации: значими (r вътре в медията, BH)", float(corr["значимо (r вътре, BH)"].sum()), label)
                    res.check_metric("корелации: знак ρ ≠ знак r вътре в медията", float(corr["знак ρ ≠ знак r вътре в медията"].sum()), label)
                    res.check_metric("корелации: най-силен индекс (r вътре в медията)",
                               str(corr.loc[corr["r вътре в медията"].abs().idxmax(), "признак"]), label)
                # проверка след пилота: обърнатото U по четвъртини от периода
                per = period_check(part.assign(**{COMPOSITE: composite}), indices + [COMPOSITE], alpha)
                res.check_table(f"Обърнато U по четвъртини от периода{suffix}", per)
                for idx, name in ((INDEX, "t_lix"), (COMPOSITE, "съставен индекс за трудност")):
                    s = per[per["индекс"] == idx]
                    res.check_metric(f"четвъртини със съдържателно обърнато U ({name})",
                                     float(s["обърнато U (съдържателно)"].sum()), label)
                    res.check_metric(f"четвъртини с β₂ < 0 ({name})", float((s["β₂"] < 0).sum()), label)

            if not label:
                res.dataset = pd.DataFrame({"platform": work["platform"].to_numpy(),
                                            "outlet_name": work["outlet_name"].to_numpy(),
                                            "t_lix": work[INDEX].to_numpy(), TARGET: work[TARGET].to_numpy(),
                                            "x (центриран по източник)": x, "y (центриран по източник)": y})
        signs = sign_table(by_cut)
        if len(signs):
            res.table("Знак на корелацията по платформи", signs)
            load = signs[signs["група"] == "натоварване"]
            res.metric("признаци за натоварване с обърнат знак между платформите (r)", float(load["обръща знака (r)"].sum()))
            res.metric("признаци за натоварване с обърнат знак между платформите (r вътре в медията)",
                       float(load["обръща знака (r вътре в медията)"].sum()))
            res.metric("признаци за натоварване с обърнат знак: списък (r)",
                       ", ".join(load.loc[load["обръща знака (r)"], "признак"]) or "няма")
        res.note("Корелациите по признак са r на Pearson: върху суровите стойности и вътре в медията (отклонения от "
                 "средната на медията). Във вариант 1 таблицата е със Spearman ρ върху суровите стойности.")
        res.note("Стойностите са центрирани по източник – тълкуването е вътрешномедийно.")
        res.note("При стотици хиляди наблюдения значимостта на β₂ не е довод за форма на връзката; "
                 f"изводът се прави по ΔR² (праг {MIN_DELTA_R2}), както във вариант 1.")
        return res

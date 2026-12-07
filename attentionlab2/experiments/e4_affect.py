"""E4 – Афект, любопитство и асиметрия на негативността (Mann-Whitney U).

Извадка и дефиниции: `e05_affect_curiosity.py` на вариант 1.
  * наблюдения: публикациите с непразна цел y_age_adjusted;
  * асиметрия: заглавия с t_valence < 0 срещу заглавия с t_valence > 0;
  * любопитство: t_curiosity_index ≥ 0,4 срещу < 0,4;
  * сигнали: афективните и куриозитетните признаци с вариация (17).
Метод: Mann-Whitney U с величина на ефекта δ = 2U₁/(n₁n₂) − 1 (същото число като
Cliff's δ във вариант 1). Връзката на всеки сигнал с вниманието се оценява с
проста линейна регресия (r на Pearson) вместо със Spearman ρ; значимостта е с
корекция на Benjamini-Hochberg.

Проверка, добавена след пилота (22.11.2026; не е избрана предварително):
за всеки сигнал връзката се разделя на наличие (r с индикатора x > 0) и
интензитет (r между x и вниманието само сред заглавията с x > 0); до тях стои
Spearman ρ за сравнение с вариант 1. Поводът е, че в пилота два сигнала
(многоточие и второ лице) са значими по Spearman във вариант 1, а не са по
Pearson във вариант 2, и най-силният сигнал е различен. Основната таблица и
метриките ѝ не са променени.

Втора проверка, добавена след пилота (22.11.2026; не е избрана предварително):
асиметрията на негативността поотделно във всяка медия (платформа × медия, по
поне 30 заглавия във всяка група) с Mann-Whitney U, корекция на
Benjamini-Hochberg и Wilcoxon signed ranks върху δ по медии. Поводът е, че
обединената δ може да идва от разлики между медиите, а не от разлика вътре в тях.

Добавка от 24.11.2026 (раздел 18 на „методи и решения“): описателната таблица към
теста за асиметрията – брой, средна стойност и стандартно отклонение на целта в
двете групи (отрицателна и положителна валентност) и броят на неутралните, които
са извън сравнението, за трите разреза. Нов тест няма.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..features import AFFECT_FEATURES, CURIOSITY_FEATURES, TARGET, TEXT_FEATURE_GROUPS
from .common import attention_frame, cuts

CURIOSITY_SPLIT = 0.4


def _asymmetry(part: pd.DataFrame):
    neg = part.loc[part["t_valence"] < 0, TARGET].to_numpy()
    pos = part.loc[part["t_valence"] > 0, TARGET].to_numpy()
    if neg.size < 15 or pos.size < 15:
        return None
    return stats.mann_whitney(neg, pos, labels=("отрицателна валентност", "положителна валентност"))


MIN_GROUP = 30   # най-малко заглавия във всяка от двете групи, за да влезе медията в проверката


def within_outlet_asymmetry(res: Result, part: pd.DataFrame, label: str, suffix: str, alpha: float,
                            pooled: float) -> None:
    """Асиметрията на негативността поотделно във всяка медия (платформа × медия; само за проверките)."""
    rows = []
    for (pl, o), g in part.groupby(["platform", "outlet_name"], sort=True):
        neg, pos = g.loc[g["t_valence"] < 0, TARGET], g.loc[g["t_valence"] > 0, TARGET]
        if len(neg) < MIN_GROUP or len(pos) < MIN_GROUP:
            continue
        m = stats.mann_whitney(neg.to_numpy(), pos.to_numpy())
        rows.append({"платформа": pl, "медия": o, "отрицателни": len(neg), "положителни": len(pos),
                     "средна цел в медията": float(g[TARGET].mean()), "δ": m["delta"], "Sig.": m["p"]})
    if len(rows) < 3:
        return
    t = pd.DataFrame(rows)
    bh = stats.benjamini_hochberg(t["Sig."], alpha)
    t["Sig. (BH)"], t["значимо"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
    t["същият знак като обединената"] = np.sign(t["δ"]) == np.sign(pooled)
    res.check_table(f"Асиметрия вътре в медиите{suffix}", t.sort_values(["платформа", "δ"]).reset_index(drop=True))
    n = t["отрицателни"] + t["положителни"]
    w = stats.wilcoxon_signed_ranks(t["δ"].to_numpy())
    p_w = w.get("p_exact", np.nan)
    p_w = w["p"] if not np.isfinite(p_w) else p_w
    res.check_metric("асиметрия вътре в медиите: медии", float(len(t)), label)
    res.check_metric("асиметрия вътре в медиите: δ, претеглена средна", float(np.sum(n * t["δ"]) / n.sum()), label)
    res.check_metric("асиметрия вътре в медиите: медии със знака на обединената δ",
                     float(t["същият знак като обединената"].sum()), label)
    res.check_metric("асиметрия вътре в медиите: значими (BH) със знака на обединената",
                     float((t["значимо"] & t["същият знак като обединената"]).sum()), label)
    res.check_metric("асиметрия вътре в медиите: значими (BH) с обратен знак",
                     float((t["значимо"] & ~t["същият знак като обединената"]).sum()), label)
    res.check_metric("асиметрия вътре в медиите: Wilcoxon върху δ по медии (p)", float(p_w), label)


@register
class AffectCuriosity(Experiment):
    id = "E4"
    title = "Афект, любопитство и асиметрия на негативността"
    question = ("Кои афективни и куриозитетни сигнали са свързани със свръхнормално внимание "
                "и потвърждава ли се асиметрията на негативността?")
    method = "Mann-Whitney U (δ = 2U₁/(n₁n₂) − 1); проста линейна регресия за всеки сигнал; Benjamini-Hochberg"
    v1_method = "Cliff's δ с пермутационен тест; Spearman ρ с бутстрап интервал"
    v1_module = "attentionlab/experiments/e05_affect_curiosity.py"

    def run(self, data, **params) -> Result:
        res = Result()
        alpha = data.cfg.alpha
        signals = AFFECT_FEATURES + CURIOSITY_FEATURES
        df = attention_frame(data, signals)
        by_platform, group_stats = [], []
        for label, part in cuts(df):
            suffix = f" · {label}" if label else ""
            available = [c for c in signals if part[c].nunique(dropna=True) > 1]

            # 1. връзка на всеки сигнал с вниманието
            rows = []
            for f in available:
                c = stats.correlation(part[f], part[TARGET])
                rows.append({"признак": f,
                             "конструкт": "афект" if f in AFFECT_FEATURES else
                             "въпросна рамка" if f in TEXT_FEATURE_GROUPS["въпросна рамка"] else "подмамване",
                             "n": c["n"], "r": c["r"], "R Square": c["r"] ** 2, "Sig.": c["p"]})
            corr = pd.DataFrame(rows)
            bh = stats.benjamini_hochberg(corr["Sig."], alpha)
            corr["Sig. (BH)"], corr["значимо"] = bh["q (BH)"].to_numpy(), bh["значимо"].to_numpy()
            corr = corr.reindex(corr["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
            res.table(f"Връзка на сигналите с вниманието{suffix}", corr)
            res.metric("най-силна абсолютна корелация", float(corr["r"].abs().max()), label)
            res.metric("най-силен сигнал", str(corr.iloc[0]["признак"]), label)
            res.metric("значими сигнали", float(corr["значимо"].sum()), label)
            res.metric("проверени сигнали", float(len(corr)), label)

            if data.checks:
                # 1а. проверка след пилота: наличие срещу интензитет
                y = part[TARGET]
                pi = []
                for f in available:
                    x = part[f]
                    nz = x > 0
                    sp = stats.correlation(x, y, kind="spearman")
                    nan = {"r": np.nan, "p": np.nan, "n": int(nz.sum())}
                    signed = bool((x < 0).any())      # знакова величина (валентност): „наличие“ няма смисъл
                    pr = nan if signed else stats.correlation(nz.astype(float).where(x.notna()), y)
                    within = nan if signed or nz.sum() < 30 else stats.correlation(x[nz], y[nz])
                    pi.append({"признак": f, "знакова величина": signed,
                               "дял x > 0": float(nz.mean()), "заглавия с x > 0": int(nz.sum()),
                               "r на Pearson (основна)": float(corr.set_index("признак").loc[f, "r"]),
                               "Spearman ρ (за сравнение)": sp["r"], "Spearman Sig.": sp["p"],
                               "наличие: r с x > 0": pr["r"], "наличие Sig.": pr["p"],
                               "интензитет: r сред x > 0": within["r"], "интензитет Sig.": within["p"]})
                pi = pd.DataFrame(pi)
                pi["наличие и интензитет с различен знак"] = (np.sign(pi["наличие: r с x > 0"])
                                                             * np.sign(pi["интензитет: r сред x > 0"]) < 0)
                pi = pi.reindex(pi["r на Pearson (основна)"].abs().sort_values(ascending=False).index).reset_index(drop=True)
                res.check_table(f"Наличие и интензитет на сигналите{suffix}", pi)
                res.check_metric("сигнали с различен знак на наличие и интензитет",
                           float(pi["наличие и интензитет с различен знак"].sum()), label)
                res.check_metric("сигнали с разделени наличие и интензитет",
                           float(pi["интензитет: r сред x > 0"].notna().sum()), label)
                res.check_metric("най-силен сигнал по Spearman ρ",
                           str(pi.loc[pi["Spearman ρ (за сравнение)"].abs().idxmax(), "признак"]), label)

            # 2. асиметрия на негативността
            mw = _asymmetry(part)
            if mw is not None:
                res.metric("асиметрия негативност (δ)", mw["delta"], label)
                res.metric("асиметрия негативност (p)", mw["p"], label)
                res.metric("асиметрия негативност (r = Z/√N)", mw["r"], label)
                res.table(f"Асиметрия: Ranks{suffix}", mw["Ranks"])
                res.table(f"Асиметрия: Test Statistics{suffix}", mw["Test Statistics"])
                # добавка от 24.11.2026 (раздел 18): описателната таблица към теста
                neg = part.loc[part["t_valence"] < 0, TARGET]
                pos = part.loc[part["t_valence"] > 0, TARGET]
                group_stats.append({"разрез": label or "всички", "отрицателни (N)": int(len(neg)), "положителни (N)": int(len(pos)),
                                    "неутрални, извън сравнението (N)": int(len(part) - len(neg) - len(pos)),
                                    "Mean, отрицателни": float(neg.mean()), "Mean, положителни": float(pos.mean()),
                                    "Std. Deviation, отрицателни": float(neg.std()), "Std. Deviation, положителни": float(pos.std()),
                                    "δ": mw["delta"], "Sig.": mw["p"]})
                res.metric("асиметрия: средно внимание, отрицателни", float(neg.mean()), label)
                res.metric("асиметрия: средно внимание, положителни", float(pos.mean()), label)
                res.metric("асиметрия: неутрални, извън сравнението", float(len(part) - len(neg) - len(pos)), label)
                if data.checks:
                    # 2а. проверка след пилота: асиметрията вътре във всяка медия
                    within_outlet_asymmetry(res, part, label, suffix, alpha, mw["delta"])
                if label:
                    by_platform.append({"платформа": label, "отрицателни": mw["n1"], "положителни": mw["n2"],
                                        "δ": mw["delta"], "Z": mw["Z"], "Sig.": mw["p"]})

            # 3. висок срещу нисък индекс на любопитство
            if "t_curiosity_index" in part.columns:
                high = part.loc[part["t_curiosity_index"] >= CURIOSITY_SPLIT, TARGET]
                low = part.loc[part["t_curiosity_index"] < CURIOSITY_SPLIT, TARGET]
                if len(high) >= 15 and len(low) >= 15:
                    cw = stats.mann_whitney(high, low, labels=(f"висок (≥ {CURIOSITY_SPLIT})", f"нисък (< {CURIOSITY_SPLIT})"))
                    res.metric("любопитство висок−нисък (δ)", cw["delta"], label)
                    res.table(f"Любопитство: Ranks{suffix}", cw["Ranks"])
                    res.table(f"Любопитство: Test Statistics{suffix}", cw["Test Statistics"])

        if group_stats:
            res.table("Асиметрия: Group Statistics по разрези", pd.DataFrame(group_stats))
        if by_platform:
            t = pd.DataFrame(by_platform)
            res.table("Асиметрия по платформи", t)
            if len({np.sign(x) for x in t["δ"]}) > 1:
                res.note("Асиметрията на негативността е с различен знак по платформи: "
                         + "; ".join(f"{r['платформа']} δ = {r['δ']:+.4f}" for _, r in t.iterrows())
                         + ". Обединената стойност е претеглена средна от противоположни ефекти и "
                           "се цитира по платформи, не общо.")
        res.dataset = df[["platform", "outlet_name", TARGET] + signals]
        res.note("δ е същата статистика като Cliff's δ във вариант 1, записана чрез U на Mann-Whitney. "
                 "Значимостта тук е асимптотична (Z), а във вариант 1 – пермутационна.")
        res.note("Връзката на сигналите е измерена с r на Pearson (проста линейна регресия), а във "
                 "вариант 1 – със Spearman ρ. Двете величини не са едно и също число; сравняват се "
                 "посоката и порядъкът.")
        res.note("Разрезът „вътре в предметна област“ (ρ и δ при фиксирана област) не е част от "
                 "пилота и остава за етап 4.")
        return res

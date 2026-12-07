"""C1 – Семантичен дисонанс между уеб заглавие и YouTube миниатюра и връзката му с гледанията.

Извадка и дефиниции: `c1_dissonance.py` на вариант 1.
  * двойките уеб заглавие ↔ видео от `dissonance_pairs.parquet`; дисонансът
    Δ = 1 − съгласуваност е измерен във вариант 1 (многоезичен CLIP) и се чете
    като готова колона – не се пресмята наново;
  * подгрупи: „идентично заглавие“ (близост ≥ 0,98) и „преформулирано“;
  * цел: логаритъм на гледанията минус очакваното за възрастта на видеото вътре
    в медията (проста регресия на log гледания върху log възраст);
  * крайни групи: долният и горният квартил на Δ.
Метод: корелация (r на Pearson) между Δ и изчистените гледания, общо и по
подгрупи; Mann-Whitney U между горния и долния квартил на Δ с δ = 2U₁/(n₁n₂) − 1
(същата статистика като Cliff's δ във вариант 1); Kruskal-Wallis за разликите в
Δ между медиите (водещ) и еднофакторен дисперсионен анализ (втори).
Във вариант 1: Spearman ρ с бутстрап интервал и пермутационен тест.

Добавки от 24.11.2026 (раздел 14 на „методи и решения“):
  * вътре в оператора – същата корелация (r на Pearson между Δ и изчистените гледания)
    за всяка клетка медия × подгрупа с поне 300 двойки (прагът на вариант 1) и броят
    на медиите, при които връзката е по-силно отрицателна при идентичното заглавие;
  * валидност на мярката – както в S7: близостта при истинските двойки уеб заглавие –
    миниатюра срещу същите заглавия с миниатюрата на случайно друга двойка (едно
    разбъркване със случайното начало от конфигурацията); Mann-Whitney U (водещ, δ) и
    t-тест за независими извадки с теста на Levene (втори; дава d на Cohen). Векторите
    са тези на вариант 1 и се четат готови от кеша му; нови не се пресмятат. Във
    вариант 1: двайсет разбърквания и d на Cohen спрямо тях.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..vectors import VectorCache

MIN_CELL = 300        # най-малко двойки в клетка медия × подгрупа (прагът на вариант 1)
SAMPLE_PAIRS = 4000   # само при проба: толкова случайни двойки за проверката на валидността (четенето на векторите е бавно)
SUBGROUPS = ("идентично заглавие", "преформулирано")


def expected_by_age(frame: pd.DataFrame) -> pd.Series:
    """Очаквани log гледания според възрастта, оценени вътре във всяка медия (проста регресия)."""
    expected = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, g in frame.groupby("медия"):
        mask = g["age_days"].notna() & g["log_гледания"].notna()
        if mask.sum() < 20:
            expected.loc[g.index] = g["log_гледания"].mean()
            continue
        sub = g.loc[mask]
        x = np.log1p(sub["age_days"].to_numpy(float))
        y = sub["log_гледания"].to_numpy(float)
        if np.std(x) < 1e-9:
            expected.loc[g.index] = y.mean()
            continue
        f = stats.regression(pd.DataFrame({"x": x}), y)
        expected.loc[g.index] = f.intercept + f.b[0] * np.log1p(g["age_days"].to_numpy(float))
    return expected


@register
class Dissonance(Experiment):
    id = "C1"
    title = "Семантичен дисонанс (уеб заглавие ↔ YouTube миниатюра) и гледания"
    question = ("Съпътства ли по-голямото разминаване между заглавието и миниатюрата повече или по-малко "
                "внимание, и различават ли се медиите по това разминаване?")
    method = ("Корелация (r на Pearson), общо, по подгрупи и вътре в оператора; Mann-Whitney U между крайните квартили; "
              "Kruskal-Wallis и ANOVA по медии; валидност: Mann-Whitney U и t-тест с Levene (истински срещу разбъркани двойки)")
    v1_method = "Spearman ρ с бутстрап интервал; Cliff's δ с пермутационен тест"
    v1_module = "attentionlab/experiments/c1_dissonance.py"

    def run(self, data, **params) -> Result:
        res = Result()
        pairs = data.read("dissonance", sample=False)
        for c in ("медия", "подгрупа", "yt_id", "pub_id"):
            pairs[c] = pairs[c].astype(str)
        usable = pairs.dropna(subset=["Δ дисонанс"]).copy()
        usable["Δ дисонанс"] = usable["Δ дисонанс"].astype(float)

        # ---- пренесено от вариант 1 (готови колони) ----
        res.metric("средно Δ", float(usable["Δ дисонанс"].mean()))
        res.metric("ст. откл. Δ", float(usable["Δ дисонанс"].std()))
        res.metric("двойки", float(len(usable)))
        res.metric("дял идентични", float((usable["подгрупа"] == "идентично заглавие").mean()))
        try:
            ref = pd.read_csv(data.cfg.reference_dir / "метрики.csv", encoding="utf-8-sig")
            d = ref[(ref["експеримент"] == "C1") & (ref["метрика"] == "валидност (Cohen's d)")]["стойност"]
            if len(d):
                res.metric("валидност (Cohen's d), пренесена от вариант 1", float(d.iloc[0]))
        except FileNotFoundError:
            pass
        desc = usable.groupby("подгрупа")["Δ дисонанс"].agg(["count", "mean", "std", "median"]).reset_index()
        desc.columns = ["подгрупа", "N", "Mean", "Std. Deviation", "Median"]
        res.table("Descriptives: Δ по подгрупи", desc)

        # ---- Δ и гледанията ----
        vf = usable.dropna(subset=["views"]).copy()
        vf["log_гледания"] = np.log1p(vf["views"])
        vf["цел"] = vf["log_гледания"] - expected_by_age(vf)
        rows = []
        for name, g in list(vf.groupby("подгрупа")) + [("всички", vf)]:
            if len(g) < 50:
                continue
            c = stats.correlation(g["Δ дисонанс"], g["цел"])
            rows.append({"подгрупа": name, "N": c["n"], "r": c["r"], "R Square": c["r"] ** 2, "Sig.": c["p"]})
            res.metric(f"r (Δ ↔ гледания){'' if name == 'всички' else ' · ' + name}", c["r"])
        res.table("Correlations: Δ и изчистени гледания", pd.DataFrame(rows))

        # ---- вътре в оператора: същата корелация по медия и подгрупа (добавка от 24.11.2026) ----
        cells = []
        for (outlet, sub), g in vf.groupby(["медия", "подгрупа"], sort=True):
            if len(g) < MIN_CELL:
                continue
            c = stats.correlation(g["Δ дисонанс"], g["цел"])
            cells.append({"медия": outlet, "подгрупа": sub, "N": c["n"], "r": c["r"], "R Square": c["r"] ** 2, "Sig.": c["p"]})
        inside = pd.DataFrame(cells)
        if len(inside):
            res.table("Correlations: Δ и изчистени гледания по медии и подгрупи", inside)
            r_wide = inside.pivot(index="медия", columns="подгрупа", values="r").reindex(columns=list(SUBGROUPS))
            n_wide = inside.pivot(index="медия", columns="подгрупа", values="N").reindex(columns=list(SUBGROUPS))
            both = r_wide.dropna().index
            if len(both):
                pair = pd.DataFrame({
                    "медия": both,
                    "r · идентично заглавие": r_wide.loc[both, SUBGROUPS[0]].to_numpy(float),
                    "N · идентично заглавие": n_wide.loc[both, SUBGROUPS[0]].to_numpy(float).astype(int),
                    "r · преформулирано": r_wide.loc[both, SUBGROUPS[1]].to_numpy(float),
                    "N · преформулирано": n_wide.loc[both, SUBGROUPS[1]].to_numpy(float).astype(int)})
                pair["по-силно отрицателна при идентичното"] = pair["r · идентично заглавие"] < pair["r · преформулирано"]
                pair = pair.sort_values("r · идентично заглавие").reset_index(drop=True)
                res.table("Вътре в оператора: идентично срещу преформулирано заглавие", pair)
                res.metric("медии с двете подгрупи (поне 300 двойки във всяка)", float(len(pair)))
                res.metric("медии с по-силно отрицателна връзка при идентичното заглавие",
                           float(pair["по-силно отрицателна при идентичното"].sum()))
                res.metric("медии с отрицателна връзка и в двете подгрупи",
                           float(((pair["r · идентично заглавие"] < 0) & (pair["r · преформулирано"] < 0)).sum()))
            res.metric("клетки медия × подгрупа с поне 300 двойки", float(len(inside)))

        q25, q75 = vf["Δ дисонанс"].quantile(0.25), vf["Δ дисонанс"].quantile(0.75)
        low, high = vf[vf["Δ дисонанс"] <= q25], vf[vf["Δ дисонанс"] >= q75]
        if len(low) >= 30 and len(high) >= 30:
            mw = stats.mann_whitney(high["цел"], low["цел"], labels=("висок Δ (горен квартил)", "нисък Δ (долен квартил)"))
            res.table("Висок срещу нисък дисонанс: Ranks", mw["Ranks"])
            res.table("Висок срещу нисък дисонанс: Test Statistics", mw["Test Statistics"])
            res.table("Висок срещу нисък дисонанс: средни", pd.DataFrame({
                "група": ["нисък Δ (долен квартил)", "висок Δ (горен квартил)"], "N": [len(low), len(high)],
                "Mean": [low["цел"].mean(), high["цел"].mean()], "Median": [low["цел"].median(), high["цел"].median()]}))
            res.metric("δ (висок−нисък Δ)", mw["delta"])
            res.metric("δ (висок−нисък Δ): Sig.", mw["p"])
            res.metric("r = Z/√N (висок−нисък Δ)", mw["r"])

        # ---- различават ли се медиите по Δ ----
        kw = stats.kruskal_wallis(usable["Δ дисонанс"], usable["медия"])
        av = stats.anova_oneway(usable["Δ дисонанс"], usable["медия"])
        res.table("Kruskal-Wallis: Δ по медии (Ranks)", kw["Ranks"])
        res.table("Kruskal-Wallis: Test Statistics", kw["Test Statistics"])
        res.table("ANOVA: Δ по медии", av["ANOVA"])
        by = usable.groupby(["медия", "подгрупа"])["Δ дисонанс"].agg(["count", "mean", "std"]).reset_index()
        by.columns = ["медия", "подгрупа", "N", "средно Δ", "ст. откл."]
        res.table("Δ по медии и подгрупи", by)
        res.metric("медии", float(kw["k"]))
        res.metric("Kruskal-Wallis η²(H) (Δ по медии)", kw["eta2"])
        res.metric("Kruskal-Wallis Sig. (Δ по медии)", kw["p"])
        res.metric("ANOVA η² (Δ по медии)", av["eta2"])

        # ---- валидност на мярката: истински срещу разбъркани двойки (добавка от 24.11.2026) ----
        checked = usable
        if data.sample and len(usable) > SAMPLE_PAIRS:
            pick = np.random.default_rng(data.cfg.seed).choice(len(usable), SAMPLE_PAIRS, replace=False)
            checked = usable.iloc[np.sort(pick)]
            res.note(f"ПРОБА: валидността е проверена върху {SAMPLE_PAIRS} случайни двойки; при пълно пускане – върху всички.")
        cache = VectorCache(data)
        text_vectors, text_missing = cache.clip_text(checked["web_title"].astype(str).tolist())
        image_vectors, image_missing = cache.clip_images(checked["image_path"].astype(object).tolist())
        cache.close()
        similarity = np.sum(text_vectors * image_vectors, axis=1)
        ok = np.isfinite(similarity)
        stored = checked["съгласуваност"].to_numpy(float)
        res.metric("валидност: двойки с двата вектора в кеша", float(ok.sum()))
        res.metric("валидност: заглавия без вектор в кеша", float(text_missing))
        res.metric("валидност: миниатюри без файл или без вектор в кеша", float(image_missing))
        res.metric("валидност: двойки, при които записаната съгласуваност се възпроизвежда",
                   float(np.sum(np.abs(similarity[ok] - stored[ok]) < 1e-4)))
        if ok.sum() >= 30:
            tv, iv = text_vectors[ok], image_vectors[ok]
            order = np.random.default_rng(data.cfg.seed).permutation(len(tv))
            shuffled = np.sum(tv * iv[order], axis=1)
            true = similarity[ok].astype(float)
            labels = ("истински двойки", "разбъркани двойки")
            vmw = stats.mann_whitney(true, shuffled, labels=labels)
            vtt = stats.t_test_independent(true, shuffled, labels=labels)
            res.table("Валидност: Group Statistics", vtt["Group Statistics"])
            res.table("Валидност: Independent Samples Test", vtt["Independent Samples Test"])
            res.table("Валидност: Mann-Whitney (Ranks)", vmw["Ranks"])
            res.table("Валидност: Mann-Whitney (Test Statistics)", vmw["Test Statistics"])
            res.metric("валидност: средна близост на истинските двойки", float(true.mean()))
            res.metric("валидност: средна близост на разбърканите двойки", float(shuffled.mean()))
            res.metric("валидност (Cohen's d)", float(vtt["d"]))
            res.metric("валидност: δ (истински − разбъркани)", vmw["delta"])
            res.metric("валидност: Sig. (Mann-Whitney)", vmw["p"])
            res.metric("валидност: Sig. (t-тест)", vtt["p_welch"])
        else:
            res.note(f"Само {int(ok.sum())} двойки имат и двата вектора в кеша; валидността не е проверена наново.")

        res.dataset = vf[["yt_id", "pub_id", "медия", "подгрупа", "близост", "views", "age_days", "Δ дисонанс", "цел"]]
        if data.sample:
            res.note("Таблицата с двойки е малка: и при проба се използват всички двойки.")
        res.note("Дисонансът Δ и подгрупите са измерени във вариант 1 и са пренесени без промяна. Валидността на мярката "
                 "е проверена наново с векторите на вариант 1 от кеша му: всяко уеб заглавие е сравнено със своята "
                 "миниатюра и с миниатюрата на случайно друга двойка (едно разбъркване, случайно начало от конфигурацията). "
                 "Във вариант 1 разбъркванията са двайсет, затова двете стойности на d не са едно и също число; "
                 "стойността на вариант 1 стои до новата като пренесена.")
        res.note("Вътре в оператора се гледат само клетките медия × подгрупа с поне 300 двойки (прагът на вариант 1).")
        res.note("δ между крайните квартили е същата статистика като Cliff's δ във вариант 1. Връзката между Δ и "
                 "гледанията тук е r на Pearson, а там – Spearman ρ; сравняват се посоката и порядъкът.")
        res.note("При десетки хиляди двойки значимостта не е довод за сила на връзката; изводът се прави по r, δ и η².")
        return res

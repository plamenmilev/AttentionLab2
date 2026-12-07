"""S7 – Кросмодална съгласуваност между заглавието и миниатюрата (YouTube).

Извадка и дефиниции: `s07_crossmodal.py` на вариант 1.
  * всички видеа от YouTube корпуса със заглавие, момент на публикуване и миниатюра;
  * съгласуваност = скаларното произведение на вектора на заглавието (многоезичният
    текстов енкодер, подравнен към CLIP) и вектора на миниатюрата (CLIP). Двата
    вектора са тези на вариант 1 и се четат готови от кеша му – нови не се пресмятат;
  * конструктите са средна на z-стандартизираните признаци, стандартизирани върху
    целия корпус (както `construct_scores` във вариант 1).
Метод:
  * валидност на мярката – истинските двойки заглавие–миниатюра срещу същите заглавия
    с миниатюрата на случайно друго видео: Mann-Whitney U (водещ, δ) и t-тест за
    независими извадки с теста на Levene (втори; дава d на Cohen, сравнимо с вариант 1);
  * различия между медиите – Kruskal-Wallis (водещ) и еднофакторен дисперсионен анализ;
  * връзка със сигналите в заглавието – r на Pearson и частична корелация при
    контрол на дължината на заглавието (множествена регресия), Benjamini-Hochberg;
  * динамика – линеен тренд върху месечните средни с Durbin-Watson.
Във вариант 1: пермутационна проверка с 200 разбърквания и d на Cohen; Spearman ρ и
частична рангова корелация; описателни таблици по медии и по месеци без тест.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .. import stats
from ..base import Experiment, Result, register
from ..features import CONSTRUCT_INDICES
from ..vectors import VectorCache
from .common import month_of

MIN_USABLE = 50


def frame_moments(frame_path, columns: list[str]) -> tuple[pd.Series, pd.Series]:
    """Средна и стандартно отклонение на признаците върху целия корпус (колона по колона)."""
    mean, std = {}, {}
    f = pq.ParquetFile(frame_path)
    for c in columns:
        v = f.read(columns=[c]).column(0).to_pandas().astype(float)
        mean[c], std[c] = v.mean(), v.std()
    return pd.Series(mean), pd.Series(std)


def partial_r(x, y, control) -> tuple[float, float, int]:
    """Частична корелация между x и y при контрол на една променлива (от множествена регресия)."""
    df = pd.DataFrame({"x": np.asarray(x, float), "c": np.asarray(control, float), "y": np.asarray(y, float)}).dropna()
    if len(df) < 30 or df["x"].std() == 0 or df["c"].nunique() < 3:
        return np.nan, np.nan, len(df)
    fit = stats.regression(df[["x", "c"]], df["y"].to_numpy())
    t, dof = float(fit.t[0]), len(df) - 3
    return t / np.sqrt(t * t + dof), float(fit.p[0]), len(df)


@register
class CrossModal(Experiment):
    id = "S7"
    title = "Кросмодална съгласуваност заглавие ↔ миниатюра"
    question = ("Доколко миниатюрата съответства на заглавието и различават ли се медиите по това?")
    method = ("Mann-Whitney U и t-тест с Levene (истински срещу разбъркани двойки); Kruskal-Wallis и ANOVA по медии; "
              "r на Pearson и частична корелация; линеен тренд по месеци")
    v1_method = "Пермутационна проверка, d на Cohen; Spearman ρ и частична рангова корелация; описателни таблици"
    v1_module = "attentionlab/experiments/s07_crossmodal.py"

    def run(self, data, **params) -> Result:
        res = Result()
        cfg = data.cfg
        alpha = cfg.alpha
        available = set(data.columns("frame"))
        construct_columns = {name: [c for c in cols if c in available] for name, cols in CONSTRUCT_INDICES.items()}
        feature_columns = sorted({c for cols in construct_columns.values() for c in cols} | {"t_words"})
        frame = data.read("frame", ["item_id", "outlet_name", "published_at", "title", "image_path"] + feature_columns,
                          platforms=["youtube"])
        youtube_rows = len(frame)
        frame["title"] = frame["title"].astype(object)
        frame["image_path"] = frame["image_path"].astype(object)
        frame["outlet_name"] = frame["outlet_name"].astype(str)
        cand = frame.dropna(subset=["image_path", "title", "published_at"])
        cand = cand[cand["image_path"].astype(str).str.strip() != ""]
        cand = cand.sort_values("published_at", kind="stable").reset_index(drop=True)

        # ---- мярката: готовите вектори на вариант 1 ----
        cache = VectorCache(data)
        text_vectors, text_missing = cache.clip_text(cand["title"].astype(str).tolist())
        image_vectors, image_missing = cache.clip_images(cand["image_path"].tolist())
        cache.close()
        cand["съгласуваност"] = np.sum(text_vectors * image_vectors, axis=1)
        ok = cand["съгласуваност"].notna().to_numpy()
        usable = cand[ok].copy()
        res.metric("видеа със заглавие и миниатюра", float(len(cand)))
        res.metric("заглавия без вектор в кеша", float(text_missing))
        res.metric("миниатюри без файл или без вектор в кеша", float(image_missing))
        res.metric("обработени изображения", float(len(usable)))
        res.metric("покритие на YouTube корпуса", len(usable) / youtube_rows if youtube_rows else np.nan)
        if len(usable) < MIN_USABLE:
            res.note(f"Само {len(usable)} видеа имат и двата вектора в кеша; анализът не се прави.")
            return res
        res.metric("средна съгласуваност", float(usable["съгласуваност"].mean()))
        res.metric("ст. откл.", float(usable["съгласуваност"].std()))
        d = usable["съгласуваност"].describe()
        res.table("Descriptives: съгласуваност", pd.DataFrame({"показател": d.index, "стойност": d.to_numpy()}))

        # ---- валидност: истински срещу разбъркани двойки ----
        tv, iv = text_vectors[ok], image_vectors[ok]
        order = np.random.default_rng(cfg.seed).permutation(len(tv))
        shuffled = np.sum(tv * iv[order], axis=1)
        true = usable["съгласуваност"].to_numpy(float)
        labels = ("истински двойки", "разбъркани двойки")
        mw = stats.mann_whitney(true, shuffled, labels=labels)
        tt = stats.t_test_independent(true, shuffled, labels=labels)
        res.table("Валидност: Group Statistics", tt["Group Statistics"])
        res.table("Валидност: Independent Samples Test", tt["Independent Samples Test"])
        res.table("Валидност: Mann-Whitney (Ranks)", mw["Ranks"])
        res.table("Валидност: Mann-Whitney (Test Statistics)", mw["Test Statistics"])
        res.metric("валидност: средна близост на истинските двойки", float(true.mean()))
        res.metric("валидност: средна близост на разбърканите двойки", float(shuffled.mean()))
        res.metric("валидност (Cohen's d)", float(tt["d"]))
        res.metric("валидност: δ (истински − разбъркани)", mw["delta"])
        res.metric("валидност: Sig. (Mann-Whitney)", mw["p"])
        res.metric("валидност: Sig. (t-тест)", tt["p_welch"])

        # ---- различия между медиите ----
        by_outlet = usable.groupby("outlet_name")["съгласуваност"].agg(["count", "mean", "std", "median"])
        by_outlet = by_outlet.sort_values("mean").reset_index()
        by_outlet.columns = ["медия", "N", "Mean", "Std. Deviation", "Median"]
        res.table("Съгласуваност по медии", by_outlet)
        res.metric("медии", float(len(by_outlet)))
        if len(by_outlet) > 1:
            kw = stats.kruskal_wallis(usable["съгласуваност"], usable["outlet_name"])
            av = stats.anova_oneway(usable["съгласуваност"], usable["outlet_name"])
            res.table("Kruskal-Wallis: съгласуваност по медии (Ranks)", kw["Ranks"])
            res.table("Kruskal-Wallis: Test Statistics", kw["Test Statistics"])
            res.table("ANOVA: съгласуваност по медии", av["ANOVA"])
            res.metric("Kruskal-Wallis η²(H) (по медии)", kw["eta2"])
            res.metric("Kruskal-Wallis Sig. (по медии)", kw["p"])
            res.metric("ANOVA η² (по медии)", av["eta2"])
            res.metric("най-ниска средна съгласуваност: медия", str(by_outlet.iloc[0]["медия"]))
            res.metric("най-висока средна съгласуваност: медия", str(by_outlet.iloc[-1]["медия"]))
            res.metric("размах на средните по медии", float(by_outlet["Mean"].max() - by_outlet["Mean"].min()))

        # ---- връзка със сигналите в заглавието ----
        used = sorted({c for cols in construct_columns.values() for c in cols})
        mean, std = frame_moments(data.path("frame"), used)
        std = std.replace(0, np.nan)
        rows, shrunk = [], []
        length = usable["t_words"].astype(float)
        for name, cols in construct_columns.items():
            if not cols:
                continue
            score = ((usable[cols].astype(float) - mean[cols]) / std[cols]).mean(axis=1)
            c = stats.correlation(score, usable["съгласуваност"])
            pr, pp, pn = partial_r(score, usable["съгласуваност"], length)
            rows.append({"конструкт": name, "N": c["n"], "r": c["r"], "Sig.": c["p"],
                         "r при контрол на дължината": pr, "Sig. (частична)": pp})
            if np.isfinite(c["r"]) and np.isfinite(pr) and abs(c["r"]) > 0.1 and abs(pr) < abs(c["r"]) / 2:
                shrunk.append(name)
        links = pd.DataFrame(rows)
        if len(links):
            bh = stats.benjamini_hochberg(links["Sig."], alpha)
            links["Sig. (BH)"] = bh["q (BH)"].to_numpy()
            links["значимо"] = bh["значимо"].to_numpy()
            res.table("Връзка със сигналите в заглавието", links)
            res.metric("конструкти със значима връзка", float(links["значимо"].sum()))
            res.metric("конструкти, чиято връзка се стопява при контрол на дължината", float(len(shrunk)))
            strongest = links.loc[links["r"].abs().idxmax()]
            res.metric("най-силна връзка: конструкт", str(strongest["конструкт"]))
            res.metric("най-силна връзка: r", float(strongest["r"]))
            for _, r in links.iterrows():
                res.metric(f"r · {r['конструкт']}", float(r["r"]))

        # ---- динамика по месеци ----
        usable["месец"] = month_of(usable["published_at"])
        monthly = usable.groupby("месец")["съгласуваност"].agg(["count", "mean"]).reset_index()
        monthly.columns = ["месец", "N", "средно"]
        if len(monthly) >= 6:
            res.table("Динамика по месеци", monthly)
            tr = stats.trend_with_diagnostics(monthly["средно"].to_numpy(float))
            res.table("Линеен тренд на месечната средна", pd.DataFrame([{
                "месеци": len(monthly), "наклон на месец": tr["slope"], "наклон на година": tr["slope"] * 12,
                "Std. Error": tr["se"], "t": tr["t"], "Sig.": tr["p"], "R Square": tr["r2"], "Durbin-Watson": tr["dw"]}]))
            res.metric("месеци", float(len(monthly)))
            res.metric("тренд: наклон на година", float(tr["slope"] * 12))
            res.metric("тренд: Sig.", float(tr["p"]))
            res.metric("тренд: Durbin-Watson", float(tr["dw"]))

        res.dataset = usable[["item_id", "outlet_name", "месец", "съгласуваност", "t_words"]].rename(
            columns={"outlet_name": "медия"})

        if data.sample:
            res.note(f"ПРОБА: случайна извадка от {youtube_rows} видеа; числата не се цитират.")
        res.note("Съгласуваността е измерена с векторите на вариант 1 (кешът му); нови вектори не са пресмятани. "
                 "Абсолютната стойност на косинусовата близост при CLIP не се тълкува сама по себе си – смисъл имат "
                 "сравненията между медии и във времето.")
        res.note("Валидност: всяко заглавие е сравнено със собствената си миниатюра и с миниатюрата на случайно друго "
                 "видео (едно разбъркване, случайно начало от конфигурацията). Във вариант 1 разбъркванията са 200 и "
                 "d на Cohen е спрямо двайсет от тях, затова двете стойности на d не са едно и също число.")
        if shrunk:
            res.note("Връзката с " + ", ".join(shrunk) + " намалява поне наполовина при контрол на дължината на "
                     "заглавието: по-дългото заглавие дава на модела повече опорни точки. За тези конструкти се чете "
                     "частичната корелация.")
        res.note("При десетки хиляди видеа значимостта не е довод за сила; изводът се прави по d, δ, η² и r. "
                 "Мярката описва практиката на медиите, а не действието ѝ върху публиката.")
        return res

"""S5 – Насищане, жизнен цикъл и лидерство по теми (уеб).

Извадка и дефиниции: `s05_topics.py` и `topics.topic_chains` на вариант 1 (platform = web,
window_hours = 48, similarity_threshold = 0,8, duplicate_threshold = 0,97, months_back = 3,
max_items = 200 000).
  * пълният уеб поток за последните три месеца, подреден по момент на публикуване;
    последните 200 000 публикации;
  * верига по теми: всяка публикация се сравнява с публикациите от предходните 48 часа
    по косинусова близост между ембедингите на заглавията; ако най-близката е с близост
    ≥ 0,8, публикацията продължава нейната тема, иначе започва нова; новост = 1 − най-голямата
    близост; практически дубликат = новост ≤ 0,03.
  Ембедингите са тези на вариант 1 и се четат готови от кеша му.
Метод: честотни разпределения (дялове нови, повторени и дубликати; размер и живот на
темите; дял „пръв“ по медии); хи-квадрат с Cramer's V за връзката между медията и това
дали публикацията започва нова тема; успоредно – косинусова близост по TF-IDF между
всяка публикация и най-близката ѝ по ембединги предходна (r между двете близости,
Mann-Whitney U между свързаните и несвързаните двойки).
Във вариант 1: същите честотни разпределения, без тест и без TF-IDF.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.compute as pc

from .. import stats
from ..base import Experiment, Result, register
from ..text import tfidf_pair_similarity
from ..vectors import VectorCache
from .a1_lexical import study_window
from .s4_crossplatform import window_starts

WINDOW_HOURS, THRESHOLD, DUPLICATE_THRESHOLD, MONTHS_BACK, MAX_ITEMS = 48, 0.8, 0.97, 3, 200_000
MIN_ROWS = 500


def topic_chains(vectors: np.ndarray, times: np.ndarray, outlets: np.ndarray, window_hours: int, threshold: float) -> dict:
    """Веригите по теми на вариант 1; допълнително връща най-близката предходна публикация и близостта с нея."""
    n = len(vectors)
    novelty, is_new = np.ones(n), np.ones(n, dtype=bool)
    topic = np.full(n, -1, dtype=np.int64)
    lag, offset = np.full(n, np.nan), np.zeros(n)
    follows_self = np.zeros(n, dtype=bool)
    nearest, nearest_score = np.full(n, -1, dtype=np.int64), np.full(n, np.nan)
    window = window_hours * 3600.0
    next_topic, topic_start, start = 0, {}, 0
    for i in range(n):
        while times[i] - times[start] > window:
            start += 1
        if i > start:
            sims = vectors[start:i] @ vectors[i]
            best = int(np.argmax(sims))
            score = float(sims[best])
            novelty[i] = 1.0 - score
            nearest[i], nearest_score[i] = start + best, score
            if score >= threshold:
                parent = start + best
                is_new[i] = False
                topic[i] = topic[parent]
                lag[i] = (times[i] - times[parent]) / 3600.0
                offset[i] = (times[i] - topic_start[topic[i]]) / 3600.0
                follows_self[i] = outlets[i] == outlets[parent]
        if is_new[i]:
            topic[i] = next_topic
            topic_start[next_topic] = times[i]
            next_topic += 1
    return {"новост": novelty, "е_нова_тема": is_new, "тема": topic, "закъснение_ч": lag, "отместване_ч": offset,
            "следва_себе_си": follows_self, "най-близка": nearest, "близост с най-близката": nearest_score}


@register
class Topics(Experiment):
    id = "S5"
    title = "Насищане, жизнен цикъл и лидерство по теми"
    question = ("Каква част от публикациите въвеждат нова тема, колко живее една тема, коя медия я задава първа и "
                "потвърждава ли близостта по TF-IDF веригите, построени с ембединги?")
    method = ("Честотни разпределения; хи-квадрат с Cramer's V (медия × нова тема); успоредна близост по TF-IDF, "
              "r на Pearson и Mann-Whitney U")
    v1_method = "Честотни разпределения върху веригите по теми (ембединги)"
    v1_module = "attentionlab/experiments/s05_topics.py"

    def run(self, data, **params) -> Result:
        res = Result()
        cfg = data.cfg
        table, ordered, published = study_window(data.path("web"), ["title", "outlet", "item_id"])
        start = window_starts(data, MONTHS_BACK)["web"]
        ordered = ordered[(published.iloc[ordered] >= start).to_numpy()]
        ordered = ordered[pc.is_valid(table.column("title")).to_numpy(zero_copy_only=False)[ordered]]
        in_window = len(ordered)
        max_items = min(MAX_ITEMS, data.sample) if data.sample else MAX_ITEMS
        truncated = in_window > max_items
        ordered = ordered[-max_items:]
        if len(ordered) < MIN_ROWS:
            res.note(f"Само {len(ordered)} годни публикации за последните {MONTHS_BACK} месеца.")
            return res
        titles = [str(t).strip() for t in table.column("title").take(ordered).to_pylist()]
        outlets = np.array(table.column("outlet").take(ordered).to_pylist(), dtype=object)
        item_ids = np.array(table.column("item_id").take(ordered).to_pylist(), dtype=object)
        when = published.iloc[ordered].reset_index(drop=True)
        times = ((when - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(float)
        del table

        cache = VectorCache(data)
        vectors, missing = cache.text(titles)
        cache.close()
        vectors = np.nan_to_num(vectors, nan=0.0)
        chains = topic_chains(vectors, times, outlets, WINDOW_HOURS, THRESHOLD)
        del vectors
        frame = pd.DataFrame({"item_id": item_ids, "медия": outlets, "published_at": when, **chains})
        frame["дубликат"] = frame["новост"] <= (1.0 - DUPLICATE_THRESHOLD)

        # ---- ново срещу повторение по медии ----
        by_outlet = frame.groupby("медия").agg(записи=("item_id", "size"), дял_нови=("е_нова_тема", "mean"),
                                               дял_дубликати=("дубликат", "mean"), дял_собствено_ехо=("следва_себе_си", "mean"),
                                               медианно_закъснение_ч=("закъснение_ч", "median")
                                               ).sort_values("дял_нови", ascending=False).reset_index()
        res.table("Ново срещу повторение по медии", by_outlet)
        chi = stats.chi_square(frame["медия"], np.where(frame["е_нова_тема"], "нова тема", "повторена тема"))
        for name in ("Crosstab", "Chi-Square Tests", "Symmetric Measures"):
            if name in chi:
                res.table(f"Медия × нова тема: {name}", chi[name])

        # ---- жизнен цикъл ----
        topics = frame.groupby("тема").agg(публикации=("item_id", "size"), медии=("медия", "nunique"), живот_ч=("отместване_ч", "max"))
        recurring = topics[topics["публикации"] > 1]
        lifetime = float(recurring["живот_ч"].median()) if len(recurring) else np.nan
        new_share = float(frame["е_нова_тема"].mean())
        res.table("Жизнен цикъл на темите", pd.DataFrame([
            {"показател": "теми с поне 2 публикации", "стойност": int(len(recurring))},
            {"показател": "среден брой публикации на тема", "стойност": float(topics["публикации"].mean())},
            {"показател": "медианен живот на повторена тема (часове)", "стойност": lifetime},
            {"показател": "най-дълго живяла тема (часове)", "стойност": float(topics["живот_ч"].max())},
            {"показател": "теми, подети от повече от една медия", "стойност": int((topics["медии"] > 1).sum())},
            {"показател": "дял нови публикации", "стойност": new_share},
            {"показател": "дял практически дубликати", "стойност": float(frame["дубликат"].mean())}]))
        sizes = topics["публикации"].clip(upper=15).value_counts().sort_index()
        res.table("Разпределение на темите по размер", pd.DataFrame(
            {"публикации в темата (15 = 15 и повече)": sizes.index.astype(int), "брой теми": sizes.to_numpy(),
             "дял": sizes.to_numpy() / sizes.sum()}))

        # ---- лидерство ----
        multi = topics[topics["медии"] > 1].index
        if len(multi) >= 20:
            leaders = frame[frame["тема"].isin(multi)]
            first = leaders.loc[leaders.groupby("тема")["published_at"].idxmin()]
            share = first["медия"].value_counts(normalize=True).rename("дял пръв")
            part = leaders.groupby("медия")["тема"].nunique().rename("участия в теми")
            lead = pd.concat([share, part], axis=1).fillna(0).sort_values("дял пръв", ascending=False).reset_index(names="медия")
            res.table("Лидерство по теми", lead)
            res.metric("медия с най-голям дял „пръв“", str(lead.iloc[0]["медия"]))
            res.metric("най-голям дял „пръв“", float(lead.iloc[0]["дял пръв"]))
            res.metric("теми, подети от повече от една медия", float(len(multi)))

        # ---- успоредната близост по TF-IDF ----
        has = frame["най-близка"].to_numpy() >= 0
        idx = np.flatnonzero(has)
        near = frame["най-близка"].to_numpy()[idx]
        sim, _, _, info = tfidf_pair_similarity([titles[i] for i in idx], [titles[j] for j in near], cfg.raw["tfidf"])
        pairs = pd.DataFrame({"близост по ембединги": frame["близост с най-близката"].to_numpy()[idx], "близост TF-IDF": sim,
                              "свързана": ~frame["е_нова_тема"].to_numpy()[idx]}).dropna()
        linked, unlinked = pairs[pairs["свързана"]], pairs[~pairs["свързана"]]
        c = stats.correlation(pairs["близост TF-IDF"], pairs["близост по ембединги"])
        bands = pd.cut(pairs["близост по ембединги"], [-1.01, 0.5, 0.65, THRESHOLD, DUPLICATE_THRESHOLD, 1.01], right=False,
                       labels=["под 0.50", "[0.50; 0.65)", "[0.65; 0.80)", "[0.80; 0.97) – същата тема", "≥ 0.97 – дубликат"])
        band_table = pairs.groupby(bands, observed=True).agg(двойки=("близост TF-IDF", "size"), средна=("близост TF-IDF", "mean"),
                                                              медиана=("близост TF-IDF", "median")).reset_index()
        band_table.columns = ["близост по ембединги", "двойки", "средна близост TF-IDF", "медиана близост TF-IDF"]
        band_table["близост по ембединги"] = band_table["близост по ембединги"].astype(str)
        res.table("TF-IDF по ленти на близостта по ембединги", band_table)
        rows = [{"показател": "двойки публикация – най-близка предходна", "стойност": len(pairs)},
                {"показател": "r между двете близости", "стойност": c["r"]},
                {"показател": "средна близост по TF-IDF, свързани (същата тема)", "стойност": float(linked["близост TF-IDF"].mean())},
                {"показател": "средна близост по TF-IDF, несвързани (нова тема)", "стойност": float(unlinked["близост TF-IDF"].mean())},
                {"показател": f"дял свързани с близост по TF-IDF ≥ {THRESHOLD}", "стойност": float((linked["близост TF-IDF"] >= THRESHOLD).mean())},
                {"показател": f"дял несвързани с близост по TF-IDF ≥ {THRESHOLD}", "стойност": float((unlinked["близост TF-IDF"] >= THRESHOLD).mean())},
                {"показател": "термини в речника на TF-IDF", "стойност": info["термини"]}]
        if len(linked) >= 30 and len(unlinked) >= 30:
            mw = stats.mann_whitney(linked["близост TF-IDF"], unlinked["близост TF-IDF"], labels=("свързани", "несвързани"))
            res.table("TF-IDF, свързани срещу несвързани: Mann-Whitney (Test Statistics)", mw["Test Statistics"])
            rows.append({"показател": "δ (свързани − несвързани)", "стойност": mw["delta"]})
            res.metric("δ близост по TF-IDF (свързани − несвързани)", mw["delta"])
            res.metric("δ близост по TF-IDF: Sig.", mw["p"])
        res.table("TF-IDF и ембединги", pd.DataFrame(rows))

        res.metric("дял нови", new_share)
        res.metric("дял дубликати", float(frame["дубликат"].mean()))
        res.metric("медианен живот на повторена тема (ч)", lifetime)
        res.metric("среден размер на тема", float(topics["публикации"].mean()))
        res.metric("анализирани записи", float(len(frame)))
        res.metric("публикации в тримесечния срез", float(in_window))
        res.metric("заглавия без вектор в кеша", float(missing))
        res.metric("теми с поне 2 публикации", float(len(recurring)))
        res.metric("хи-квадрат (медия × нова тема): Cramer's V", chi["V"])
        res.metric("хи-квадрат (медия × нова тема): Sig.", chi["p"])
        res.metric("r (TF-IDF ↔ ембединги)", c["r"])
        res.metric("средна близост TF-IDF, свързани", float(linked["близост TF-IDF"].mean()))
        res.metric("средна близост TF-IDF, несвързани", float(unlinked["близост TF-IDF"].mean()))
        res.dataset = frame[["item_id", "медия", "тема", "е_нова_тема", "новост", "дубликат", "закъснение_ч", "отместване_ч",
                             "следва_себе_си"]]

        first_day, last_day = when.min(), when.max()
        if data.sample:
            res.note(f"ПРОБА: последните {len(frame)} публикации вместо {MAX_ITEMS}; числата не се цитират.")
        res.note(f"Работи се върху пълния уеб поток за периода {first_day:%Y-%m-%d} – {last_day:%Y-%m-%d} ({len(frame)} "
                 "публикации), защото разреден поток разкъсва веригите по теми."
                 + (f" В тримесечния срез има {in_window} публикации; взети са последните {len(frame)}, както във вариант 1."
                    if truncated else ""))
        res.note(f"Тема = верига от заглавия: публикация продължава темата на най-близката по ембединги публикация от "
                 f"предходните {WINDOW_HOURS} часа, ако близостта е поне {THRESHOLD}. Ембедингите са от кеша на вариант 1.")
        res.note("Близостта по TF-IDF е между всяка публикация и най-близката ѝ по ембединги предходна публикация, със "
                 "същата подготовка на текста като в A2 и B2. Тя не преподрежда веригите, а показва дали двойките, които "
                 "ембедингите свързват в една тема, са близки и по думи.")
        if missing:
            res.note(f"⚠ За {missing} заглавия няма вектор в кеша; те се третират като несходни с всичко.")
        return res

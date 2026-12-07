"""B2 – Семантична дивергенция между уеб заглавието и публикацията във Facebook.

Извадка и дефиниции: `b2_divergence.py` и `matching.py` на вариант 1 (months_back = 36,
window_hours = 24, min_jaccard = 0,2, min_similarity = 0,5, threshold_sweep).
  * пълният поток на уеб и на Facebook за последните 36 месеца на всяка платформа,
    само медиите с присъствие и в двете;
  * свързване вътре в медията: за всяка публикация във Facebook с поне едно собствено
    име – уеб статиите в прозорец ±24 часа с Jaccard на имената ≥ 0,2 (до осемте най-добри),
    от които се взима тази с най-голяма косинусова близост между ембедингите, ако
    близостта е поне 0,3 (най-ниският праг от проверката за чувствителност);
  * основният резултат е върху двойките с близост ≥ 0,5; δ = 1 − близост.
  Ембедингите са тези на вариант 1 и се четат готови от кеша му.
Метод: описателни статистики на δ по медии; Kruskal-Wallis (водещ) и ANOVA за
различията между медиите; r на Pearson между δ и логаритъма на отношението на
дължините; чувствителност към прага; успоредно – косинусова близост по TF-IDF върху
същите двойки текстове (корелация с близостта по ембединги, средни по ленти и по медии).
Във вариант 1: описателни статистики, Spearman ρ с дължината, Jaccard на лемите като
втори инструмент.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from .. import stats
from ..base import Experiment, Result, register
from ..text import _TOKEN, _proper_noun, clean, lemma, tfidf_pair_similarity
from ..vectors import VectorCache
from .s4_crossplatform import epoch_seconds, window_starts

MONTHS_BACK, WINDOW_HOURS, MIN_JACCARD, MAIN_THRESHOLD = 36, 24.0, 0.20, 0.5
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
MAX_CANDIDATES, MIN_ENTITIES = 8, 1
SAMPLE_OUTLETS = 2
NOT_ENTITIES = {"видео", "снимки", "снимка", "живо", "ексклузивно", "новини", "новина",
                "ето", "как", "какво", "защо", "кой", "коя", "кога", "къде", "колко"}
_WORD = re.compile(r"[а-яА-Яa-zA-Z]{3,}")


def extract_entities(title: str) -> set[str]:
    """Собствените имена в заглавието (малки букви), както в `matching.py` на вариант 1."""
    out = set()
    for position, token in enumerate(_TOKEN.findall(clean(title))):
        if not _proper_noun(token, position):
            continue
        low = token.lower()
        if len(low) >= 3 and low not in NOT_ENTITIES:
            out.add(low)
    return out


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b) if inter else 0.0


def lemma_set(text) -> set[str]:
    return {lemma(w) for w in _WORD.findall(str(text).lower())}


def match_outlet(web: pd.DataFrame, fb: pd.DataFrame, cache: VectorCache, min_similarity: float) -> tuple[pd.DataFrame, int]:
    """Свързване на публикациите във Facebook с уеб статиите на същата медия (алгоритъмът на вариант 1)."""
    web = web.dropna(subset=["published_at", "title"]).sort_values("published_at", kind="stable")
    fb = fb.dropna(subset=["published_at", "title"]).sort_values("published_at", kind="stable")
    if web.empty or fb.empty:
        return pd.DataFrame(), 0
    web_titles, fb_titles = web["title"].astype(str).tolist(), fb["title"].astype(str).tolist()
    web_entities = [extract_entities(t) for t in web_titles]
    web_time, fb_time = epoch_seconds(web["published_at"]), epoch_seconds(fb["published_at"])
    window = WINDOW_HOURS * 3600.0
    candidates = []
    for i, title in enumerate(fb_titles):
        entities = extract_entities(title)
        if len(entities) < MIN_ENTITIES:
            continue
        start = int(np.searchsorted(web_time, fb_time[i] - window, side="left"))
        end = int(np.searchsorted(web_time, fb_time[i] + window, side="right"))
        if end <= start:
            continue
        scored = [(j, jaccard(entities, web_entities[j])) for j in range(start, end)]
        scored = [p for p in scored if p[1] >= MIN_JACCARD]
        if not scored:
            continue
        scored.sort(key=lambda p: p[1], reverse=True)
        candidates.extend((i, j, s) for j, s in scored[:MAX_CANDIDATES])
    if not candidates:
        return pd.DataFrame(), 0
    fb_idx = sorted({i for i, _, _ in candidates})
    web_idx = sorted({j for _, j, _ in candidates})
    fb_vec, miss1 = cache.text([fb_titles[i] for i in fb_idx])
    web_vec, miss2 = cache.text([web_titles[j] for j in web_idx])
    fb_vec, web_vec = np.nan_to_num(fb_vec, nan=0.0), np.nan_to_num(web_vec, nan=0.0)
    fb_row = {v: k for k, v in enumerate(fb_idx)}
    web_row = {v: k for k, v in enumerate(web_idx)}
    best = {}
    for i, j, score in candidates:
        sim = float(fb_vec[fb_row[i]] @ web_vec[web_row[j]])
        if sim < min_similarity:
            continue
        current = best.get(i)
        if current is None or sim > current[1]:
            best[i] = (j, sim, score)
    if not best:
        return pd.DataFrame(), miss1 + miss2
    fb_ids, web_ids = fb["item_id"].to_numpy(), web["item_id"].to_numpy()
    rows = [{"fb_id": fb_ids[i], "pub_id": web_ids[j], "разлика_часове": (fb_time[i] - web_time[j]) / 3600.0,
             "jaccard": round(score, 4), "близост": round(sim, 4), "web_title": web_titles[j], "fb_text": fb_titles[i]}
            for i, (j, sim, score) in sorted(best.items())]
    return pd.DataFrame(rows), miss1 + miss2


@register
class Divergence(Experiment):
    id = "B2"
    title = "Семантична дивергенция уеб → Facebook"
    question = ("Колко се отдалечава публикацията във Facebook от уеб заглавието на същата новина, различават ли се "
                "медиите по това и потвърждава ли го близостта по TF-IDF?")
    method = ("Описателни статистики на δ по медии; Kruskal-Wallis и ANOVA; r на Pearson с дължината; "
              "успоредна близост по TF-IDF върху същите двойки")
    v1_method = "Описателни статистики на δ по медии; Spearman ρ с дължината; Jaccard на лемите като втори инструмент"
    v1_module = "attentionlab/experiments/b2_divergence.py"

    def run(self, data, **params) -> Result:
        res = Result()
        cfg = data.cfg
        starts = window_starts(data, MONTHS_BACK)
        dset = ds.dataset(data.path("frame"), format="parquet")
        ts_type = dset.schema.field("published_at").type
        frames = {}
        for platform in ("web", "facebook"):
            flt = (ds.field("platform") == platform) & (
                ds.field("published_at") >= pa.scalar(starts[platform].to_pydatetime(), type=ts_type))
            f = dset.to_table(columns=["item_id", "outlet_name", "published_at", "title"], filter=flt).to_pandas()
            f["published_at"] = pd.to_datetime(f["published_at"], utc=True)
            frames[platform] = f
        web, fb = frames["web"], frames["facebook"]
        shared = sorted(set(web["outlet_name"]) & set(fb["outlet_name"]))
        if data.sample:
            sizes = fb[fb["outlet_name"].isin(shared)].groupby("outlet_name").size().sort_values()
            shared = sorted(sizes.index[:SAMPLE_OUTLETS])
            res.note(f"ПРОБА: свързването е само за {len(shared)} медии ({', '.join(shared)}); числата не се цитират.")
        web, fb = web[web["outlet_name"].isin(shared)], fb[fb["outlet_name"].isin(shared)]
        total_fb = int(len(fb))

        cache = VectorCache(data)
        parts, missing = [], 0
        for outlet in shared:
            pairs, miss = match_outlet(web[web["outlet_name"] == outlet], fb[fb["outlet_name"] == outlet], cache, THRESHOLDS[0])
            missing += miss
            if len(pairs):
                pairs.insert(0, "медия", outlet)
                parts.append(pairs)
        cache.close()
        del web, fb, frames
        res.metric("публикации във Facebook в среза", float(total_fb))
        res.metric("заглавия без вектор в кеша", float(missing))
        if not parts:
            res.note("Не са намерени съответствия.")
            return res
        every = pd.concat(parts, ignore_index=True)
        every["δ дивергенция"] = 1.0 - every["близост"]
        every["дължина_web"] = every["web_title"].astype(str).str.len()
        every["дължина_fb"] = every["fb_text"].astype(str).str.len()
        every["съотношение_дължини"] = every["дължина_fb"] / every["дължина_web"].clip(lower=1)
        every["леми · jaccard"] = [(lambda a, b: len(a & b) / len(a | b) if (a | b) else 0.0)(lemma_set(w), lemma_set(f))
                                    for w, f in zip(every["web_title"], every["fb_text"])]
        sim, _, _, info = tfidf_pair_similarity(every["web_title"].tolist(), every["fb_text"].tolist(), cfg.raw["tfidf"])
        every["близост TF-IDF"] = sim
        matched = every[every["близост"] >= MAIN_THRESHOLD].copy()
        if matched.empty:
            res.note(f"При праг {MAIN_THRESHOLD} няма съответствия.")
            return res

        # ---- δ по медии ----
        by = matched.groupby("медия").agg(n=("δ дивергенция", "size"), средно=("δ дивергенция", "mean"),
                                           ст=("δ дивергенция", "std"), медиана=("δ дивергенция", "median"),
                                           tfidf=("близост TF-IDF", "mean")).reset_index()
        by.columns = ["медия", "n", "средно δ", "ст. откл.", "медиана", "средна близост TF-IDF"]
        by["δ по TF-IDF (1 − близост)"] = 1.0 - by["средна близост TF-IDF"]
        by = by.sort_values("средно δ", ascending=False).reset_index(drop=True)
        res.table("Дивергенция по медии", by)
        if matched["медия"].nunique() > 1:
            kw = stats.kruskal_wallis(matched["δ дивергенция"], matched["медия"])
            av = stats.anova_oneway(matched["δ дивергенция"], matched["медия"])
            res.table("Kruskal-Wallis: δ по медии (Test Statistics)", kw["Test Statistics"])
            res.table("ANOVA: δ по медии", av["ANOVA"])
            res.metric("Kruskal-Wallis η²(H) (δ по медии)", kw["eta2"])
            res.metric("Kruskal-Wallis Sig. (δ по медии)", kw["p"])
            res.metric("ANOVA η² (δ по медии)", av["eta2"])

        # ---- дължината ----
        log_ratio = np.log(matched["съотношение_дължини"].clip(lower=0.01))
        c_len = stats.correlation(matched["δ дивергенция"], log_ratio)
        res.table("Влияние на дължината", pd.DataFrame([
            {"показател": "r между δ и log(дължина FB / дължина уеб)", "стойност": c_len["r"]},
            {"показател": "Sig.", "стойност": c_len["p"]},
            {"показател": "медианно съотношение на дължините", "стойност": float(matched["съотношение_дължини"].median())}]))
        if data.checks:
            res.check_metric("Spearman ρ между δ и log отношението на дължините (само за сравнение с вариант 1)",
                             stats.correlation(matched["δ дивергенция"], log_ratio, kind="spearman")["r"])

        # ---- чувствителност към прага ----
        sweep = []
        for tau in THRESHOLDS:
            part = every[every["близост"] >= tau]
            sweep.append({"праг": tau, "съответствия": len(part),
                          "дял от Facebook публикациите": len(part) / max(total_fb, 1),
                          "различни уеб статии": int(part["pub_id"].nunique()),
                          "средно δ (по построение ≤ 1 − праг)": float(part["δ дивергенция"].mean()) if len(part) else np.nan,
                          "средно Jaccard на лемите": float(part["леми · jaccard"].mean()) if len(part) else np.nan,
                          "средна близост TF-IDF": float(part["близост TF-IDF"].mean()) if len(part) else np.nan})
        res.table("Чувствителност към прага", pd.DataFrame(sweep))
        edges = THRESHOLDS + [1.01]
        every["лента"] = pd.cut(every["близост"], edges, right=False,
                                labels=[f"[{a:.2f}; {b:.2f})" for a, b in zip(edges[:-1], edges[1:])])
        bands = every.groupby("лента", observed=True).agg(
            двойки=("близост", "size"), j_mean=("леми · jaccard", "mean"), j_med=("леми · jaccard", "median"),
            j_zero=("леми · jaccard", lambda s: float((s == 0).mean())), fb_len=("дължина_fb", "median"),
            t_mean=("близост TF-IDF", "mean"), t_med=("близост TF-IDF", "median")).reset_index()
        bands.columns = ["лента", "двойки", "средно Jaccard на лемите", "медиана Jaccard на лемите", "дял с Jaccard = 0",
                         "медианна дължина на текста във Facebook", "средна близост TF-IDF", "медиана близост TF-IDF"]
        bands["лента"] = bands["лента"].astype(str)
        bands["под основния праг"] = [float(b.strip("[").split(";")[0]) < MAIN_THRESHOLD for b in bands["лента"]]
        res.table("Двойките по ленти на близост", bands)

        # ---- успоредната близост по TF-IDF ----
        valid = matched.dropna(subset=["близост TF-IDF"])
        c_tf = stats.correlation(valid["близост TF-IDF"], valid["близост"])
        c_all = stats.correlation(every["близост TF-IDF"], every["близост"])
        outlet_r = stats.correlation(by["средно δ"], by["δ по TF-IDF (1 − близост)"])
        loo = pd.Series({o: stats.correlation(by.loc[by["медия"] != o, "средно δ"],
                                              by.loc[by["медия"] != o, "δ по TF-IDF (1 − близост)"])["r"]
                         for o in by["медия"]}) if len(by) >= 5 else pd.Series(dtype=float)
        res.table("TF-IDF и ембединги", pd.DataFrame([
            {"показател": "двойки с близост ≥ 0,5", "стойност": len(matched)},
            {"показател": "средна близост по ембединги", "стойност": float(matched["близост"].mean())},
            {"показател": "средна близост по TF-IDF", "стойност": float(valid["близост TF-IDF"].mean())},
            {"показател": "r между двете близости (двойки ≥ 0,5)", "стойност": c_tf["r"]},
            {"показател": "r между двете близости (всички двойки ≥ 0,3)", "стойност": c_all["r"]},
            {"показател": f"дял с близост по TF-IDF ≥ {MAIN_THRESHOLD}", "стойност": float((valid["близост TF-IDF"] >= MAIN_THRESHOLD).mean())},
            {"показател": "r между средните δ по медии (ембединги ↔ TF-IDF)", "стойност": outlet_r["r"]},
            {"показател": "същото r при изваждане на по една медия: най-малко", "стойност": float(loo.min()) if len(loo) else np.nan},
            {"показател": "същото r при изваждане на по една медия: най-много", "стойност": float(loo.max()) if len(loo) else np.nan},
            {"показател": "термини в речника на TF-IDF", "стойност": info["термини"]}]))
        res.table("Най-силно преформулирани", matched.nlargest(15, "δ дивергенция")[
            ["медия", "δ дивергенция", "близост TF-IDF", "web_title", "fb_text"]].assign(
            fb_text=lambda t: t["fb_text"].astype(str).str.slice(0, 160)).reset_index(drop=True))

        res.metric("съответствия", float(len(matched)))
        res.metric("съответствия при праг 0.3", float(len(every)))
        res.metric("средно δ", float(matched["δ дивергенция"].mean()))
        res.metric("ст. откл. δ", float(matched["δ дивергенция"].std()))
        res.metric("r с дължината", c_len["r"])
        res.metric("медии", float(matched["медия"].nunique()))
        res.metric("дял от Facebook публикациите със съответствие", len(matched) / max(total_fb, 1))
        res.metric("най-голямо средно δ: медия", str(by.iloc[0]["медия"]))
        res.metric("най-малко средно δ: медия", str(by.iloc[-1]["медия"]))
        res.metric("средна близост TF-IDF", float(valid["близост TF-IDF"].mean()))
        res.metric("r (TF-IDF ↔ ембединги)", c_tf["r"])
        res.metric("r (TF-IDF ↔ ембединги), всички двойки над 0.3", c_all["r"])
        res.metric(f"дял с близост по TF-IDF ≥ {MAIN_THRESHOLD}", float((valid["близост TF-IDF"] >= MAIN_THRESHOLD).mean()))
        res.metric("r между средните δ по медии (ембединги ↔ TF-IDF)", outlet_r["r"])
        if len(loo):
            res.metric("r между средните δ по медии: най-малко без една медия", float(loo.min()))
        res.dataset = matched[["медия", "fb_id", "pub_id", "разлика_часове", "jaccard", "близост", "δ дивергенция",
                               "близост TF-IDF", "леми · jaccard", "дължина_web", "дължина_fb"]]

        res.note("δ = 1 − косинусова близост между ембедингите на уеб заглавието и на текста на публикацията във "
                 "Facebook. Ембедингите са от кеша на вариант 1; нови вектори не са пресмятани.")
        res.note(f"Facebook няма отделно заглавие; текстът на публикацията е медианно "
                 f"{float(matched['съотношение_дължини'].median()):.1f} пъти по-дълъг от уеб заглавието и част от δ отразява "
                 f"тази разлика (r = {c_len['r']:+.3f}). По същата причина близостта по TF-IDF е по-ниска по построение: "
                 "дългият текст носи много термини, които заглавието няма. Сравняват се подредбите, не равнищата.")
        res.note("Двойките минават през праг за близост, затова δ има таван по построение: публикация, преформулирана "
                 "до неузнаваемост, не се разпознава като съответствие. Средното δ пада с прага по построение.")
        res.note("Близостта по TF-IDF е върху същите двойки текстове, със същата подготовка на текста като в A2; "
                 "речникът и теглата се оценяват върху всички текстове в двойките. При четиринайсет медии корелацията "
                 "между средните по медии се чете заедно с обхвата ѝ при изваждане на по една медия.")
        if missing:
            res.note(f"⚠ За {missing} заглавия няма вектор в кеша; те не могат да образуват двойка.")
        return res

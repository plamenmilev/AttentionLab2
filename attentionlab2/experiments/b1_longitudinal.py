"""B1 – Лексиката на уеб заглавията по години: TF-IDF, ентропия и сензационни маркери.

Извадка и дефиниции: `b1_longitudinal.py` на вариант 1 (platform = web, max_per_year =
570 000, min_df = 20, top_terms = 50, by_outlet).
  * целият уеб корпус в периода на изследването; изследователската година е юли–юни;
    остават годините с поне 30 % от обема на най-пълната;
  * от всяка година се теглят до 570 000 заглавия със случайно начало 42 (същото
    теглене като във вариант 1), за да не отразява TF-IDF обема на публикуване;
  * обработката на текста е тази на вариант 1 (`text.preprocess`);
  * сензационните маркери са основите от вариант 1, търсени в оригиналното заглавие;
  * профилът при изравнени токени: за всяка година заглавията се трупат в случаен ред
    до токените на най-бедната година, пет повторения, както във вариант 1.
Метод: честотни разпределения по години; TF-IDF (векторизаторът на вариант 1) и
средното тегло на термина по години; линеен тренд по години за всеки показател.
Методите са същите като във вариант 1 – и TF-IDF, и трендът са сред познатите методи;
новото е пълната таблица на тренда (наклон, стандартна грешка, t, значимост, R²).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .. import stats
from ..base import Experiment, Result, register
from ..features import TIMEZONE
from ..text import preprocess
from .a1_lexical import study_window

MAX_PER_YEAR, MIN_DF, MAX_FEATURES, TOP_TERMS = 570_000, 20, 40_000, 50
MIN_OUTLET_YEAR = 200
STUDY_YEAR_START_MONTH = 7
BUDGET_REPEATS = 5
SENSATIONAL_MARKERS = [
    "шок", "потрес", "скандал", "ужас", "разкри", "сензац", "невероятн",
    "смая", "изумител", "апокалип", "кошмар", "трагед", "паник", "хаос",
    "взрив", "експлоз", "край на", "вижте", "гледайте", "внимание",
    "извънредн", "спешн", "последн минут", "не пропускайте", "ето защо",
    "ето как", "истинат за", "тайнат", "какво се случи",
]


def year_label(year: int) -> str:
    return f"07.{int(year)} — 06.{int(year) + 1}"


def profile(docs: list[list[str]]) -> dict:
    counts, lengths = Counter(), 0
    for tokens in docs:
        counts.update(tokens)
        lengths += len(tokens)
    freq = np.array(list(counts.values()), dtype=float)
    p = freq / freq.sum() if freq.size else freq
    entropy = float(-np.sum(p * np.log2(p)) / np.log2(len(counts))) if len(counts) >= 2 else np.nan
    n = max(len(docs), 1)
    return {"заглавия": len(docs), "средна дължина": lengths / n, "различни леми": len(counts),
            "type-token ratio": len(counts) / max(lengths, 1), "нормализирана ентропия": entropy}


def equal_token_budget(docs_by_year: dict[int, list[list[str]]], seed: int) -> pd.DataFrame:
    """Лексикален профил на всяка година при един и същ брой токени (както във вариант 1)."""
    if len(docs_by_year) < 3:
        return pd.DataFrame()
    budget = min(sum(len(d) for d in docs) for docs in docs_by_year.values())
    rows = []
    for year, docs in docs_by_year.items():
        types_by_seed, titles_by_seed = [], []
        for offset in range(BUDGET_REPEATS):
            order = np.random.default_rng(seed + offset).permutation(len(docs))
            types, tokens, used = set(), 0, 0
            for i in order:
                if tokens >= budget:
                    break
                types.update(docs[i])
                tokens += len(docs[i])
                used += 1
            types_by_seed.append(len(types))
            titles_by_seed.append(used)
        mean_types = float(np.mean(types_by_seed))
        rows.append({"година": year, "период": year_label(year), "токени (бюджет)": int(budget),
                     "заглавия за бюджета": int(np.mean(titles_by_seed)), "различни леми": round(mean_types, 1),
                     "ст. откл. между семената": round(float(np.std(types_by_seed)), 1),
                     "type-token ratio": round(mean_types / budget, 5)})
    return pd.DataFrame(rows).sort_values("година").reset_index(drop=True)


@register
class Longitudinal(Experiment):
    id = "B1"
    title = "Лонгитюден TF-IDF и ентропиен анализ по години"
    question = ("Променя ли се лексиката на уеб заглавията през петте години – дължината, разнообразието на речника, "
                "делът на сензационната лексика и термините с най-голямо тегло?")
    method = "Честотни разпределения по години; TF-IDF със средно тегло на термина по години; линеен тренд по години"
    v1_method = "Честотни разпределения по години; TF-IDF; линеен тренд по години"
    v1_module = "attentionlab/experiments/b1_longitudinal.py"

    def run(self, data, **params) -> Result:
        from sklearn.feature_extraction.text import TfidfVectorizer

        res = Result()
        seed = data.cfg.seed
        table, ordered, published = study_window(data.path("web"), ["title", "outlet"])
        import pyarrow.compute as pc
        has_title = pc.is_valid(table.column("title")).to_numpy(zero_copy_only=False)
        ordered = ordered[has_title[ordered]]
        local = published.iloc[ordered].dt.tz_convert(TIMEZONE)
        years_all = (local.dt.year - (local.dt.month < STUDY_YEAR_START_MONTH).astype(int)).to_numpy()
        counts = pd.Series(years_all).value_counts().sort_index()
        complete = counts[counts >= counts.max() * 0.3].index.to_numpy()
        years = sorted(int(y) for y in complete)
        if len(years) < 3:
            res.note(f"Само {len(years)} пълни години; трендът не може да се оцени.")
            return res
        cap = MAX_PER_YEAR if not data.sample else max(2000, data.sample // len(years))

        chosen, chosen_year = [], []
        for year in years:
            group = ordered[years_all == year]
            # същото теглене като `group.sample(min(len(group), cap), random_state=42)` във вариант 1
            pick = np.random.RandomState(seed).choice(len(group), size=min(len(group), cap), replace=False)
            chosen.append(group[pick])
            chosen_year.append(np.full(len(pick), year))
        chosen, chosen_year = np.concatenate(chosen), np.concatenate(chosen_year)
        titles = [str(t).strip() for t in table.column("title").take(chosen).to_pylist()]
        outlets = np.array(table.column("outlet").take(chosen).to_pylist(), dtype=object)
        del table
        documents = [preprocess(t) for t in titles]
        marker = pd.Series(titles).str.lower().str.contains("|".join(SENSATIONAL_MARKERS), regex=True).to_numpy()

        # ---- профил по години ----
        docs_by_year, yearly_rows = {}, []
        for year in years:
            idx = np.flatnonzero(chosen_year == year)
            docs = [documents[i] for i in idx]
            docs_by_year[year] = docs
            p = profile(docs)
            yearly_rows.append({"година": year, "период": year_label(year), "заглавия": p["заглавия"],
                                "средна дължина": round(p["средна дължина"], 3), "различни леми": p["различни леми"],
                                "type-token ratio": round(p["type-token ratio"], 4),
                                "нормализирана ентропия": round(p["нормализирана ентропия"], 4),
                                "дял сензационни": round(float(marker[idx].mean()), 4)})
        yearly = pd.DataFrame(yearly_rows)
        res.table("Профил по години", yearly)
        equal = equal_token_budget(docs_by_year, seed)
        if len(equal):
            res.table("Профил при изравнени токени", equal)
        del docs_by_year

        # ---- TF-IDF: средно тегло на термина по години ----
        joined = [" ".join(d) for d in documents]
        vectorizer = TfidfVectorizer(min_df=MIN_DF, max_features=MAX_FEATURES, token_pattern=r"\S+")
        matrix = vectorizer.fit_transform(joined)
        terms = np.array(vectorizer.get_feature_names_out())
        weights = {year: np.asarray(matrix[chosen_year == year].mean(axis=0)).ravel() for year in years}
        first, last = years[0], years[-1]
        growth = pd.DataFrame({"термин": terms, f"тегло {first}": weights[first], f"тегло {last}": weights[last]})
        growth["промяна"] = growth[f"тегло {last}"] - growth[f"тегло {first}"]
        growth["относителна промяна"] = growth["промяна"] / (growth[f"тегло {first}"] + 1e-9)
        res.table(f"Термини с най-голям ръст (топ {TOP_TERMS})", growth.nlargest(TOP_TERMS, "промяна").reset_index(drop=True))
        res.table(f"Термини с най-голям спад (топ {TOP_TERMS})", growth.nsmallest(TOP_TERMS, "промяна").reset_index(drop=True))
        del matrix

        # ---- трендове по години ----
        series = [(c, yearly, c) for c in ["средна дължина", "type-token ratio", "нормализирана ентропия", "дял сензационни"]]
        if len(equal):
            series += [("type-token ratio", equal, "type-token ratio (изравнени токени)"),
                       ("различни леми", equal, "различни леми (изравнени токени)")]
        trend_rows = []
        for column, source, label in series:
            tr = stats.linear_trend(source[column].to_numpy(float), source["година"].to_numpy(float))
            trend_rows.append({"показател": label, "години": tr["n"], "промяна за година": tr["slope"],
                               "Std. Error": tr["se"], "t": tr["t"], "Sig.": tr["p"], "R Square": tr["r2"],
                               "посока": "нагоре" if tr["slope"] > 0 else "надолу"})
        trends = pd.DataFrame(trend_rows)
        res.table("Трендове", trends)

        # ---- по медии и години ----
        by = pd.DataFrame({"медия": outlets, "година": chosen_year, "i": np.arange(len(chosen))})
        outlet_rows = []
        for (outlet, year), g in by.groupby(["медия", "година"], sort=True):
            if len(g) < MIN_OUTLET_YEAR:
                continue
            idx = g["i"].to_numpy()
            outlet_rows.append({"медия": outlet, "година": int(year),
                                "нормализирана ентропия": round(profile([documents[i] for i in idx])["нормализирана ентропия"], 4),
                                "дял сензационни": round(float(marker[idx].mean()), 4)})
        if outlet_rows:
            res.table("По медии и години", pd.DataFrame(outlet_rows))

        t = trends.set_index("показател")
        res.metric("години", float(len(years)))
        res.metric("анализирани заглавия", float(len(chosen)))
        res.metric("термини", float(len(terms)))
        res.metric("тренд сензационност", round(float(t.loc["дял сензационни", "промяна за година"]), 6))
        res.metric("тренд сензационност: Sig.", float(t.loc["дял сензационни", "Sig."]))
        res.metric("тренд ентропия", round(float(t.loc["нормализирана ентропия", "промяна за година"]), 6))
        res.metric("тренд ентропия: Sig.", float(t.loc["нормализирана ентропия", "Sig."]))
        res.metric("тренд средна дължина", float(t.loc["средна дължина", "промяна за година"]))
        res.metric("тренд средна дължина: Sig.", float(t.loc["средна дължина", "Sig."]))
        res.metric("дял сензационни, първа година", float(yearly["дял сензационни"].iloc[0]))
        res.metric("дял сензационни, последна година", float(yearly["дял сензационни"].iloc[-1]))
        res.dataset = yearly

        if data.sample:
            res.note(f"ПРОБА: до {cap} заглавия на година вместо {MAX_PER_YEAR}; числата не се цитират.")
        res.note(f"Годините са изравнени до най-много {MAX_PER_YEAR} заглавия, за да не отразява TF-IDF обема на "
                 "публикуване. Ентропията е нормализирана спрямо най-голямата възможна за същия брой леми.")
        res.note(f"Сензационните маркери са {len(SENSATIONAL_MARKERS)} основи, търсени в оригиналното заглавие.")
        res.note("Трендът е върху пет годишни стойности (закръглени както в таблицата „Профил по години“, както във "
                 "вариант 1). При пет точки значимостта е ориентир, а не доказателство; чете се заедно с R Square.")
        res.note("Термините с най-голямо движение в TF-IDF отразяват главно смяната на дневния ред, а не промяна в "
                 "начина на формулиране; за последното служат показателите в „Профил по години“ и „Трендове“.")
        return res

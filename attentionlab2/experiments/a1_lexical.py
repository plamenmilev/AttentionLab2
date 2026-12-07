"""A1 – Предварителна обработка и лексикален профил на уеб заглавията.

Извадка и дефиниции: `a1_preprocessing.py` на вариант 1 (пускане с platform = web,
max_rows = 200 000, use_full_corpus, top = 100, min_count = 3).
  * целият уеб корпус в периода на изследването, подреден по момент на публикуване
    (устойчиво сортиране върху реда на суровата таблица), без редовете без заглавие;
  * случайна извадка от 200 000 заглавия със случайно начало 42 (същата като във вариант 1);
  * всяко заглавие минава през обработката на вариант 1 (`text.preprocess`:
    почистване, токени, стоп-думи, лематизация със simplemma, собствените имена не
    се лематизират).
Метод: честотни разпределения – брой токени и различни леми, отношение типове/токени,
нормализирана ентропия на честотното разпределение, честотни речници на 1-, 2- и
3-грамите. Методът е същият като във вариант 1; експериментът е описателен.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..base import Experiment, Result, register
from ..features import TIMEZONE
from ..text import STOP_LEMMAS, STOP_WORDS, preprocess

MAX_ROWS, TOP, MIN_COUNT = 200_000, 100, 3
PERIOD_FROM, PERIOD_TO = "2021-07-01", "2026-07-01"     # периодът на изследването (config.yaml на вариант 1)


def study_window(path, columns: list[str]):
    """Суровата таблица на платформата, приведена към реда на `load_window` във вариант 1.

    Връща таблицата (pyarrow) и индексите на редовете в периода на изследването,
    подредени по момент на публикуване (устойчиво) – без да се зареждат текстовете в pandas.
    """
    table = pq.read_table(path, columns=["published_at"] + columns)
    published = pd.to_datetime(table.column("published_at").to_pandas(), utc=True, errors="coerce")
    local = published.dt.tz_convert(TIMEZONE)
    keep = (local >= pd.Timestamp(PERIOD_FROM, tz=TIMEZONE)) & (local < pd.Timestamp(PERIOD_TO, tz=TIMEZONE))
    idx = np.flatnonzero(keep.to_numpy())
    order = np.argsort(published.to_numpy()[idx], kind="stable")
    return table, idx[order], published


def ngrams(tokens, n: int) -> list[str]:
    return list(tokens) if n <= 1 else [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def frequency_table(documents, n: int, top: int, min_count: int) -> pd.DataFrame:
    counts, doc_freq, total = Counter(), Counter(), 0
    for tokens in documents:
        total += 1
        grams = ngrams(tokens, n)
        counts.update(grams)
        doc_freq.update(set(grams))
    rows = [{"израз": g, "честота": c, "документи": doc_freq[g], "дял документи": doc_freq[g] / max(total, 1)}
            for g, c in counts.items() if c >= min_count]
    columns = ["израз", "честота", "документи", "дял документи"]
    if not rows:
        return pd.DataFrame(columns=columns)
    # при равна честота редът е по азбучен ред на израза, за да е определен
    table = pd.DataFrame(rows, columns=columns).sort_values(["честота", "израз"], ascending=[False, True])
    return table.head(top).reset_index(drop=True)


def lexical_profile(documents) -> dict:
    counts = Counter()
    lengths = []
    for tokens in documents:
        counts.update(tokens)
        lengths.append(len(tokens))
    total = int(sum(lengths))
    freq = np.array(list(counts.values()), dtype=float)
    p = freq / freq.sum() if freq.size else freq
    entropy = float(-np.sum(p * np.log2(p)) / np.log2(len(counts))) if len(counts) >= 2 else np.nan
    return {"документи": float(max(len(lengths), 1)), "токени": float(total), "различни леми": float(len(counts)),
            "type-token ratio": len(counts) / max(total, 1), "средна дължина": total / max(len(lengths), 1),
            "нормализирана ентропия": entropy}


@register
class LexicalProfile(Experiment):
    id = "A1"
    title = "Предварителна обработка и лексикален профил"
    question = "Какъв е речникът на уеб заглавията след обработката на текста и кои изрази са най-чести?"
    method = "Честотни разпределения на лемите и на N-грамите; отношение типове/токени; нормализирана ентропия"
    v1_method = "Честотни разпределения на лемите и на N-грамите; отношение типове/токени; нормализирана ентропия"
    v1_module = "attentionlab/experiments/a1_preprocessing.py"

    def run(self, data, **params) -> Result:
        res = Result()
        table, ordered, _ = study_window(data.path("web"), ["title"])
        has_title = pc.is_valid(table.column("title")).to_numpy(zero_copy_only=False)
        ordered = ordered[has_title[ordered]]
        max_rows = min(MAX_ROWS, data.sample) if data.sample else MAX_ROWS
        if len(ordered) > max_rows:
            # същото теглене като `DataFrame.sample(max_rows, random_state=42)` във вариант 1
            pick = np.random.RandomState(data.cfg.seed).choice(len(ordered), size=max_rows, replace=False)
            chosen = ordered[pick]
        else:
            chosen = ordered
        titles = table.column("title").take(chosen).to_pylist()
        del table
        documents = [preprocess(str(t).strip()) for t in titles]

        profile = lexical_profile(documents)
        res.table("Лексикален профил", pd.DataFrame([{"показател": k, "стойност": v} for k, v in profile.items()]))
        for n in (1, 2, 3):
            res.table(f"{n}-грами", frequency_table(documents, n, TOP, MIN_COUNT))
        for k in ("документи", "токени", "различни леми", "type-token ratio", "нормализирана ентропия"):
            res.metric(k, profile[k])
        res.metric("средна дължина", profile["средна дължина"])
        res.metric("заглавия в корпуса", float(len(ordered)))

        if data.sample:
            res.note(f"ПРОБА: {len(chosen)} заглавия вместо {MAX_ROWS}; числата не се цитират.")
        res.note(f"Извадката е {len(chosen)} от {len(ordered)} уеб заглавия в периода на изследването, изтеглена със "
                 "същото случайно начало и по същия начин като във вариант 1.")
        res.note("Лематизацията не променя собствените имена (главна буква извън началото или изцяло главни букви). "
                 f"Стоп-думите са {len(STOP_WORDS)} словоформи и {len(STOP_LEMMAS)} леми на служебни думи, "
                 "пренесени от вариант 1.")
        res.note("Експериментът е описателен: методът е същият като във вариант 1 и числата трябва да съвпадат; "
                 "разлика би означавала друга версия на лематизатора или различна извадка.")
        return res
